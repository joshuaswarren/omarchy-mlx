// bench_kv_restore.cpp — local-NVMe KV-restore read-path benchmark.
//
// Simulates the MFlashKV/SSD-tier restore shape: a directory of chunk files
// (safetensors-style, 2–64 MiB each) read whole into memory, in the order a
// ParallelFileReader consumer issues them. Five read strategies:
//
//   serial          sequential pread of each chunk (unbatched reader shape)
//   batched         per-chunk piece reads on a worker pool (read-batches shape)
//   odirect         batched pool + O_DIRECT, aligned buffers (no ARC pollution)
//   uring           io_uring submission queue across all chunks, buffered
//   uring-odirect   io_uring + O_DIRECT (cold-restore zero-copy path)
//
// Every mode must produce the identical dataset checksum — that is the
// byte-integrity contract, asserted by --selftest.
//
// Build: g++ -O2 -std=c++17 -pthread bench_kv_restore.cpp -o bench_kv_restore
// Run:   ./bench_kv_restore --dir /path/to/chunks --files 64 --mib 16 --iters 3
//        ./bench_kv_restore --selftest
//
// io_uring is used through raw syscalls (no liburing) so the tool builds on
// any Linux ≥5.1 host with <linux/io_uring.h>.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/utsname.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kPiece = 1 << 20; // default piece 1 MiB
constexpr int kDefaultQD = 64;

// --- data generation: incompressible PRNG bytes (ZFS compresses zeros) ---
uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint64_t rng_next() {
  uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// cheap sampled fold: every 8 bytes at 4 KiB stride + length/offset mix.
// catches misplacement, short reads, stale buffers — the real failure modes.
uint64_t fold_piece(const uint8_t* p, size_t n, uint64_t off) {
  uint64_t h = 0xCBF29CE484222325ull ^ (off * 0x9E3779B1ull) ^ n;
  for (size_t i = 0; i + 8 <= n; i += 4096) {
    uint64_t w;
    memcpy(&w, p + i, 8);
    h = (h ^ w) * 0x100000001B3ull;
  }
  uint64_t tail;
  memcpy(&tail, p + n - 8, 8);
  return (h ^ tail) * 0x100000001B3ull;
}

struct Dataset {
  std::string dir;
  std::vector<std::string> files;
  size_t piece = kPiece;
  size_t total_bytes = 0;
};

int gen_files(const Dataset& ds, int nfiles, size_t mib) {
  std::vector<uint8_t> buf(kPiece);
  for (int f = 0; f < nfiles; ++f) {
    char path[512];
    snprintf(path, sizeof(path), "%s/kvchunk-%04d.bin", ds.dir.c_str(), f);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("gen open"); return 1; }
    for (size_t i = 0; i < mib; ++i) {
      uint64_t* w = reinterpret_cast<uint64_t*>(buf.data());
      for (size_t j = 0; j < kPiece / 8; ++j) w[j] = rng_next();
      ssize_t r = write(fd, buf.data(), kPiece);
      if (r != (ssize_t)kPiece) { perror("gen write"); return 1; }
    }
    close(fd);
  }
  return 0;
}

std::vector<std::string> list_chunks(const std::string& dir) {
  std::vector<std::string> out;
  DIR* d = opendir(dir.c_str());
  if (!d) return out;
  while (auto* e = readdir(d))
    if (strncmp(e->d_name, "kvchunk-", 8) == 0) out.push_back(dir + "/" + e->d_name);
  closedir(d);
  std::sort(out.begin(), out.end());
  return out;
}

// ---------------- serial: one pread stream per chunk ----------------
uint64_t run_serial(const Dataset& ds) {
  std::vector<uint8_t> buf(kPiece);
  uint64_t h = 0;
  for (auto& f : ds.files) {
    int fd = open(f.c_str(), O_RDONLY);
    if (fd < 0) { perror("serial open"); exit(1); }
    off_t off = 0;
    ssize_t r;
    while ((r = pread(fd, buf.data(), kPiece, off)) > 0) {
      h ^= fold_piece(buf.data(), r, off);
      off += r;
    }
    close(fd);
  }
  return h;
}

// ---------------- pooled piece reads (batched / odirect) ----------------
struct Pool {
  int workers;
  std::vector<std::thread> ts;
  std::mutex m;
  std::condition_variable cv;
  std::vector<std::function<void()>> q;
  size_t qi = 0;
  std::atomic<int> inflight{0};
  std::condition_variable done;
  bool stop = false;

  explicit Pool(int n) : workers(n) {}
  void start() {
    for (int i = 0; i < workers; ++i)
      ts.emplace_back([this] {
        for (;;) {
          std::function<void()> job;
          {
            std::unique_lock lk(m);
            cv.wait(lk, [&] { return stop || qi < q.size(); });
            if (stop) return;
            job = std::move(q[qi++]);
          }
          job();
          if (--inflight == 0) done.notify_all();
        }
      });
  }
  // Swap a whole batch in atomically: workers only ever see q/qi/inflight
  // change together under m, so a stale predicate can't dequeue early.
  void run(std::vector<std::function<void()>> jobs) {
    {
      std::lock_guard lk(m);
      q = std::move(jobs);
      qi = 0;
      inflight = (int)q.size();
    }
    cv.notify_all();
    std::unique_lock lk(m);
    done.wait(lk, [&] { return inflight.load() == 0; });
  }
  ~Pool() {
    { std::lock_guard lk(m); stop = true; }
    cv.notify_all();
    for (auto& t : ts) t.join();
  }
};

uint64_t run_pooled(const Dataset& ds, int nworkers, bool direct) {
  Pool pool(nworkers);
  pool.start();
  std::atomic<uint64_t> h{0};
  std::mutex bm;
  std::vector<uint8_t*> bufs; // freelist, caps at nworkers by construction
  auto take = [&]() -> uint8_t* {
    std::lock_guard lk(bm);
    if (!bufs.empty()) { auto* b = bufs.back(); bufs.pop_back(); return b; }
    uint8_t* b;
    if (posix_memalign((void**)&b, 4096, ds.piece)) exit(1);
    return b;
  };
  auto give = [&](uint8_t* b) { std::lock_guard lk(bm); bufs.push_back(b); };
  int flags = O_RDONLY | (direct ? O_DIRECT : 0);
  for (auto& f : ds.files) {
    int fd = open(f.c_str(), flags);
    if (fd < 0) { perror("pooled open"); exit(1); }
    struct stat st;
    fstat(fd, &st);
    std::vector<std::function<void()>> jobs;
    for (off_t off = 0; off < st.st_size; off += (off_t)ds.piece) {
      size_t n = std::min<off_t>((off_t)ds.piece, st.st_size - off);
      jobs.push_back([&, fd, off, n] {
        uint8_t* b = take();
        ssize_t r = pread(fd, b, n, off);
        if (r != (ssize_t)n) { fprintf(stderr, "short read %zd/%zu\n", r, n); exit(1); }
        uint64_t old = h.load();
        while (!h.compare_exchange_weak(old, old ^ fold_piece(b, n, off))) {}
        give(b);
      });
    }
    pool.run(std::move(jobs));
    close(fd);
  }
  for (auto b : bufs) free(b);
  return h.load();
}

// ---------------- io_uring (raw syscalls) ----------------
struct Ring {
  int fd = -1;
  unsigned* sq_tail = nullptr; unsigned* sq_mask = nullptr; unsigned* sq_array = nullptr;
  unsigned* cq_head = nullptr; unsigned* cq_tail = nullptr; unsigned* cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  io_uring_sqe* sqes = nullptr;
  unsigned* sq_head = nullptr;
  void* sq_ring = nullptr; void* cq_ring = nullptr;
  size_t sq_ring_sz = 0, cq_ring_sz = 0, sqes_sz = 0;
  unsigned entries = 0;

  bool init(unsigned n) {
    io_uring_params p;
    memset(&p, 0, sizeof(p));
    fd = (int)syscall(__NR_io_uring_setup, n, &p);
    if (fd < 0) { perror("io_uring_setup"); return false; }
    entries = p.sq_entries;
    sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
    sq_ring = mmap(0, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    cq_ring = mmap(0, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    sqes = (io_uring_sqe*)mmap(0, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sq_ring == MAP_FAILED || cq_ring == MAP_FAILED || sqes == MAP_FAILED) {
      perror("uring mmap"); return false;
    }
    sq_head = (unsigned*)((char*)sq_ring + p.sq_off.head);
    sq_tail = (unsigned*)((char*)sq_ring + p.sq_off.tail);
    sq_mask = (unsigned*)((char*)sq_ring + p.sq_off.ring_mask);
    sq_array = (unsigned*)((char*)sq_ring + p.sq_off.array);
    cq_head = (unsigned*)((char*)cq_ring + p.cq_off.head);
    cq_tail = (unsigned*)((char*)cq_ring + p.cq_off.tail);
    cq_mask = (unsigned*)((char*)cq_ring + p.cq_off.ring_mask);
    cqes = (io_uring_cqe*)((char*)cq_ring + p.cq_off.cqes);
    return true;
  }
  int submit(unsigned want, unsigned minc) {
    return (int)syscall(__NR_io_uring_enter, fd, want, minc,
                        minc ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
  }
  ~Ring() {
    if (sq_ring && sq_ring != MAP_FAILED) munmap(sq_ring, sq_ring_sz);
    if (cq_ring && cq_ring != MAP_FAILED) munmap(cq_ring, cq_ring_sz);
    if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
    if (fd >= 0) close(fd);
  }
};

struct Job { int fd; off_t off; size_t n; int buf; };

uint64_t run_uring(const Dataset& ds, unsigned qd, bool direct) {
  std::vector<Job> jobs;
  std::vector<int> fds;
  int flags = O_RDONLY | (direct ? O_DIRECT : 0);
  for (auto& f : ds.files) {
    int fd = open(f.c_str(), flags);
    if (fd < 0) { perror("uring open"); exit(1); }
    fds.push_back(fd);
    struct stat st;
    fstat(fd, &st);
    for (off_t off = 0; off < st.st_size; off += (off_t)ds.piece)
      jobs.push_back({fd, off, (size_t)std::min<off_t>((off_t)ds.piece, st.st_size - off), -1});
  }
  std::vector<uint8_t*> bufs(qd);
  for (auto& b : bufs)
    if (posix_memalign((void**)&b, 4096, ds.piece)) exit(1);
  std::vector<int> freebuf(qd);
  for (unsigned i = 0; i < qd; ++i) freebuf[i] = (int)i;

  Ring ring;
  if (!ring.init(qd)) exit(1);
  uint64_t h = 0;
  size_t next = 0, inflight = 0;
  while (next < jobs.size() || inflight) {
    unsigned submitted = 0;
    while (next < jobs.size() && inflight < qd && !freebuf.empty()) {
      unsigned idx = *ring.sq_tail & *ring.sq_mask;
      io_uring_sqe* s = &ring.sqes[idx];
      memset(s, 0, sizeof(*s));
      Job& j = jobs[next];
      j.buf = freebuf.back(); freebuf.pop_back();
      s->opcode = IORING_OP_READ;
      s->fd = j.fd;
      s->off = j.off;
      s->addr = (uintptr_t)bufs[j.buf];
      s->len = (unsigned)j.n;
      s->user_data = next;
      ring.sq_array[idx] = idx;
      __atomic_store_n(ring.sq_tail, *ring.sq_tail + 1, __ATOMIC_RELEASE);
      ++next; ++inflight; ++submitted;
    }
    if (ring.submit(submitted, 1) < 0) { perror("io_uring_enter"); exit(1); }
    for (;;) {
      unsigned head = __atomic_load_n(ring.cq_head, __ATOMIC_ACQUIRE);
      if (head == __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE)) break;
      io_uring_cqe* c = &ring.cqes[head & *ring.cq_mask];
      size_t ji = (size_t)c->user_data;
      Job& j = jobs[ji];
      if (c->res != (int)j.n) {
        fprintf(stderr, "uring short/err read %d/%zu\n", c->res, j.n); exit(1);
      }
      h ^= fold_piece(bufs[j.buf], j.n, j.off);
      freebuf.push_back(j.buf);
      __atomic_store_n(ring.cq_head, head + 1, __ATOMIC_RELEASE);
      --inflight;
    }
  }
  for (auto b : bufs) free(b);
  for (int fd : fds) close(fd);
  return h;
}

// ---------------- driver ----------------
struct Args {
  std::string dir;
  std::string modes = "serial,batched,odirect,uring,uring-odirect";
  int files = 64;
  size_t mib = 16;
  int iters = 3;
  int workers = 0; // 0 = nproc/2
  unsigned qd = kDefaultQD;
  bool selftest = false;
  bool gen = true;
  bool genonly = false;
  uint64_t ref_checksum = 0; // nonzero = skip the warming serial reference
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&] { return std::string(argv[++i]); };
    if (k == "--dir") a.dir = next();
    else if (k == "--modes") a.modes = next();
    else if (k == "--files") a.files = atoi(next().c_str());
    else if (k == "--mib") a.mib = atol(next().c_str());
    else if (k == "--iters") a.iters = atoi(next().c_str());
    else if (k == "--workers") a.workers = atoi(next().c_str());
    else if (k == "--qd") a.qd = (unsigned)atoi(next().c_str());
    else if (k == "--selftest") a.selftest = true;
    else if (k == "--no-gen") a.gen = false;
    else if (k == "--genonly") a.genonly = true;
    else if (k == "--ref-checksum") a.ref_checksum = strtoull(next().c_str(), nullptr, 16);
    else { fprintf(stderr, "unknown arg %s\n", k.c_str()); exit(2); }
  }
  return a;
}

bool want(const Args& a, const char* m) {
  size_t pos = 0;
  for (;;) {
    size_t comma = a.modes.find(',', pos);
    if (a.modes.substr(pos, comma == std::string::npos ? comma : comma - pos) == m)
      return true;
    if (comma == std::string::npos) return false;
    pos = comma + 1;
  }
}

void provenance() {
  struct utsname u;
  uname(&u);
  struct statfs sf;
  statfs("/tmp", &sf);
  printf("provenance: kernel=%s arch=%s tmpfs_magic=0x%lx nproc=%ld\n",
         u.release, u.machine, (unsigned long)sf.f_type, sysconf(_SC_NPROCESSORS_ONLN));
}

using Clock = std::chrono::steady_clock;

double bench_mode(const char* name, const Dataset& ds, uint64_t expect,
                  int iters, std::function<uint64_t()> fn) {
  if (iters <= 0) return 0.0;
  std::vector<double> gbs;
  for (int i = 0; i < iters; ++i) {
    auto t0 = Clock::now();
    uint64_t h = fn();
    auto t1 = Clock::now();
    if (expect && h != expect) {
      printf("FAIL %s iter%d checksum %016lx != %016lx\n", name, i, h, expect);
      exit(1);
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double g = (double)ds.total_bytes / 1e9 / (ms / 1e3);
    gbs.push_back(g);
    printf("%-14s iter%d  %8.1f ms  %6.2f GB/s\n", name, i, ms, g);
    fflush(stdout);
  }
  std::sort(gbs.begin(), gbs.end());
  return gbs[gbs.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  provenance();

  if (a.selftest) {
    a.dir = "/tmp/kvbench-selftest";
    a.files = 8; a.mib = 4; a.iters = 1;
    mkdir(a.dir.c_str(), 0755);
  }
  if (a.dir.empty()) { fprintf(stderr, "--dir required\n"); return 2; }
  Dataset ds{a.dir, {}, kPiece, 0};
  if (a.gen && gen_files(ds, a.files, a.mib)) return 1;
  if (a.genonly) { printf("generated %d x %zu MiB in %s\n", a.files, a.mib, a.dir.c_str()); return 0; }
  ds.files = list_chunks(a.dir);
  if (ds.files.empty()) { fprintf(stderr, "no kvchunk-* files in %s\n", a.dir.c_str()); return 2; }
  for (auto& f : ds.files) {
    struct stat st; stat(f.c_str(), &st); ds.total_bytes += st.st_size;
  }
  int workers = a.workers ? a.workers : (int)sysconf(_SC_NPROCESSORS_ONLN) / 2;
  printf("dataset: %zu files, %.2f GiB total, piece %zu KiB, workers %d, qd %u\n",
         ds.files.size(), ds.total_bytes / (double)(1 << 30),
         ds.piece >> 10, workers, a.qd);

  uint64_t ref;
  if (a.ref_checksum) {
    ref = a.ref_checksum;
  } else {
    auto t0 = Clock::now();
    ref = run_serial(ds); // reference checksum (also = cold serial iter 0)
    auto t1 = Clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("%-14s iter0  %8.1f ms  %6.2f GB/s  checksum %016lx\n", "serial",
           ms, (double)ds.total_bytes / 1e9 / (ms / 1e3), ref);
  }
  if (!a.selftest && want(a, "serial"))
    bench_mode("serial", ds, ref, a.ref_checksum ? a.iters : a.iters - 1,
               [&] { return run_serial(ds); });
  if (!a.selftest) {
    double b = 0, d = 0, u = 0, uo = 0;
    if (want(a, "batched"))
      b = bench_mode("batched", ds, ref, a.iters,
                     [&] { return run_pooled(ds, workers, false); });
    if (want(a, "odirect"))
      d = bench_mode("odirect", ds, ref, a.iters,
                     [&] { return run_pooled(ds, workers, true); });
    if (want(a, "uring"))
      u = bench_mode("uring", ds, ref, a.iters,
                     [&] { return run_uring(ds, a.qd, false); });
    if (want(a, "uring-odirect"))
      uo = bench_mode("uring-odirect", ds, ref, a.iters,
                      [&] { return run_uring(ds, a.qd, true); });
    printf("median GB/s: batched %.2f  odirect %.2f  uring %.2f  uring-odirect %.2f\n",
           b, d, u, uo);
  }
  if (a.selftest) {
    uint64_t hb = run_pooled(ds, 4, false), hd = run_pooled(ds, 4, true);
    uint64_t hu = run_uring(ds, 8, false), huo = run_uring(ds, 8, true);
    bool ok = hb == ref && hd == ref && hu == ref && huo == ref;
    printf("selftest: serial=%016lx batched=%016lx odirect=%016lx uring=%016lx uring-odirect=%016lx -> %s\n",
           ref, hb, hd, hu, huo, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  return 0;
}
