"""Linux io_uring + O_DIRECT reads with reusable buffers, for the MFlashKV-style expert streaming.

Ported from omarchy-cluster's verified IoBatch reader
(omarchy-cluster receipts/2026-12-07-uring-expert-reads, `omarchy_cluster/iobatch.py`): one kernel ring per session,
a read names a byte range and the caller keeps the buffer, queued chunks issue as ring slots free up, and finishing a
read reaps its completions. Every read is split into chunks of at most 1 MiB so one expert keeps several commands in
the device queue. With `direct` the file is opened O_DIRECT: the kernel reads the 4 KiB-aligned span around the range
straight into the read's own page-aligned reusable buffer, and the page cache is left alone. Buffers are pooled by
size (a stream-mode layer reads the same few expert part sizes again and again) and registered with the ring once
(sparse fixed-buffer table) so the kernel does not pin and unpin pages per chunk; a buffer the RLIMIT_MEMLOCK limit
refuses is read the plain way.

`available()` says whether the module's ring path can run (Linux with liburing's FFI library, 2.4 or newer).
`ExpertReader` picks the ring per file — ring reads only on network filesystems, where the matched bench measured
them winning; local block devices keep parallel `os.pread` threads, so default-on never regresses a local read —
and the pread threads are also the whole reader when `available()` is false.
"""
import ctypes
import ctypes.util
import errno
import mmap
import os
import platform
import threading
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor

ALIGN = 4096
# A whole expert projection read as one command waits on one queue slot; 1 MiB is the Apple NVMe's max_sectors_kb.
CHUNK = 1 << 20
DEPTH = 64
SLOTS = 1024  # fixed-buffer table entries; a buffer past them is read unregistered
READERS = 4  # the pread fallback's thread count (stream.py's READERS)

_lib_cache = []


def prefetch_prefix(path, length):
    """Hint a bounded buffered read without waiting or owning the file."""
    if length <= 0 or not hasattr(os, "POSIX_FADV_WILLNEED"):
        return
    try:
        with open(path, "rb", buffering=0) as file:
            os.posix_fadvise(file.fileno(), 0, length, os.POSIX_FADV_WILLNEED)
    except OSError:
        # Regular reads still determine success and report any I/O error.
        pass


def _lib():
    if not _lib_cache:
        lib = None
        for name in ("liburing-ffi.so.2", ctypes.util.find_library("uring-ffi")):
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name, use_errno=True)
                break
            except OSError:
                continue
        if lib is not None:
            p, i, u32, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64
            lib.io_uring_queue_init.argtypes = [u32, p, u32]
            lib.io_uring_queue_exit.argtypes = [p]
            lib.io_uring_get_sqe.argtypes = [p]
            lib.io_uring_get_sqe.restype = p
            lib.io_uring_prep_read.argtypes = [p, i, p, u32, u64]
            lib.io_uring_sqe_set_data64.argtypes = [p, u64]
            lib.io_uring_submit.argtypes = [p]
            lib.io_uring_submit_and_wait.argtypes = [p, u32]
            lib.io_uring_peek_cqe.argtypes = [p, ctypes.POINTER(p)]
            lib.io_uring_cqe_seen.argtypes = [p, p]
            lib.io_uring_cqe_get_data64.argtypes = [p]
            lib.io_uring_cqe_get_data64.restype = u64
            try:  # liburing 2.2+: a sparse table filled and emptied one buffer at a time
                lib.io_uring_register_buffers_sparse.argtypes = [p, u32]
                lib.io_uring_register_buffers_update_tag.argtypes = [p, u32, p, p, u32]
                lib.io_uring_prep_read_fixed.argtypes = [p, i, p, u32, u64, i]
                lib.fixed = True  # type: ignore[attr-defined]
            except AttributeError:
                lib.fixed = False  # type: ignore[attr-defined]
        _lib_cache.append(lib)
    return _lib_cache[0]


def available():
    """True when the io_uring path can run: Linux, liburing loaded, and the kernel allows io_uring."""
    if platform.system() != "Linux" or _lib() is None:
        return False
    try:
        with open("/proc/sys/kernel/io_uring_disabled") as f:
            if f.read().strip() not in ("", "0"):
                return False
    except OSError:
        pass  # pre-5.15 kernels have no such file and no io_uring either; the open below still decides
    try:
        os.close(os.eventfd(0))
    except (AttributeError, OSError):
        return False
    return True


class Status:
    PENDING = "pending"
    SUCCESS = "success"
    IO_ERROR = "io_error"
    NOT_COMPLETED = "not_completed"


# Filesystem magics (linux/magic.h) whose reads the ring has been measured to win on: a network share's latency
# hides the Python per-chunk cost that loses to plain preads on local NVMe (receipt README, matched ABBA bench).
NETWORK_FS_MAGICS = {0x6969}  # NFS_SUPER_MAGIC

_statfs = None  # resolved once: getattr + argtypes are not free and must not run per read
_statfs_ready = False
_statfs_lock = threading.Lock()
_network_fs_cache = {}  # path -> True/False/None; a mount does not change under a live serve process


def _resolve_statfs():
    global _statfs, _statfs_ready
    with _statfs_lock:
        if _statfs_ready:
            return _statfs
        fn = None
        if platform.system() == "Linux":
            fn = getattr(ctypes.CDLL(None, use_errno=True), "statfs", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
        _statfs = fn
        _statfs_ready = True
        return _statfs


def is_network_fs(path):
    """True for a known network filesystem (NFS today), False for everything else, None if statfs is unavailable.
    Cached per path: a mount does not change for a live serve process, and every read_slice call would otherwise
    repeat the syscall."""
    path = os.fspath(path)
    if path in _network_fs_cache:
        return _network_fs_cache[path]
    fn = _resolve_statfs()
    got = None
    if fn:
        buf = ctypes.create_string_buffer(1024)  # per call: a shared module buffer would race across threads
        if fn(path.encode(), buf) == 0:
            magic = int.from_bytes(bytes(buf.raw[0:8]), "little", signed=True)
            got = magic in NETWORK_FS_MAGICS
    _network_fs_cache[path] = got
    return got


class _Cqe(ctypes.Structure):
    _fields_ = [("user_data", ctypes.c_uint64), ("res", ctypes.c_int32), ("flags", ctypes.c_uint32)]


class _Iovec(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]


class Read:
    """One byte range of one file. `view()` is the range once `status` is SUCCESS; `error` names a failure."""

    def __init__(self, ring, fd, offset, length, direct):
        self.ring, self.offset, self.length = ring, offset, length
        start = offset & ~(ALIGN - 1) if direct else offset
        end = (offset + length + ALIGN - 1) & ~(ALIGN - 1) if direct else offset + length
        self._start, self._skip = start, offset - start
        self._buf = ring._take(max(end - start, ALIGN))
        self._addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
        self._slot = ring._slots.get(self._addr, -1)  # its fixed-buffer index, or -1 when not registered
        # A Read dropped without release() takes its registration with it: the slot is cleared, so no later mapping at
        # this address can inherit it. The buffer is not pooled: a view from result() may still be reading it.
        self._finalizer = weakref.finalize(self, ring._retire, self._buf) if self._slot >= 0 else None
        if self._finalizer is not None:
            self._finalizer.atexit = False
        self._fd, self._direct = fd, direct
        self._open = 0  # chunks issued or queued and not yet complete
        self._kernel = 0  # chunks the kernel holds: the buffer is not ours to reuse until they are reaped
        self._give_back = False
        self.status = Status.PENDING
        self.error = None
        self._chunks = [(o, min(ring.chunk, end - o)) for o in range(start, end, ring.chunk)]

    def view(self):
        if self._give_back:
            raise TypeError("read was released")
        return memoryview(self._buf)[self._skip:self._skip + self.length]

    def result(self):
        """The range's bytes as a memoryview; waits for this read only, issuing queued chunks meanwhile."""
        self.ring.finish(self)
        if self.status is not Status.SUCCESS:
            raise OSError(self.error or "read of %d bytes at %d did not complete" % (self.length, self.offset))
        return self.view()

    def done(self):
        return self.status is not Status.PENDING

    def release(self):
        """Hand the buffer back for the next read of the same size; the bytes from `view()` are gone after this."""
        if self.status is Status.PENDING:
            raise RuntimeError("release of a read still in flight")
        with self.ring._lock:
            if self._buf is None or self._give_back:
                return
            self._give_back = True
            if self._kernel == 0:  # else the last of a failed read's chunks to be reaped hands it back
                self.ring._give_back(self)


# Free read buffers kept for reuse, by size: a stream-mode layer reads the same few expert part sizes again and again,
# and a fresh buffer costs a page fault per page for the kernel to read into.
POOL_BYTES = 512 << 20


class IoRing:
    """One io_uring and the reads queued on it. Thread-safe: one lock covers the ring and its bookkeeping."""

    def __init__(self, depth=DEPTH, chunk=CHUNK, direct=True, pool_bytes=POOL_BYTES, fixed_bytes=POOL_BYTES):
        lib = _lib()
        if lib is None:
            raise OSError("liburing-ffi is not installed")
        if chunk % ALIGN:
            raise ValueError("chunk must be a multiple of %d" % ALIGN)
        self.depth, self.chunk, self.direct, self.pool_bytes = depth, chunk, direct, pool_bytes
        self.fixed_bytes, self.registered_bytes = fixed_bytes, 0
        self._lib = lib
        # struct io_uring is opaque here; 216 bytes in liburing 2.15 on LP64, so a page leaves room for growth.
        self._ring = ctypes.create_string_buffer(4096)
        rc = lib.io_uring_queue_init(depth, self._ring, 0)
        if rc < 0:
            raise OSError(-rc, "io_uring_queue_init: " + os.strerror(-rc))
        self._fds = {}
        self._queued = deque()  # (read, file offset, bytes) not yet in the ring
        self._inflight = {}  # user_data -> (read, file offset, bytes)
        self._next = 1
        self._free = {}  # size -> [mmap]
        self._free_bytes = 0
        self._lock = threading.RLock()
        self._slots = {}  # buffer address -> fixed-buffer index
        self._free_slots = []
        self._stuck = []  # buffers the kernel refused to unregister: kept mapped so no new buffer takes their address
        if fixed_bytes > 0 and lib.fixed and lib.io_uring_register_buffers_sparse(self._ring, SLOTS) == 0:
            self._free_slots = list(range(SLOTS - 1, -1, -1))

    def close(self):
        with self._lock:
            if self._ring is not None:
                while self._inflight:  # the kernel still writes into those reads' buffers
                    self._reap(True)
                self._lib.io_uring_queue_exit(self._ring)  # unregisters every fixed buffer
                self._ring = None
                self._slots.clear()
                self._free_slots = []
                self._stuck = []
            for fd, _ in self._fds.values():
                os.close(fd)
            self._fds.clear()

    def _take(self, size):
        with self._lock:
            free = self._free.get(size)
            if free:
                self._free_bytes -= size
                return free.pop()
            buf = mmap.mmap(-1, size)
            self._register(buf)
            return buf

    def _set_slot(self, slot, addr, size):
        iov, tag = _Iovec(addr, size), ctypes.c_uint64(0)
        return self._lib.io_uring_register_buffers_update_tag(self._ring, slot, ctypes.byref(iov), ctypes.byref(tag), 1)

    def _register(self, buf):
        """Pin `buf` once for every later read into it; a full table or budget, or a refusal, leaves it unregistered."""
        if not self._free_slots or self.registered_bytes + len(buf) > self.fixed_bytes:
            return
        addr, slot = ctypes.addressof(ctypes.c_char.from_buffer(buf)), self._free_slots.pop()
        if self._set_slot(slot, addr, len(buf)) < 0:  # ENOMEM is this buffer against the lock limit: a smaller may fit
            self._free_slots.append(slot)
            return
        self._slots[addr] = slot
        self.registered_bytes += len(buf)

    def _unregister(self, buf):
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        slot = self._slots.get(addr)
        if slot is None:
            return
        if self._set_slot(slot, None, 0) < 0:  # the kernel still holds it: keep it charged, mapped and out of reuse
            self._stuck.append(buf)
            return
        del self._slots[addr]
        self._free_slots.append(slot)
        self.registered_bytes -= len(buf)

    def _give_back(self, read):
        buf, read._buf = read._buf, None
        if read._finalizer is not None:
            read._finalizer.detach()
        self._give(buf)

    def _give(self, buf):
        with self._lock:
            if self._free_bytes + len(buf) <= self.pool_bytes:
                self._free.setdefault(len(buf), []).append(buf)
                self._free_bytes += len(buf)
            else:
                self._retire(buf)

    def _retire(self, buf):
        """Unregister a buffer that leaves the ring; its pages stop counting against the lock limit."""
        with self._lock:
            if self._ring is not None:
                self._unregister(buf)

    def _fd(self, path):
        """The file's descriptor and whether it is O_DIRECT: a filesystem that refuses O_DIRECT (tmpfs) reads buffered."""
        got = self._fds.get(path)
        if got is None:
            try:
                got = (os.open(path, os.O_RDONLY | os.O_DIRECT), True) if self.direct else None
            except OSError as e:
                if e.errno != errno.EINVAL:
                    raise
            got = self._fds[path] = got or (os.open(path, os.O_RDONLY), False)
        return got

    def read(self, path, offset, length):
        """Queue one range and issue what fits; returns at once."""
        with self._lock:
            fd, direct = self._fd(path)
            r = Read(self, fd, offset, length, direct)
            r._open = len(r._chunks)
            self._queued.extend((r, o, n) for o, n in r._chunks)
            self._issue()
            return r

    def _issue(self):
        lib, issued = self._lib, 0
        while self._queued and len(self._inflight) < self.depth:
            r, off, n = self._queued.popleft()
            if r.status is not Status.PENDING:
                continue
            sqe = lib.io_uring_get_sqe(self._ring)
            if not sqe:
                self._queued.appendleft((r, off, n))
                break
            if r._slot >= 0:
                lib.io_uring_prep_read_fixed(sqe, r._fd, r._addr + (off - r._start), n, off, r._slot)
            else:
                lib.io_uring_prep_read(sqe, r._fd, r._addr + (off - r._start), n, off)
            tag = self._next
            self._next += 1
            lib.io_uring_sqe_set_data64(sqe, tag)
            self._inflight[tag] = (r, off, n)
            r._kernel += 1
            issued += 1
        if issued:
            rc = lib.io_uring_submit(self._ring)
            if rc < 0:
                raise OSError(-rc, "io_uring_submit: " + os.strerror(-rc))

    def _reap(self, wait):
        lib = self._lib
        cqe = ctypes.c_void_p()
        if wait:
            # Submits whatever a failed io_uring_submit left in the SQ before waiting, so a tag in _inflight always
            # has its command in the kernel; a submit the kernel keeps refusing raises here instead of waiting forever.
            rc = -errno.EINTR
            while rc == -errno.EINTR:
                rc = lib.io_uring_submit_and_wait(self._ring, 1)
            if rc < 0:
                raise OSError(-rc, "io_uring_submit_and_wait: " + os.strerror(-rc))
        rc = lib.io_uring_peek_cqe(self._ring, ctypes.byref(cqe))
        while rc == 0 and cqe.value:
            c = _Cqe.from_address(cqe.value)
            tag, res = c.user_data, c.res
            lib.io_uring_cqe_seen(self._ring, cqe)
            r, off, n = self._inflight.pop(tag)
            r._kernel -= 1
            if r.status is Status.PENDING:
                if res < 0:
                    r.status, r.error = Status.IO_ERROR, "read at %d: %s" % (off, os.strerror(-res))
                elif res < n and off + res < r.offset + r.length:
                    # Zero bytes, or an O_DIRECT read stopping inside a block, is the end of the file.
                    if res == 0 or (r._direct and (off + res) % ALIGN):
                        r.status, r.error = Status.IO_ERROR, "end of file at %d" % (off + res)
                    else:  # a short read on the block grid: issue the rest
                        self._queued.appendleft((r, off + res, n - res))
                        r._open += 1
                r._open -= 1
                if r.status is Status.PENDING and r._open == 0:
                    r.status = Status.SUCCESS
            if r._kernel == 0 and r._give_back and r._buf is not None:
                self._give_back(r)
            rc = lib.io_uring_peek_cqe(self._ring, ctypes.byref(cqe))
        if rc < 0 and rc != -errno.EAGAIN:  # EAGAIN: nothing more to reap
            raise OSError(-rc, "io_uring cqe: " + os.strerror(-rc))
        self._issue()

    def poll(self):
        """Reap whatever has completed without waiting, and issue queued chunks into the freed slots."""
        with self._lock:
            if self._inflight:
                self._reap(False)

    def finish(self, read):
        with self._lock:
            while read.status is Status.PENDING:
                if not self._inflight:
                    self._issue()
                    if not self._inflight:
                        read.status, read.error = Status.NOT_COMPLETED, "pending read with nothing queued or in flight"
                        break
                self._reap(True)


class ExpertReader:
    """One session's expert-slice reads: io_uring + O_DIRECT with pooled buffers when available, pread threads otherwise.

    `read_slices` takes (path, offset, size) triples and returns the bytes in order; ring reads copy out of their
    pooled buffers before returning, so the caller owns its bytes and the buffer is reused at once.
    """

    def __init__(self, window=8, chunk=CHUNK, direct=True, force_pread=False):
        self.window = window
        self._ring = None
        self._fallback = None
        self._pread_fds = {}
        if available() and not force_pread:
            self._ring = IoRing(chunk=chunk, direct=direct)
        if self._fallback is None:
            self._fallback = ThreadPoolExecutor(READERS)
        self.ring_bytes = 0
        self.pread_bytes = 0

    def _use_ring(self, path):
        """Ring reads only where they have been measured to win: a network share. Local block devices keep preads
        (the matched bench measured -31% for the ring on local NVMe at expert-read size), so default-on never
        regresses a local read. The statfs verdict is cached per path, so this is a dict hit after a path's first slice."""
        return self._ring is not None and is_network_fs(path) is True

    def read_slices(self, wants):
        """[(path, offset, size)] -> [bytes], in order. One method for both paths, so callers never branch."""
        if self._ring is not None:
            ring_wants = [w for w in wants if self._use_ring(w[0])]
            pread_wants = [w for w in wants if not self._use_ring(w[0])]
            out = {}
            if ring_wants:
                reads = [self._ring.read(p, o, n) for p, o, n in ring_wants]
                for w, r in zip(ring_wants, reads):
                    out[w] = bytes(r.result())
                    r.release()
                self.ring_bytes += sum(len(b) for b in out.values())
            if pread_wants:
                for w, b in zip(pread_wants, self._pread_slices(pread_wants)):
                    out[w] = b
            return [out[w] for w in wants]
        return self._pread_slices(wants)

    def _pread_slices(self, wants):
        # Per-path descriptors kept for the reader's lifetime (closed in close()): stream reads revisit the same
        # shards every step, and an open-per-call leaks one fd per slice (wFQ review, repro 4 -> 804 fds).
        for p in {w[0] for w in wants}:
            if p not in self._pread_fds:
                self._pread_fds[p] = os.open(p, os.O_RDONLY)
        if len(wants) == 1:
            # A singleton from the async SSD worker has nothing to parallelize.
            path, off, size = wants[0]
            out = [os.pread(self._pread_fds[path], size, off)]
        else:
            pool = self._fallback
            assert pool is not None
            out = list(pool.map(lambda w: os.pread(self._pread_fds[w[0]], w[2], w[1]), wants))
        for (p, off, n), b in zip(wants, out):  # the ring path raises at EOF; the fallback must match
            if len(b) != n:
                raise OSError("short read of %d bytes at %d: got %d" % (n, off, len(b)))
        self.pread_bytes += sum(len(b) for b in out)
        return out

    def close(self):
        if self._ring is not None:
            self._ring.close()
            self._ring = None
        if self._fallback is not None:
            self._fallback.shutdown()
            self._fallback = None
        for fd in self._pread_fds.values():
            os.close(fd)
        self._pread_fds.clear()
