# BEY-05: vkCreateQueryPool ENOSPC — root cause + verified fix (2026-12-16, lane w7W)

## Finding
GPU profiler attach failed with DRM_IOCTL_ASAHI_GEM_BIND_OBJECT ENOSPC on jw16
(M1 Max, boot jw16-5fbcc652). LD_PRELOAD shim census (binds.log) shows the
failing bind was range=524288 bytes (65536 queries x 8B); it is byte-space
exhaustion in the shared 64MiB kernel-VM window IOVA_KERN_TIMESTAMP_RANGE
(0xffffffae10000000..0xffffffae14000000, drivers/gpu/drm/asahi/file.rs ->
object.rs), NOT a per-process 256-entry count table.

## Evidence (this dir)
- binds.log: first attach landed 4x512KiB pools (obj 2-5); second attach's
  4th pool (handle=2025, range=524288) got ENOSPC; retry at 262144 (32768
  queries) bound all 4 slots (obj 7-10). rc=0 lines with stale errno are
  successes; only rc=-1 lines are real failures.
- decode-shim.log: 'vkCreateQueryPool shrunk to 32768' then 8 tokens.
- prof-shim.ndjson.gz: 4731 d-records, 0 dropped, 51 submissions.
- analysis-shim.txt: 8 tokens, 51.7 tok/s steady, gpu_busy 0.695,
  188 dispatches/token median; top kernel QmmVecQ4ResNormBF16R2S10W2VecFast.
- win-shim.jsonl: per-token windows. tsbind_shim.c + run_shim.sh: repro.

## Fix verified
Upstream omarchy-mlx 9c81a1e31 (profiler: retry encoder query-pool attach
with halved sizes, lane w7Y) cherry-picked onto jw16 wheel base f466fce,
keeping w7W's detach patch (Ctx dtor + detach() on encoder teardown).
Wheel: mlx_omarchy-0.32.4.dev202612160911+diag.f466fce (in
~/.venvs/w7w-bey05). Profiler now degrades 65536->32768->...->1024 instead
of losing the attach.

## Dead theories
- 'process mints ~256 binds before attach' — strace census showed ~17 binds.
- 'global table starved by chromium' — probe4: two processes each held 256
  binds concurrently (per-VM byte accounting per binding, shared window bytes).

## r6 headroom probe (2026-12-16 10:31Z, arena_headroom.c)
Fresh process, Honeykrisp ICD: single-pool bisect 32/16/8MiB all ENOSPC,
4MiB succeeds; immediately after, even one 512KiB pool fails. Reads as
~4.1-4.5MiB contiguous headroom (single consumed it) + scattered <512KiB
fragments, i.e. arena ~93% occupied by external consumers (chromium GPU
process 2x renderD128 live during probe per guard FOREIGN-GPU lines) and
transient lane jobs. Implications: profiler attach at 65536 (4x512KiB)
has ~even odds of a partial failure whenever another job just ran; the
halving retry lands comfortably (1024 queries = 8KiB floor). Re-run this
probe periodically: if max_single and concurrent_64k trend to 0 across
the boot, faulted-job retention is draining the arena and a reboot is
the only cure (kernel retains failed-job kernel_vm mappings).

## r7 trend point (2026-12-16 11:21Z) — occupancy is STABLE, not draining
Identical to r6 (~50 min apart): max_single=4MiB, concurrent_64k=0,
same 2 chromium FOREIGN-GPU fds, zero gpu timeouts between runs.
The ~60MiB occupancy is a plateau held by long-lived consumers, not a
monotonic leak: nothing continued to drain between the two probes.
Read: ENOSPC risk for 65536-query attaches stays ~constant this boot —
the halving retry is the right mitigation and its 8KiB floor is
comfortable. Re-probe still worthwhile if a lane job faults or after
heavy churn; two identical samples = trend flat.
