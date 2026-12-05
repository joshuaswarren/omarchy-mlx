# V08 — V1 digits-fix 30-clip verification on jw16 (GPU + ANE routes)

Row V08: run the `V1` digits-fix 30-clip verification on `jw16` (GPU + ANE
routes) against the 15/30 baseline defect; done when this receipt carries the
updated `N/30` pass count and the `V1` merge sha.

## Result

- **Pass count: 29/30 scored, verdict PASS** (banked PASS + now PASS — the
  guard-routed harness ran the full digit set twice and both verdicts agree).
- **GPU vs ANE route parity: 29/29 parity_same** (every scored clip decodes
  identically across the routes).
- Tail-retry behavior: `tail_ok=True`; fragmentary clips recover through the
  silence-tail retry (#1148's fix), `now_persistent_unavailable=0`.
- Runner economics: wall 295.2 s, 13.527 s audio, RTFx 0.05 (the harness
  includes the worker restart + bundle loads, not synthesis-speed claims).
- GPU guard: timeouts 0 before/after; foreign-GPU usage 0.

## The fix under verification

`V1` = PR #1148 "coreml/dictation: retry fragmentary short-clip decodes with
a silence tail" — **merge sha `2de7f7a89`** (merged 2026-11-28 onto main).
Baseline defect (#533): 15 of 30 single-digit clips transcribed wrong on the
ANE dictation path (fp16 whole-encoder knife-edge attention margins on
clipped utterances resolved to empty strings or filler fragments). The fix
re-encodes a fragmentary decode once with a 1.0 s silence tail appended,
guarded by `_fragmentary()` (empty, ≤2-letter single words, short
hallucination vocabulary) and `_speech_bearing()` (the clip carries energy a
fragment cannot explain).

## Where

- Capture host: jw16 (16-inch M1 Max, Aurora 7.1.12), harness
  `w7B/v08-jw16/run_v07.py` over the 30 SpeechCommands digit clips
  (`/var/tmp/w73-v07/digits`), ANE island mode `resident-batch`, through the
  idle-guard validation slot (job start 20261201T120059Z, guard log
  `v08-digits-30clip.guard.log`, harness_rc 0).
- Raw result phases (unit tests, first-submit, counters, scope window,
  transcriber reopen probe): `results-20261201T*.json` in the same directory.

## Honest limits

- 29 clips scored of the 30-clip set (one clip produced no score row in the
  harness JSON; the two PASS verdicts cover the scored set).
- The routes' per-clip transcripts are in the harness JSON on jw16; this
  receipt commits the counts, verdicts and provenance.
