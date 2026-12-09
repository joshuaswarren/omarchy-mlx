# ANECCompile: h16 whole-encoder MIL -> HWX (G414 capture run)

Question this answers: does Apple's `ANECCompile` accept `TargetArchitecture
h16` on the rewritten Parakeet encoder MIL, and what does it emit.

## Environment

- Host: Mac13,2, macOS 26.6.2 (25G83), Xcode 27.2 (27B52)
- Tool: `ane-compile-hwx`, the `dlopen`/`dlsym` build — `ANECompiler.framework`
  is dyld-cache-only on macOS 26+, so the `-framework` link fails; the binary
  resolves `ANECCompile` at runtime and prints the callback info dictionary on
  failure. (Patch held on `wAY/ane-compile-hwx-dlopen` @ `0009903b`,
  ane-linux-experiments issue #26; the pre-push hook there currently rejects
  new refs.)

## Input

`cap-enc/` in the capture layout: `model.mil` — the ios18-dialect encoder MIL
produced by `xcrun coremlc compile encoder.mlpackage` and rewritten by
`overlay/tools/coreml/h16_encoder_mil.py` (3265 lines) — plus
`weights/weight.bin` and `weights/normalized.bin` carrying the `0xdeadbeef`
blob-file headers the parser requires.

## Run

```
$ /usr/bin/time -p ./tools/ane-compile-hwx cap-enc out-enc2 h16
}
callback_status=0
ANECCompile=0 callback_status=0
hwx_normalise: program command is not the 0x8a0 non-mixed layout
hwx-normalise failed (rc=1); output kept unnormalised
real 15.25
user 13.28
sys 0.74
```

`ANECCompile=0` — the compile succeeded. The `hwx_normalise` refusal is the
tool's own post-pass, not the compiler: this program uses the mixed layout,
and the bundle builder (`build_whole_encoder_bundle_h16.py`) consumes the
unnormalised object directly.

## Output

`out-enc2/model.hwx`: 450,904,064 bytes,
sha256 `aad9f8b6984c528f05b8add244439b195a7a206a12c034559455bee902db8c17`.

A first run of the same command produced the same-size object with a
different sha256 (`39373a8d6424681dc765ef56b43e6cc548488b3a90c6b511143d511ee561b53d`);
the emitted HWX is not byte-deterministic between runs (header metadata). The
first run's object is the one sealed into the `parakeet-encoder-whole-h16`
bundle — subtype 7 (H16G), 3001 tasks, validated by the bundle's `--check`
against the golden `encoder_hidden` (published as the
`g414-parakeet-encoder-h16` release asset on this repository).

Wall time: ~13 s on the first run, 15.25 s on the receipt run.
