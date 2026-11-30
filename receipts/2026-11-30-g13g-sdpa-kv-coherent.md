# G13G coherent ValueCache reads in sdpa_decode_online_rope (#1365)

- Defect: on Apple M1 (G13G), the producer-direct KV window store lands
  through a `writeonly` Sum binding; the online-rope decode kernel's
  later-submission `readonly` `ValueCache` load never sees it — the aliased
  `writeonly`/`readonly` pair `fast_rope.comp` documents as dropping
  stores. Sequential decode corrupts once the KV offset passes ~166
  (issue #1365 seq arm; the fused kernel is gated off on G13G by #1379).
- Heal verified on hardware (jwm1, wheel +c454f6db): `coherent readonly`
  on `ValueCache` emits pos46=1887 with the fused kernel forced on
  (`MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=2304`).
- Perf, 5-pair ABBA base 40a82140 vs head, Qwen3-4B-4bit ctx=2048,
  identical ids every pair and across hosts (f80f2037a7b89d5a):
  unconditional coherent: jwm1 (G13G) decode +0.01%, prefill +0.06%;
  m2 (G14C) decode +8.99%, prefill -0.06%. The qualifier is free where it
  is needed and ~9% decode where it is not — hence the `_coh` twins
  selected only by `omarchy::sdpa_kv_coherent_part` (G13G default;
  MLX_OMARCHY_SDPA_KV_COHERENT overrides). On every other part the
  pipeline is byte-identical to base.
- Gated head ABBA (this commit) re-runs below once wheels build.
- Note: the split_p1 coherent reads from the earlier probe are dropped;
  Main's merge bar asked for the single verified binding only.
