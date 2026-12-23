"""Absolute time accounting for Qwen3.5-2B, base wheel vs prefill-3000 wheel, from the medians in the row-built tables.
Decode time over N-1 generated intervals = (N-1) / decode_tok_s; prefill time = prompt_tokens / prefill_tok_s.
Medians are typed in from data/tables.txt (rb3 for 64 decode tokens, rb4 for 256). Usage: time_accounting.py"""
CASES = [
    # label, decode tokens, base decode tok/s, p3000 decode tok/s, prompt tokens, base prefill tok/s, p3000 prefill tok/s
    ("ctx512, 64 tokens (twin-control run)", 63, 230.4, 219.3, 460, 516.4, 654.7),
    ("ctx2048, 64 tokens (twin-control run)", 63, 227.8, 214.8, 1930, 707.2, 908.1),
    ("ctx512, 256 tokens", 255, 260.2, 255.8, 460, 518.8, 657.7),
    ("ctx2048, 256 tokens", 255, 250.7, 247.3, 1930, 711.0, 913.3),
]
print(f"{'case':40s} {'decode +ms':>11s} {'prefill saved ms':>17s} {'net ms':>8s}")
for label, n, d0, d1, pt, p0, p1 in CASES:
    dec = n / d1 * 1000 - n / d0 * 1000
    pre = pt / p0 * 1000 - pt / p1 * 1000
    print(f"{label:40s} {dec:11.1f} {pre:17.1f} {pre - dec:8.1f}")
