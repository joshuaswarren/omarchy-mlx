# RSI-1 G2 / M6 RX 7600 — blocked (host on macOS)

Lane wG6. 2026-12-19. Linux eGPU RSI-1 loop blocked: ssh m6 is Darwin, not Linux 7.3.0-m6-union+.

Planned: SDPA_ONLINE ABBA then QMM Rows4 on RADV NAVI33; harness ~/scratch/wG6-rsi1-m6 on Linux.

Verified Linux earlier: renderD129, flock lock_ok, venv /usr/lib/omarchy-mlx/venv/bin/python.

Now: uname Darwin 27.0.0, HOME=/Users/joshuawarren — no reboot per P0.

Resume: flock /tmp/m6-rx7600.lock, run ~/scratch/wG6-rsi1-m6/run_rsi1_abba.sh when Linux returns.
