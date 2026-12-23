#!/usr/bin/env bash
# BEY-05 G13C env-matrix screen: 4B@2048 decode, 5 arms x 4 interleaved pairs.
# Runs inside gpu-turn; one leg = fresh bench_decode subprocess.
set -uo pipefail
cd "$HOME/scratch/wAY-bey05-r2"
exec "$HOME/venvs/wAY-bey05-r2/bin/python" abba.py \
  --venv "$HOME/venvs/wAY-bey05-r2" \
  --wt "$HOME/scratch/wAY-bey05-r2/wt" \
  --cell 4b2048 --arms ship,blk6,blk8,rnvec4,rn32 --pairs 4 \
  --out "$HOME/scratch/wAY-bey05-r2/screen-4b2048.jsonl"
