#!/usr/bin/env bash
# G29 one-command completion for the next quiet window on jw16 (run from a gh-authed box):
#   scripts/ci/g29_when_quiet.sh [watch-pid]
# Watches the co-tenant llama-server on jw16 (default: auto-detect; pass its pid to pin),
# waits for a quiet window (60 s jiffies delta <= 20 AND die temp < 72 C headroom),
# then dispatches the egpu-slot-thermal-ceiling workflow on main and streams the run.
# The in-leg THERMAL_QUIET witness and the egpu-slots-v2 gate re-verify quiescence and
# throttle state on the receipt itself; this script only decides WHEN to fire.
set -euo pipefail
HOST=16m1mbp
WORKFLOW=egpu-slot-thermal-ceiling.yml
WATCH_PID=${1:-}
sample() {
  # server jiffies + die temp, one line each
  ssh -o ConnectTimeout=8 "$HOST" 'pid='"${WATCH_PID:-$(pgrep -f llama-server | head -1)}"'; if [ -n "$pid" ] && [ -d /proc/$pid ]; then awk "{print \$14+\$15}" /proc/$pid/stat; else echo exited; fi; for h in /sys/class/hwmon/hwmon*; do [ -r "$h/name" ] && grep -q macsmc "$h/name" 2>/dev/null && cat "$h/temp1_input" 2>/dev/null && break; done' 2>/dev/null
}
echo "watching $HOST for a quiet window (pid: ${WATCH_PID:-auto-detect})"
prev=""
while :; do
  read -r cur temp_milli <<<"$(sample | tr '\n' ' ' | awk '{print $1, $2}')"
  if [ "${cur:-}" = exited ] || [ -z "${cur:-}" ]; then
    echo "no serving pid: quiet"; break
  fi
  die_c=$(( temp_milli / 1000 ))  # macsmc hwmon exposes milli-degrees Celsius
  if [ -n "$prev" ]; then
    delta=$(( cur - prev ))
    echo "delta=${delta} jiffies/60s die=${die_c}C"
    if [ "$delta" -le 20 ] && [ "$die_c" -lt 72 ]; then
      echo "QUIET-WINDOW (delta $delta, die ${die_c}C)"; break
    fi
  fi
  prev=$cur
  sleep 60
done
echo "dispatching $WORKFLOW on main"
gh workflow dispatch "$WORKFLOW" --repo joshuaswarren/omarchy-mlx --ref main
RUN_ID=$(gh run list --repo joshuaswarren/omarchy-mlx --workflow "$WORKFLOW" --limit 1 --json databaseId -q '.[0].databaseId')
echo "run: https://github.com/joshuaswarren/omarchy-mlx/actions/runs/$RUN_ID"
gh run watch "$RUN_ID" --repo joshuaswarren/omarchy-mlx --exit-status
CONCLUSION=$(gh run view "$RUN_ID" --repo joshuaswarren/omarchy-mlx --json conclusion -q .conclusion)
echo "run conclusion: $CONCLUSION"
echo "next: gh run download $RUN_ID -R joshuaswarren/omarchy-mlx -n egpu-slots-receipt -D /tmp/g29-run; verify sha256 against the jw16 workspace file; land evidence per receipts/2026-12-31-g29-egpu-slot-throughput/README.md"
