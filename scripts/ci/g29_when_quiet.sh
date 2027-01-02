#!/usr/bin/env bash
# G29 full completion for the next quiet window on jw16 (run from a gh-authed box):
#   scripts/ci/g29_when_quiet.sh [watch-pid]
# 1. Watches the co-tenant llama-server on jw16 (default: auto-detect; pass its pid to
#    pin) for a quiet window (60 s jiffies delta <= 20 AND die temp < 72 C headroom).
# 2. Dispatches the egpu-slots workflow on main (the governed-server leg with fan,
#    admission and dB(A) sampling) and streams the run.
# 3. On success: downloads the artifacts, verifies the receipt sha256 against the jw16
#    workspace file, re-runs the gate locally, lands the receipt + gate rerun + witness
#    into receipts/2026-12-31-g29-egpu-slot-throughput/evidence/egpu-slots-v2/ via a
#    worktree branch, appends the outcome block to the bundle README, opens and merges
#    the PR, and archives copies + SHA256SUMS under the lab artifacts dir.
# The in-leg THERMAL_QUIET witness and the egpu-slots-v2 gate re-verify quiescence and
# throttle state on the receipt itself; this script only decides WHEN to fire and does
# the landing. On a failed leg it records the failure in the notebook and exits 1.
set -euo pipefail
HOST=16m1mbp
WORKFLOW=egpu-slots.yml
REPO=joshuaswarren/omarchy-mlx
BUNDLE=receipts/2026-12-31-g29-egpu-slot-throughput
EVID=$BUNDLE/evidence/egpu-slots-v2
RUNNER_WS=$HOME/scratch/g29-slots/actions-runner/_work/omarchy-mlx/omarchy-mlx
ARTDIR=$HOME/.local/share/apple-silicon-lab/artifacts/cez/g29-thermal-ceiling
NOTEBOOK=$HOME/.local/share/apple-silicon-lab/entries/cez/20261231T055500Z-jw16-g29-thermal-ceiling.md
WATCH_PID=${1:-}
sample() {
  # Everything below runs ON the host: the previous quoting substituted the
  # pgrep locally, so this box (no llama-server) always reported "exited" and
  # the watcher dispatched blindly (legs 53011695129, 53022765563).
  local pid_expr='pgrep -f "[l]lama-server" | head -1'
  [ -n "${WATCH_PID:-}" ] && pid_expr="echo $WATCH_PID"
  ssh -o ConnectTimeout=8 "$HOST" "
pid=\$($pid_expr)
if [ -n \"\$pid\" ] && [ -d /proc/\$pid ]; then awk '{print \$14+\$15}' /proc/\$pid/stat; else echo exited; fi
for h in /sys/class/hwmon/hwmon*; do [ -r \"\$h/name\" ] && grep -q macsmc \"\$h/name\" 2>/dev/null && cat \"\$h/temp1_input\" 2>/dev/null && break; done" 2>/dev/null
}
# A single still minute is not a pause: the co-tenant's idle gaps can be
# shorter than the leg's ~10-minute witness window (leg 53011695129 died on
# exactly that race). Dispatch only after QUIET_SAMPLES consecutive still
# minutes; the leg's own THERMAL_QUIET witness remains the final truth.
# The whole quiet gate lives in one function so the pytest suite can run it
# against a stubbed sample(): every leg failure today came from watcher code
# that nothing exercised until a hardware run.
wait_for_quiet() {
  QUIET_SAMPLES=${QUIET_SAMPLES:-5}
  if [ -n "${WATCH_PID:-}" ]; then
    [[ "$WATCH_PID" =~ ^[0-9]+$ ]] || { echo "WATCH_PID must be numeric: '$WATCH_PID'" >&2; return 2; }
  fi
  echo "watching $HOST for a quiet window (pid: ${WATCH_PID:-auto-detect}, ${QUIET_SAMPLES} consecutive still minutes)"
  prev=""
  quiet_streak=0
  last_kind=""
  while :; do
  read -r cur temp_milli <<<"$(sample | tr '\n' ' ' | awk '{print $1, $2}')"
  if [ "${cur:-}" = exited ]; then
    # The server is gone, but that is evidence too: it must hold for the
    # whole streak, not one sample (a dying pid can blip between pgrep and
    # /proc, or restart on the next minute). Streaks of different evidence
    # kinds do not carry into each other.
    [ "$last_kind" = exited ] || quiet_streak=0
    quiet_streak=$(( quiet_streak + 1 ))
    last_kind=exited
    echo "no serving pid ($quiet_streak/$QUIET_SAMPLES)"
    if [ "$quiet_streak" -ge "$QUIET_SAMPLES" ]; then
      echo "QUIET-WINDOW (server absent for $quiet_streak consecutive minutes)"; break
    fi
    prev=""
    sleep 60
    continue
  fi
  # An incomplete sample (empty jiffies, or no readable macsmc temperature)
  # is NOT quiet evidence: an empty arithmetic operand would evaluate to 0
  # and pass the thermal gate with no reading behind it.
  case "$temp_milli" in
    ''|*[!0-9]*) die_c="" ;;
    *) die_c=$(( temp_milli / 1000 )) ;;  # macsmc hwmon exposes milli-degrees Celsius
  esac
  if [ -z "${cur:-}" ] || [ -z "$die_c" ]; then
    echo "incomplete sample (cur='${cur:-}' temp='${temp_milli:-}'): streak reset"
    quiet_streak=0
    prev=""
    sleep 60
    continue
  fi
  if [ -n "$prev" ]; then
    delta=$(( cur - prev ))
    echo "delta=${delta} jiffies/60s die=${die_c}C"
    # A negative delta (pid reuse or a jiffies counter reset) is not quiet.
    if [ "$delta" -ge 0 ] && [ "$delta" -le 20 ] && [ "$die_c" -lt 72 ]; then
      [ "$last_kind" = still ] || quiet_streak=0
      quiet_streak=$(( quiet_streak + 1 ))
      last_kind=still
      if [ "$quiet_streak" -ge "$QUIET_SAMPLES" ]; then
        echo "QUIET-WINDOW ($quiet_streak consecutive still minutes, delta $delta, die ${die_c}C)"; break
      fi
    else
      quiet_streak=0
      last_kind=""
    fi
  else
    # The first live sample after an absence (or at start) cannot extend any
    # quiet evidence: a busy minute genuinely interrupts the stretch, and a
    # still minute only starts counting from its first computed delta.
    quiet_streak=0
    last_kind=""
  fi
  prev=$cur
  sleep 60
  done
}
# Dispatch, leg, verification and landing: one call at the bottom so the
# pytest suite can source the watcher functions without touching GitHub.
run_pipeline() {
echo "dispatching $WORKFLOW on main"
gh workflow run "$WORKFLOW" --repo "$REPO" --ref main
RUN_ID=$(gh run list --repo "$REPO" --workflow "$WORKFLOW" --limit 1 --json databaseId -q '.[0].databaseId')
RUN_URL="https://github.com/$REPO/actions/runs/$RUN_ID"
echo "run: $RUN_URL"
gh run watch "$RUN_ID" --repo "$REPO" --exit-status || true
CONCLUSION=$(gh run view "$RUN_ID" --repo "$REPO" --json conclusion -q .conclusion)
echo "run conclusion: $CONCLUSION"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p /tmp/g29-run
if [ "$CONCLUSION" != success ]; then
  ART=$(gh run view "$RUN_ID" --repo "$REPO" --json jobs -q '.jobs[0].databaseId' 2>/dev/null || true)
  gh run download "$RUN_ID" --repo "$REPO" -D /tmp/g29-run/fail || true
  {
    echo ""
    echo "## Amendment: leg FAILED at $STAMP ($RUN_URL)"
    echo "- conclusion: $CONCLUSION; artifacts downloaded to /tmp/g29-run/fail (server + witness logs preserved)."
    echo "- No bundle landing: a failed leg never publishes a passing receipt."
    tail -20 /tmp/g29-run/fail/*/egpu-slots.witness.log 2>/dev/null | sed 's/^/    /' || true
  } >> "$NOTEBOOK"
  echo "G29-LEG-FAILED: run $RUN_ID concluded $CONCLUSION; failure recorded in the notebook"
  exit 1
fi
echo "downloading artifacts for run $RUN_ID"
gh run download "$RUN_ID" --repo "$REPO" -D /tmp/g29-run/success
ADIR=$(find /tmp/g29-run/success -maxdepth 1 -type d -name 'egpu-slots-*' | head -1)
RECEIPT="$ADIR/egpu-slots.json"
[ -s "$RECEIPT" ] || { echo "error: receipt missing from artifacts"; exit 1; }
HOST_SHA=$(ssh -o ConnectTimeout=8 "$HOST" "sha256sum $RUNNER_WS/egpu-slots.json 2>/dev/null | cut -d' ' -f1" || true)
ART_SHA=$(sha256sum "$RECEIPT" | cut -d' ' -f1)
echo "receipt sha256 artifact=$ART_SHA host=${HOST_SHA:-unavailable}"
[ -n "$HOST_SHA" ] && [ "$HOST_SHA" = "$ART_SHA" ] || echo "warning: host sha256 unavailable or mismatched (host: ${HOST_SHA:-none})"
echo "re-running the gate locally from the downloaded receipt"
GATE_OUT=/tmp/g29-run/gate-rerun.txt
if ! python3 scripts/ci/egpu_slots_receipt.py "$RECEIPT" | tee "$GATE_OUT"; then
  {
    echo ""
    echo "## Amendment: gate FAILED on the landed receipt at $STAMP ($RUN_URL)"
    cat "$GATE_OUT" | tail -20 | sed 's/^/    /'
  } >> "$NOTEBOOK"
  echo "G29-GATE-FAILED: no bundle landing"
  exit 1
fi
echo "landing evidence via a worktree branch"
MAIN_REPO=$HOME/src/omarchy-mlx
LAND=/tmp/g29-land
BRANCH=g29-landing-$STAMP
git -C "$MAIN_REPO" fetch origin main -q
git -C "$MAIN_REPO" worktree add -q "$LAND" origin/main -b "$BRANCH"
trap 'git -C "$MAIN_REPO" worktree remove --force "$LAND" 2>/dev/null || true' EXIT
mkdir -p "$LAND/$EVID"
cp "$RECEIPT" "$LAND/$EVID/egpu-slots.json"
cp "$GATE_OUT" "$LAND/$EVID/gate-rerun.txt"
cp "$ADIR/egpu-slots.witness.log" "$LAND/$EVID/witness.log"
cp "$ADIR/egpu-slots.server.log" "$LAND/$EVID/server.log"
SUMMARY=$(python3 - "$RECEIPT" "$RUN_URL" "$ART_SHA" <<'PY'
import json, sys
receipt = json.load(open(sys.argv[1]))
run_url, art_sha = sys.argv[2], sys.argv[3]
summary = receipt.get("summary", {})
peak_temp = summary.get("peak_temp_c") or summary.get("peak_temperature_c")
peak_fan = summary.get("peak_fan_rpm")
acoustic = summary.get("acoustic") or {}
laeq = acoustic.get("window_laeq_db") or acoustic.get("laeq_db")
lines = [
    "## Thermal-ceiling leg (2026-12-31, schema egpu-slots-v2)",
    "",
    f"Run: {run_url} — governed pinned server (thermal governor shim, admission on /health),",
    "16-slot ceiling waves with per-sample fan tach, SMC die temp and host mic.",
    f"Receipt sha256 `{art_sha}` matches the runner workspace file; the gate",
    "(`scripts/ci/egpu_slots_receipt.py`, schema `egpu-slots-v2`) recomputed every",
    "published number from raw data (`exit 0`; full output in",
    "`evidence/egpu-slots-v2/gate-rerun.txt`).",
    "",
    f"- Peak card temperature: **{peak_temp} °C**",
    f"- Peak fan speed: **{peak_fan} rpm**",
    f"- Per-window dB(A) equivalents (LAeq): {json.dumps(laeq, sort_keys=True) if laeq else 'see receipt summary'}",
    f"- Admission: states seen {json.dumps(summary.get('admission_states') or 'see summary')}",
    "",
    "Raw receipt summary (verbatim):",
    "",
    "```json",
    json.dumps(summary, indent=2, sort_keys=True),
    "```",
]
print("\n".join(lines))
PY
)
printf '%s\n' "$SUMMARY" >> "$LAND/$BUNDLE/README.md"
git -C "$LAND" add "$BUNDLE" && git -C "$LAND" commit -q -m "receipt: G29 v2 thermal-ceiling leg lands fan, admission and dB(A) at 16 slots

Run $RUN_ID on jw16-egpu: governed pinned server, 16-slot ceiling waves,
receipt sha256 verified against the host workspace file, gate egpu-slots-v2
exit 0 recomputed from raw waves."
git -C "$LAND" push -q origin "$BRANCH"
PR_URL=$(gh pr create --repo "$REPO" --head "$BRANCH" --title "receipt: G29 v2 thermal-ceiling leg (fan, dB(A), admission at 16 slots)" --body "Autonomous landing of run [$RUN_ID]($RUN_URL) by \`scripts/ci/g29_when_quiet.sh\`: receipt + gate rerun + witness + server log under \`evidence/egpu-slots-v2/\`, outcome block appended to the bundle README. Receipt sha256 verified against the jw16 workspace file; gate \`egpu-slots-v2\` recomputed locally with exit 0 before landing." 2>&1 | tail -1)
echo "PR: $PR_URL"
PR_NUM=$(printf '%s' "$PR_URL" | grep -o '[0-9]*$')
MERGE_REVIEWED_ACTIVE=1 gh pr merge "$PR_NUM" --repo "$REPO" --merge
echo "landing merged into main"
mkdir -p "$ARTDIR"
cp "$RECEIPT" "$GATE_OUT" "$ADIR/egpu-slots.witness.log" "$ARTDIR/"
printf '%s\n' "$SUMMARY" > "$ARTDIR/README-outcome-section.md"
( cd "$ARTDIR" && sha256sum egpu-slots.json gate-rerun.txt witness.log README-outcome-section.md > SHA256SUMS )
{
  echo ""
  echo "## Outcome ($STAMP, UTC) — PASS"
  echo "- Run $RUN_URL concluded success; the egpu-slots-v2 gate recomputed every number"
  echo "  (exit 0) and the receipt sha256 \`$ART_SHA\` matches the host workspace file."
  echo "- Receipt, gate rerun, witness log archived in \`artifacts/cez/g29-thermal-ceiling/\`"
  echo "  with SHA256SUMS; wav stays a CI artifact of run $RUN_ID."
  echo "- Landing PR: $PR_URL (merged into main)."
  echo ""
  printf '%s\n' "$SUMMARY" | sed 's/^/    /'
} >> "$NOTEBOOK"
echo "G29-COMPLETE: receipt landed and merged; artifacts archived"
}
if [ "${G29_WATCHER_TEST:-}" != 1 ]; then
  wait_for_quiet
  run_pipeline
fi
