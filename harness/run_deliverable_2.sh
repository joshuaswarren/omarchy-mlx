#!/usr/bin/env bash
# PairGates deliverable 2 orchestrator. Runs three workers under
# gpu-turn (one ticket each) with the count_cpu gdb breakpoint:
#   1. chat worker (qwen3.8-2b-4bit, WORKLOAD_PORT 59931) -> artifacts/PairGates/<ts>-chat-cpu
#   2. decision worker (laya-mlx, WORKLOAD_PORT 59932) -> artifacts/PairGates/<ts>-decision-cpu
#   3. TTS worker (qwen3-tts-0.6b-customvoice-4bit, WORKLOAD_PORT 59933) -> artifacts/PairGates/<ts>-tts-cpu
#
# Each runs the gdb control (mx.gpu = 0, mx.cpu = 3) then captures
# counts + native chains + python stacks if nonzero.
#
# 2026-12-03: the guard now requires GPU_QUEUE_NONCE for direct gpu-turn
# (the 10:01Z daily-ledger failure). Default mode emits the three guard
# queue rows instead: pipe them to the private repo's
# tools/idle-guard/append_ticket.py (host, engine, ticket, sha) from the
# machine that owns the queue file. --direct-gpu-turn keeps the old
# in-place launches for hosts where the nonce env is already set.
set -uo pipefail
DIRECT=0
[ "${1:-}" = "--direct-gpu-turn" ] && { DIRECT=1; shift; }
RUN_ID=${1:-$(date -u +%Y-%m-%dT%H-%MZ)}
ART_BASE=${ARTIFACT_BASE:-<home>/.local/share/apple-silicon-lab/artifacts/PairGates}
mkdir -p "$ART_BASE" 2>/dev/null || true

HARNESS=<home>/src/omarchy-mlx/harness
PORTS=(59931 59932 59933)

if [ "$DIRECT" = 0 ]; then
  # The guard rows the caller feeds to tools/idle-guard/append_ticket.py:
  # cap, lane+nonce field, receipt, preflight ;; command - one TSV line
  # per worker (label, port, artifact dir). Paths keep the <home>
  # placeholder this template file uses everywhere; expand them the same
  # way when staging on the target host. No boot pin: the rows run on
  # whichever boot the host presents.
  i=0
  for label in chat decision tts; do
    port=${PORTS[$i]}
    printf '30\tlane=PairGates class=perf engine=gpu dev=apple quiet-host GPU_QUEUE_NONCE=%s w7B-pairgates-%s: gdb control mx.gpu=0 mx.cpu=3, counts + native chains + stacks\t<home>/.local/share/apple-silicon-lab/artifacts/PairGates/%s-%s-cpu/wrapper.log\tpreflight: test -x <home>/src/omarchy-mlx/harness/run_one_worker_gdb.sh ;; bash <home>/src/omarchy-mlx/harness/run_one_worker_gdb.sh %s %s <home>/.local/share/apple-silicon-lab/artifacts/PairGates/%s-%s-cpu\n' \
      "$RUN_ID" "$label" "$RUN_ID" "$label" "$label" "$port" "$RUN_ID" "$label"
    i=$((i + 1))
  done
  echo "emit done: pipe the rows to append_ticket.py (or queue_ops.py append)" >&2
  exit 0
fi

i=0
for label in chat decision tts; do
  OUT="$ART_BASE/${RUN_ID}-${label}-cpu"
  mkdir -p "$OUT"
  echo "=== $label (port ${PORTS[$i]}) -> $OUT ===" >&2
  nohup bash -c "<home>/bin/gpu-turn -m 30 -- $HARNESS/run_one_worker_gdb.sh $label ${PORTS[$i]} $OUT" \
    >> "$OUT/wrapper.log" 2>&1
  echo "done $label" >&2
  i=$((i + 1))
done

echo "all 3 done" >&2
