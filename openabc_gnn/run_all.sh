#!/usr/bin/env bash
# Run the full OpenABC-D sweep: 4 models x 2 splits x 3 seeds = 24 runs.
#
# Usage:
#   ./run_all.sh                       # sequential, CPU, 80 epochs
#   DEVICE=mps PARALLEL=2 ./run_all.sh # Apple GPU, 2 concurrent jobs
#
# Environment overrides: DEVICE, EPOCHS, PATIENCE, EVAL_EVERY,
# Per-run logs land in results/logs/, the aggregated table in results/summary.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-80}"
PATIENCE="${PATIENCE:-20}"
EVAL_EVERY="${EVAL_EVERY:-2}"
PARALLEL="${PARALLEL:-1}"

mkdir -p results/logs

# mlp first: its runs are cheap, so it produces results early.
MODELS="mlp gcn sage gat"
SPLITS="set1 set2"
SEEDS="1 2 3"

running=0

run_one() {
  local split="$1" model="$2" seed="$3"
  local log="results/logs/${split}_${model}_seed${seed}.log"
  echo "[run_all] start ${split}/${model}/seed${seed} -> ${log}"
  python3 train.py \
    --split "${split}" \
    --model "${model}" \
    --seed "${seed}" \
    --device "${DEVICE}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --eval-every "${EVAL_EVERY}" \
    --outdir results \
    >> "${log}" 2>&1
  echo "[run_all] done  ${split}/${model}/seed${seed}"
}

for model in ${MODELS}; do
  for split in ${SPLITS}; do
    for seed in ${SEEDS}; do
      if [ "${PARALLEL}" -le 1 ]; then
        run_one "${split}" "${model}" "${seed}"
      else
        run_one "${split}" "${model}" "${seed}" &
        running=$((running + 1))
        if [ "${running}" -ge "${PARALLEL}" ]; then
          wait -n 2>/dev/null || wait
          running=$((running - 1))
        fi
      fi
    done
  done
done

# Drain any remaining background jobs before summarizing.
if [ "${PARALLEL}" -gt 1 ]; then
  wait
fi

python3 summarize.py
echo "[run_all] all runs finished; summary at results/summary.md"
