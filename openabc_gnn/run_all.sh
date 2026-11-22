#!/usr/bin/env bash
# Common baseline: 4 models x 2 splits x seeds 1/2/3. Bash 3.2 compatible.
# Every sweep has a fresh directory. Any child failure prevents formal summary.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-80}"
PATIENCE="${PATIENCE:-20}"
EVAL_EVERY="${EVAL_EVERY:-2}"
PARALLEL="${PARALLEL:-1}"
PYTHON="${PYTHON:-python3}"
if ! [[ "${PARALLEL}" =~ ^[1-9][0-9]*$ ]]; then
  echo '[run_all] PARALLEL must be a positive integer' >&2
  exit 2
fi
if [ -n "${OPENABC_SMOKE_LIMIT:-}" ]; then
  echo '[run_all] unset OPENABC_SMOKE_LIMIT for a formal sweep' >&2
  exit 2
fi
RESULTS_DIR="${RESULTS_DIR:-results/run-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$(dirname "${RESULTS_DIR}")"
mkdir "${RESULTS_DIR}"  # refuse reuse instead of mixing stale runs
mkdir "${RESULTS_DIR}/logs"
echo "[run_all] results: ${RESULTS_DIR}"
pids=()
cleanup() {
  if [ "${#pids[@]}" -gt 0 ]; then
    for pid in "${pids[@]}"; do kill "${pid}" 2>/dev/null || true; done
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait_batch() {
  local failed=0 pid
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then failed=1; fi
  done
  pids=()
  if [ "${failed}" -ne 0 ]; then
    echo "[run_all] child failed; inspect ${RESULTS_DIR}/logs; no summary produced" >&2
    return 1
  fi
}
run_one() {
  local split="$1" model="$2" seed="$3"
  local log="${RESULTS_DIR}/logs/${split}_${model}_seed${seed}.log"
  echo "[run_all] start ${split}/${model}/seed${seed}"
  exec "${PYTHON}" train.py --split "${split}" --model "${model}" --seed "${seed}" \
    --device "${DEVICE}" --epochs "${EPOCHS}" --patience "${PATIENCE}" \
    --eval-every "${EVAL_EVERY}" --outdir "${RESULTS_DIR}" > "${log}" 2>&1
}
for model in mlp gcn sage gat; do
  for split in set1 set2; do
    for seed in 1 2 3; do
      run_one "${split}" "${model}" "${seed}" &
      pids+=("$!")
      if [ "${#pids[@]}" -ge "${PARALLEL}" ]; then wait_batch; fi
    done
  done
done
if [ "${#pids[@]}" -gt 0 ]; then wait_batch; fi
"${PYTHON}" summarize.py --results-dir "${RESULTS_DIR}"
echo "[run_all] completed: ${RESULTS_DIR}/summary.md"
