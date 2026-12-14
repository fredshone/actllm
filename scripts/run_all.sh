#!/usr/bin/env bash
# Full experiment in the order of EXPERIMENTS.md §10. Each step can be run on its own.
# CPU steps use the main env (uv run); GPU steps use .venv-vllm (vLLM + QLoRA).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen3.5-2B}
PY=.venv-vllm/bin/python
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p outputs/logs

step=${1:-all}

if [[ $step == all || $step == data ]]; then
  uv run python -c "from actllm.data import prepare; import json; print(json.dumps(prepare(), indent=1))"
fi
if [[ $step == all || $step == reference ]]; then
  uv run python scripts/build_reference.py --n-jobs 8 | tee outputs/logs/reference.log
  uv run python scripts/make_oracle_run.py
fi
if [[ $step == all || $step == b1 ]]; then
  for n in 100000 10000 1000; do uv run python scripts/run_b1.py --n $n | tee outputs/logs/b1_$n.log; done
fi
if [[ $step == all || $step == s4 ]]; then
  for n in 100000 10000 1000; do uv run python scripts/run_s4.py --n $n --model $MODEL | tee outputs/logs/s4_$n.log; done
fi
if [[ $step == all || $step == prompting ]]; then
  for s in $SEEDS; do
    $PY scripts/generate.py --run-id Q-S1 --strategy s1 --model $MODEL --seed $s
    $PY scripts/generate.py --run-id Q-S2 --strategy s2 --model $MODEL --seed $s
    $PY scripts/generate.py --run-id Q-S3 --strategy s3 --model $MODEL --seed $s
  done 2>&1 | tee outputs/logs/prompting.log
fi
if [[ $step == all || $step == temperature ]]; then
  # T-* appendix runs: S1 and the 100k fine-tuned model at 0.7 and 1.3 (1.0 is the main run).
  for t in 0.7 1.3; do
    $PY scripts/generate.py --run-id T-Q1-t$t --strategy s1 --model $MODEL --temperature $t --seed 0
    $PY scripts/generate.py --run-id T-Q4-t$t --strategy s4 --model $MODEL --temperature $t --seed 0 \
      --adapter outputs/tuning/Q-S4-100k/final_seed0/adapter
  done 2>&1 | tee outputs/logs/temperature.log
fi
if [[ $step == all || $step == evaluate ]]; then
  uv run python scripts/evaluate.py | tee outputs/logs/evaluate.log
  uv run python scripts/figures.py
fi
