"""Generate one schedule per person with an open model via vLLM (EXPERIMENTS.md §3.2, §6).

Run with the vLLM environment:
    .venv-vllm/bin/python scripts/generate.py --run-id Q-S1 --strategy s1 --model Qwen/Qwen3.5-2B --seed 0

Writes outputs/runs/<run-id>/seed<seed>/{schedules.parquet, attempts.parquet, failures.jsonl, meta.json}.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import pandas as pd

from actllm import config as C
from actllm.data import load_processed, subset
from actllm.llm.engine import Engine, EngineConfig
from actllm.llm.run import FewShotPool, GenSettings, generate_batch, generate_per_person


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--strategy", choices=["s1", "s2", "s3", "s4"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None, help="LoRA adapter directory (s4)")
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--no-guided", action="store_true", help="plain sampling, parse and reject")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--batch-n", type=int, default=50)
    p.add_argument("--limit", type=int, default=None, help="first N persons only (smoke tests)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=None)
    a = p.parse_args()

    attrs, sched, splits = load_processed()
    query, _ = subset(attrs, sched, splits, a.split)
    if a.limit:
        query = query.sample(n=min(a.limit, len(query)), random_state=0).sort_index()
    out = C.RUNS_DIR / a.run_id / f"seed{a.seed}" if a.out_dir is None else C.ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)

    s = GenSettings(strategy=a.strategy, seed=a.seed, temperature=a.temperature, top_p=a.top_p,
                    guided=not a.no_guided, k=a.k, batch_n=a.batch_n, adapter=a.adapter)
    max_len = a.max_model_len or (16384 if a.strategy == "s3" else 8192)
    engine = Engine(EngineConfig(model=a.model, seed=a.seed, enable_lora=a.strategy == "s4" and a.adapter is not None,
                                 gpu_memory_utilization=a.gpu_mem, max_model_len=max_len))
    t0 = time.time()
    if a.strategy == "s3":
        res = generate_batch(engine, query, s)
    else:
        pool = None
        if a.strategy == "s2":
            tra, trs = subset(attrs, sched, splits, "train")
            pool = FewShotPool(tra, trs)
        res = generate_per_person(engine, query, s, pool)
    wall = time.time() - t0

    res.schedules.to_parquet(out / "schedules.parquet", index=False)
    res.attempts.to_parquet(out / "attempts.parquet", index=False)
    with open(out / "failures.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in res.failures)
    att = res.attempts
    meta = {
        "run_id": a.run_id, "args": vars(a), "settings": s.__dict__, "date": dt.datetime.now().isoformat(),
        "n_persons": len(query), "n_valid": int(res.schedules.pid.nunique()) if len(res.schedules) else 0,
        "n_missing": len(res.missing), "missing_pids": [int(x) for x in res.missing],
        "rejection_rate": float((att.reason != "ok").mean()) if len(att) else None,
        "reasons": att.reason.value_counts().to_dict() if len(att) else {},
        "wall_seconds": wall, "usage": engine.usage.__dict__,
        "gpu": _gpu_name(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta[k] for k in ["n_persons", "n_valid", "n_missing", "rejection_rate", "reasons",
                                            "wall_seconds"]}, indent=1))


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    pd.options.mode.copy_on_write = True
    main()
