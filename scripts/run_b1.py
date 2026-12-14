"""B1-n: composhed ActivitySim with its default options, 3 seeds, generate TEST (EXPERIMENTS.md §3.1).

    uv run python scripts/run_b1.py --n 100000            # B1-100k: composhed defaults, no tuning
    uv run python scripts/run_b1.py --n 100000 --tune     # B1T-100k: 10-trial search on VAL first
"""

from __future__ import annotations

import json
import time

import typer

from actllm import config as C
from actllm.baseline import composhed as B
from actllm.tuning import (
    N_TRIALS,
    TrialLog,
    sample_b1_configs,
    test_pids,
    train_pids,
    val_objective,
    val_query,
)


def main(n: int = 100_000, trials: int = N_TRIALS, seeds: str = "0,1,2", tune: bool = False,
         skip_tuning: bool = False) -> None:
    run_id = f"{'B1T' if tune else 'B1'}-{n // 1000}k"
    work = C.OUT_DIR / "tuning" / run_id
    log = TrialLog(work / "trials.jsonl")
    tr = train_pids(n)
    if tune and not skip_tuning:
        va, vs = val_query()
        done = {json.dumps(r["config"], sort_keys=True) for r in log.read()}
        for i, cfg in enumerate(sample_b1_configs(B.OPTION_SPACE, trials)):
            if json.dumps(cfg, sort_keys=True) in done:
                continue
            t0 = time.time()
            d = work / f"trial{i}"
            models = B.train(tr, d, seed=0, options=cfg)
            t1 = time.time()
            gen, rep = B.generate(models, va.pid.values, d, seed=0)
            obj = val_objective(gen, va, vs)
            log.append({"trial": i, "config": cfg, **obj, "train_seconds": t1 - t0,
                        "generate_seconds": time.time() - t1, "zero_duration_share": float((gen.end <= gen.start).mean()),
                        "fallback_share": rep.get("fallback_share")})
            print(f"trial {i} {cfg}: objective {obj['objective']:.4f}")
    if tune:
        best = log.best()
        print(f"best: {best['config']} ({best['objective']:.4f})")
    else:
        best = {"config": {}}  # composhed's own defaults: 60-min periods, segmentation, constraint
    te = test_pids()
    for seed in [int(s) for s in seeds.split(",")]:
        out = C.RUNS_DIR / run_id / f"seed{seed}"
        work_s = work / f"final_seed{seed}"
        t0 = time.time()
        models = B.train(tr, work_s, seed=seed, options=best["config"])
        t1 = time.time()
        gen, rep = B.generate(models, te, work_s, seed=seed)
        out.mkdir(parents=True, exist_ok=True)
        gen.to_parquet(out / "schedules.parquet", index=False)
        meta = {"run_id": run_id, "train_n": n, "seed": seed, "config": best["config"],
                "train_seconds": t1 - t0, "generate_seconds": time.time() - t1, "n_persons": len(te),
                "n_valid": int(gen.pid.nunique()), "zero_duration_share": float((gen.end <= gen.start).mean()),
                "composhed_report": rep}
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"{run_id} seed {seed}: {meta['n_valid']} schedules")


if __name__ == "__main__":
    typer.run(main)
