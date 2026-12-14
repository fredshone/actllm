"""Sanity run: real VAL schedules attribute-matched to TEST persons (an R(n) draw at n = 10k from
another sample). Its n_eq should be close to 10k; a check that the pipeline is calibrated."""

import json

import numpy as np
import typer

from actllm import config as C
from actllm.data import load_processed, subset
from actllm.matching import Matcher


def main(seed: int = 0) -> None:
    attrs, sched, splits = load_processed()
    va, vs = subset(attrs, sched, splits, "val")
    te, _ = subset(attrs, sched, splits, "test")
    pids, level = Matcher(va).sample(te, np.random.default_rng(seed))
    src = vs.set_index("pid")
    out = src.loc[pids].reset_index()
    out["pid"] = np.repeat(te.pid.values, vs.groupby("pid").size().loc[pids].values)
    d = C.RUNS_DIR / "ORACLE-val10k" / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    out[["pid", "seq", "act", "start", "end"]].to_parquet(d / "schedules.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({"run_id": "ORACLE-val10k", "n_persons": len(te),
                                             "mean_relax_level": float(level.mean())}))


if __name__ == "__main__":
    typer.run(main)
