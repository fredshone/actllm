"""Matched tuning budget (EXPERIMENTS.md §5): same trial count and VAL objective for B1 and S4.

Objective: mean across features of the whole-distribution EMD (``emd_all``) between
generated and real VAL schedules. Deliberately not a tail metric.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from actllm.data import load_processed, subset
from actllm.eval.features import FEATURES, SeqVocab, build_population
from actllm.eval.metrics import build_headtail, score

N_TRIALS = 10
VAL_LIMIT = 2_000  # VAL persons generated per trial (cost); same for every model


def val_query(limit: int | None = VAL_LIMIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    attrs, sched, splits = load_processed()
    a, s = subset(attrs, sched, splits, "val")
    if limit:
        a = a.sample(n=min(limit, len(a)), random_state=0).sort_index()
        s = s[s.pid.isin(a.pid)]
    return a, s


def val_objective(gen: pd.DataFrame, val_attrs: pd.DataFrame, val_sched: pd.DataFrame) -> dict:
    vocab = SeqVocab()
    real = build_population(val_sched, vocab, val_attrs.pid.values)
    g = build_population(gen, vocab, val_attrs.pid.values)
    ht = build_headtail(real)
    valid = np.zeros(g.n)
    valid[np.unique(g.codes["trips"][0])] = 1.0
    sc = score({f: real.counts(f) for f in FEATURES}, g, ht, valid)
    return {"objective": sc["mean"]["emd_all"], "valid_share": float(valid.mean()),
            **{f"emd_all/{f}": sc[f]["emd_all"] for f in FEATURES}}


class TrialLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def append(self, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def best(self) -> dict:
        rows = [r for r in self.read() if np.isfinite(r.get("objective", np.nan))]
        return min(rows, key=lambda r: r["objective"])


def sample_s4_configs(n: int = N_TRIALS, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{"rank": int(rng.choice([8, 16, 32])), "lr": float(np.exp(rng.uniform(np.log(5e-5), np.log(5e-4)))),
             "epochs": int(rng.integers(1, 5)), "dropout": float(rng.choice([0.0, 0.05]))} for _ in range(n)]


def sample_b1_configs(space: dict, n: int = N_TRIALS, seed: int = 0) -> list[dict]:
    import itertools

    grid = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    rng = np.random.default_rng(seed)
    # Always include composhed's defaults as the first trial.
    default = {"time_resolution": "60", "segmentation": True, "consistency": "constraint",
               "independent_timing": False}
    rest = [g for g in grid if g != default]
    pick = rng.choice(len(rest), size=min(n - 1, len(rest)), replace=False)
    return [default] + [rest[i] for i in pick]


def train_pids(n: int):
    _, _, splits = load_processed()
    return splits.pid[splits[f"in_train_{n // 1000}k"]].to_numpy()


def test_pids():
    _, _, splits = load_processed()
    return splits.pid[splits.split == "test"].to_numpy()


RUN_SEEDS = [0, 1, 2]
