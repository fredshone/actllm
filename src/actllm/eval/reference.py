"""Reference curves R(n): what n real respondents buy (EXPERIMENTS.md §3.4, §7.3 steps 1–2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from actllm import config as C
from actllm.eval.features import FEATURES, Population
from actllm.eval.metrics import HeadTail, score
from actllm.matching import Matcher


def real_counts(test: Population, persons: np.ndarray) -> dict[str, np.ndarray]:
    return {f: test.counts(f, persons=persons) for f in FEATURES}


def _one(n: int, rep: int, train_attrs: pd.DataFrame, train_pop: Population, test_attrs: pd.DataFrame,
         test_pop: Population, ht: HeadTail, groups: dict[str, np.ndarray], seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, n, rep])
    sample = rng.choice(len(train_attrs), size=min(n, len(train_attrs)), replace=False)
    matcher = Matcher(train_attrs.iloc[sample])
    matched_pids, level = matcher.sample(test_attrs, rng)
    pos = pd.Series(np.arange(train_pop.n), index=train_pop.pids)
    matched = pos.loc[matched_pids].to_numpy()  # train-population index for each test person
    rows = []
    for g, persons in groups.items():
        w = np.bincount(matched[persons], minlength=train_pop.n).astype(float)
        sc = score(real_counts(test_pop, persons), train_pop, ht, w)
        for f, d in sc.items():
            rows.append({"n": n, "rep": rep, "group": g, "feature": f, **d,
                         "mean_relax_level": float(level[persons].mean())})
    return rows


def reference_curves(train_attrs: pd.DataFrame, train_pop: Population, test_attrs: pd.DataFrame,
                     test_pop: Population, ht: HeadTail, groups: dict[str, np.ndarray],
                     ns=C.REF_NS, reps=C.REF_REPS, seed: int = 0, n_jobs: int = -1) -> pd.DataFrame:
    """Long table: n, rep, group, feature, emd_head, emd_tail, tail_mass_ratio, off_support.

    ``train_pop`` must hold every person of ``train_attrs``; ``test_pop`` persons are in
    ``test_attrs`` row order.
    """
    # Sequence codes are assigned on the fly; touching the vocab in workers would diverge,
    # so codes are all built before this point and the vocab is only read here.
    jobs = [(n, r) for n in ns for r in range(reps)]
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_one)(n, r, train_attrs, train_pop, test_attrs, test_pop, ht, groups, seed) for n, r in jobs)
    return pd.DataFrame([row for rows in out for row in rows])


def _floor_one(rep: int, train_attrs: pd.DataFrame, train_pop: Population, test_attrs: pd.DataFrame,
               ht: HeadTail, groups: dict[str, np.ndarray], seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, 999, rep])
    matcher = Matcher(train_attrs)
    pos = pd.Series(np.arange(train_pop.n), index=train_pop.pids)
    a = pos.loc[matcher.sample(test_attrs, rng)[0]].to_numpy()
    b = pos.loc[matcher.sample(test_attrs, rng)[0]].to_numpy()
    rows = []
    for g, persons in groups.items():
        wa = np.bincount(a[persons], minlength=train_pop.n).astype(float)
        wb = np.bincount(b[persons], minlength=train_pop.n).astype(float)
        ref = {f: train_pop.counts(f, weights=wa) for f in FEATURES}
        for f, d in score(ref, train_pop, ht, wb).items():
            rows.append({"rep": rep, "group": g, "feature": f, **d})
    return rows


def noise_floor(train_attrs: pd.DataFrame, train_pop: Population, test_attrs: pd.DataFrame, ht: HeadTail,
                groups: dict[str, np.ndarray], reps: int = C.FLOOR_REPS, seed: int = 0,
                n_jobs: int = -1) -> pd.DataFrame:
    """EMD between two independent attribute-matched draws for the TEST persons from all of TRAIN.

    Both draws come from the same distribution, at the sizes every scored comparison has (one
    schedule per TEST person in the group, against the same number), so this is the distance chance
    alone gives: the floor a perfect generator would sit on.
    """
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_floor_one)(r, train_attrs, train_pop, test_attrs, ht, groups, seed) for r in range(reps))
    return pd.DataFrame([row for rows in out for row in rows])


SUMMARY_METRICS = ("emd_all", "emd_head", "emd_tail", "tail_mass_ratio", "common_delta")


def summarise_floor(floor: pd.DataFrame, metrics=("emd_all", "emd_head", "emd_tail")) -> pd.DataFrame:
    g = floor.groupby(["group", "feature"])[list(metrics)]
    m, sd = g.mean(), g.std()
    m.columns = [f"{c}_floor" for c in m.columns]
    sd.columns = [f"{c}_floor_sd" for c in sd.columns]
    return pd.concat([m, sd], axis=1).reset_index()


def summarise(curves: pd.DataFrame, metrics=SUMMARY_METRICS) -> pd.DataFrame:
    """Mean and 2.5–97.5% range across replicates per group, feature, n."""
    g = curves.groupby(["group", "feature", "n"])
    parts = []
    for m in metrics:
        s = g[m].agg(mean="mean", lo=lambda x: x.quantile(0.025), hi=lambda x: x.quantile(0.975))
        s.columns = [f"{m}_{c}" for c in s.columns]
        parts.append(s)
    return pd.concat(parts, axis=1).reset_index()
