"""Schedule features as categorical distributions with ground costs (EXPERIMENTS.md §7.1).

Each feature turns a population into (owner, code) pairs: ``owner`` indexes the
person, ``code`` the category. Weighting persons (for bootstrap or resampling)
is then a ``bincount``. Costs are scaled to [0, 1] so EMDs average across
features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from actllm import config as C

ACT_IDX = {a: i for i, a in enumerate(C.ACTS)}
N_TBIN = C.DAY_LEN // C.TIME_BIN
MAX_COUNT = 3  # participation: 0, 1, 2, 3+ episodes
MAX_TRIPS = 12
FEATURES = ["participation", "start", "duration", "trips", "sequence"]


class SeqVocab:
    """Grows as new activity sequences appear; shared by every population of a run."""

    def __init__(self, seqs: list[str] | None = None):
        self.index: dict[str, int] = {}
        self.strings: list[str] = []
        for s in seqs or []:
            self.code(s)

    def code(self, s: str) -> int:
        i = self.index.get(s)
        if i is None:
            i = self.index[s] = len(self.strings)
            self.strings.append(s)
        return i

    def __len__(self) -> int:
        return len(self.strings)


def _ordinal_cost(n_groups: int, n_levels: int) -> np.ndarray:
    """Cost 1 across groups; |level difference| / (n_levels - 1) within a group."""
    lv = np.arange(n_levels)
    within = np.abs(lv[:, None] - lv[None, :]) / max(n_levels - 1, 1)
    cost = np.ones((n_groups * n_levels, n_groups * n_levels))
    for g in range(n_groups):
        sl = slice(g * n_levels, (g + 1) * n_levels)
        cost[sl, sl] = within
    return cost


COSTS = {
    "participation": _ordinal_cost(len(C.NON_HOME), MAX_COUNT + 1),
    "start": _ordinal_cost(len(C.ACTS), N_TBIN),
    "duration": _ordinal_cost(len(C.ACTS), N_TBIN),
    "trips": _ordinal_cost(1, MAX_TRIPS + 1),
    "sequence": None,  # nominal: EMD with 0/1 cost = total variation
}
SIZES = {k: v.shape[0] for k, v in COSTS.items() if v is not None}


@dataclass
class Population:
    """Feature codes for one population, persons in ``pids`` order."""

    pids: np.ndarray
    codes: dict[str, tuple[np.ndarray, np.ndarray]]  # feature -> (owner, code)
    vocab: SeqVocab

    @property
    def n(self) -> int:
        return len(self.pids)

    def size(self, feature: str) -> int:
        return len(self.vocab) if feature == "sequence" else SIZES[feature]

    def counts(self, feature: str, weights: np.ndarray | None = None, persons: np.ndarray | None = None) -> np.ndarray:
        """Category counts. ``weights`` per person (length n), or ``persons`` to restrict to a subset."""
        owner, code = self.codes[feature]
        if persons is not None:
            w = np.zeros(self.n)
            w[persons] = 1.0
            weights = w if weights is None else weights * w
        w = None if weights is None else weights[owner]
        return np.bincount(code, weights=w, minlength=self.size(feature)).astype(float)


def build_population(sched: pd.DataFrame, vocab: SeqVocab, pids: np.ndarray | None = None) -> Population:
    """Feature codes from a schedule table (pid, seq, act, start, end; minutes from DAY_START)."""
    s = sched.sort_values(["pid", "seq"], kind="stable")
    if pids is None:
        pids = s.pid.unique()
    pids = np.asarray(pids)
    pos = pd.Series(np.arange(len(pids)), index=pids)
    s = s[s.pid.isin(pos.index)]
    owner = pos.loc[s.pid.values].to_numpy()
    act = s.act.map(ACT_IDX).to_numpy()
    start = s.start.to_numpy()
    dur = (s.end - s.start).to_numpy()
    seq = s.seq.to_numpy()
    n = len(pids)
    codes = {}

    # Participation: each person contributes one entry per non-home activity.
    cnt = np.zeros((n, len(C.ACTS)), dtype=np.int64)
    np.add.at(cnt, (owner, act), 1)
    part = np.minimum(cnt[:, 1:], MAX_COUNT)
    codes["participation"] = (np.repeat(np.arange(n), len(C.NON_HOME)),
                              (np.arange(len(C.NON_HOME))[None, :] * (MAX_COUNT + 1) + part).ravel())
    # Start times: every episode except the first (always at DAY_START).
    m = seq > 0
    codes["start"] = (owner[m], act[m] * N_TBIN + np.minimum(start[m] // C.TIME_BIN, N_TBIN - 1))
    codes["duration"] = (owner, act * N_TBIN + np.minimum(dur // C.TIME_BIN, N_TBIN - 1))
    n_eps = cnt.sum(1)
    codes["trips"] = (np.arange(n), np.minimum(np.maximum(n_eps - 1, 0), MAX_TRIPS))
    strings = s.groupby("pid", sort=False).act.agg("-".join).reindex(pids).fillna("")
    codes["sequence"] = (np.arange(n), np.array([vocab.code(x) for x in strings], dtype=np.int64))
    return Population(pids, codes, vocab)
