"""Attribute matching with ordered relaxation (EXPERIMENTS.md §7.3 step 1, §4 S2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from actllm import config as C

MATCH_COLS = C.ATTRIBUTES + ["day_type"]


def relax_levels(relax_order: list[list[str]] = C.RELAX_ORDER) -> list[list[str]]:
    """Key columns at each relaxation level, from exact match to no attributes."""
    cols = list(MATCH_COLS)
    cols.remove("day_type")  # implied by day at level 0
    levels = [list(cols)]
    for drop in relax_order:
        for d in drop:
            if d in cols:
                cols.remove(d)
        if drop == ["day"]:
            cols.append("day_type")
        levels.append(list(cols))
    if levels[-1]:
        levels.append([])
    return levels


class Matcher:
    """Draw pool members that match each query's attributes, relaxing in order.

    ``pool`` and ``query`` are attribute frames with ``pid`` and MATCH_COLS.
    """

    def __init__(self, pool: pd.DataFrame, relax_order: list[list[str]] = C.RELAX_ORDER):
        self.pool_pids = pool.pid.to_numpy()
        self.levels = relax_levels(relax_order)
        self.codes = {c: {v: i for i, v in enumerate(sorted(pool[c].astype(str).unique()))} for c in MATCH_COLS}
        self.pool_codes = self._encode(pool)
        self.index = []
        for cols in self.levels:
            key = self._key(self.pool_codes, cols)
            order = np.argsort(key, kind="stable")
            uniq, start, count = np.unique(key[order], return_index=True, return_counts=True)
            self.index.append((cols, order, uniq, start, count))

    def _encode(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {}
        for c in MATCH_COLS:
            m = self.codes[c]
            out[c] = np.array([m.get(v, -1) for v in df[c].astype(str)], dtype=np.int64)
        return out

    def _key(self, codes: dict[str, np.ndarray], cols: list[str]) -> np.ndarray:
        n = len(next(iter(codes.values())))
        key = np.zeros(n, dtype=np.int64)
        for c in cols:
            key = key * (len(self.codes[c]) + 1) + (codes[c] + 1)
        return key

    def _lookup(self, query: pd.DataFrame, min_count: int):
        """For each query row: (level, start, count, order) of the first level with >= min_count matches."""
        q = self._encode(query)
        n = len(query)
        level = np.full(n, -1)
        start = np.zeros(n, dtype=np.int64)
        count = np.zeros(n, dtype=np.int64)
        for li, (cols, _order, uniq, st, ct) in enumerate(self.index):
            todo = level < 0
            if not todo.any():
                break
            key = self._key({c: v[todo] for c, v in q.items()}, cols)
            pos = np.clip(np.searchsorted(uniq, key), 0, max(len(uniq) - 1, 0))
            hit = (uniq[pos] == key) & (ct[pos] >= min_count)
            idx = np.flatnonzero(todo)[hit]
            level[idx], start[idx], count[idx] = li, st[pos[hit]], ct[pos[hit]]
        return level, start, count

    def sample(self, query: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """One pool pid per query row (with replacement). Returns (pids, relaxation level)."""
        level, start, count = self._lookup(query, 1)
        u = rng.random(len(query))
        out = np.empty(len(query), dtype=self.pool_pids.dtype)
        for li in np.unique(level):
            m = level == li
            order = self.index[li][1]
            out[m] = self.pool_pids[order[start[m] + (u[m] * count[m]).astype(np.int64)]]
        return out, level

    def sample_k(self, query: pd.DataFrame, k: int, rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray]:
        """k distinct pool pids per query row, from the first level holding >= k matches."""
        level, start, count = self._lookup(query, k)
        out = []
        for li, s, c in zip(level, start, count):
            order = self.index[li][1]
            out.append(self.pool_pids[order[s + rng.choice(c, size=k, replace=False)]])
        return out, level
