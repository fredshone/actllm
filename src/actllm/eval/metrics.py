"""Head/tail split and per-feature metrics (EXPERIMENTS.md §7.2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ot

from actllm import config as C
from actllm.eval.features import COSTS, FEATURES, Population, SeqVocab


@dataclass
class HeadTail:
    """Head category codes per feature. Sequence codes refer to ``vocab``."""

    head: dict[str, np.ndarray]
    vocab: SeqVocab

    def mask(self, feature: str, size: int) -> np.ndarray:
        m = np.zeros(size, dtype=bool)
        m[self.head[feature]] = True
        return m

    def save(self, path: Path) -> None:
        out = {f: [int(c) for c in h] for f, h in self.head.items() if f != "sequence"}
        out["sequence"] = [self.vocab.strings[c] for c in self.head["sequence"]]
        Path(path).write_text(json.dumps(out, indent=1))

    @classmethod
    def load(cls, path: Path, vocab: SeqVocab) -> HeadTail:
        raw = json.loads(Path(path).read_text())
        head = {f: np.array(v, dtype=np.int64) for f, v in raw.items() if f != "sequence"}
        head["sequence"] = np.array([vocab.code(s) for s in raw["sequence"]], dtype=np.int64)
        return cls(head, vocab)


def greedy_head(counts: np.ndarray, mass: float = C.HEAD_MASS) -> np.ndarray:
    """Most common categories until they hold at least ``mass`` of the total."""
    order = np.argsort(-counts, kind="stable")
    cum = np.cumsum(counts[order]) / counts.sum()
    k = int(np.searchsorted(cum, mass) + 1)
    return np.sort(order[:k])


def build_headtail(real: Population) -> HeadTail:
    return HeadTail({f: greedy_head(real.counts(f)) for f in FEATURES}, real.vocab)


def emd(p: np.ndarray, q: np.ndarray, cost: np.ndarray | None) -> float:
    """EMD between two count vectors after normalising. 1.0 (the maximum) if either is empty."""
    sp, sq = p.sum(), q.sum()
    if sp <= 0 or sq <= 0:
        return 1.0
    p, q = p / sp, q / sq
    if cost is None:
        return 0.5 * float(np.abs(p - q).sum())
    sup = (p > 0) | (q > 0)
    a, b = p[sup], q[sup]
    return float(ot.emd2(a / a.sum(), b / b.sum(), cost[np.ix_(sup, sup)]))


def feature_scores(real: np.ndarray, gen: np.ndarray, head: np.ndarray, cost: np.ndarray | None) -> dict:
    """Head/tail EMD, tail mass ratio and off-support mass for one feature."""
    n = max(len(real), len(gen))
    real = np.pad(real, (0, n - len(real)))
    gen = np.pad(gen, (0, n - len(gen)))
    h = np.zeros(n, dtype=bool)
    h[head[head < n]] = True
    ch = None if cost is None else cost[np.ix_(h, h)]
    ct = None if cost is None else cost[np.ix_(~h, ~h)]
    real_tail = real[~h].sum() / real.sum()
    gen_tail = gen[~h].sum() / gen.sum() if gen.sum() > 0 else np.nan
    return {
        "emd_all": emd(real, gen, cost),
        "emd_head": emd(real[h], gen[h], ch),
        "emd_tail": emd(real[~h], gen[~h], ct),
        "tail_mass_ratio": float(gen_tail / real_tail) if real_tail > 0 else np.nan,
        # bias: generated minus real share of mass in the common part (absolute; x100 = pp)
        "common_delta": float(real_tail - gen_tail),
        "off_support": float(gen[real == 0].sum() / gen.sum()) if gen.sum() > 0 else np.nan,
    }


def score(real_counts: dict[str, np.ndarray], gen: Population, ht: HeadTail,
          weights: np.ndarray | None = None) -> dict[str, dict]:
    """Per-feature scores plus their mean across features under key ``mean``."""
    out = {f: feature_scores(real_counts[f], gen.counts(f, weights), ht.head[f], COSTS[f]) for f in FEATURES}
    out["mean"] = {k: float(np.nanmean([out[f][k] for f in FEATURES])) for k in out[FEATURES[0]]}
    return out


def flat(scores: dict[str, dict]) -> dict[str, float]:
    return {f"{f}/{k}": v for f, d in scores.items() for k, v in d.items()}
