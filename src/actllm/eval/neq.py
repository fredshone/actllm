"""Equivalent sample size n_eq (EXPERIMENTS.md §7.3 steps 3–8, §7.7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from actllm import config as C
from actllm.eval.features import FEATURES, Population
from actllm.eval.metrics import HeadTail, score
from actllm.eval.reference import real_counts


def monotone_grid(ns: np.ndarray, means: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """Non-increasing isotonic fit (PAVA) of the reference means over n.

    Returns sorted ns, fitted means, and the ns whose raw mean broke monotonicity (pooled).
    Small-n violations and the large-n plateau (finite TEST noise floor) both end up pooled.
    """
    order = np.argsort(ns)
    x, y = ns[order].astype(float), means[order].astype(float)
    blocks = [[y[i], 1.0, [i]] for i in range(len(y))]  # value, weight, members
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:  # violation of non-increasing
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1], blocks[i][2] + blocks[i + 1][2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    fit = np.empty_like(y)
    pooled = []
    for v, _, members in blocks:
        fit[members] = v
        if len(members) > 1:
            pooled += [x[m] for m in members]
    return x, fit, sorted(pooled)


def interpolate_neq(value: float, ns: np.ndarray, means: np.ndarray) -> float:
    """n where the (decreasing) reference curve equals ``value``; log-linear in n.

    Returns ``+inf`` if better than the largest n and ``0`` if worse than the smallest
    (reported as "> max n" and "< min n").
    """
    if not np.isfinite(value):
        return np.nan
    if value < means[-1]:
        return np.inf
    if value > means[0]:
        return 0.0
    # First grid point the curve has reached the value by: on a flat (pooled)
    # segment this is the smallest n of the segment.
    j = int(np.flatnonzero(means <= value)[0])
    if j == 0 or means[j] == value:
        return float(ns[j])
    x0, x1 = np.log(ns[j - 1]), np.log(ns[j])
    y0, y1 = means[j - 1], means[j]
    return float(np.exp(x0 + (value - y0) * (x1 - x0) / (y1 - y0)))


def fit_power_floor(ns: np.ndarray, means: np.ndarray) -> tuple[float, float, float] | None:
    """Fit EMD(n) = floor + a * n**-b to the reference means (relative least squares).

    ``floor`` is what chance alone leaves at unlimited real data (TEST's own noise, including its
    household clustering, plus the noise of a 1-schedule-per-person draw); it is capped at the
    smallest reference mean. Returns (floor, a, b) or None if the fit fails.
    """
    from scipy.optimize import curve_fit

    x, y = np.asarray(ns, float), np.asarray(means, float)
    ok = np.isfinite(y) & (y > 0)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return None
    ymin = float(y.min())

    def f(n, fl, la, b):
        return fl + np.exp(la) * n ** -b

    try:
        p, _ = curve_fit(f, x, y, p0=[0.8 * ymin, np.log(max(y[0] - 0.8 * ymin, 1e-6)) + 0.5 * np.log(x[0]), 0.5],
                         sigma=y, bounds=([0.0, -50.0, 0.05], [ymin, 50.0, 2.0]), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    return float(p[0]), float(np.exp(p[1])), float(p[2])


class Curves:
    """Reference curve lookups from reference.summarise (and optionally the measured noise floor).

    n_eq is read off the fitted curve floor + a n^-b; if the fit fails, off the isotonic fit of
    the raw means (``fallback`` lists those curves). n_eq outside [min n, max n] is reported as
    0 ("< min n") or inf ("> max n"); a value at or below the floor is "> max n".
    """

    def __init__(self, summary: pd.DataFrame, floor: pd.DataFrame | None = None):
        self.s = summary.set_index(["group", "feature"]).sort_index()
        self.floor = floor.set_index(["group", "feature"]).sort_index() if floor is not None else None
        self.dropped: dict = {}
        self.fallback: set = set()
        self._fits: dict = {}

    def grid(self, group: str, feature: str, metric: str):
        d = self.s.loc[(group, feature)].sort_values("n")
        ns, means, dropped = monotone_grid(d.n.to_numpy(float), d[f"{metric}_mean"].to_numpy())
        if dropped:
            self.dropped[(group, feature, metric)] = dropped
        return ns, means

    def fit(self, group: str, feature: str, metric: str):
        key = (group, feature, metric)
        if key not in self._fits:
            d = self.s.loc[(group, feature)].sort_values("n")
            r = fit_power_floor(d.n.to_numpy(float), d[f"{metric}_mean"].to_numpy())
            if r is None:
                self.fallback.add(key)
            self._fits[key] = r
        return self._fits[key]

    def bounds(self, group: str, feature: str) -> tuple[float, float]:
        nn = self.s.loc[(group, feature)].n
        return float(nn.min()), float(nn.max())

    def neq(self, value: float, group: str, feature: str, metric: str) -> float:
        if not np.isfinite(value):
            return np.nan
        r = self.fit(group, feature, metric)
        if r is None:
            return interpolate_neq(value, *self.grid(group, feature, metric))
        fl, a, b = r
        lo, hi = self.bounds(group, feature)
        e = value - fl
        if e <= 0:
            return np.inf
        n = (a / e) ** (1 / b)
        return np.inf if n > hi else (0.0 if n < lo else float(n))

    def floor_of(self, group: str, feature: str, metric: str) -> float:
        r = self.fit(group, feature, metric)
        if r is not None:
            return r[0]
        return float(self.grid(group, feature, metric)[1][-1])

    def at(self, n: float, group: str, feature: str, metric: str) -> float:
        """Fitted reference EMD at n."""
        r = self.fit(group, feature, metric)
        if r is None:
            ns, means = self.grid(group, feature, metric)
            return float(np.interp(np.log(n), np.log(ns), means))
        return r[0] + r[1] * n ** -r[2]

    def excess(self, value: float, group: str, feature: str, metric: str) -> float:
        """EMD above the noise floor: the error chance alone does not explain."""
        return value - self.floor_of(group, feature, metric)

    def ratio(self, value: float, group: str, feature: str, metric: str, n: float = C.RATIO_N) -> float:
        """Excess EMD relative to that of n real persons (1 = as good as n real persons)."""
        ref = self.at(n, group, feature, metric) - self.floor_of(group, feature, metric)
        return self.excess(value, group, feature, metric) / ref if ref > 0 else np.nan

    def measured_floor(self, group: str, feature: str, metric: str) -> float:
        if self.floor is None or (group, feature) not in self.floor.index:
            return np.nan
        return float(self.floor.loc[(group, feature), f"{metric}_floor"])

    def mean_at_max(self, group: str, feature: str, metric: str) -> float:
        """Reference mean of ``metric`` at the largest n (e.g. the bias real samples show)."""
        d = self.s.loc[(group, feature)].sort_values("n")
        return float(d[f"{metric}_mean"].iloc[-1])

    def range_at(self, n: float, group: str, feature: str, metric: str) -> tuple[float, float]:
        """Reference 2.5–97.5% range of ``metric`` at the grid n nearest (in log n) to ``n``."""
        d = self.s.loc[(group, feature)].sort_values("n")
        nn = d.n.to_numpy(float)
        n = np.clip(n if np.isfinite(n) else nn[-1], nn[0], nn[-1]) if n > 0 else nn[0]
        row = d.iloc[int(np.argmin(np.abs(np.log(nn) - np.log(n))))]
        return float(row[f"{metric}_lo"]), float(row[f"{metric}_hi"])


def boot_weights(n: int, n_boot: int, rng: np.random.Generator, clusters: np.ndarray | None = None) -> np.ndarray:
    """(n_boot, n) person weights: plain or cluster (e.g. household) bootstrap."""
    if clusters is None:
        return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    out = np.empty((n_boot, n))
    for b in range(n_boot):
        draw = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        out[b] = draw[inv]
    return out


METRICS = ("emd_all", "emd_head", "emd_tail")
DRAW_KEYS = (*METRICS, "common_delta")


def run_scores(gen: Population, test_pop: Population, ht: HeadTail, groups: dict[str, np.ndarray],
               boot: np.ndarray | None = None, n_boot_groups: int = 200) -> tuple[pd.DataFrame, dict]:
    """Point scores for every group × feature, and bootstrap draws of the mean-feature EMDs.

    ``gen`` persons are in ``test_pop`` order; persons without a schedule get zero weight.
    ``boot`` holds (B, n) person weights shared by all runs (paired contrasts). Group "all"
    uses every draw; other groups the first ``n_boot_groups``.
    """
    valid = np.zeros(gen.n)
    valid[np.unique(gen.codes["trips"][0])] = 1.0
    rows, draws = [], {}
    for g, persons in groups.items():
        rc = real_counts(test_pop, persons)
        mask = np.zeros(gen.n)
        mask[persons] = 1.0
        sc = score(rc, gen, ht, valid * mask)
        for f in ["mean", *FEATURES]:
            rows.append({"group": g, "feature": f, **sc[f], "n_valid": int((valid * mask).sum()),
                         "n_persons": len(persons)})
        if boot is not None:
            nb = len(boot) if g == "all" else min(n_boot_groups, len(boot))
            arr = np.empty((nb, len(DRAW_KEYS)))
            for b in range(nb):
                sb = score(rc, gen, ht, boot[b] * valid * mask)
                arr[b] = [sb["mean"][m] for m in DRAW_KEYS]
            for j, m in enumerate(DRAW_KEYS):
                draws[(g, m)] = arr[:, j]
    return pd.DataFrame(rows), draws


def pool_seeds(points: list[pd.DataFrame], draws: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Average scores over seeds (same bootstrap indices in each seed)."""
    p = pd.concat(points).groupby(["group", "feature"], sort=False).mean(numeric_only=True).reset_index()
    d = {k: np.mean([x[k] for x in draws], axis=0) for k in draws[0]} if draws and draws[0] else {}
    return p, d


def _ci(x: np.ndarray) -> tuple[float, float]:
    # Non-interpolating quantiles: n_eq draws can be +inf ("> max n").
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan
    return float(np.quantile(x, 0.025, method="lower")), float(np.quantile(x, 0.975, method="higher"))


def add_neq(point: pd.DataFrame, draws: dict, curves: Curves) -> tuple[pd.DataFrame, dict]:
    """The four measures for each row, with bootstrap CIs for the mean feature:

    bias (common_delta, with the R(n) range at the largest n), and for all / head (common) /
    tail (rare): excess EMD over the noise floor, the ratio of that excess to RATIO_N real
    persons', and n_eq off the fitted curve. Returns (table, n_eq draws).
    """
    out = point.copy()
    neq_draws = {}
    bl, bh = [], []
    for _, r in out.iterrows():
        a, b = curves.range_at(np.inf, r.group, r.feature, "common_delta")
        bl.append(a)
        bh.append(b)
    out["ref_common_delta_lo"], out["ref_common_delta_hi"] = bl, bh
    # Bias relative to real data: the common part is chosen on TEST, so even real samples show a
    # (negative) Δcommon; subtract the reference mean at the largest n so 0 = as biased as real data.
    mid = np.array([curves.mean_at_max(r.group, r.feature, "common_delta") for _, r in out.iterrows()])
    out["bias"] = out.common_delta - mid
    out["ref_bias_lo"], out["ref_bias_hi"] = out.ref_common_delta_lo - mid, out.ref_common_delta_hi - mid
    if draws:
        for g in out.group.unique():
            d = draws.get((g, "common_delta"))
            if d is not None:
                lo, hi = np.quantile(d, [0.025, 0.975])
                sel = (out.group == g) & (out.feature == "mean")
                out.loc[sel, "common_delta_lo"], out.loc[sel, "common_delta_hi"] = lo, hi
                m0 = curves.mean_at_max(g, "mean", "common_delta")
                out.loc[sel, "bias_lo"], out.loc[sel, "bias_hi"] = lo - m0, hi - m0
    for m in METRICS:
        k = m.split("_")[1]
        cols = {c: [] for c in ["neq", "neq_lo", "neq_hi", "excess", "excess_lo", "excess_hi", "ratio", "ratio_lo",
                                "ratio_hi", "floor", "measured_floor"]}
        for _, r in out.iterrows():
            g, f = r.group, r.feature
            cols["neq"].append(curves.neq(r[m], g, f, m))
            cols["excess"].append(curves.excess(r[m], g, f, m))
            cols["ratio"].append(curves.ratio(r[m], g, f, m))
            cols["floor"].append(curves.floor_of(g, f, m))
            cols["measured_floor"].append(curves.measured_floor(g, f, m))
            d = draws.get((g, m)) if f == "mean" else None
            if d is None:
                for c in ["neq", "excess", "ratio"]:
                    cols[f"{c}_lo"].append(np.nan)
                    cols[f"{c}_hi"].append(np.nan)
                continue
            # Bias-correct the bootstrap: resampling TEST duplicates persons, which adds noise and
            # inflates every draw's EMD; near the floor that shift alone would move n_eq a lot.
            d = d - (d.mean() - r[m])
            nd = np.array([curves.neq(x, g, "mean", m) for x in d])
            neq_draws[(g, m)] = nd
            for c, arr in [("neq", nd), ("excess", np.array([curves.excess(x, g, "mean", m) for x in d])),
                           ("ratio", np.array([curves.ratio(x, g, "mean", m) for x in d]))]:
                lo, hi = _ci(arr)
                cols[f"{c}_lo"].append(lo)
                cols[f"{c}_hi"].append(hi)
        for c, v in cols.items():
            name = f"{c}_{k}" if "_" not in c else f"{c.split('_')[0]}_{k}_{c.split('_', 1)[1]}"
            if c == "measured_floor":
                name = f"measured_floor_{k}"
            out[name] = v
    return out, neq_draws


def clip_neq(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Bounded n_eq for contrasts: "< min n" -> min n, "> max n" -> max n (conservative)."""
    return np.clip(np.where(np.isinf(x), hi, x), lo, hi)


def paired_contrast(a: np.ndarray, b: np.ndarray, fn=lambda a, b: a - b) -> dict:
    """Paired bootstrap on ``fn`` of two runs' n_eq draws (same resample indices)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = fn(a, b)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "p_two_sided": np.nan, "n_finite": 0}
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"estimate": float(np.median(d)), "lo": float(np.quantile(d, 0.025)),
            "hi": float(np.quantile(d, 0.975)), "p_two_sided": float(min(p, 1.0)), "n_finite": len(d)}
