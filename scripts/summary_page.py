"""Self-contained HTML review page: reference curves (aggregated and per domain) with model seeds,
and summaries of the model evaluations. Writes outputs/summary.html.

    uv run python scripts/summary_page.py

Needs outputs/reference (build_reference.py) and outputs/eval (evaluate.py).
"""

from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import typer

from actllm import config as C
from actllm.eval.context import EvalContext
from actllm.eval.features import FEATURES
from actllm.eval.metrics import score
from actllm.eval.reference import real_counts
from actllm.names import display

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Colour = run family (categorical slots in fixed order); marker = training size.
FAMILY_COLOURS = [("ORACLE", INK2), ("B1T-", "#f47230"), ("B1-", "#257de0"), ("Q-S1", "#00b894"),
                  ("Q-S2", "#f2a600"), ("Q-S3", "#ee7fac"), ("Q-S4", "#008a17"), ("C-", "#6a4ce2"),
                  ("T-", "#ec4647")]
SIZE_MARKERS = {"1k": "o", "10k": "s", "100k": "^"}
PARTS = [("all", "emd_all", "Whole distribution"), ("head", "emd_head", "Common patterns"),
         ("tail", "emd_tail", "Rare patterns")]
DOMAINS = ["mean", *FEATURES]
DOMAIN_LABEL = {"mean": "Aggregated (mean of domains)", "participation": "Participation", "start": "Start time",
                "duration": "Duration", "trips": "Trips", "sequence": "Sequence"}

plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "axes.titlesize": 9, "axes.titlecolor": INK})


def colour(run: str) -> str:
    for k, c in FAMILY_COLOURS:
        if run.startswith(k):
            return c
    return INK2


def marker(run: str) -> str:
    m = re.search(r"-(\d+k)$", run)
    return SIZE_MARKERS.get(m.group(1), "D") if m else "D"


def fmt_n(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if np.isinf(x):
        return f">{max(C.REF_NS) // 1000}k"
    if x <= 0:
        return f"<{min(C.REF_NS)}"
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def seed_scores(ctx: EvalContext, drop: tuple = ()) -> pd.DataFrame:
    """Per-seed EMDs (group all) for every run, so seeds can be drawn individually."""
    rc = real_counts(ctx.test_pop, np.arange(ctx.test_pop.n))
    rows = []
    for p in sorted(C.RUNS_DIR.glob("*/seed*/schedules.parquet")):
        run, seed = p.parent.parent.name, p.parent.name
        if drop and run.startswith(drop):
            continue
        pop = ctx.population(pd.read_parquet(p))
        valid = np.zeros(pop.n)
        valid[np.unique(pop.codes["trips"][0])] = 1.0
        sc = score(rc, pop, ctx.headtail, valid)
        for f, d in sc.items():
            rows.append({"run": run, "seed": seed, "feature": f, **d})
    return pd.DataFrame(rows)


def place(curves, value, feature, metric):
    """x position on the reference axis: n_eq, clipped to the grid (and whether it was clipped)."""
    ne = curves.neq(value, "all", feature, metric)
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    if np.isnan(ne):
        return np.nan, True
    if np.isinf(ne) or ne > hi:
        return hi * 1.25, True
    if ne < lo:
        return lo / 1.25, True
    return ne, False


def curve_grid(domains: list[str], ref: pd.DataFrame, curves, seeds: pd.DataFrame, runs: list[str],
               t_all: pd.DataFrame) -> str:
    """One row per domain, one column per part: replicates, mean, fitted curve, floors, model seeds."""
    fig, axes = plt.subplots(len(domains), 3, figsize=(11, 2.9 * len(domains)), squeeze=False)
    nn = np.geomspace(min(C.REF_NS), max(C.REF_NS), 120)
    rng = np.random.default_rng(0)
    for i, f in enumerate(domains):
        r = ref[(ref.group == "all") & (ref.feature == f)]
        for j, (k, m, title) in enumerate(PARTS):
            ax = axes[i, j]
            jit = np.exp(rng.normal(0, 0.06, len(r)))
            ax.plot(r.n * jit, r[m], ".", ms=2.5, color=INK, alpha=0.18, zorder=1)
            means = r.groupby("n")[m].mean()
            ax.plot(means.index, means.values, "o", ms=3.5, color=INK, zorder=2, label="R(n) mean of 20 resamples")
            fit = curves.fit("all", f, m)
            fl = curves.floor_of("all", f, m)
            if fit is not None:
                ax.plot(nn, [curves.at(x, "all", f, m) for x in nn], color=INK, lw=1.2, zorder=2,
                        label=f"fit floor + a·n^-{fit[2]:.2f}")
            ax.axhline(fl, color=INK2, lw=1, ls="--", zorder=1, label="fitted floor")
            mf = curves.measured_floor("all", f, m)
            if np.isfinite(mf):
                ax.axhline(mf, color=INK2, lw=1, ls=":", zorder=1, label="measured draw-vs-draw floor")
            for run in runs:
                s = seeds[(seeds.run == run) & (seeds.feature == f)]
                for v in s[m]:
                    x, clipped = place(curves, v, f, m)
                    ax.plot([x], [v], marker(run), ms=4.5, color=colour(run), alpha=0.55, zorder=3,
                            mfc="white" if clipped else colour(run), mew=1)
                tv = t_all[(t_all.run == run) & (t_all.feature == f)]
                if len(tv):
                    v = float(tv[m].iloc[0])
                    x, clipped = place(curves, v, f, m)
                    ax.plot([x], [v], marker(run), ms=8, color=colour(run), mec="white", mew=1.2, zorder=4,
                            label=display(run))
            ax.set_xscale("log")
            ax.set_xlim(min(C.REF_NS) / 1.6, max(C.REF_NS) * 1.6)
            ax.set_title(f"{DOMAIN_LABEL[f].split(' (')[0]}: {title}", loc="left")
            if i == len(domains) - 1:
                ax.set_xlabel("Real respondents n (models placed at their n_eq)")
            if j == 0:
                ax.set_ylabel("EMD to TEST")
    h, lab = axes[0, 0].get_legend_handles_labels()
    top = 1 - 0.75 / fig.get_figheight()  # keep ~0.75 in above the panels for the legend
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, top))
    return png(fig)


def raw_emd_plot(domains: list[str], ref: pd.DataFrame, curves, seeds: pd.DataFrame, runs: list[str],
                 t_all: pd.DataFrame) -> str:
    """Raw EMD per run (seeds small, mean large) against real-respondent reference lines and the fitted floor."""
    ref_ns = [(1_000, "-"), (10_000, "--"), (100_000, ":")]
    r = ref[ref.group == "all"].groupby(["feature", "n"])[["emd_all", "emd_head", "emd_tail"]].mean()
    fig, axes = plt.subplots(len(domains), 3, figsize=(11, 0.36 * len(runs) * len(domains) + 1.2 * len(domains) + 0.4),
                             squeeze=False)
    y = np.arange(len(runs))
    for i, f in enumerate(domains):
        for j, (_, m, title) in enumerate(PARTS):
            ax = axes[i, j]
            fl = curves.floor_of("all", f, m)
            ax.axvspan(0, fl, color=INK, alpha=0.07, lw=0, label="below fitted floor")
            for n, ls in ref_ns:
                ax.axvline(r.loc[(f, n), m], color=INK2, lw=1, ls=ls, label=f"{n // 1000}k real respondents")
            for k, run in enumerate(runs):
                s = seeds[(seeds.run == run) & (seeds.feature == f)]
                ax.plot(s[m], np.full(len(s), k), marker(run), ms=4.5, color=colour(run), alpha=0.5, ls="none")
                tv = t_all[(t_all.run == run) & (t_all.feature == f)]
                if len(tv):
                    ax.plot(float(tv[m].iloc[0]), k, marker(run), ms=8, color=colour(run), mec="white", mew=1.2)
            vals = [*seeds[seeds.feature == f][m], *(r.loc[(f, n), m] for n, _ in ref_ns), fl]
            ax.set_xlim(0, max(vals) * 1.12)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.set_yticks(y, [display(x) for x in runs] if j == 0 else [])
            ax.set_ylim(len(runs) - 0.5, -0.5)
            ax.set_title(f"{DOMAIN_LABEL[f].split(' (')[0]}: {title}", loc="left")
            if i == len(domains) - 1:
                ax.set_xlabel("EMD to TEST (lower is better)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    top = 1 - 0.45 / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, top))
    return png(fig)


def forest(t1: pd.DataFrame, runs: list[str]) -> str:
    """Bias and n_eq (all / common / rare) per run with 95% CIs."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.42 * len(runs) + 1.3), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.3, 1.3, 1.3]})
    y = np.arange(len(runs))
    t = t1.set_index("run").loc[runs]
    ax = axes[0]
    lo, hi = t.ref_bias_lo.iloc[0] * 100, t.ref_bias_hi.iloc[0] * 100
    ax.axvspan(lo, hi, color=INK, alpha=0.08, lw=0)
    ax.axvline(0, color=AXIS, lw=1)
    for i, run in enumerate(runs):
        r = t.loc[run]
        ax.hlines(i, r.bias_lo * 100, r.bias_hi * 100, color=colour(run), lw=1.5)
        ax.plot(r.bias * 100, i, marker(run), ms=7, color=colour(run), mec="white", mew=1.2)
    ax.set_title("(i) Bias (pp)", loc="left")
    ax.set_xlabel("Δ common mass, relative to real samples")
    ax.set_yticks(y, [display(r) for r in runs])
    ax.invert_yaxis()
    nlo, nhi = min(C.REF_NS), max(C.REF_NS)
    for ax, (k, _, title) in zip(axes[1:], PARTS):
        for i, run in enumerate(runs):
            r = t.loc[run]
            v, a, b = (np.clip(np.nan_to_num(r[c], posinf=nhi * 1.25), nlo / 1.25, nhi * 1.25)
                       for c in [f"neq_{k}", f"neq_{k}_lo", f"neq_{k}_hi"])
            ax.hlines(i, a, b, color=colour(run), lw=1.5)
            ax.plot(v, i, marker(run), ms=7, color=colour(run), mec="white", mew=1.2)
            ax.annotate(fmt_n(r[f"neq_{k}"]), (v, i), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=6.5, color=INK)
        ax.axvline(nhi, color=AXIS, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(nlo / 1.6, nhi * 1.6)
        ax.set_title(f"n_eq: {title}", loc="left")
        ax.set_xlabel("equivalent real respondents")
    fig.text(0.01, -0.02, "Bars: 95% bootstrap CI (1,000 paired TEST resamples, bias-corrected). Grey band in (i): "
             "2.5–97.5% of real samples (R(100k)), centred on their mean. Values beyond 100k are drawn just right of the dashed line.",
             fontsize=7, color=INK2)
    fig.tight_layout()
    return png(fig)



def training_size(t1: pd.DataFrame) -> str | None:
    rows = []
    for _, r in t1.iterrows():
        m = re.match(r"^(B1T?|Q-S4)-(\d+)k$", r.run)
        if m:
            rows.append({"family": m.group(1), "n": int(m.group(2)) * 1000, **r.to_dict()})
    if not rows:
        return None
    d = pd.DataFrame(rows).sort_values("n")
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (k, _, title) in zip(axes, PARTS):
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.text(hi, hi, "  n_eq = n", fontsize=7, color=INK2, va="center")
        for fam, g in d.groupby("family"):
            c = colour(g.run.iloc[0])
            y, yl, yh = (np.clip(g[col].replace(np.inf, hi * 1.25), lo / 1.25, hi * 1.25)
                         for col in [f"neq_{k}", f"neq_{k}_lo", f"neq_{k}_hi"])
            ax.vlines(g.n, yl, yh, color=c, lw=1.5)
            ax.plot(g.n, y, "-", color=c, lw=1.5, label=display(g.run.iloc[0]).rsplit("-", 1)[0])
            for n, yy, run in zip(g.n, y, g.run):
                ax.plot(n, yy, marker(run), ms=7, color=c, mec="white", mew=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo / 1.6, hi * 1.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training respondents n")
    axes[0].set_ylabel("n_eq")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    return png(fig)


def groups_plot(scores: pd.DataFrame, runs: list[str]) -> str:
    s = scores[scores.feature == "mean"]
    groups = list(dict.fromkeys(s.group))
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.26 * len(groups) + 1.4), sharey=True)
    y = np.arange(len(groups))
    off = np.linspace(-0.3, 0.3, max(len(runs), 1))
    for ax, (k, _, title) in zip(axes, PARTS):
        for j, run in enumerate(runs):
            g = s[s.run == run].set_index("group").reindex(groups)
            v = np.clip(g[f"neq_{k}"].replace(np.inf, hi * 1.25).fillna(np.nan), lo / 1.25, hi * 1.25)
            ax.plot(v, y + off[j], marker(run), ms=4.5, color=colour(run), label=display(run), ls="none")
        ax.axvline(hi, color=AXIS, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.6, hi * 1.6)
        ax.set_title(f"n_eq within group: {title}", loc="left")
    axes[0].set_yticks(y, groups)
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return png(fig)


def behaviour_plots(beh: pd.DataFrame, prof: pd.DataFrame, runs: list[str]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    bb = beh[beh.group == "all"].set_index("source")
    cols = ["many_trips", "night_departure", "escort", "escort_trip_share"]
    labels = [f"≥{C.MANY_TRIPS} trips", "Night departure", "Any escort", "Escort share of trips"]
    srcs = ["real", *[r for r in runs if r in bb.index]]  # runs already exclude dropped prefixes
    yb = np.arange(len(cols))
    offb = np.linspace(-0.3, 0.3, len(srcs))
    for j, src in enumerate(srcs):
        c = INK if src == "real" else colour(src)
        ax.plot(bb.loc[src, cols].values * 100, yb + offb[j], "D" if src == "real" else marker(src), ms=5,
                color=c, ls="none", label=display(src))
    ax.set_yticks(yb, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Share of schedules (%)")
    ax.set_title("Behaviours, all persons", loc="left")
    ax.legend(fontsize=6.5, loc="lower right")
    ax = axes[1]
    d = prof[prof.group == "all"]
    for src in srcs:
        x = d[d.source == src]
        ax.plot(x.hour, x.departures_per_person, color=INK if src == "real" else colour(src),
                lw=2.4 if src == "real" else 1.2, ls="-" if src == "real" else "--" if "B1T" in src else "-",
                label=display(src), zorder=3 if src == "real" else 2)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Clock hour of departure")
    ax.set_ylabel("Departures per person")
    ax.set_title("Departure profile, all persons", loc="left")
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    return png(fig)


def html_table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, escape=True, border=0, classes="t")


def four_measures_table(t1: pd.DataFrame, runs: list[str]) -> str:
    t = t1.set_index("run").loc[runs]

    def ci(r, c, f):
        return f"{f(r[c])} <span class=ci>[{f(r[c + '_lo'])}, {f(r[c + '_hi'])}]</span>"

    def pp(x):
        return "–" if pd.isna(x) else f"{100 * x:+.1f}"


    rows = []
    for run, r in t.iterrows():
        rows.append({"Run": display(run), "Seeds": int(r.n_seeds), "(i) Bias, pp": ci(r, "bias", pp),
                     "(ii) n_eq all": ci(r, "neq_all", fmt_n), "(iii) n_eq common": ci(r, "neq_head", fmt_n),
                     "(iv) n_eq rare": ci(r, "neq_tail", fmt_n)})
    return pd.DataFrame(rows).to_html(index=False, escape=False, border=0, classes="t")


def per_domain_table(scores: pd.DataFrame, runs: list[str], k: str) -> str:
    s = scores[scores.group == "all"]
    p = s.pivot(index="run", columns="feature", values=f"neq_{k}").reindex(runs)[DOMAINS]
    p.columns = [DOMAIN_LABEL[c].split(" (")[0] for c in p.columns]
    p.index = [display(r) for r in p.index]
    return p.map(fmt_n).rename_axis("Run").reset_index().to_html(index=False, border=0, classes="t")


def raw_emd_tables(t_all: pd.DataFrame, ref: pd.DataFrame, curves, runs: list[str]) -> str:
    """Raw EMD (no reference conversion): aggregated table, then common / rare per domain."""
    r = ref[ref.group == "all"].groupby(["feature", "n"])[["emd_all", "emd_head", "emd_tail"]].mean()
    rows = []
    for run in runs:
        v = t_all[(t_all.run == run) & (t_all.feature == "mean")].iloc[0]
        rows.append((display(run), v.emd_all, v.emd_head, v.emd_tail))
    for n in (1_000, 10_000, 100_000):
        v = r.loc[("mean", n)]
        rows.append((f"Real respondents, n = {fmt_n(n)} (reference mean)", v.emd_all, v.emd_head, v.emd_tail))
    rows.append(("Fitted floor (unlimited real data)",
                 *(curves.floor_of("all", "mean", m) for m in ("emd_all", "emd_head", "emd_tail"))))
    agg = pd.DataFrame(rows, columns=["Source", "Whole", "Common", "Rare"])
    agg["Rare ÷ common"] = agg.Rare / agg.Common
    for c in ["Whole", "Common", "Rare"]:
        agg[c] = agg[c].map(lambda x: f"{x:.4f}")
    agg["Rare ÷ common"] = agg["Rare ÷ common"].map(lambda x: f"{x:.1f}×")

    cells = {}
    for run in runs:
        s = t_all[t_all.run == run].set_index("feature")
        cells[display(run)] = {d: (s.loc[d, "emd_head"], s.loc[d, "emd_tail"]) for d in DOMAINS}
    cells["Real, n = 100k"] = {d: (r.loc[(d, 100_000), "emd_head"], r.loc[(d, 100_000), "emd_tail"]) for d in DOMAINS}
    dom = pd.DataFrame({k: {DOMAIN_LABEL[d].split(" (")[0]: f"{c:.4f} / {ra:.4f}" for d, (c, ra) in v.items()}
                        for k, v in cells.items()}).T.rename_axis("Source").reset_index()
    return (html_table(agg) + "<p class=\"sub\">Per domain, common / rare:</p>" + html_table(dom))


NOTE_TRAIN = ('<div class="note"><b>How it is calculated.</b> Each point is a model trained on n TRAIN '
              'respondents (x) and scored on TEST, with its n_eq on y for each part (whole, common, rare). The dashed '
              'diagonal is n_eq = n: on it the model is worth exactly the data it was trained on; above it, more. '
              'Values beyond the 100–100k grid are drawn at its edge. Bars are 95% bootstrap CIs.</div>'
              '<div class="note mean"><b>What it means.</b> Above the diagonal, a model is worth more than the data it '
              'was trained on: it generalises, e.g. by smoothing and recombining patterns. Below it, the model captures '
              'less than its own training data would if reused directly. A line that flattens means more training '
              'data has stopped helping.</div>')

CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1180px;margin:0 auto;padding:24px 28px 80px;background:#fff}
h1{font-size:22px;margin:8px 0 4px} h2{font-size:17px;margin:36px 0 8px;border-top:1px solid #e7e7e7;padding-top:18px}
h3{font-size:14px;margin:22px 0 6px} p,li{font-size:13.5px;line-height:1.5;max-width:900px}
.sub{color:#666;font-size:13px} img{max-width:100%;display:block;margin:8px 0}
table.t{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;margin:8px 0}
table.t th{text-align:left;color:#666;font-weight:600;border-bottom:1px solid #c2c2c2;padding:4px 10px}
table.t td{border-bottom:1px solid #eee;padding:4px 10px;white-space:nowrap} .ci{color:#666;font-size:11px}
.note{background:#f4f4f4;border-left:3px solid #c2c2c2;padding:8px 12px;font-size:13px;max-width:900px;margin:8px 0}
.note.mean{background:#eef4fc;border-left-color:#2370cd}
nav a{margin-right:14px;font-size:13px;color:#2370cd;text-decoration:none}
"""


def main(exclude: str = "B1T-") -> None:
    """``exclude``: comma-separated run-id prefixes left off the page (default: the tuned B1 variants)."""
    drop = tuple(x for x in exclude.split(",") if x)
    ctx = EvalContext.load()
    _ = ctx.headtail
    curves = ctx.curves()
    ref = pd.read_parquet(C.REF_DIR / "curves.parquet")
    scores = pd.read_csv(C.EVAL_DIR / "scores.csv")
    if drop:
        scores = scores[~scores.run.str.startswith(drop)]
    t1 = scores[(scores.group == "all") & (scores.feature == "mean")]
    t_all = scores[scores.group == "all"]
    order = {"B1-": 0, "B1T-": 1, "Q-": 2, "C-": 3, "T-": 4, "ORACLE": 5}

    def key(r):
        fam = next((v for k, v in order.items() if r.startswith(k)), 9)
        m = re.search(r"-(\d+)k$", r)
        return fam, int(m.group(1)) if m else 0, r

    runs = sorted(t1.run, key=key)
    print("per-seed scores ...")
    seeds = seed_scores(ctx, drop)
    print("figures ...")
    agg = curve_grid(["mean"], ref, curves, seeds, runs, t_all)
    dom = curve_grid(FEATURES, ref, curves, seeds, runs, t_all)
    fst, trn = forest(t1, runs), training_size(t1)
    raw_agg = raw_emd_plot(["mean"], ref, curves, seeds, runs, t_all)
    raw_dom = raw_emd_plot(FEATURES, ref, curves, seeds, runs, t_all)
    grp = groups_plot(scores, runs)
    beh = behaviour_plots(pd.read_csv(C.EVAL_DIR / "behaviours.csv"), pd.read_csv(C.EVAL_DIR / "profiles.csv"),
                          runs)
    fits = pd.read_csv(C.REF_DIR / "fits.csv")
    fits_all = fits[fits.group == "all"].copy()
    for c in ["floor", "a", "b", "max_rel_error", "measured_floor"]:
        fits_all[c] = fits_all[c].map(lambda x: "–" if pd.isna(x) else f"{x:.4f}")
    n_seeds = seeds.groupby("run").seed.nunique().to_dict()
    runs_desc = {
        "B1-": "composhed ActivitySim, default options (60-min periods, segmentation, constraint), trained on n",
        "B1T-": "composhed ActivitySim, options tuned on VAL (10 trials; 15/30-min periods), trained on n",
        "ORACLE": "real VAL schedules matched to TEST persons: 10k real respondents (calibration check)",
    }
    run_rows = "".join(f"<tr><td>{display(r)}</td><td>{n_seeds.get(r, '–')}</td><td>"
                       f"{next((v for k, v in runs_desc.items() if r.startswith(k)), '')}</td></tr>" for r in runs)

    rep = json.loads((C.DATA_DIR / "data_report.json").read_text())
    sc, hh = rep["split_counts"], rep["households_by_split"]
    n_days, n_drop = rep["person_days_in_years"], rep.get("dropped_not_home_anchored", 0)
    day_start = f"{C.DAY_START // 60:02d}:{C.DAY_START % 60:02d}"
    day_span = "00:00 to 24:00 (midnight to midnight, the NTS diary day)" if C.DAY_START == 0 else \
        f"{day_start} to {day_start} next day"
    day_note = (f"All {n_days - n_drop:,} days start and end at home in the source data; none were dropped."
                if n_drop == 0 else f"The {n_drop:,} days ({n_drop / n_days:.2%}) not at home at {day_start} were dropped.")

    rc = ref[ref.group == "all"].groupby(["feature", "n"]).emd_all.mean()
    tr = rc["trips"]
    seq_x = rc["sequence"].iloc[-1] / rc["participation"].iloc[-1]
    b1 = t1[t1.run.str.match(r"B1-\d+k$")].assign(size=lambda d: d.run.str.extract(r"(\d+)k")[0].astype(int))
    b1 = b1.sort_values("size")
    b1_neq = " → ".join(f"{fmt_n(v)} ({display(r)})" for r, v in zip(b1.run, b1.neq_all))
    mono = bool((b1.neq_all.diff().dropna() > 0).all())
    b1_note = ("<b>ActSim n_eq increases with training size</b> on the whole distribution" if mono
               else "<b>ActSim n_eq does not increase steadily with training size</b> on the whole distribution")
    blo, bhi = t1.ref_bias_lo.iloc[0], t1.ref_bias_hi.iloc[0]
    lo_runs = [display(r) for r, b in zip(t1.run, t1.bias) if b < blo]
    hi_runs = [display(r) for r, b in zip(t1.run, t1.bias) if b > bhi]
    bias_note = "Currently " + "; ".join(
        x for x in [f"too varied (below the band): {', '.join(lo_runs)}" if lo_runs else "",
                    f"too typical (above the band): {', '.join(hi_runs)}" if hi_runs else ""] if x) + \
        ". Real-10k's offset is expected: its household-clustered sample varies more than the band allows." \
        if (lo_runs or hi_runs) else "Currently every run is inside the band."
    orc = t1[t1.run.str.startswith("ORACLE")]
    orc_note = (f"Real-10k lands at n_eq ≈ {fmt_n(orc.neq_all.iloc[0])} (whole) / {fmt_n(orc.neq_head.iloc[0])} (common) / "
                f"{fmt_n(orc.neq_tail.iloc[0])} (rare), with wide CIs: the scale is roughly calibrated but not precise."
                if len(orc) else "")

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>actllm: evaluation summary</title>
<style>{CSS}</style></head><body><main>
<h1>How much travel survey data is a model worth? Evaluation summary</h1>
<div class="sub">Generated {datetime.now():%Y-%m-%d %H:%M}. TEST = {sc["test"]:,} person-days (NTS 2023–24, {hh["test"]:,} households).
Time bins: {C.TIME_BIN} min. LLM runs (S1–S4) not yet run at full scale.</div>
<nav><a href="#data">Data</a><a href="#measures">Measures</a><a href="#runs">Runs</a><a href="#agg">Reference curves: aggregated</a>
<a href="#dom">…per domain</a><a href="#evals">Model evaluations</a><a href="#domains">Per domain</a>
<a href="#groups">Groups</a><a href="#beh">Behaviours</a><a href="#caveats">Caveats</a></nav>

<h2 id="data">Data and splits</h2>
<p><b>Source.</b> National Travel Survey (England) diaries for 2024 and 2023, the most recent years, pooled: {n_days:,}
person-days. Each diary day is treated as a separate person (a <i>person-day</i>); a respondent contributes up to seven
days and a household several respondents. Each person-day carries nine attributes (age band, sex, employment, income
band, household type, child under 5 in household, car access, day of week, urban/rural) and a schedule of activity
episodes in eight classes (home, work, education, shop, escort, leisure, visit, other). Travel is implicit: the time
between activities is not modelled.</p>
<p><b>Day format.</b> Days run {day_span} and must start and end at home. {day_note}</p>
<p><b>Splits.</b> Drawn by <i>household</i>, so all days of a household fall in the same split and no respondent appears in
two splits.</p>
<table class="t">
<tr><th>Split</th><th>Person-days</th><th>Households</th><th>Used for</th></tr>
<tr><td>TRAIN</td><td>{sc["train"]:,}</td><td>{hh["train"]:,}</td><td>Training data for every model: ActSim and Qwen fine-tuning use
TRAIN<sub>n</sub>; few-shot examples are drawn from it. Also the pool the reference curves R(n) and the noise floor
draw real respondents from.</td></tr>
<tr><td>&nbsp;&nbsp;TRAIN<sub>1k</sub> ⊂ TRAIN<sub>10k</sub> ⊂ TRAIN<sub>100k</sub></td><td>1k / 10k / 100k</td>
<td>–</td><td>Nested training subsets (random person-days within TRAIN), so a larger model sees everything a smaller
one saw.</td></tr>
<tr><td>VAL</td><td>{sc["val"]:,}</td><td>{hh["val"]:,}</td><td>Tuning (the ActSim-tuned and Qwen fine-tuning searches, on 2,000 VAL
persons) and the Real-10k calibration run.</td></tr>
<tr><td>TEST</td><td>{sc["test"]:,}</td><td>{hh["test"]:,}</td><td>The target. Every run generates one schedule for each TEST person from
their attributes, and is scored against TEST's real schedules. The common/rare split is defined on TEST.</td></tr>
<tr><td>unused</td><td>{sc["unused"]:,}</td><td>{hh["unused"]:,}</td><td>Held back (available to enlarge TEST later).</td></tr>
</table>
<p><b>How "worth n respondents" is measured.</b> For each n, n person-days are drawn from TRAIN; each TEST person is then
given the schedule of an attribute-matched person from that sample (relaxing attributes when no exact match exists).
That synthetic TEST is scored like a model (20 resamples per n), which gives the reference curve. A model's EMD is read
off that curve as n_eq. <b>Real-10k</b> applies the same matching to the 10k VAL days: it is what 10,000 real respondents
from different households score, a check that the scale is roughly calibrated.</p>
<p><b>Clustering.</b> TEST and VAL are clustered (about 15 days per household), so they vary more by chance than a set
of 10,000 independent people. Reference draws and model outputs are one schedule per TEST person and close to
independent, so the reference bands are the right yardstick for models but understate the spread for Real-10k.</p>

<h2 id="measures">Measures</h2>
<ul>
<li><b>Domains</b>: participation (activity × count 0/1/2/3+), start time (activity × hour), duration (activity × hour),
trips (0–12), sequence (whole-day activity string). <b>Aggregated</b> = mean of the five domain EMDs.</li>
<li><b>Common / rare</b>: per domain, the most frequent TEST categories holding ≥50% of mass are <i>common</i>; the rest
are <i>rare</i>. Common and rare EMDs compare each part rescaled to sum to 1 (shape within the part).</li>
<li><b>(i) Bias</b>: Δcommon = model's share of mass in common categories − TEST's, in percentage points
(+ = too typical, − = too spread into rare categories), minus the mean Δcommon of real samples (R(100k)). The common
part is chosen on TEST, so real samples show a small negative Δcommon by chance (about −0.8 pp); after subtracting
it, 0 means "as biased as real data". The grey band is for independent draws; household-clustered samples such as
Real-10k vary more (about twice as much in a check on the earlier 04:00 data).</li>
<li><b>(ii–iv) Accuracy</b>: EMD for the whole distribution, the common part and the rare part, each reported as
raw EMD and as <b>n_eq</b> (equivalent real respondents).</li>
<li><b>Reference curve</b> R(n): EMD of an attribute-matched draw of TEST persons from n TRAIN respondents, 20 resamples
per n. Fitted as <i>floor + a·n<sup>−b</sup></i>; the floor is the EMD chance alone leaves with unlimited real data.
n_eq is read off the fitted curve (outside 100–100k reported as &lt;100 / &gt;100k).</li>
<li>Measured draw-vs-draw floor (two independent draws from all of TRAIN) is shown as a dotted line: it is lower than
the fitted floor because TEST is household-clustered (several days per person and per household), which a draw is not.</li>
</ul>

<h2 id="runs">Runs</h2>
<table class="t"><tr><th>Run</th><th>Seeds</th><th>Description</th></tr>{run_rows}</table>
<p class="sub">Colour = family (blue ActSim, grey real); marker = training size
(○ 1k, □ 10k, △ 100k, ◇ other).</p>

<h2 id="agg">Reference curves: aggregated</h2>
<p>Small grey dots: the 20 resamples at each n. Large black dots: their mean. Line: fitted curve. Dashed: fitted floor;
dotted: measured draw-vs-draw floor. Small coloured markers: individual seeds placed at their own n_eq; large
markers: the seed-averaged run. Open markers sit beyond the 100–100k grid.</p>
{agg}
<div class="note"><b>How it is calculated.</b> For each n on the grid (100 … 100k) we draw n person-days at random from TRAIN, give each of the 10,000
TEST persons the schedule of an attribute-matched person from that draw, and compute the EMD between this synthetic
TEST and the real TEST, per domain and part. This is repeated 20 times per n (grey dots). The aggregated value is
the mean of the five domain EMDs within each resample. The curve <i>floor + a·n<sup>−b</sup></i> is fitted to
the 7 means (relative least squares). A model's EMD is computed the same way (its 10,000 schedules against TEST) and
plotted at the n where the fitted curve reaches that EMD: its n_eq. The three panels use different EMDs: whole =
all categories; common / rare = only the common / rare categories, each rescaled to sum to 1, so each panel has its
own reference curve.</div>
<div class="note mean"><b>What it means.</b> Further right = more real data. A model's x-position is its
worth: a model at 5k in the common panel matches what 5,000 real respondents achieve on common patterns. Where the
curve flattens, extra real data stops helping because TEST itself is a finite sample; markers there are "as good as
the data can show", and their n_eq is imprecise (a small change in EMD moves n_eq a lot). The horizontal spread of a
run's seeds shows how much its n_eq varies between generations of the same model.</div>

<h2 id="dom">Reference curves: per domain</h2>
{dom}
<div class="note"><b>How it is calculated.</b> As above, but one row per domain: participation (activity × number of episodes), start time and duration
(activity × hour, so neighbouring hours are cheap to confuse), trips per day, and the whole-day activity sequence
(all different sequences are equally far apart). Each domain has its own curve and floor, and a run's n_eq is read off
its domain's own curve; the aggregated row above is not the mean of these n_eq values.</div>
<div class="note mean"><b>What it means.</b> Shows which aspects of a day a model gets right. Far right in a domain =
well captured; far left = a weakness. Steep curves (participation, start time) separate runs well; flat or bumpy ones
(trips) do not, so n_eq there is unstable. The aggregate is pulled towards sequence, which has by far the largest
EMDs.</div>
<h3>Curve fits (all persons)</h3>
{html_table(fits_all[["feature", "metric", "fit_ok", "floor", "a", "b", "max_rel_error", "measured_floor"]])}
<div class="note"><b>How it is calculated.</b> One row per domain and part (all persons). floor, a and b are the fitted parameters of
<i>floor + a·n<sup>−b</sup></i> (b limited to 0.05–2, floor no higher than the lowest mean). max_rel_error is the
largest gap between the fit and the 7 means, relative to the mean. fit_ok = False means the fit failed and an
isotonic (monotone step) curve was used instead. measured_floor is the mean EMD between two independent matched draws
from all of TRAIN (20 pairs): the chance-only EMD between two real samples of TEST's size.</div>
<div class="note mean"><b>What it means.</b> A check before trusting n_eq. A small
max_rel_error (a few %) means the curve describes the reference points well. b is how fast real data improves:
0.5 is the usual sampling-error rate, larger means faster. A fitted floor above the measured floor reflects TEST's
household clustering. Rows with fit_ok = False use a coarser step curve, so their n_eq is less precise.</div>

<h2 id="evals">Model evaluations</h2>
<h3>The four measures (aggregated, all persons)</h3>
{four_measures_table(t1, runs)}
<p class="sub">95% CIs in grey.</p>
{fst}
<div class="note"><b>How it is calculated.</b> All values are for the aggregated measure (mean over the five domains), all TEST persons, seeds pooled by
averaging each EMD over a run's seeds. <b>(i) Bias</b>: per domain, the share of the run's mass that falls in the
common categories minus TEST's share, averaged over domains, minus the same quantity for real samples (mean at
n = 100k), in percentage points; the grey band is the 2.5–97.5% range of real samples, centred the same way.
<b>n_eq</b>: the run's EMD for each part converted through that part's fitted reference curve (previous section);
values outside 100–100k are reported as &lt;100 / &gt;100k. <b>CIs</b>: 1,000 bootstrap resamples of the run's schedules
(drawn by TEST person, with TEST's real distribution held fixed; the same resamples are used for every run, so runs can
be compared pairwise); each resample's EMD is shifted so the resamples average to the
point estimate (resampling duplicates persons and otherwise inflates EMD), then converted to n_eq; bars are the
2.5–97.5% range.</div>
<div class="note mean"><b>What it means.</b> <b>Bias.</b> Negative = the model puts too little mass on the
common patterns and too much on rare ones: its days are too varied or unusual compared with real days. Positive =
the opposite: its days are too typical, collapsing onto the stereotypical patterns (e.g. home–work–home), a common
failure of generative models. −1 pp means, averaged over domains, 1% of all mass has moved from common to rare
categories. Inside the grey band = indistinguishable from a real sample. {bias_note}
<b>n_eq.</b> What the model is worth in real respondents, for the whole distribution and for each part. Compare it
with the model's training size: n_eq &lt; n means the model captures less than simply reusing its training data
would; n_eq &gt; n means it generalises beyond it. Overlapping bars = no clear difference between runs. Bars reaching
the dashed line cannot be told apart from unlimited real data.</div>
<h3>Raw EMD</h3>
<p>The accuracy measures before conversion to n_eq. Compare a run with the real-respondent lines in the same
panel; raw EMD is not comparable between common and rare (see the note under the raw tables). Per-domain plots and tables are in the "Raw EMD, before conversion to n_eq" section below.</p>
{raw_agg}
<div class="note"><b>How it is calculated.</b> Each run's EMD to TEST, computed directly from its 10,000
schedules (no reference curve involved). Small markers: individual seeds; large markers: the run's value (EMD averaged
over seeds). Vertical lines: mean EMD of 20 matched draws from 1k, 10k and 100k real respondents (the reference curve's
points); shaded: below the curve's fitted floor (what chance alone leaves with unlimited real data). Whole uses all
categories; common / rare use only that part's categories, rescaled to sum to 1. The aggregated panel is the mean
over the five domains. Axes differ between panels: compare a run with the reference lines in the same panel, not
across panels.</div>
<div class="note mean"><b>What it means.</b> Left of a reference line = better than that many real
respondents on that part. The gap to the shaded area is the room left for improvement. A run's horizontal position
can only be compared with the lines in its own panel: the common and rare panels have different floors and scales.</div>
{"<h3>n_eq against training size</h3>" + trn + NOTE_TRAIN if trn else ""}

<h2 id="domains">n_eq per domain (all persons)</h2>
<h3>Whole distribution</h3>{per_domain_table(scores, runs, "all")}
<h3>Common patterns</h3>{per_domain_table(scores, runs, "head")}
<h3>Rare patterns</h3>{per_domain_table(scores, runs, "tail")}
<div class="note"><b>How it is calculated.</b> Each cell is the run's EMD in that domain and part (all persons, averaged over seeds) converted through
that domain's own reference curve for that part. "&gt;100k" means the EMD is at or below the fitted floor (as good as
unlimited real data, within noise); "&lt;100" means worse than 100 real respondents.</div>
<div class="note mean"><b>What it means.</b> Read across a row to find a model's strong and weak
domains; read down a column to compare models. "&gt;100k" means indistinguishable from unlimited real data in that
domain at this TEST size, not perfect. Common n_eq well below rare n_eq means the model's errors are in the typical
days, which real data pins down quickly, while on rare days small real samples are themselves poor.</div>

<h3>Raw EMD, before conversion to n_eq</h3>
<p>Lower is better. These are the EMDs the n_eq values above are computed from, next to what real respondents
achieve. Rare EMD is several times larger than common EMD for every source, but most of that gap is the floor:
even unlimited real data leaves rare EMD about 7× common EMD (bottom row), because TEST's own rare part is a thin,
noisy sample. So raw EMD does not show that rare patterns are 5–7× harder; compare each run with the real-respondent
rows in the same column instead. Per domain, duration is the exception, where real samples score slightly lower on
the rare part. Rare n_eq can exceed common n_eq because the rare reference curve falls slowly (small real samples
miss most rare patterns) while the common curve reaches its floor by a few thousand respondents.</p>
{raw_dom}
<p class="sub">Same as the raw EMD plot above, one row per domain.</p>
{raw_emd_tables(t_all, ref, curves, runs)}
<div class="note"><b>How it is calculated.</b> EMD between the run's 10,000 schedules and TEST's, per domain and part, averaged over seeds; the
aggregated table is the mean over the five domains. Common and rare EMDs use only that part's categories, rescaled to
sum to 1, so they measure the shape within each part, not how much mass falls in it (that is bias). Reference rows
are the mean of the 20 resamples at that n; the fitted floor is the curve's asymptote.</div>
<div class="note mean"><b>What it means.</b> The real-respondent rows are the
yardstick and the floor row is the best achievable. A model between the 1k and 10k rows is worth between 1k and 10k
respondents on that part. For real data, rare ÷ common rises towards the floor's value as n grows; a model with a
lower value is relatively weaker on common patterns than on rare ones.</div>

<h2 id="groups">By person group</h2>
<p>n_eq read off each group's own reference curve (TEST persons in the group only).</p>
{grp}
<div class="note"><b>How it is calculated.</b> For each person group with at least {C.MIN_GROUP} TEST persons (age bands, employment, households with
children, …), the run's schedules for the group's TEST persons are compared with those persons' real schedules
(aggregated EMD, mean of five domains). The reference curve is rebuilt from the same matched draws restricted to
the group, so each group has its own curve and floor; the common/rare split is the TEST-wide one. Group CIs use
200 bootstrap resamples. Smaller groups have
noisier curves, so differences of less than about 2× between groups should not be over-read.</div>
<div class="note mean"><b>What it means.</b> Shows whether a model serves some people worse than others. A group
well to the left of the others is poorly represented, typically small groups or groups with unusual schedules. n
counts respondents in the whole survey draw (of whom only some are in the group), so groups can be compared on the
same scale.</div>

<h2 id="beh">Behaviours and departure profiles</h2>
{beh}
<div class="note"><b>How it is calculated.</b> Left: share of schedules (all TEST persons) with {C.MANY_TRIPS} or more trips (a trip = a change of
activity), with any departure between 22:00 and 06:00, and with any escort episode; escort share = escort episodes as a
share of all trips. Right: out-of-home departures per person by clock hour, counting the start of every non-home
episode. "Real" is TEST; runs are averaged over seeds.</div>
<div class="note mean"><b>What it means.</b> Checks specific behaviours that the distribution-level EMD
averages away. A model marker far from the real diamond over- or under-produces that behaviour: too few days with
many trips suggests over-simple schedules; too many night departures suggests implausible timing. In the departure
profile, model peaks should line up with the real morning and afternoon peaks; shifted or flattened peaks mean timing
errors.</div>

<h2 id="caveats">Caveats</h2>
<ul>
<li><b>The aggregate is dominated by sequence.</b> Sequence EMDs (nominal) are ~{seq_x:.0f}× participation's at n = 100k,
so the mean-of-domains EMD and its n_eq mostly reflect sequences. Per-domain tables above; an equal-weight aggregate
across domains is an option.</li>
<li><b>Trips is not resolved at this TEST size.</b> Its reference curve rises from 10k to 100k ({tr.loc[10000]:.4f} → {tr.loc[100000]:.4f}), so the
fitted floor sits too high and several runs land below it (n_eq &gt;100k). Treat trips n_eq as unreliable.</li>
<li><b>Rare n_eq above common n_eq</b> for ActSim reflects that small real samples are sparse in rare categories while a model
is smooth; the fitted curve makes this a measured effect, not a flat-curve artefact. Raw rare EMD is still larger
than common EMD, mostly because of the larger rare floor.</li>
<li><b>Bootstrap CIs are bias-corrected</b>: resampling TEST adds duplicate persons and inflates every draw's EMD; draws
are shifted so their mean equals the point estimate before conversion to n_eq.</li>
<li>{b1_note}: {b1_neq}.
composhed zero-length episodes (~10–12% at defaults) are scored as produced.</li>
<li>{orc_note}</li>
</ul>
</main></body></html>"""
    out = C.OUT_DIR / "summary.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    typer.run(main)
