"""Paper figures from outputs/reference and outputs/eval (EXPERIMENTS.md §9). Writes outputs/paper/.

Colour follows the run family (fixed order), never rank; real data is the text ink.
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from actllm import config as C

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {  # categorical slots 1..8, fixed order
    "B1": "#257de0", "Q-S1": "#f47230", "Q-S2": "#00b894", "Q-S3": "#f2a600", "Q-S4": "#ee7fac",
    "C-S": "#6a4ce2", "T-": "#008a17", "ORACLE": "#666666",
}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight"})


def colour(run: str) -> str:
    for k, c in FAMILY.items():
        if run.startswith(k):
            return c
    return INK2


def fmt_neq(x: float) -> str:
    if np.isinf(x):
        return f">{max(C.REF_NS) // 1000}k"
    if x <= 0:
        return f"<{min(C.REF_NS)}"
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


PARTS = [("all", "emd_all", "Whole distribution"), ("head", "emd_head", "Common patterns"),
         ("tail", "emd_tail", "Rare patterns")]


def fig1(summary: pd.DataFrame, fits: pd.DataFrame, t1: pd.DataFrame) -> None:
    """Excess EMD over the noise floor against n real respondents (mean feature, all persons): the
    fitted curve a n^-b, the reference resamples, and each run at its excess and n_eq."""
    s = summary[(summary.group == "all") & (summary.feature == "mean")].sort_values("n")
    f = fits[(fits.group == "all") & (fits.feature == "mean")].set_index("metric")
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), sharex=True)
    nn = np.geomspace(s.n.min(), s.n.max(), 100)
    for ax, (k, m, title) in zip(axes, PARTS):
        fl, aa, bb = f.loc[m, ["floor", "a", "b"]]
        lo = np.maximum(s[f"{m}_lo"] - fl, 1e-5)
        ax.fill_between(s.n, lo, s[f"{m}_hi"] - fl, color=INK, alpha=0.08, lw=0)
        ax.plot(s.n, s[f"{m}_mean"] - fl, "o", ms=3, color=INK, label="Real respondents, R(n)")
        ax.plot(nn, aa * nn ** -bb, color=INK, lw=1.2, label=f"Fit a·n^-{bb:.2f}")
        for _, r in t1.iterrows():
            ne, ex = r[f"neq_{k}"], r[f"excess_{k}"]
            x = np.clip(ne if np.isfinite(ne) else s.n.max(), s.n.min(), s.n.max())
            ax.plot([x], [max(ex, 1e-5)], "o", ms=6, color=colour(r.run), mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{r.run} ({fmt_neq(ne)})", (x, max(ex, 1e-5)), xytext=(5, 3),
                        textcoords="offset points", fontsize=6, color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{title} (floor {fl:.4f})", loc="left", fontsize=8.5, color=INK)
        ax.set_xlabel("Real respondents, n")
    axes[0].set_ylabel("Excess EMD over noise floor")
    axes[0].legend(loc="lower left", fontsize=6.5)
    fig.text(0.01, -0.05, "Mean across features, all persons, 1-hour time bins. Band: 2.5–97.5% of 20 resamples. "
             "Each run sits at its excess EMD, placed at its equivalent sample size.", fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.savefig(C.PAPER_DIR / "fig1_reference_curves.png")
    fig.savefig(C.PAPER_DIR / "fig1_reference_curves.pdf")
    plt.close(fig)


def fig2(t1: pd.DataFrame) -> None:
    """Fine-tuning curve: n_eq against training n for Q-S4-n and B1-n."""
    rows = []
    for _, r in t1.iterrows():
        m = re.match(r"^(Q-S4|B1)-(\d+)k$", r.run)
        if m:
            rows.append({"family": m.group(1), "n": int(m.group(2)) * 1000, **r.to_dict()})
    if not rows:
        return
    d = pd.DataFrame(rows).sort_values("n")
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, (k, _, title) in zip(axes, PARTS):
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.text(hi, hi, " n_eq = n", fontsize=6.5, color=INK2, va="center")
        for fam, g in d.groupby("family"):
            y = np.clip(g[f"neq_{k}"].replace(np.inf, hi), lo, hi)
            yl = np.clip(g[f"neq_{k}_lo"].replace(np.inf, hi), lo, hi)
            yh = np.clip(g[f"neq_{k}_hi"].replace(np.inf, hi), lo, hi)
            ax.vlines(g.n, yl, yh, color=colour(fam), lw=1.5)
            ax.plot(g.n, y, "-o", color=colour(fam), ms=6, mec="white", mew=1.5, label=fam)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("Training respondents, n")
    axes[0].set_ylabel("Equivalent sample size, n_eq")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.text(0.01, -0.04, f"Bars: 95% bootstrap CI. Values beyond the reference grid are drawn at "
             f"{lo} or {hi // 1000}k.", fontsize=6.5, color=INK2)
    fig.savefig(C.PAPER_DIR / "fig2_finetuning.png")
    fig.savefig(C.PAPER_DIR / "fig2_finetuning.pdf")
    plt.close(fig)


def fig3(scores: pd.DataFrame, beh: pd.DataFrame) -> None:
    """(a) tail n_eq by person group; (b) behaviour shares, real vs generated (all persons)."""
    s = scores[(scores.feature == "mean") & ~scores.run.str.startswith(("ORACLE", "T-"))]
    runs = list(dict.fromkeys(s.run))
    groups = [g for g in dict.fromkeys(s.group)]
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 0.22 * len(groups) + 1.2),
                               gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(groups))
    off = np.linspace(-0.3, 0.3, max(len(runs), 1))
    for j, run in enumerate(runs):
        g = s[s.run == run].set_index("group").reindex(groups)
        v = np.clip(g.neq_all.replace(np.inf, hi), lo, hi)
        a.plot(v, y + off[j], "o", ms=4, color=colour(run), label=run)
    a.set_yticks(y, groups)
    a.invert_yaxis()
    a.set_xscale("log")
    a.set_xlabel("Whole-distribution n_eq (within group)")
    a.set_title("(a) Who: value by person group", loc="left", fontsize=9, color=INK)
    a.legend(fontsize=6.5, loc="lower right")
    bb = beh[beh.group == "all"].set_index("source")
    cols = ["many_trips", "night_departure", "escort", "escort_trip_share"]
    labels = [f"≥{C.MANY_TRIPS} trips", "Night departure", "Any escort", "Escort share of trips"]
    yb = np.arange(len(cols))
    srcs = [x for x in bb.index if not x.startswith(("ORACLE", "T-"))]
    offb = np.linspace(-0.3, 0.3, max(len(srcs), 1))
    for j, src in enumerate(srcs):
        c = INK if src == "real" else colour(src)
        b.plot(bb.loc[src, cols].values * 100, yb + offb[j], "s" if src == "real" else "o", ms=4, color=c,
               label=src)
    b.set_yticks(yb, labels)
    b.invert_yaxis()
    b.set_xlabel("Share of schedules (%)")
    b.set_title("(b) What: behaviours", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(C.PAPER_DIR / "fig3_groups_behaviours.png")
    fig.savefig(C.PAPER_DIR / "fig3_groups_behaviours.pdf")
    plt.close(fig)


def fig4(prof: pd.DataFrame) -> None:
    """Hourly departure profiles: real vs each model, all persons and three groups (small multiples)."""
    panels = [g for g in ["all", "hh_child_u5", "employment:full-time", "age:75+"] if g in set(prof.group)]
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, panels):
        d = prof[prof.group == g]
        for src, x in d.groupby("source", sort=False):
            if src.startswith(("ORACLE", "T-")):
                continue
            ax.plot(x.hour, x.departures_per_person, color=INK if src == "real" else colour(src),
                    lw=2.4 if src == "real" else 1.4, label=src, zorder=3 if src == "real" else 2)
        ax.set_title(g, loc="left", fontsize=8, color=INK)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour of departure")
    axes[0].set_ylabel("Departures per person")
    axes[-1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(C.PAPER_DIR / "fig4_departures.png")
    fig.savefig(C.PAPER_DIR / "fig4_departures.pdf")
    plt.close(fig)


def _ci(t1, col, f=fmt_neq):
    return [f"{f(a)} [{f(b)}, {f(c)}]" for a, b, c in zip(t1[col], t1[f"{col}_lo"], t1[f"{col}_hi"])]


def table1(t1: pd.DataFrame) -> None:
    pp = lambda x: f"{100 * x:+.1f}"
    r2 = lambda x: f"{x:.2f}"
    out = pd.DataFrame({
        "Run": t1.run,
        "Bias: Δ common (pp) [95% CI]": _ci(t1, "common_delta", pp),
        "R(100k) Δ range (pp)": [f"{pp(a)} to {pp(b)}" for a, b in zip(t1.ref_common_delta_lo,
                                                                         t1.ref_common_delta_hi)],
        "n_eq all": _ci(t1, "neq_all"),
        "n_eq common": _ci(t1, "neq_head"),
        "n_eq rare": _ci(t1, "neq_tail"),
        "Excess ratio to 1k, all": _ci(t1, "ratio_all", r2),
        "common": _ci(t1, "ratio_head", r2),
        "rare": _ci(t1, "ratio_tail", r2),
        "Seeds": t1.n_seeds,
    })
    out.to_csv(C.PAPER_DIR / "table1.csv", index=False)
    (C.PAPER_DIR / "table1.md").write_text(out.to_markdown(index=False))


def main() -> None:
    C.PAPER_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_parquet(C.REF_DIR / "summary.parquet")
    scores = pd.read_csv(C.EVAL_DIR / "scores.csv")
    t1 = scores[(scores.group == "all") & (scores.feature == "mean")]
    fig1(summary, pd.read_csv(C.REF_DIR / "fits.csv"), t1)
    fig2(t1)
    fig3(scores, pd.read_csv(C.EVAL_DIR / "behaviours.csv"))
    fig4(pd.read_csv(C.EVAL_DIR / "profiles.csv"))
    table1(t1)
    contr = C.EVAL_DIR / "contrasts.csv"
    if contr.exists() and contr.stat().st_size > 1:
        pd.read_csv(contr).to_csv(C.PAPER_DIR / "table2_contrasts.csv", index=False)
    print(f"wrote {C.PAPER_DIR}")


if __name__ == "__main__":
    typer.run(main)
