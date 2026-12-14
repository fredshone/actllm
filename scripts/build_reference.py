"""Reference curves R(n) overall and by person group (EXPERIMENTS.md §3.4, §10 step 3)."""

import json

import numpy as np
import pandas as pd
import typer

from actllm import config as C
from actllm.eval.context import EvalContext
from actllm.eval.neq import Curves, monotone_grid
from actllm.eval.reference import noise_floor, reference_curves, summarise, summarise_floor


def main(reps: int = C.REF_REPS, n_jobs: int = -1, seed: int = 0, fits_only: bool = False) -> None:
    if fits_only:
        report_fits(pd.read_parquet(C.REF_DIR / "summary.parquet"), pd.read_parquet(C.REF_DIR / "floor.parquet"))
        return
    ctx = EvalContext.load()
    tra, _ = ctx.train
    tea, _ = ctx.test
    train_pop, test_pop, ht = ctx.train_pop, ctx.test_pop, ctx.headtail
    groups = ctx.groups
    print(f"{len(groups)} groups: {', '.join(f'{k} ({len(v)})' for k, v in groups.items())}")
    curves = reference_curves(tra, train_pop, tea, test_pop, ht, groups, reps=reps, seed=seed, n_jobs=n_jobs)
    C.REF_DIR.mkdir(parents=True, exist_ok=True)
    curves.to_parquet(C.REF_DIR / "curves.parquet", index=False)
    summary = summarise(curves)
    summary.to_parquet(C.REF_DIR / "summary.parquet", index=False)
    floor = noise_floor(tra, train_pop, tea, ht, groups, seed=seed, n_jobs=n_jobs)
    floor.to_parquet(C.REF_DIR / "floor_draws.parquet", index=False)
    fl = summarise_floor(floor)
    fl.to_parquet(C.REF_DIR / "floor.parquet", index=False)

    report_fits(summary, fl)

    # §7.3 step 7: monotonicity check.
    report = {}
    for (g, f), d in summary.groupby(["group", "feature"]):
        d = d.sort_values("n")
        for m in ["emd_all", "emd_head", "emd_tail"]:
            _, _, dropped = monotone_grid(d.n.to_numpy(float), d[f"{m}_mean"].to_numpy())
            if dropped:
                report[f"{g}|{f}|{m}"] = dropped
    (C.REF_DIR / "monotonicity.json").write_text(json.dumps(report, indent=1))
    print(f"non-monotone (n pooled by isotonic fit): {len(report)} curves")
    print(summary[(summary.group == "all") & (summary.feature == "mean")].round(4).to_string(index=False))


def report_fits(summary: pd.DataFrame, fl: pd.DataFrame) -> None:
    # Fitted curves floor + a n^-b: parameters, fit error, and the measured (draw-vs-draw) floor.
    cv = Curves(summary, fl)
    fits = []
    for (g, f), d in summary.groupby(["group", "feature"]):
        d = d.sort_values("n")
        for m in ["emd_all", "emd_head", "emd_tail"]:
            r = cv.fit(g, f, m)
            pred = [cv.at(n, g, f, m) for n in d.n]
            y = d[f"{m}_mean"].to_numpy()
            rel = float(np.max(np.abs(y - pred) / np.where(y > 0, y, np.nan), initial=0, where=y > 0))
            fits.append({"group": g, "feature": f, "metric": m, "fit_ok": r is not None,
                         "floor": r[0] if r else None, "a": r[1] if r else None, "b": r[2] if r else None,
                         "max_rel_error": rel, "measured_floor": cv.measured_floor(g, f, m)})
    fits = pd.DataFrame(fits)
    fits.to_csv(C.REF_DIR / "fits.csv", index=False)
    print(f"curve fits failed (isotonic fallback): {(~fits.fit_ok).sum()} of {len(fits)}; "
          f"max relative error median {fits.max_rel_error.median():.3f}, worst {fits.max_rel_error.max():.3f}")
    print(fits[(fits.group == "all")].round(4).to_string(index=False))


if __name__ == "__main__":
    typer.run(main)
