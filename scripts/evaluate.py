"""Evaluate every run in outputs/runs against TEST (EXPERIMENTS.md §7) and write outputs/eval/.

    uv run python scripts/evaluate.py            # all runs
    uv run python scripts/evaluate.py --runs B1-100k,Q-S1

Outputs
- table1.csv           the four measures (group "all", mean feature): bias (common_delta), and for all /
                       head (common) / tail (rare) the excess EMD over the noise floor, its ratio to
                       1k real persons, and n_eq off the fitted reference curve, each with 95% CIs
- scores.csv           every run × group × feature: EMDs, tail mass ratio, off-support, n_eq
- contrasts.csv        C-a, C-b, C-c (§7.7)
- behaviours.csv       behaviour shares real vs generated, overall and by group (§7.4)
- profiles.csv         hourly departure profiles (§7.5)
- rejections.csv, novelty.csv, cost.csv (§7.6)
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import typer
from joblib import Parallel, delayed

from actllm import config as C
from actllm.eval.context import EvalContext
from actllm.eval.groups import behaviours, departure_profile, escort_share
from actllm.eval.neq import add_neq, boot_weights, clip_neq, paired_contrast, pool_seeds, run_scores
from actllm.llm.format import schedule_frame_to_json

LLM_PREFIXES = ("Q-", "C-")


def discover(runs: str | None) -> dict[str, list]:
    found = {}
    for d in sorted(C.RUNS_DIR.glob("*/seed*/schedules.parquet")):
        found.setdefault(d.parent.parent.name, []).append(d.parent)
    if runs:
        keep = set(runs.split(","))
        found = {k: v for k, v in found.items() if k in keep}
    return found


def _score_seed(ctx, seed_dir, boot, n_boot_groups):
    sched = pd.read_parquet(seed_dir / "schedules.parquet")
    pop = ctx.population(sched)
    return run_scores(pop, ctx.test_pop, ctx.headtail, ctx.groups, boot, n_boot_groups)


def main(runs: str | None = None, n_boot: int = C.N_BOOT, n_boot_groups: int = 200, n_jobs: int = 8,
         seed: int = 0) -> None:
    ctx = EvalContext.load()
    _ = ctx.headtail  # builds vocab, test_pop
    curves = ctx.curves()
    found = discover(runs)
    print(f"runs: { {k: len(v) for k, v in found.items()} }")
    boot = boot_weights(ctx.test_pop.n, n_boot, np.random.default_rng(seed))
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Score every seed of every run (parallel), then pool seeds per run.
    jobs = [(r, d) for r, ds in found.items() for d in ds]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_score_seed)(ctx, d, boot, n_boot_groups) for _, d in jobs)
    tables, neq_draws = [], {}
    for run in found:
        idx = [i for i, (r, _) in enumerate(jobs) if r == run]
        point, draws = pool_seeds([res[i][0] for i in idx], [res[i][1] for i in idx])
        t, nd = add_neq(point, draws, curves)
        t.insert(0, "run", run)
        t.insert(1, "n_seeds", len(idx))
        tables.append(t)
        neq_draws[run] = nd
    scores = pd.concat(tables, ignore_index=True)
    scores.to_csv(C.EVAL_DIR / "scores.csv", index=False)
    t1 = scores[(scores.group == "all") & (scores.feature == "mean")]
    t1.to_csv(C.EVAL_DIR / "table1.csv", index=False)
    show = t1[["run", "n_seeds", "common_delta", "neq_all", "neq_head", "neq_tail", "ratio_all", "ratio_head",
               "ratio_tail", "excess_all", "excess_head", "excess_tail"]].copy()
    show["common_delta"] = (show.common_delta * 100).round(2)  # percentage points
    print(show.round(4).to_string(index=False))
    if curves.fallback:
        print(f"isotonic fallback used for {len(curves.fallback)} curves: {sorted(curves.fallback)[:5]} ...")

    contrasts(scores, neq_draws)
    behaviour_tables(ctx, found)
    appendix(ctx, found)


def contrasts(scores: pd.DataFrame, neq_draws: dict) -> None:
    lo, hi = min(C.REF_NS), max(C.REF_NS)
    t1 = scores[(scores.group == "all") & (scores.feature == "mean")].set_index("run")
    rows = []
    llms = [r for r in t1.index if r.startswith(LLM_PREFIXES)]
    b1 = "B1-100k" if "B1-100k" in t1.index else None
    if llms and b1:
        best = max(llms, key=lambda r: clip_neq(np.array([t1.loc[r, "neq_tail"]]), lo, hi)[0])
        a = clip_neq(neq_draws[best][("all", "emd_tail")], lo, hi)
        b = clip_neq(neq_draws[b1][("all", "emd_tail")], lo, hi)
        rows.append({"id": "C-a", "comparison": f"{best} - {b1}, tail n_eq", **paired_contrast(a, b)})
        ah = clip_neq(neq_draws[best][("all", "emd_head")], lo, hi)
        bh = clip_neq(neq_draws[b1][("all", "emd_head")], lo, hi)
        rows.append({"id": "C-b", "comparison": f"tail/head n_eq: {best} - {b1}",
                     **paired_contrast(a / ah, b / bh)})
    for r in t1.index:
        m = re.match(r"^(Q-S4|B1)-(\d+)k$", r)
        if not m:
            continue
        n = int(m.group(2)) * 1000
        for metric in ["emd_all", "emd_head", "emd_tail"]:
            d = clip_neq(neq_draws[r][("all", metric)], lo, hi)
            rows.append({"id": "C-c", "comparison": f"{r} n_eq/n - 1 ({metric.split('_')[1]})",
                         **paired_contrast(d / n, np.ones_like(d))})
    pd.DataFrame(rows).to_csv(C.EVAL_DIR / "contrasts.csv", index=False)
    if rows:
        print(pd.DataFrame(rows).round(4).to_string(index=False))


def behaviour_tables(ctx: EvalContext, found: dict) -> None:
    tea, tes = ctx.test
    groups = ctx.groups
    sources = {"real": [tes]} | {r: [pd.read_parquet(d / "schedules.parquet") for d in ds]
                                 for r, ds in found.items()}
    brows, prows = [], []
    for src, scheds in sources.items():
        for g, persons in groups.items():
            pids = tea.pid.values[persons]
            b = pd.concat([behaviours(s, pids[np.isin(pids, s.pid)]).mean() for s in scheds], axis=1).mean(axis=1)
            esc = np.nanmean([escort_share(s, pids) for s in scheds])
            brows.append({"source": src, "group": g, **b.to_dict(), "escort_trip_share": esc})
            prof = np.mean([departure_profile(s, pids[np.isin(pids, s.pid)]) for s in scheds], axis=0)
            prows += [{"source": src, "group": g, "hour": h, "departures_per_person": v}
                      for h, v in enumerate(prof)]
    pd.DataFrame(brows).to_csv(C.EVAL_DIR / "behaviours.csv", index=False)
    pd.DataFrame(prows).to_csv(C.EVAL_DIR / "profiles.csv", index=False)


def appendix(ctx: EvalContext, found: dict) -> None:
    _, trs = ctx.train
    train_json = set(schedule_frame_to_json(trs).values())
    train_by_pid = None
    rej, nov, cost = [], [], []
    for run, ds in found.items():
        for d in ds:
            sched = pd.read_parquet(d / "schedules.parquet")
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            gen_json = schedule_frame_to_json(sched)
            row = {"run": run, "seed": d.name, "novelty_vs_train": 1 - np.mean([j in train_json
                                                                               for j in gen_json.values()])}
            att_path = d / "attempts.parquet"
            if att_path.exists():
                att = pd.read_parquet(att_path)
                rr = {"run": run, "seed": d.name, "attempts": len(att), "rejection_rate": (att.reason != "ok").mean(),
                      "n_missing": meta.get("n_missing")}
                rr.update({f"reason:{k}": v / len(att) for k, v in att.reason.value_counts().items() if k != "ok"})
                rej.append(rr)
                if "examples" in att.columns:  # S2: copies of the prompt's own examples
                    if train_by_pid is None:
                        train_by_pid = schedule_frame_to_json(trs)
                    ok = att[att.reason == "ok"]
                    copies = [gen_json.get(p) in {train_by_pid[e] for e in ex}
                              for p, ex in zip(ok.unit, ok.examples)]
                    row["copy_of_prompt_example"] = float(np.mean(copies)) if copies else np.nan
            nov.append(row)
            u = meta.get("usage", {})
            secs = meta.get("wall_seconds") or (meta.get("train_seconds", 0) + meta.get("generate_seconds", 0))
            n = max(meta.get("n_persons", 0), 1)
            cost.append({"run": run, "seed": d.name, "wall_seconds": secs, "per_10k_seconds": secs / n * 1e4,
                         "requests": u.get("requests"), "prompt_tokens": u.get("prompt_tokens"),
                         "output_tokens": u.get("output_tokens"), "gpu": meta.get("gpu")})
    pd.DataFrame(rej).to_csv(C.EVAL_DIR / "rejections.csv", index=False)
    pd.DataFrame(nov).to_csv(C.EVAL_DIR / "novelty.csv", index=False)
    pd.DataFrame(cost).to_csv(C.EVAL_DIR / "cost.csv", index=False)


if __name__ == "__main__":
    typer.run(main)
