"""B1: schedule-only ActivitySim (composhed's ActivitySim-aligned variant), EXPERIMENTS.md §3.1, §8.

composhed lives in its own project and environment; this module writes its inputs
(foundata format, midnight-based), calls its CLIs, and converts the output to the
04:00 day used here.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from actllm import config as C
from actllm.data import home_anchored, shift_schedules

COMPOSHED = Path(os.environ.get("ACTLLM_COMPOSHED", "~/Projects/composhed")).expanduser()

# Options searched under the matched tuning budget (§5).
OPTION_SPACE = {
    "time_resolution": ["15", "30", "60"],
    "segmentation": [True, False],
    "consistency": ["constraint", "rescale"],
    "independent_timing": [False, True],
}


def _run(args: list[str], log: Path) -> None:
    cmd = ["uv", "run", "--project", str(COMPOSHED), *args]
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=COMPOSHED)


def write_inputs(pids, out_dir: Path, name: str, with_schedules: bool) -> tuple[Path, Path | None]:
    attrs = pd.read_parquet(C.DATA_DIR / "nts_binned_attributes.parquet")
    a = attrs[attrs.pid.isin(pids)]
    ap = out_dir / f"{name}_attributes.parquet"
    a.to_parquet(ap, index=False)
    sp = None
    if with_schedules:
        s = pd.read_parquet(C.DATA_DIR / "nts_activity_schedules.parquet")
        sp = out_dir / f"{name}_schedules.parquet"
        s[s.pid.isin(pids)].to_parquet(sp, index=False)
    return ap, sp


def train(train_pids, out_dir: Path, seed: int, options: dict) -> Path:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ap, sp = write_inputs(train_pids, out_dir, "train", True)
    args = ["composhed-train-activitysim", "--attributes", str(ap), "--schedules", str(sp),
            "--output-dir", str(out_dir), "--seed", str(seed),
            "--time-resolution", str(options.get("time_resolution", "60")),
            "--consistency", options.get("consistency", "constraint"),
            "--segmentation" if options.get("segmentation", True) else "--no-segmentation"]
    if options.get("independent_timing"):
        args.append("--independent-timing")
    _run(args, out_dir / "composhed.log")
    return out_dir / "activitysim_models.pkl"


def generate(models: Path, query_pids, out_dir: Path, seed: int) -> tuple[pd.DataFrame, dict]:
    """Generate for ``query_pids``; returns (04:00-based schedules, composhed generation report)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ap, _ = write_inputs(query_pids, out_dir, "query", False)
    sched_csv = out_dir / "composhed_schedules.csv"
    report = out_dir / "generation_report.json"
    _run(["composhed-generate-activitysim", "--attributes", str(ap), "--models", str(models),
          "--out-attributes", str(out_dir / "composhed_attributes.csv"), "--out-schedules", str(sched_csv),
          "--seed", str(seed), "--report", str(report)], out_dir / "composhed.log")
    raw = pd.read_csv(sched_csv, index_col=0)
    raw = raw.sort_values(["pid", "start"], kind="stable")
    raw["seq"] = raw.groupby("pid").cumcount()
    shifted = shift_schedules(raw)
    rep = json.loads(report.read_text()) if report.exists() else {}
    anchored = home_anchored(shifted)
    rep["not_home_anchored_at_0400"] = int((~anchored).sum())
    return shifted, rep
