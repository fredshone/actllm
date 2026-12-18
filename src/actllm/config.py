"""Paths and frozen experiment constants (EXPERIMENTS.md v4).

Everything that defines the experiment lives here, so a change is one diff.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NTS_DIR = Path(os.environ.get("ACTLLM_NTS_DIR", "~/Projects/foundata/output/nts")).expanduser()
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
RUNS_DIR = OUT_DIR / "runs"
REF_DIR = OUT_DIR / "reference"
EVAL_DIR = OUT_DIR / "eval"
PAPER_DIR = OUT_DIR / "paper"

# --- §2 data -----------------------------------------------------------------
# Most recent years first; years are added until the pool covers all splits.
YEARS_PREFERENCE = [2024, 2023, 2022, 2021, 2019, 2018]
N_TRAIN = 100_000
N_VAL = 10_000
N_TEST = 10_000
TRAIN_SIZES = [1_000, 10_000, 100_000]
SPLIT_SEED = 0

# Day runs 00:00 -> 24:00 (the NTS diary day). Minutes are measured from DAY_START.
DAY_START = 0
DAY_LEN = 1440

ACTS = ["home", "work", "education", "shop", "escort", "leisure", "visit", "other"]
NON_HOME = ACTS[1:]

# Attributes used for conditioning (prompts, matching, baselines). Order is the
# order of the prompt header.
ATTRIBUTES = [
    "age_band",
    "sex",
    "employment",
    "income_band",
    "hh_type",
    "hh_child_u5",
    "car_access",
    "day",
    "area",
]

# Matching relaxation (R(n) and S2): drop attributes in this order until a match
# exists. The first four follow EXPERIMENTS.md §7.3; the rest is our extension.
RELAX_ORDER = [
    ["area"],
    ["income_band"],
    ["hh_type", "hh_child_u5"],
    ["sex"],
    ["car_access"],
    ["day"],  # falls back to day_type (weekday / saturday / sunday)
    ["day_type"],
    ["employment"],
    ["age_band"],
]

# --- §3.4 reference curves ---------------------------------------------------
REF_NS = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]
REF_REPS = 20

# --- §7 evaluation -----------------------------------------------------------
TIME_BIN = 60  # minutes (scoring bins for start and duration; ActivitySim default period)
FLOOR_REPS = 20  # pairs of independent matched draws for the noise floor
RATIO_N = 1000  # excess EMD is also reported relative to n real persons
HEAD_MASS = 0.5
N_BOOT = 1_000
MIN_GROUP = 300
MANY_TRIPS = 5
NIGHT_START, NIGHT_END = 22 * 60, 6 * 60  # clock minutes

# --- §6 generation -----------------------------------------------------------
MAX_ATTEMPTS = 5
TIME_ROUND = 5
