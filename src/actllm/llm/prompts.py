"""Prompts for S1 zero-shot, S2 few-shot and S3 batch (EXPERIMENTS.md §4).

S4 (fine-tuned) uses the S1 prompt at inference and for its training examples.
"""

from __future__ import annotations

import pandas as pd

from actllm import config as C
from actllm.llm.format import to_clock

T0, T1 = to_clock(0), to_clock(C.DAY_LEN)  # "00:00", "24:00"
DAY_SPAN = "midnight to midnight" if C.DAY_START == 0 else f"{T0} to {T0} the next morning"

SYSTEM = (
    "You generate realistic one-day activity schedules for residents of Great Britain, as they would be "
    "recorded in the National Travel Survey travel diary. Respond with JSON only."
)

TASK = f"""\
A schedule lists what a person is doing over one day, from {DAY_SPAN}, as a sequence of \
activity episodes. Travel between activities is not recorded.

Activities (use these exact names):
- home: at home
- work: at the workplace or working elsewhere
- education: at school, college or university
- shop: shopping, including food and personal business
- escort: dropping off, picking up or accompanying someone else (e.g. children to school)
- leisure: sport, entertainment, eating out, holidays, day trips
- visit: visiting friends or relatives
- other: anything else, e.g. medical appointments

Rules:
- The first episode starts at "{T0}" and the last ends at "{T1}".
- Each episode starts when the previous one ends.
- The day starts and ends at home.
- Times are 24-hour "HH:MM", rounded to 5 minutes.
- Many people stay at home all day; then the schedule is a single home episode."""

FORMAT_ONE = f"""\
Respond with JSON in this form:
{{"episodes": [{{"act": "home", "start": "{T0}", "end": "08:15"}}, {{"act": "work", "start": "08:15", \
"end": "17:30"}}, {{"act": "home", "start": "17:30", "end": "{T1}"}}]}}"""

FORMAT_BATCH = f"""\
Respond with JSON in this form, with exactly {{n}} schedules:
{{{{"schedules": [{{{{"episodes": [{{{{"act": "home", "start": "{T0}", "end": "{T1}"}}}}]}}}}, {{{{"episodes": [...]}}}}, ...]}}}}"""


def _hh(row) -> str:
    s = row["hh_type"]
    if "with children" in s and row["hh_child_u5"] == "yes":
        s += " (youngest under 5)"
    return s


def header(row) -> str:
    """One-line attribute header (EXPERIMENTS.md §4)."""
    inc = row["income_band"]
    income = f"income band {inc} of 5" if inc != "unknown" else "income unknown"
    return (f"Person: age {row['age_band']}; gender {row['sex']}; employment {row['employment']}; "
            f"{income}; household {_hh(row)}; car access {row['car_access']}; "
            f"day {row['day'].capitalize()}; area {row['area']}.")


def s1(row) -> list[dict]:
    user = f"{TASK}\n\n{FORMAT_ONE}\n\nGenerate one schedule for this person.\n{header(row)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def s2(row, examples: list[tuple[pd.Series, str]]) -> list[dict]:
    """``examples`` are (attribute row, schedule JSON) pairs from TRAIN."""
    ex = "\n\n".join(f"{header(a)}\n{j}" for a, j in examples)
    user = (f"{TASK}\n\n{FORMAT_ONE}\n\nHere are real schedules from the survey for similar people:\n\n{ex}\n\n"
            f"Generate one schedule for this person.\n{header(row)}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def s3(row, n: int) -> list[dict]:
    user = (f"{TASK}\n\n{FORMAT_BATCH.format(n=n)}\n\nGenerate {n} schedules for different people who all match "
            f"this profile. Together they should reflect the real variety of days that such people have, "
            f"in realistic proportions.\n{header(row)}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def profile_key(attrs: pd.DataFrame) -> pd.Series:
    """S3 profiles: persons with identical prompt attributes share a profile."""
    return attrs[C.ATTRIBUTES].astype(str).agg("|".join, axis=1)
