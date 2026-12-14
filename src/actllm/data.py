"""Load NTS person-days, derive conditioning attributes, shift to a 04:00 day, and split.

The unit is the person-day (``pid``); each diary day is treated as a person.
Splits are drawn by household (``hid``) so no household is in two splits.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from actllm import config as C

AGE_BANDS = [(0, 4), (5, 10), (11, 15), (16, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 74), (75, 200)]
EMPLOYMENT = {
    ("employed", "ft"): "full-time",
    ("employed", "pt"): "part-time",
    ("retired", "void"): "retired",
    ("student", "void"): "student",
    ("unemployed", "void"): "unemployed",
    ("void", "void"): "not in work or education",
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def age_band(age: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=age.index, dtype=object)
    for lo, hi in AGE_BANDS:
        out[(age >= lo) & (age <= hi)] = f"{lo}+" if hi >= 200 else f"{lo}-{hi}"
    return out


def _income_rank(bins: pd.Series) -> pd.Series:
    levels = sorted((b for b in bins.unique() if b != "unknown"), key=lambda b: float(b.split("-")[0]))
    rank = {b: str(i + 1) for i, b in enumerate(levels)}
    rank["unknown"] = "unknown"
    return bins.map(rank)


def derive_attributes(binned: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Conditioning attributes (config.ATTRIBUTES) for each person-day."""
    df = binned.merge(raw[["pid", "age"]].rename(columns={"age": "age_years"}), on="pid", how="left")
    hh = df.groupby("hid").agg(min_age=("age_years", "min"), n_children=("hh_children", "max"),
                               n_adults=("hh_adults", "max"))
    hh["u16"] = (hh.n_children > 0) | (hh.min_age < 16)
    hh["u5"] = hh.min_age < 5
    df = df.join(hh[["u16", "u5", "n_adults"]], on="hid")

    out = pd.DataFrame({"pid": df.pid.values, "hid": df.hid.values, "year": df.year.values})
    out["age_years"] = df.age_years.values
    out["age_band"] = age_band(df.age_years).values
    out["sex"] = df.sex.values
    emp = [EMPLOYMENT.get((e, t), "unknown") for e, t in zip(df.employment, df.employed_type)]
    out["employment"] = emp
    out["income_band"] = _income_rank(df.hh_income).values
    adults = np.where(df.n_adults <= 1, "single adult", "two or more adults")
    kids = np.where(df.u16, "with children", "no children")
    out["hh_type"] = [f"{a}, {k}" for a, k in zip(adults, kids)]
    out["hh_child_u5"] = np.where(df.u5, "yes", "no")
    out["car_access"] = np.select([df.vehicles > 0, df.vehicles == 0], ["yes", "no"], "unknown")
    out["day"] = df.day.values
    out["day_type"] = np.where(df.day.isin(WEEKDAYS), "weekday", df.day)
    out["area"] = df.hh_zone.values
    return out


def shift_schedules(s: pd.DataFrame, offset: int = C.DAY_START) -> pd.DataFrame:
    """Re-base midnight-to-midnight schedules (pid, act, start, end) to a day starting at ``offset``.

    The 00:00-offset part of the diary day is moved to the end of the day. Episodes
    that meet at the old midnight seam with the same activity are merged.
    """
    s = s[["pid", "act", "start", "end"]].copy()
    cross = (s.start < offset) & (s.end > offset)
    early = s[cross].copy()
    early["end"] = offset
    late = s[cross].copy()
    late["start"] = offset
    s = pd.concat([s[~cross], early, late], ignore_index=True)
    wrap = s.start < offset
    seam = C.DAY_LEN - offset
    s["start"] = np.where(wrap, s.start + seam, s.start - offset)
    s["end"] = np.where(wrap, s.end + seam, s.end - offset)
    s = s.sort_values(["pid", "start"], kind="stable").reset_index(drop=True)
    prev_act = s.act.shift()
    same = (s.pid == s.pid.shift()) & (s.act == prev_act) & (s.start == seam)
    block = (~same).cumsum()
    s = s.groupby(block, sort=False).agg(pid=("pid", "first"), act=("act", "first"), start=("start", "min"),
                                         end=("end", "max")).reset_index(drop=True)
    s["seq"] = s.groupby("pid").cumcount().astype(np.int16)
    return s[["pid", "seq", "act", "start", "end"]]


def home_anchored(s: pd.DataFrame) -> pd.Series:
    """Per pid: True if the (shifted) day starts and ends at home."""
    g = s.sort_values(["pid", "seq"]).groupby("pid").act
    return (g.first() == "home") & (g.last() == "home")


def load_nts(years: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (attributes, shifted schedules, raw binned attributes, raw midnight schedules)."""
    years = years or C.YEARS_PREFERENCE
    binned = pd.read_parquet(C.NTS_DIR / "binned_attributes.parquet")
    binned = binned[binned.year.isin(years)].reset_index(drop=True)
    raw = pd.read_parquet(C.NTS_DIR / "attributes.parquet", columns=["pid", "age"])
    raw = raw[raw.pid.isin(binned.pid)]
    sched = pd.read_parquet(C.NTS_DIR / "activity_schedules.parquet", columns=["pid", "seq", "act", "start", "end"])
    sched = sched[sched.pid.isin(binned.pid)].reset_index(drop=True)
    return derive_attributes(binned, raw), shift_schedules(sched), binned, sched


def choose_years(binned_years: pd.Series, needed: int, slack: float = 1.05) -> list[int]:
    """Most recent years first, until the pool holds ``needed * slack`` person-days."""
    counts = binned_years.value_counts()
    chosen, total = [], 0
    for y in C.YEARS_PREFERENCE:
        if y in counts:
            chosen.append(y)
            total += counts[y]
        if total >= needed * slack:
            break
    return chosen


def _take_households(hids: np.ndarray, persons_per_hid: pd.Series, n: int) -> tuple[list, np.ndarray]:
    """Take households in order until they hold >= n persons. Returns (hids taken, remaining hids)."""
    cum = persons_per_hid.loc[hids].cumsum().values
    k = int(np.searchsorted(cum, n) + 1)
    return list(hids[:k]), hids[k:]


def make_splits(attrs: pd.DataFrame, seed: int = C.SPLIT_SEED) -> pd.DataFrame:
    """Household-grouped TEST / VAL / TRAIN with nested TRAIN_n flags."""
    rng = np.random.default_rng(seed)
    per_hid = attrs.groupby("hid").size()
    hids = rng.permutation(per_hid.index.values)
    split = pd.Series("unused", index=attrs.pid.values, dtype=object)
    by_hid = attrs.groupby("hid").pid.apply(list)
    for name, n in [("test", C.N_TEST), ("val", C.N_VAL), ("train", C.N_TRAIN)]:
        taken, hids = _take_households(hids, per_hid, n)
        pids = np.concatenate([by_hid[h] for h in taken])[:n]  # trim the last household
        split[pids] = name
    out = pd.DataFrame({"pid": attrs.pid.values, "split": split.loc[attrs.pid.values].values})
    train = out.pid[out.split == "train"].values
    order = rng.permutation(train)
    for n in C.TRAIN_SIZES:
        out[f"in_train_{n // 1000}k"] = out.pid.isin(order[:n])
    return out


def prepare(out_dir=C.DATA_DIR) -> dict:
    """Build data/processed: attributes, schedules, splits and a report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    years_all = pd.read_parquet(C.NTS_DIR / "binned_attributes.parquet", columns=["year"]).year
    needed = C.N_TRAIN + C.N_VAL + C.N_TEST
    years = choose_years(years_all, needed)
    attrs, sched, binned, raw_sched = load_nts(years)
    n0 = len(attrs)
    anchored = home_anchored(sched)
    keep = anchored[anchored].index
    attrs = attrs[attrs.pid.isin(keep)].reset_index(drop=True)
    sched = sched[sched.pid.isin(keep)].reset_index(drop=True)
    splits = make_splits(attrs)
    attrs.to_parquet(out_dir / "attributes.parquet", index=False)
    sched.to_parquet(out_dir / "schedules.parquet", index=False)
    splits.to_parquet(out_dir / "splits.parquet", index=False)
    # Unshifted copies in the foundata format, for the composhed baseline.
    used = splits.pid[splits.split != "unused"]
    binned[binned.pid.isin(used)].to_parquet(out_dir / "nts_binned_attributes.parquet", index=False)
    raw_sched[raw_sched.pid.isin(used)].to_parquet(out_dir / "nts_activity_schedules.parquet", index=False)
    report = {
        "years": years,
        "person_days_in_years": n0,
        "dropped_not_home_anchored_at_0400": int(n0 - len(attrs)),
        "split_counts": splits.split.value_counts().to_dict(),
        "train_n_counts": {c: int(splits[c].sum()) for c in splits.columns if c.startswith("in_train")},
        "households_by_split": attrs.merge(splits, on="pid").groupby("split").hid.nunique().to_dict(),
    }
    (out_dir / "data_report.json").write_text(json.dumps(report, indent=2, default=int))
    return report


# --- loaders used everywhere else ------------------------------------------------

def load_processed(data_dir=C.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attrs = pd.read_parquet(data_dir / "attributes.parquet")
    sched = pd.read_parquet(data_dir / "schedules.parquet")
    splits = pd.read_parquet(data_dir / "splits.parquet")
    return attrs, sched, splits


def subset(attrs: pd.DataFrame, sched: pd.DataFrame, splits: pd.DataFrame, split: str,
           train_n: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if train_n is not None:
        pids = splits.pid[splits[f"in_train_{train_n // 1000}k"]]
    else:
        pids = splits.pid[splits.split == split]
    a = attrs[attrs.pid.isin(pids)].reset_index(drop=True)
    return a, sched[sched.pid.isin(pids)].reset_index(drop=True)
