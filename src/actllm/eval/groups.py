"""Person groups (who) and behaviours (what), EXPERIMENTS.md §7.4–7.5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from actllm import config as C


def person_groups(attrs: pd.DataFrame, min_size: int = C.MIN_GROUP) -> dict[str, np.ndarray]:
    """Group name -> row indices into ``attrs``. Groups under ``min_size`` are dropped."""
    adult = attrs.age_years >= 16
    g = {
        "all": np.ones(len(attrs), bool),
        "hh_child_u5": attrs.hh_child_u5 == "yes",
        "hh_child_u16": attrs.hh_type.str.contains("with children"),
        "adult_in_hh_child_u5": (attrs.hh_child_u5 == "yes") & adult,
        "single_adult_with_children": (attrs.hh_type == "single adult, with children") & adult,
    }
    for band in sorted(attrs.age_band.unique(), key=lambda b: int(b.rstrip("+").split("-")[0])):
        g[f"age:{band}"] = attrs.age_band == band
    for e in sorted(attrs.employment.unique()):
        g[f"employment:{e}"] = attrs.employment == e
    return {k: np.flatnonzero(np.asarray(v)) for k, v in g.items() if np.asarray(v).sum() >= min_size}


def _clock(minutes: pd.Series) -> pd.Series:
    return (minutes + C.DAY_START) % C.DAY_LEN


def behaviours(sched: pd.DataFrame, pids: np.ndarray) -> pd.DataFrame:
    """Per person: many trips, any night departure, any escort trip."""
    s = sched[sched.pid.isin(pids)]
    g = s.groupby("pid")
    trips = g.size() - 1
    dep = s[s.seq > 0]  # departures = starts of every episode after the first
    clock = _clock(dep.start)
    night = (clock >= C.NIGHT_START) | (clock < C.NIGHT_END)
    out = pd.DataFrame(index=pd.Index(pids, name="pid"))
    out["many_trips"] = trips.reindex(pids).fillna(0) >= C.MANY_TRIPS
    out["night_departure"] = out.index.isin(dep.pid[night.values])
    out["escort"] = out.index.isin(s.pid[s.act == "escort"])
    return out


def departure_profile(sched: pd.DataFrame, pids: np.ndarray) -> np.ndarray:
    """Out-of-home departures per person by clock hour (length 24). A trip leaving home starts a
    non-home episode, so departures are starts of non-home episodes."""
    s = sched[sched.pid.isin(pids) & (sched.act != "home")]
    hours = (_clock(s.start) // 60).astype(int)
    return np.bincount(hours, minlength=24) / max(len(pids), 1)


def escort_share(sched: pd.DataFrame, pids: np.ndarray) -> float:
    """Share of trips (episodes after the first) that are to escort."""
    s = sched[sched.pid.isin(pids) & (sched.seq > 0)]
    return float((s.act == "escort").mean()) if len(s) else float("nan")
