"""Schedule <-> JSON text, and validity checks with failure reasons (EXPERIMENTS.md §6.1, §6.3).

JSON times are clock times "HH:MM". The day runs from DAY_START to DAY_START next day (00:00 -> 24:00
by default, where the final end is written "24:00"; "00:00" is also accepted there).
"""

from __future__ import annotations

import json
import re

import pandas as pd

from actllm import config as C

TIME_RE = re.compile(r"^(([01]\d|2[0-3]):[0-5]\d|24:00)$")


def to_clock(m: int) -> str:
    if C.DAY_START == 0 and int(m) == C.DAY_LEN:
        return "24:00"
    c = (int(m) + C.DAY_START) % C.DAY_LEN
    return f"{c // 60:02d}:{c % 60:02d}"


def from_clock(t: str) -> int:
    h, m = map(int, t.split(":"))
    if h * 60 + m == C.DAY_LEN:
        return C.DAY_LEN if C.DAY_START == 0 else -1
    return (h * 60 + m - C.DAY_START) % C.DAY_LEN


def episodes_to_json(episodes: list[tuple[str, int, int]]) -> str:
    return json.dumps({"episodes": [{"act": a, "start": to_clock(s), "end": to_clock(e)} for a, s, e in episodes]},
                      separators=(",", ":"))


def round_episodes(eps: list[tuple[str, int, int]], step: int = C.TIME_ROUND) -> list[tuple[str, int, int]]:
    """Round boundaries to ``step`` minutes; drop episodes that vanish and merge repeats this creates."""
    out: list[tuple[str, int, int]] = []
    for a, s, e in eps:
        s, e = round_time(s, step), round_time(e, step)
        if e <= s:
            continue
        if out and out[-1][2] != s:
            s = out[-1][2]
        if out and out[-1][0] == a:
            out[-1] = (a, out[-1][1], e)
        else:
            out.append((a, s, e))
    return out


def schedule_frame_to_json(sched: pd.DataFrame, rounded: bool = True) -> dict:
    """pid -> JSON string, from a schedule table (boundaries rounded to 5 minutes by default)."""
    out = {}
    for pid, g in sched.sort_values(["pid", "seq"]).groupby("pid", sort=False):
        eps = list(zip(g.act, g.start, g.end))
        out[pid] = episodes_to_json(round_episodes(eps) if rounded else eps)
    return out


def round_time(m: int, step: int = C.TIME_ROUND) -> int:
    return int(round(m / step) * step)


def json_schema(batch: int | None = None) -> dict:
    """JSON schema for guided decoding. ``batch`` wraps it in {"schedules": [...]} of that length."""
    time = {"type": "string", "pattern": r"^(([01][0-9]|2[0-3]):[0-5][05]|24:00)$"}
    episode = {"type": "object", "properties": {"act": {"type": "string", "enum": C.ACTS}, "start": time,
                                                 "end": time},
               "required": ["act", "start", "end"], "additionalProperties": False}
    one = {"type": "object", "properties": {"episodes": {"type": "array", "items": episode, "minItems": 1,
                                                         "maxItems": 30}},
           "required": ["episodes"], "additionalProperties": False}
    if batch is None:
        return one
    return {"type": "object", "properties": {"schedules": {"type": "array", "items": one, "minItems": batch,
                                                           "maxItems": batch}},
            "required": ["schedules"], "additionalProperties": False}


def _extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            return json.loads(text[i:j + 1])
        raise


def validate_episodes(eps) -> tuple[list[tuple[str, int, int]] | None, str]:
    """Check one schedule's episode list. Returns (episodes in minutes from DAY_START, reason)."""
    if not isinstance(eps, list) or not eps:
        return None, "empty"
    out = []
    for i, e in enumerate(eps):
        if not isinstance(e, dict) or not {"act", "start", "end"} <= set(e):
            return None, "bad_episode"
        if e["act"] not in C.ACTS:
            return None, "bad_activity"
        if not (isinstance(e["start"], str) and TIME_RE.match(e["start"]) and isinstance(e["end"], str)
                and TIME_RE.match(e["end"])):
            return None, "bad_time"
        s, t = from_clock(e["start"]), from_clock(e["end"])
        if i == len(eps) - 1 and t == 0:
            t = C.DAY_LEN
        out.append((e["act"], s, t))
    if out[0][1] != 0:
        return None, "not_day_start"
    for i in range(1, len(out)):
        if out[i][1] != out[i - 1][2]:
            return None, "not_contiguous"
    if any(t <= s for _, s, t in out):
        return None, "non_positive_duration"
    if out[-1][2] != C.DAY_LEN:
        return None, "not_day_end"
    if out[0][0] != "home":
        return None, "not_home_start"
    if out[-1][0] != "home":
        return None, "not_home_end"
    return out, "ok"


def parse_one(text: str) -> tuple[list[tuple[str, int, int]] | None, str]:
    try:
        obj = _extract_json(text)
    except (json.JSONDecodeError, ValueError):
        return None, "parse_error"
    if not isinstance(obj, dict) or "episodes" not in obj:
        return None, "parse_error"
    return validate_episodes(obj["episodes"])


def _salvage_schedules(text: str) -> list:
    """Complete ``{"episodes": ...}`` objects from a batch response cut off by the token limit."""
    dec, items = json.JSONDecoder(), []
    for m in re.finditer(r'\{\s*"episodes"', text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        items.append(obj)
    return items


def parse_batch(text: str) -> tuple[list[list[tuple[str, int, int]]], list[str]]:
    """S3 output: all valid schedules, and the reason for each schedule (or one parse_error)."""
    try:
        obj = _extract_json(text)
        items = obj["schedules"] if isinstance(obj, dict) else obj
        if not isinstance(items, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        items = _salvage_schedules(text)
        if not items:
            return [], ["parse_error"]
        items = items + [None]  # the cut-off schedule counts as one failure
    valid, reasons = [], []
    for it in items:
        if it is None:
            reasons.append("truncated")
            continue
        eps, why = validate_episodes(it.get("episodes") if isinstance(it, dict) else None)
        reasons.append(why)
        if eps is not None:
            valid.append(eps)
    return valid, reasons


def episodes_frame(per_pid: dict) -> pd.DataFrame:
    """pid -> episodes  ==>  schedule table (pid, seq, act, start, end)."""
    rows = [(pid, i, a, s, e) for pid, eps in per_pid.items() for i, (a, s, e) in enumerate(eps)]
    return pd.DataFrame(rows, columns=["pid", "seq", "act", "start", "end"])
