"""Generation loops with rejection and redraw (EXPERIMENTS.md §4, §6).

One schedule per person, conditioned on that person's attributes. Invalid outputs
are redrawn up to ``config.MAX_ATTEMPTS`` times; every attempt is logged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from actllm import config as C
from actllm.llm import prompts
from actllm.llm.format import (
    episodes_frame,
    json_schema,
    parse_batch,
    parse_one,
    schedule_frame_to_json,
)
from actllm.matching import Matcher


@dataclass
class GenSettings:
    strategy: str  # s1 | s2 | s3 | s4
    seed: int = 0
    temperature: float = 1.0
    top_p: float = 1.0
    guided: bool = True
    k: int = 10  # S2 examples
    batch_n: int = 50  # S3 schedules per response
    adapter: str | None = None  # S4
    max_tokens: int = 1024
    max_attempts: int = C.MAX_ATTEMPTS


@dataclass
class GenResult:
    schedules: pd.DataFrame
    attempts: pd.DataFrame  # unit, attempt, reason
    failures: list = field(default_factory=list)  # sample of raw invalid outputs
    missing: list = field(default_factory=list)  # persons with no valid schedule


class FewShotPool:
    """TRAIN examples for S2, matched to the query person and resampled for every prompt."""

    def __init__(self, attrs: pd.DataFrame, sched: pd.DataFrame):
        self.matcher = Matcher(attrs)
        self.attrs = attrs.set_index("pid")
        self.json = schedule_frame_to_json(sched)

    def examples(self, query: pd.DataFrame, k: int, rng) -> tuple[list[list], np.ndarray, list]:
        pids, level = self.matcher.sample_k(query, k, rng)
        return [[(self.attrs.loc[p], self.json[p]) for p in row] for row in pids], level, pids


def _seeds(base: int, attempt: int, n: int) -> list[int]:
    ss = np.random.SeedSequence([base, attempt])
    return ss.generate_state(n, dtype=np.uint32).astype(int).tolist()


def generate_per_person(engine, attrs: pd.DataFrame, s: GenSettings, pool: FewShotPool | None = None,
                        keep_failures: int = 200) -> GenResult:
    """S1, S2, S4."""
    rng = np.random.default_rng([s.seed, 1])
    rows = attrs.reset_index(drop=True)
    done: dict = {}
    log, failures = [], []
    pending = np.arange(len(rows))
    schema = json_schema() if s.guided else None
    for attempt in range(1, s.max_attempts + 1):
        if not len(pending):
            break
        q = rows.iloc[pending]
        if s.strategy == "s2":
            ex, level, ex_pids = pool.examples(q, s.k, rng)
            convs = [prompts.s2(r, e) for (_, r), e in zip(q.iterrows(), ex)]
        else:
            convs = [prompts.s1(r) for _, r in q.iterrows()]
        texts = engine.chat(convs, _seeds(s.seed, attempt, len(convs)), s.temperature, s.top_p, s.max_tokens,
                            schema, s.adapter if s.strategy == "s4" else None)
        still = []
        for i, (idx, text) in enumerate(zip(pending, texts)):
            pid = rows.pid.iat[idx]
            eps, why = parse_one(text)
            entry = {"unit": pid, "attempt": attempt, "reason": why}
            if s.strategy == "s2":
                entry["relax_level"] = int(level[i])
                entry["examples"] = [int(x) for x in ex_pids[i]]
            log.append(entry)
            if eps is None:
                still.append(idx)
                if len(failures) < keep_failures:
                    failures.append({"pid": int(pid), "attempt": attempt, "reason": why, "text": text})
            else:
                done[pid] = eps
        pending = np.array(still, dtype=int)
    missing = rows.pid.iloc[pending].tolist()
    return GenResult(episodes_frame(done), pd.DataFrame(log), failures, missing)


def generate_batch(engine, attrs: pd.DataFrame, s: GenSettings, keep_failures: int = 200) -> GenResult:
    """S3: ``batch_n`` schedules per response for each profile; keep c valid for a profile of c persons."""
    rng = np.random.default_rng([s.seed, 3])
    rows = attrs.reset_index(drop=True)
    key = prompts.profile_key(rows)
    profiles = {k: g.index.to_numpy() for k, g in rows.groupby(key, sort=True)}
    got: dict = {k: [] for k in profiles}
    log, failures = [], []
    schema = json_schema(s.batch_n) if s.guided else None
    max_tokens = max(s.max_tokens, 220 * s.batch_n)
    for attempt in range(1, s.max_attempts + 1):
        need = {k: len(v) - len(got[k]) for k, v in profiles.items() if len(got[k]) < len(v)}
        if not need:
            break
        reqs = [k for k, n in need.items() for _ in range(math.ceil(n / s.batch_n))]
        convs = [prompts.s3(rows.iloc[profiles[k][0]], s.batch_n) for k in reqs]
        texts = engine.chat(convs, _seeds(s.seed, attempt, len(convs)), s.temperature, s.top_p, max_tokens,
                            schema)
        for k, text in zip(reqs, texts):
            valid, reasons = parse_batch(text)
            got[k].extend(valid)
            for why in reasons:
                log.append({"unit": k, "attempt": attempt, "reason": why})
            if len(valid) < s.batch_n and len(failures) < keep_failures:
                failures.append({"profile": k, "attempt": attempt, "reasons": reasons, "text": text})
    done, missing = {}, []
    for k, idx in profiles.items():
        pool = got[k]
        take = rng.permutation(len(pool))[:len(idx)]
        for j, i in enumerate(rng.permutation(idx)):
            pid = rows.pid.iat[i]
            if j < len(take):
                done[pid] = pool[take[j]]
            else:
                missing.append(pid)
    return GenResult(episodes_frame(done), pd.DataFrame(log), failures, missing)
