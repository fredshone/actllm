import json

import numpy as np
import pandas as pd
import pytest

from actllm import config as C
from actllm.data import home_anchored, shift_schedules
from actllm.eval.features import SeqVocab, build_population
from actllm.eval.metrics import build_headtail, emd, greedy_head, score
from actllm.eval.neq import interpolate_neq, monotone_grid
from actllm.llm import prompts
from actllm.llm.format import episodes_to_json, parse_batch, parse_one, round_episodes
from actllm.llm.run import GenSettings, generate_batch, generate_per_person
from actllm.matching import Matcher, relax_levels


def sched(rows):
    df = pd.DataFrame(rows, columns=["pid", "act", "start", "end"])
    df["seq"] = df.groupby("pid").cumcount()
    return df


# --- data --------------------------------------------------------------------------

def test_shift_moves_early_hours_and_merges_home_seam():
    s = sched([(1, "home", 0, 480), (1, "work", 480, 1020), (1, "home", 1020, 1440)])
    out = shift_schedules(s, offset=240)
    assert out[["act", "start", "end"]].values.tolist() == [["home", 0, 240], ["work", 240, 780],
                                                             ["home", 780, 1440]]


def test_shift_night_worker_is_not_home_anchored():
    s = sched([(1, "home", 0, 120), (1, "work", 120, 360), (1, "home", 360, 1440)])
    out = shift_schedules(s, offset=240)
    assert out.start.min() == 0 and out.end.max() == 1440
    assert not home_anchored(out).iloc[0]


def test_shift_at_midnight_is_identity():
    s = sched([(1, "home", 0, 480), (1, "work", 480, 1020), (1, "home", 1020, 1440)])
    out = shift_schedules(s, offset=0)
    assert out[["act", "start", "end"]].values.tolist() == s[["act", "start", "end"]].values.tolist()


def attrs_frame(n, rng):
    vals = {"age_band": ["25-34", "35-44"], "sex": ["male", "female"], "employment": ["full-time", "retired"],
            "income_band": ["1", "2"], "hh_type": ["single adult, no children"], "hh_child_u5": ["no"],
            "car_access": ["yes", "no"], "day": ["monday", "sunday"], "area": ["urban", "rural"]}
    df = pd.DataFrame({k: rng.choice(v, n) for k, v in vals.items()})
    df["day_type"] = np.where(df.day == "sunday", "sunday", "weekday")
    df.insert(0, "pid", np.arange(n))
    return df


# --- matching ------------------------------------------------------------------------

def test_relax_levels_end_empty_and_swap_day_for_day_type():
    lv = relax_levels()
    assert lv[-1] == []
    i = next(i for i, x in enumerate(lv) if "day" not in x)
    assert "day_type" in lv[i]


def test_matcher_exact_when_possible_and_relaxes_otherwise():
    rng = np.random.default_rng(0)
    pool = attrs_frame(500, rng)
    m = Matcher(pool)
    pids, level = m.sample(pool.iloc[:50], rng)
    assert (level == 0).all()
    got = pool.set_index("pid").loc[pids, C.ATTRIBUTES].values
    assert (got == pool.iloc[:50][C.ATTRIBUTES].values).all()
    q = pool.iloc[:5].copy()
    q["area"] = "suburban"  # absent from pool: first relaxation drops area
    _, level = m.sample(q, rng)
    assert (level >= 1).all()


def test_matcher_sample_k_distinct():
    rng = np.random.default_rng(1)
    pool = attrs_frame(300, rng)
    rows, _ = Matcher(pool).sample_k(pool.iloc[:10], 10, rng)
    assert all(len(set(r)) == 10 for r in rows)


# --- format ---------------------------------------------------------------------------

def test_json_round_trip_and_validity():
    eps = [("home", 0, 255), ("work", 255, 840), ("home", 840, 1440)]
    text = episodes_to_json(eps)
    assert json.loads(text)["episodes"][0]["start"] == "00:00"
    assert parse_one(text) == (eps, "ok")


@pytest.mark.parametrize("eps,reason", [
    ([{"act": "home", "start": "00:00", "end": "09:00"}, {"act": "work", "start": "09:30", "end": "24:00"}],
     "not_contiguous"),
    ([{"act": "work", "start": "00:00", "end": "24:00"}], "not_home_start"),
    ([{"act": "home", "start": "05:00", "end": "24:00"}], "not_day_start"),
    ([{"act": "gym", "start": "00:00", "end": "24:00"}], "bad_activity"),
    ([{"act": "home", "start": "00:00", "end": "25:00"}], "bad_time"),
])
def test_invalid_reasons(eps, reason):
    assert parse_one(json.dumps({"episodes": eps}))[1] == reason


def test_parse_error_and_batch():
    assert parse_one("not json")[1] == "parse_error"
    good = {"episodes": [{"act": "home", "start": "00:00", "end": "24:00"}]}
    bad = {"episodes": [{"act": "home", "start": "00:00", "end": "05:00"}]}
    valid, reasons = parse_batch(json.dumps({"schedules": [good, bad]}))
    assert len(valid) == 1 and reasons == ["ok", "not_day_end"]


def test_round_episodes_merges_vanishing():
    out = round_episodes([("home", 0, 301), ("shop", 301, 302), ("home", 302, 1440)])
    assert out == [("home", 0, 1440)]


def test_header_mentions_all_attributes():
    row = attrs_frame(1, np.random.default_rng(0)).iloc[0]
    h = prompts.header(row)
    for c in ["age", "gender", "employment", "income", "household", "car access", "day", "area"]:
        assert c in h


# --- metrics ---------------------------------------------------------------------------

def small_pop():
    s = sched([(1, "home", 0, 1440),
               (2, "home", 0, 300), (2, "work", 300, 800), (2, "home", 800, 1440),
               (3, "home", 0, 400), (3, "shop", 400, 460), (3, "home", 460, 1440)])
    return s


def test_identical_populations_score_zero():
    v = SeqVocab()
    s = small_pop()
    real = build_population(s, v)
    gen = build_population(s, v)
    ht = build_headtail(real)
    sc = score({f: real.counts(f) for f in real.codes}, gen, ht)
    assert sc["mean"]["emd_head"] == pytest.approx(0) and sc["mean"]["emd_tail"] == pytest.approx(0)
    assert sc["mean"]["tail_mass_ratio"] == pytest.approx(1)


def test_greedy_head_and_emd():
    assert list(greedy_head(np.array([1, 5, 3, 1]))) == [1]
    assert list(greedy_head(np.array([4, 4, 1, 1]))) == [0, 1]
    assert emd(np.array([1, 0]), np.array([0, 1]), None) == pytest.approx(1)
    assert emd(np.array([1.0, 0]), np.array([0, 0.0]), None) == 1.0


def test_weights_equal_duplication():
    v = SeqVocab()
    s = small_pop()
    pop = build_population(s, v)
    w = np.array([2.0, 0.0, 1.0])
    dup = pd.concat([s[s.pid == 1], s[s.pid == 1].assign(pid=9), s[s.pid == 3]])
    pd2 = build_population(dup, v)
    for f in pop.codes:
        a, b = pop.counts(f, w), pd2.counts(f)
        n = max(len(a), len(b))
        assert np.allclose(np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b))))


# --- n_eq ------------------------------------------------------------------------------

def test_interpolation_and_bounds():
    ns = np.array([100.0, 1000.0, 10000.0])
    m = np.array([0.3, 0.2, 0.1])
    assert interpolate_neq(0.2, ns, m) == pytest.approx(1000)
    assert interpolate_neq(0.15, ns, m) == pytest.approx(np.sqrt(1000 * 10000))
    assert interpolate_neq(0.05, ns, m) == np.inf
    assert interpolate_neq(0.4, ns, m) == 0.0


def test_pava_pools_plateau_and_flat_segment_returns_smallest_n():
    ns = np.array([100.0, 1000.0, 10000.0, 100000.0])
    x, fit, pooled = monotone_grid(ns, np.array([0.3, 0.1, 0.09, 0.095]))
    assert pooled == [10000.0, 100000.0]
    assert np.all(np.diff(fit) <= 0)
    assert interpolate_neq(fit[-1], x, fit) == 10000.0


# --- generation loops with a fake engine -------------------------------------------------

class FakeEngine:
    """First attempt invalid for every other request; afterwards always valid."""

    def __init__(self):
        self.calls = 0

    def chat(self, convs, seeds, *args, **kwargs):
        self.calls += 1
        one = episodes_to_json([("home", 0, 300), ("work", 300, 900), ("home", 900, 1440)])
        if "schedules" in convs[0][1]["content"].split("Respond with JSON")[1][:40]:
            n = int(convs[0][1]["content"].split("exactly ")[1].split()[0])
            body = json.dumps({"schedules": [json.loads(one)] * n})
            return [body for _ in convs]
        return [one if (self.calls > 1 or i % 2) else "oops" for i in range(len(convs))]


def test_per_person_redraws_until_valid():
    a = attrs_frame(6, np.random.default_rng(0))
    res = generate_per_person(FakeEngine(), a, GenSettings("s1"))
    assert res.schedules.pid.nunique() == 6 and not res.missing
    assert (res.attempts.reason == "parse_error").sum() == 3


def test_batch_keeps_c_per_profile():
    a = attrs_frame(7, np.random.default_rng(0))
    a.loc[:, C.ATTRIBUTES] = a.loc[0, C.ATTRIBUTES].values  # one profile of 7 persons
    res = generate_batch(FakeEngine(), a, GenSettings("s3", batch_n=5))
    assert res.schedules.pid.nunique() == 7


def test_parse_batch_salvages_truncated():
    from actllm.llm.format import parse_batch

    day = '{"episodes":[{"act":"home","start":"00:00","end":"08:00"},{"act":"work","start":"08:00","end":"17:00"},' \
          '{"act":"home","start":"17:00","end":"24:00"}]}'
    text = '{"schedules":[' + day + ',' + day + ',{"episodes":[{"act":"home","sta'
    valid, reasons = parse_batch(text)
    assert len(valid) == 2
    assert reasons == ["ok", "ok", "truncated"]


def test_power_floor_fit_and_neq():
    import pandas as pd

    from actllm.eval.neq import Curves, fit_power_floor

    ns = np.array([100, 500, 1000, 5000, 10000, 50000, 100000], float)
    y = 0.02 + 0.5 * ns ** -0.5
    fl, _a, b = fit_power_floor(ns, y)
    assert abs(fl - 0.02) < 1e-3 and abs(b - 0.5) < 0.05
    s = pd.DataFrame({"group": "all", "feature": "mean", "n": ns, "emd_all_mean": y})
    cv = Curves(s)
    v = 0.02 + 0.5 * 2000 ** -0.5
    assert abs(cv.neq(v, "all", "mean", "emd_all") / 2000 - 1) < 0.1
    assert cv.neq(0.019, "all", "mean", "emd_all") == np.inf  # below the floor
    assert cv.neq(1.0, "all", "mean", "emd_all") == 0.0  # worse than 100 persons
    assert abs(cv.ratio(0.02 + 0.5 * 1000 ** -0.5, "all", "mean", "emd_all") - 1) < 0.05
