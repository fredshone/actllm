# actllm

Code for *How Much Travel Survey Data Is a Language Model Worth? Equivalent Sample Sizes for Common and
Rare Activity Schedules*. The experiment is specified in [EXPERIMENTS.md](EXPERIMENTS.md) (v4); this
README describes how the code implements it and every decision taken where the spec left a choice.

## Environments

| Env | Used for | Setup |
|---|---|---|
| `.venv` (main) | data, reference curves, B1, evaluation, figures, orchestration | `uv sync` |
| `.venv-vllm` | vLLM generation and QLoRA fine-tuning (GPU) | `uv venv .venv-vllm --python 3.12 && VIRTUAL_ENV=.venv-vllm uv pip install vllm peft trl bitsandbytes datasets accelerate pandas pyarrow flash-linear-attention && VIRTUAL_ENV=.venv-vllm uv pip install -e . --no-deps` |

B1 runs in [composhed](../composhed)'s own environment (`uv run --project ~/Projects/composhed`);
set `ACTLLM_COMPOSHED` to point elsewhere. NTS input is read from `~/Projects/foundata/output/nts`
(`ACTLLM_NTS_DIR`).

## Workflow (EXPERIMENTS.md §10)

```bash
scripts/run_all.sh data         # data/processed: attributes, schedules, splits.parquet, data_report.json
scripts/run_all.sh reference    # outputs/reference: R(n) curves overall and by group, + ORACLE sanity run
scripts/run_all.sh b1           # B1-100k/10k/1k: tune on VAL, 3 seeds on TEST           (CPU)
scripts/run_all.sh s4           # Q-S4-100k/10k/1k: QLoRA search on VAL, 3 seeds on TEST (GPU)
scripts/run_all.sh prompting    # Q-S1, Q-S2, Q-S3 × 3 seeds                             (GPU)
scripts/run_all.sh temperature  # T-* appendix runs                                      (GPU)
scripts/run_all.sh evaluate     # outputs/eval/*.csv and outputs/paper/ figures + tables
```

`MODEL=Qwen/Qwen3.5-4B scripts/run_all.sh prompting` swaps the model. Single steps:

```bash
.venv-vllm/bin/python scripts/generate.py --run-id Q-S1 --strategy s1 --model Qwen/Qwen3.5-2B --seed 0 --limit 100
uv run python scripts/evaluate.py --runs Q-S1,B1-100k
uv run pytest -q
```

Every run writes `outputs/runs/<run-id>/seed<k>/schedules.parquet` (+ `meta.json`, and for LLMs
`attempts.parquet` and `failures.jsonl`). The evaluator picks up anything in that layout.

## Layout

| Module | Spec | Content |
|---|---|---|
| `actllm/config.py` | — | every frozen constant (sizes, grids, bins, relaxation order) |
| `actllm/data.py` | §2 | load NTS, derive attributes, day re-based to `DAY_START` (midnight), household-grouped splits |
| `actllm/matching.py` | §7.3.1, §4 S2 | attribute matching with ordered relaxation (vectorised) |
| `actllm/eval/features.py` | §7.1 | features as categorical distributions with [0,1] ground costs |
| `actllm/eval/metrics.py` | §7.2 | greedy 50% head/tail split; EMD within head/tail; tail mass ratio; off-support |
| `actllm/eval/reference.py` | §3.4, §7.3 | R(n) curves, overall and within person groups |
| `actllm/eval/neq.py` | §7.3, §7.7 | isotonic curve, n_eq interpolation, bootstrap, seed pooling, contrasts |
| `actllm/eval/groups.py` | §7.4, §7.5 | person groups, behaviours, escort share, departure profiles |
| `actllm/llm/` | §4, §6 | prompts, JSON format + validity, vLLM engine, generation with redraw |
| `actllm/baseline/composhed.py` | §3.1, §8 | B1 wrapper around composhed's ActivitySim-aligned model |
| `actllm/tuning.py` | §5 | matched 10-trial budget, shared VAL objective |

## Decisions and deviations from EXPERIMENTS.md

**Data (§2)**
- Unit is the **person-day** (`pid`); each diary day counts as a person. Years are taken most recent
  first until the pool covers TRAIN+VAL+TEST: **2024 and 2023** (201,840 days).
- Splits are drawn **by household** so no household (hence no person) is in two splits. TEST's
  10,000 days come from 674 households, so TEST is clustered; R(n) and the bootstrap treat days as
  independent.
- **K = 8** activities: home, work, education, shop, escort, leisure, visit, other (what the data has).
- Day is **00:00 → 24:00**, the NTS diary day (`DAY_START = 0`). Every one of the 201,840 source days
  starts and ends at home, so none are dropped, and generated days must too (§6.3). In JSON the last
  episode ends at `"24:00"` (`"00:00"` is also accepted). An earlier 04:00 → 04:00 version (which
  dropped 310 days not at home at 04:00) is archived in `outputs/archive_day0400/`; setting
  `DAY_START = 240` restores it.
- Travel is implicit: a trip is a change of activity.
- Attributes: standard age bands from exact age; employment (full-time / part-time / retired / student /
  unemployed / not in work or education); income quintile; household type (single vs 2+ adults ×
  children under 16) and youngest child under 5 (from exact ages within the household); car access;
  day of week; area (urban / suburban / rural). No adult-carer variable exists in this data.
- Survey weights are not used.

**Matching (§7.3 step 1, S2)**: exact match on all attributes, relaxing area → income → household →
gender (spec), then car → day (to weekday/Sat/Sun) → day type → employment → age.

**Metrics (§7.1–7.2)**
- Features: participation = (activity, episode count 0/1/2/3+) for each non-home activity; start times
  and durations = (activity, 15-min bin); trips = episodes − 1 (capped at 12); sequence = the whole
  activity string.
- Ground costs: |bin difference| scaled to [0,1] within an activity, 1 across activities; sequences are
  nominal (EMD = total variation). So EMDs lie in [0,1] and average across features.
- Head/tail EMD: both distributions restricted to the head (tail) categories and renormalised. If the
  model puts no mass in the tail, tail EMD = 1.
- The tuning objective (§5) is the mean whole-distribution EMD (`emd_all`), not a tail metric.

**n_eq (§7.3)**
- Reference curves are fitted with a **non-increasing isotonic regression** (PAVA) instead of only
  dropping small n. Within groups the curves flatten from about 5–10k (the synthetic sample is only
  as big as the group), and sampling noise then makes them rise. A model whose EMD lands on a
  flat stretch gets the smallest n of that stretch (conservative). Pooled n are logged in
  `outputs/reference/monotonicity.json`.
- Seeds are pooled by averaging EMDs on the same bootstrap resamples, then interpolating.
- Bootstrap: 1,000 resamples for all persons, 200 within groups (cost), the same indices for every run
  (paired contrasts). For contrasts, n_eq beyond the grid is clipped to [100, 100k].
- **Calibration check:** `ORACLE-val10k` (real VAL schedules matched to TEST, i.e. 10k real people)
  scores n_eq ≈ 7.6k head, 18k tail.

**Generation (§6)**
- Model: **Qwen3.5-2B** (instruct, thinking off) via vLLM; Qwen3.5-4B is the "larger if not too slow"
  candidate. No Claude runs for now.
- **Guided decoding** (JSON schema with activity enum and 5-minute `HH:MM` pattern) is on by default
  (`--no-guided` turns it off). Contiguity, the 00:00/24:00 bounds and home anchoring are still checked, and
  failures are redrawn up to 5 times.
  Guided output is compact JSON (no whitespace); few-shot examples and fine-tuning targets use the
  same compact form.
- Few-shot examples and fine-tuning targets are rounded to 5 minutes to match the output format.
- Consecutive episodes of the same activity are kept, not merged: the NTS data has them too (~10.6k
  in the processed set), and participation counts episodes.
- S3 responses cut off by the token limit keep their complete schedules; the cut-off one counts as a
  `truncated` rejection.
- S3: profiles are persons with identical prompt attributes; ⌈c/50⌉ responses per profile, keep c
  valid at random. Most TEST profiles have c = 1, so S3 costs about 50× S1 in output tokens.
- S4: QLoRA (4-bit NF4, all linear layers, alpha = 2·rank), completion-only loss, S1 prompt.
  The search samples rank, lr, epochs and dropout from the §4 ranges; each trial generates 2,000 VAL
  persons. vLLM serves the adapter directly (no merge needed). `flash-linear-attention` is required
  for usable training speed on Qwen3.5's linear-attention layers (2.5 → 7.3 samples/s on an A5000);
  bf16 LoRA is no faster than QLoRA.

**Smoke tests (Qwen3.5-2B, 100 TEST persons, A5000)**

| Strategy | Valid | Rejection rate | Output tokens | Wall time |
|---|---|---|---|---|
| S1 | 99 | 46% | 32k | 22 s |
| S2 | 100 | 29% | 22k* | 30 s* |
| S3 | 100 | 82% | 1.32M | 644 s |
| S4 (adapter after 8 steps on 1k) | 100 | 17% | 12k | 14 s |

\* S2 was measured before the switch to compact JSON. Projected for 10k persons per seed: S1/S2/S4
about 40 min, S3 about 18 h.

**B1 (§3.1, §8)**: composhed's ActivitySim-aligned variant, trained on each TRAIN_n subset (composhed's
own attributes and midnight format), so no conversion of days is needed. The matched 10-trial search is
over composhed's options: time resolution {15, 30, 60} × segmentation × consistency × independent
timing (defaults are trial 0). At 60-min resolution composhed emits zero-length stops (~11% of
episodes at n = 1k); the share is logged per run.

## Tests

`uv run pytest -q` covers the day-start shift, matching, JSON validity, metrics, n_eq interpolation and the
generation loops (with a fake engine).
