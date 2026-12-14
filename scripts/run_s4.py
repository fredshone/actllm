"""Q-S4-n: QLoRA tuning search on VAL, then 3 training seeds generating TEST (EXPERIMENTS.md §3.2, §4, §5).

Runs in the main environment; training and generation run in ``.venv-vllm`` as subprocesses.

    uv run python scripts/run_s4.py --n 100000 --model Qwen/Qwen3.5-2B
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import typer

from actllm import config as C
from actllm.tuning import N_TRIALS, VAL_LIMIT, TrialLog, sample_s4_configs, val_objective, val_query

PY = str(C.ROOT / ".venv-vllm" / "bin" / "python")


def _sh(args: list[str], log: Path) -> None:
    with open(log, "a") as f:
        f.write("$ " + " ".join(args) + "\n")
        f.flush()
        subprocess.run(args, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=C.ROOT)


def finetune(model: str, n: int, cfg: dict, seed: int, out: Path, log: Path, extra: list[str]) -> float:
    t0 = time.time()
    if not (out / "adapter" / "adapter_config.json").exists():
        _sh([PY, "scripts/finetune.py", "--model", model, "--train-n", str(n), "--out", str(out),
             "--rank", str(cfg["rank"]), "--lr", str(cfg["lr"]), "--epochs", str(cfg["epochs"]),
             "--dropout", str(cfg["dropout"]), "--seed", str(seed), *extra], log)
    return time.time() - t0


def generate(model: str, ft_dir: Path, run_id: str, split: str, seed: int, out_dir: str | None, log: Path,
             limit: int | None = None, merged: bool = False) -> None:
    """S4 generation from a LoRA adapter, or from the merged model (deleted afterwards: disk)."""
    args = [PY, "scripts/generate.py", "--run-id", run_id, "--strategy", "s4", "--split", split, "--seed", str(seed)]
    args += ["--model", str(ft_dir / "merged")] if merged else ["--model", model, "--adapter", str(ft_dir / "adapter")]
    if out_dir:
        args += ["--out-dir", out_dir]
    if limit:
        args += ["--limit", str(limit)]
    _sh(args, log)
    if merged:
        import shutil

        shutil.rmtree(ft_dir / "merged", ignore_errors=True)


def main(n: int = 100_000, model: str = "Qwen/Qwen3.5-2B", trials: int = N_TRIALS, seeds: str = "0,1,2",
         skip_tuning: bool = False, no_4bit: bool = False, merge: bool = False) -> None:
    """``--merge``: serve merged weights instead of LoRA (if vLLM cannot apply this model's adapters)."""
    run_id = f"Q-S4-{n // 1000}k"
    work = C.OUT_DIR / "tuning" / run_id
    work.mkdir(parents=True, exist_ok=True)
    log = TrialLog(work / "trials.jsonl")
    sh_log = work / "subprocess.log"
    extra = (["--no-4bit"] if no_4bit else []) + (["--merge"] if merge else [])
    if not skip_tuning:
        va, vs = val_query()
        done = {r["trial"] for r in log.read()}
        for i, cfg in enumerate(sample_s4_configs(trials)):
            if i in done:
                continue
            d = work / f"trial{i}"
            secs = finetune(model, n, cfg, 0, d, sh_log, extra)
            t1 = time.time()
            rel = d.relative_to(C.ROOT) / "val"
            generate(model, d, run_id, "val", 0, str(rel), sh_log, VAL_LIMIT, merge)
            gen = pd.read_parquet(d / "val" / "schedules.parquet")
            obj = val_objective(gen, va, vs)
            log.append({"trial": i, "config": cfg, "model": model, **obj, "train_seconds": secs,
                        "generate_seconds": time.time() - t1})
            print(f"trial {i} {cfg}: objective {obj['objective']:.4f}")
    best = log.best()
    print(f"best: {best['config']} ({best['objective']:.4f})")
    for seed in [int(s) for s in seeds.split(",")]:
        d = work / f"final_seed{seed}"
        secs = finetune(model, n, best["config"], seed, d, sh_log, extra)
        generate(model, d, run_id, "test", seed, None, sh_log, merged=merge)
        meta_path = C.RUNS_DIR / run_id / f"seed{seed}" / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.update({"train_n": n, "config": best["config"], "train_seconds": secs})
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
        print(f"{run_id} seed {seed} done")


if __name__ == "__main__":
    typer.run(main)
