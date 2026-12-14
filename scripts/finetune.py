"""QLoRA fine-tuning on TRAIN_n with the S1 prompt (EXPERIMENTS.md §4 S4).

Run with the GPU environment:
    .venv-vllm/bin/python scripts/finetune.py --model Qwen/Qwen3.5-2B --train-n 1000 --out outputs/finetune/x

Training targets are the person's real schedule (rounded to 5 minutes) as JSON;
the loss is on the completion only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def build_dataset(train_n: int, seed: int):
    from datasets import Dataset

    from actllm.data import load_processed, subset
    from actllm.llm import prompts
    from actllm.llm.format import schedule_frame_to_json

    attrs, sched, splits = load_processed()
    a, s = subset(attrs, sched, splits, "train", train_n=train_n)
    js = schedule_frame_to_json(s)
    rows = [{"prompt": prompts.s1(r), "completion": [{"role": "assistant", "content": js[r.pid]}],
             "chat_template_kwargs": {"enable_thinking": False}}
            for _, r in a.iterrows()]
    return Dataset.from_list(rows).shuffle(seed=seed)


def merge(base: str, adapter: Path, out: Path) -> None:
    """Merge a LoRA adapter into a bf16 copy of the base (for servers without LoRA support)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train-n", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--no-4bit", action="store_true", help="LoRA on a bf16 base instead of QLoRA")
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--merge", action="store_true", help="also save a merged bf16 model to <out>/merged")
    a = p.parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ds = build_dataset(a.train_n, a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    quant = None if a.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_use_double_quant=True,
                                                      bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=quant, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=a.dropout, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    cfg =SFTConfig(output_dir=str(out / "trainer"), num_train_epochs=a.epochs, learning_rate=a.lr,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    lr_scheduler_type="cosine", warmup_steps=0.03, bf16=True, logging_steps=20,
                    save_strategy="no", report_to="none", seed=a.seed, max_length=a.max_length,
                    gradient_checkpointing=True, completion_only_loss=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    t0 = time.time()
    result = trainer.train()
    secs = time.time() - t0
    trainer.model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    meta = {"args": vars(a), "train_seconds": secs, "train_loss": result.training_loss,
            "log_history": trainer.state.log_history, "gpu": torch.cuda.get_device_name(0)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if a.merge:
        merge(a.model, out / "adapter", out / "merged")
    print(f"saved {out / 'adapter'} in {secs:.0f}s, loss {result.training_loss:.4f}")


if __name__ == "__main__":
    main()
