"""Diagnostic: compare raw outputs for weekday ft-employed inputs.

Runs the fine-tuned and base Qwen models side by side with NO validation or
retry, so we can see exactly what the model generates before any post-processing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from actllm.prompt.builder import PromptBuilder
from actllm.prompt.templates import SYSTEM_PROMPT

ADAPTER_PATH = "outputs/finetune/qwen2.5-0.5B/adapter"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ATTRIBUTE_FIELDS = [
    "age", "sex", "vehicles", "employment",
    "hh_income", "hh_zone", "day", "access_egress_distance",
]

TEST_INPUTS = [
    {"age": "25-34", "sex": "male",   "vehicles": "1.0", "employment": "ft-employed", "hh_income": "≤44633",    "hh_zone": "urban",    "day": "tuesday",   "access_egress_distance": "0.0-0.37"},
    {"age": "35-44", "sex": "female", "vehicles": "2.0", "employment": "ft-employed", "hh_income": "≤89266",    "hh_zone": "suburban", "day": "wednesday", "access_egress_distance": "0.37-1.0"},
    {"age": "25-34", "sex": "female", "vehicles": "0.0", "employment": "ft-employed", "hh_income": "≤22316",    "hh_zone": "urban",    "day": "monday",    "access_egress_distance": "0.0-0.37"},
    {"age": "45-54", "sex": "male",   "vehicles": "1.0", "employment": "ft-employed", "hh_income": "≤133899",   "hh_zone": "rural",    "day": "thursday",  "access_egress_distance": "5.8-9.15"},
    {"age": "35-44", "sex": "male",   "vehicles": "2.0", "employment": "ft-employed", "hh_income": "≤89266",    "hh_zone": "suburban", "day": "friday",    "access_egress_distance": "1.0-2.6"},
    {"age": "25-34", "sex": "male",   "vehicles": "1.0", "employment": "ft-employed", "hh_income": "≤44633",    "hh_zone": "urban",    "day": "wednesday", "access_egress_distance": "0.37-1.0"},
    {"age": "45-54", "sex": "female", "vehicles": "1.0", "employment": "ft-employed", "hh_income": "≤89266",    "hh_zone": "suburban", "day": "tuesday",   "access_egress_distance": "1.0-2.6"},
    {"age": "35-44", "sex": "male",   "vehicles": "0.0", "employment": "ft-employed", "hh_income": "≤22316",    "hh_zone": "urban",    "day": "monday",    "access_egress_distance": "0.0-0.37"},
    {"age": "25-34", "sex": "female", "vehicles": "2.0", "employment": "ft-employed", "hh_income": "≤133899",   "hh_zone": "rural",    "day": "thursday",  "access_egress_distance": "2.6-5.8"},
    {"age": "45-54", "sex": "male",   "vehicles": "1.0", "employment": "ft-employed", "hh_income": "≤44633",    "hh_zone": "urban",    "day": "friday",    "access_egress_distance": "0.37-1.0"},
]


def _load_pipeline(model_name: str, adapter_path: str | None):
    from peft import PeftModel  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline as hf_pipeline  # type: ignore[import-untyped]
    from transformers import GenerationConfig  # type: ignore[import-untyped]

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=False)
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        model = base
    pipe = hf_pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe


def _generate(pipe, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
    from transformers import GenerationConfig  # type: ignore[import-untyped]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    gen_config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=0.01, do_sample=True)
    out = pipe(messages, generation_config=gen_config)
    return out[0]["generated_text"][-1]["content"]


def main() -> None:
    builder = PromptBuilder(attribute_fields=ATTRIBUTE_FIELDS, mode="zero_shot")

    print("Loading fine-tuned model …")
    ft_pipe = _load_pipeline(MODEL_NAME, ADAPTER_PATH)
    print("Loading base model …")
    base_pipe = _load_pipeline(MODEL_NAME, None)

    work_ft = 0
    work_base = 0
    n = len(TEST_INPUTS)

    for i, attrs in enumerate(TEST_INPUTS, 1):
        user_prompt = builder.build(attrs)
        ft_raw   = _generate(ft_pipe,   SYSTEM_PROMPT, user_prompt)
        base_raw = _generate(base_pipe, SYSTEM_PROMPT, user_prompt)

        ft_has_work   = '"work"' in ft_raw
        base_has_work = '"work"' in base_raw

        if ft_has_work:   work_ft   += 1
        if base_has_work: work_base += 1

        label = f"[{attrs['day'][:3].upper()} {attrs['age']} {attrs['sex']}]"
        print(f"\n{'='*60}")
        print(f"Case {i:>2} {label}")
        print(f"  FINETUNED {'[WORK]' if ft_has_work else '[    ]'}  {ft_raw[:120]}")
        print(f"  BASE      {'[WORK]' if base_has_work else '[    ]'}  {base_raw[:120]}")

        # Try to parse for cleaner display
        for tag, raw in [("FT  ", ft_raw), ("BASE", base_raw)]:
            try:
                sched = json.loads(raw)
                acts = [list(e.keys())[0] for e in sched]
                print(f"    {tag} activities: {acts}")
            except Exception:
                print(f"    {tag} parse error: {raw[:80]!r}")

    print(f"\n{'='*60}")
    print(f"SUMMARY: work activity present in raw output")
    print(f"  Fine-tuned: {work_ft}/{n} ({100*work_ft/n:.0f}%)")
    print(f"  Base:       {work_base}/{n} ({100*work_base/n:.0f}%)")


if __name__ == "__main__":
    main()
