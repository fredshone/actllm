"""vLLM inference wrapper. Runs in the separate ``.venv-vllm`` environment."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class EngineConfig:
    model: str
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    max_lora_rank: int = 32
    enable_lora: bool = False
    seed: int = 0
    chat_template_kwargs: dict = field(default_factory=lambda: {"enable_thinking": False})


@dataclass
class Usage:
    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class Engine:
    def __init__(self, cfg: EngineConfig):
        from vllm import LLM

        self.cfg = cfg
        self.llm = LLM(model=cfg.model, max_model_len=cfg.max_model_len, seed=cfg.seed,
                       gpu_memory_utilization=cfg.gpu_memory_utilization, enable_lora=cfg.enable_lora,
                       max_lora_rank=cfg.max_lora_rank if cfg.enable_lora else 16,
                       # compact JSON: indentation multiplies output tokens (and truncated S3 batches)
                       structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True})
        self.usage = Usage()

    def chat(self, conversations: list[list[dict]], seeds: list[int], temperature: float = 1.0, top_p: float = 1.0,
             max_tokens: int = 1024, schema: dict | None = None, adapter: str | None = None) -> list[str]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        from vllm.sampling_params import StructuredOutputsParams

        so = StructuredOutputsParams(json=schema) if schema is not None else None
        params = [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=s,
                                 structured_outputs=so) for s in seeds]
        lora = LoRARequest("adapter", 1, adapter) if adapter else None
        t0 = time.time()
        outs = self.llm.chat(conversations, params, lora_request=lora, use_tqdm=True,
                             chat_template_kwargs=self.cfg.chat_template_kwargs)
        self.usage.seconds += time.time() - t0
        self.usage.requests += len(outs)
        texts = []
        for o in outs:
            self.usage.prompt_tokens += len(o.prompt_token_ids or [])
            self.usage.output_tokens += len(o.outputs[0].token_ids)
            texts.append(o.outputs[0].text)
        return texts
