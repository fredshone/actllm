"""Display names for run ids (run directories keep their ids)."""

from __future__ import annotations

import re

_RULES = [
    (r"^B1-(\d+k)$", r"ActSim-\1"),
    (r"^B1T-(\d+k)$", r"ActSim-tuned-\1"),
    (r"^ORACLE-val(\d+k)$", r"Real-\1"),
    (r"^Q-S1$", "Qwen-zero-shot"),
    (r"^Q-S2$", "Qwen-few-shot"),
    (r"^Q-S3$", "Qwen-batch"),
    (r"^Q-S4-(\d+k)$", r"Qwen-FT-\1"),
    (r"^T-(.+)$", r"Qwen-\1"),
]


def display(run: str) -> str:
    for pat, rep in _RULES:
        if re.match(pat, run):
            return re.sub(pat, rep, run)
    return run
