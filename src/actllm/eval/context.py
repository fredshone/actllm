"""Load everything the evaluation needs once: TEST/TRAIN populations, head/tail split, groups, curves."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

from actllm import config as C
from actllm.data import load_processed, subset
from actllm.eval.features import Population, SeqVocab, build_population
from actllm.eval.groups import person_groups
from actllm.eval.metrics import HeadTail, build_headtail
from actllm.eval.neq import Curves

HEADTAIL_PATH = C.DATA_DIR / f"split_headtail_{C.TIME_BIN}min.json"  # depends on the time bin


@dataclass
class EvalContext:
    attrs: pd.DataFrame
    sched: pd.DataFrame
    splits: pd.DataFrame

    @classmethod
    def load(cls) -> EvalContext:
        return cls(*load_processed())

    @cached_property
    def vocab(self) -> SeqVocab:
        return SeqVocab()

    @cached_property
    def test(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return subset(self.attrs, self.sched, self.splits, "test")

    @cached_property
    def train(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return subset(self.attrs, self.sched, self.splits, "train")

    @cached_property
    def val(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return subset(self.attrs, self.sched, self.splits, "val")

    @cached_property
    def test_pop(self) -> Population:
        a, s = self.test
        return build_population(s, self.vocab, a.pid.values)

    @cached_property
    def train_pop(self) -> Population:
        a, s = self.train
        return build_population(s, self.vocab, a.pid.values)

    @cached_property
    def headtail(self) -> HeadTail:
        _ = self.test_pop
        if HEADTAIL_PATH.exists():
            return HeadTail.load(HEADTAIL_PATH, self.vocab)
        ht = build_headtail(self.test_pop)
        ht.save(HEADTAIL_PATH)
        return ht

    @cached_property
    def groups(self) -> dict:
        return person_groups(self.test[0])

    @cached_property
    def households(self):
        return self.test[0].hid.to_numpy()

    def population(self, sched: pd.DataFrame) -> Population:
        """A generated population, persons in TEST order."""
        _ = self.test_pop
        return build_population(sched, self.vocab, self.test[0].pid.values)

    def curves(self, path: Path = C.REF_DIR / "summary.parquet") -> Curves:
        fp = path.parent / "floor.parquet"
        return Curves(pd.read_parquet(path), pd.read_parquet(fp) if fp.exists() else None)
