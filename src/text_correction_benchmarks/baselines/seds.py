from collections.abc import Iterable
from typing import Any

from text_correction_benchmarks.baselines import Baseline
from text_correction_benchmarks.dictionary import Dictionary


class Dummy(Baseline):
    def run(self, sequences: Iterable[str], **_: Any) -> Iterable[str]:
        for _ in sequences:
            yield "0"

    @property
    def name(self) -> str:
        return "Dummy"


class OutOfDictionary(Baseline):
    def __init__(self, dictionary: str):
        self.dictionary = Dictionary.load(dictionary)

    def run(self, sequences: Iterable[str], **_: Any) -> Iterable[str]:
        for s in sequences:
            yield "0" if all(self.dictionary.contains(w) for w in s.split()) else "1"

    @property
    def name(self) -> str:
        return "OutOfDictionary"
