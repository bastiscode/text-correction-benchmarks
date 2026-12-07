from collections.abc import Iterable
from typing import Any


class Baselines:
    # sequence-level spelling error detection
    SEDS_DUMMY = "seds_dummy"
    SEDS_OOD = "seds_ood"
    SEDS_FROM_SEC = "seds_from_sec"

    # word-level spelling error detection
    SEDW_DUMMY = "sedw_dummy"
    SEDW_OOD = "sedw_ood"
    SEDW_FROM_SEC = "sedw_from_sec"

    # spelling error correction
    SEC_DUMMY = "sec_dummy"
    # not deep learning based
    SEC_CTD = "sec_ctd"
    SEC_JAMSPELL = "sec_jamspell"
    SEC_HUNSPELL = "sec_hunspell"
    SEC_ASPELL = "sec_aspell"
    SEC_NORVIG = "sec_norvig"
    # deep learning based
    SEC_NEUSPELL_BERT = "sec_neuspell_bert"

    # whitespace correction
    WSC_DUMMY = "wsc_dummy"
    WSC_WORDSEGMENT = "wsc_wordsegment"

    # general models able to do all tasks, usually language models
    CHAT_GPT = "chat_gpt"


class Baseline:
    def __init__(self, seed: int | None = None):
        self.seed = seed

    def run(self, sequences: Iterable[str], **_: Any) -> Iterable[str]:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


def get_baseline(baseline: str, **kwargs: Any) -> Baseline:
    if baseline == Baselines.SEDS_DUMMY:
        from text_correction_benchmarks.baselines.seds import Dummy
        return Dummy()
    elif baseline == Baselines.SEDS_OOD:
        from text_correction_benchmarks.baselines.seds import OutOfDictionary
        dictionary = kwargs.get("dictionary", None)
        assert dictionary is not None, "expected a dictionary for the seds out of dictionary baseline"
        return OutOfDictionary(kwargs["dictionary"])
    elif baseline == Baselines.SEDW_DUMMY:
        from text_correction_benchmarks.baselines.sedw import Dummy
        return Dummy()
    elif baseline == Baselines.SEDW_OOD:
        from text_correction_benchmarks.baselines.sedw import OutOfDictionary
        dictionary = kwargs.get("dictionary", None)
        assert dictionary is not None, "expected a dictionary for the sedw out of dictionary baseline"
        return OutOfDictionary(kwargs["dictionary"])
    elif baseline == Baselines.SEC_DUMMY:
        from text_correction_benchmarks.baselines.sec import Dummy
        return Dummy()
    elif baseline == Baselines.WSC_DUMMY:
        from text_correction_benchmarks.baselines.wsc import Dummy
        return Dummy()
    elif baseline == Baselines.WSC_WORDSEGMENT:
        from text_correction_benchmarks.baselines.wsc import Wordsegment
        return Wordsegment()
    elif baseline == Baselines.CHAT_GPT:
        from text_correction_benchmarks.baselines.general import ChatGPT
        assert kwargs["task"] is not None, "expected a task for the ChatGPT baseline"
        return ChatGPT(task=kwargs["task"])
    else:
        raise ValueError(f"unknown baseline {baseline}")
