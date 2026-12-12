import os
from collections.abc import Iterable
from typing import Any

from openai import OpenAI, OpenAIError, RateLimitError

from text_correction_benchmarks import text
from text_correction_benchmarks.baselines import Baseline


class ChatGPT(Baseline):
    def __init__(self, task: str):
        assert "OPENAI_API_KEY" in os.environ, "expected the OPENAI_API_KEY environment variable to be set"
        if task == "wsc":
            self.system_prompt = "You are a helpful assistant that fixes " \
                "whitespace errors, but not spelling errors in text. " \
                "You only ever respond with the corrected text " \
                "and no additional information. If there are no errors, you respond with the original text."
        elif task == "seds":
            self.system_prompt = "You are a helpful assistant that detects " \
                "whether a text contains a spelling error. You respond with ERROR " \
                "if there is a spelling error, and with NO_ERROR if there is none. " \
                "You do not add any additional information to your response."
        elif task == "sec":
            self.system_prompt = "You are a helpful assistant that fixes " \
                "spelling errors in text. You only ever respond with the corrected text " \
                "and no additional information. If there are no errors, you respond with the original text."
        elif task == "gec":
            self.system_prompt = "You are a helpful assistant that fixes " \
                "spelling errors and grammatical errors in text. You only ever respond with the corrected text " \
                "and no additional information. If there are no errors, you respond with the original text."
        else:
            raise ValueError(f"unsupported task {task} for ChatGPT baseline")
        self.client = OpenAI()

    def run(self, sequences: Iterable[str], **_: Any) -> Iterable[str]:
        for sequence in sequences:
            num_tries = 0
            while num_tries < 3:
                try:
                    result = self.client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": sequence}
                        ]
                    )
                except RateLimitError:
                    continue
                except OpenAIError:
                    num_tries += 1
                    continue

                yield text.clean(result.choices[0].message.content or "")
                break

    @property
    def name(self) -> str:
        return "ChatGPT"
