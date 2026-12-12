from text_correction_benchmarks import text


class Dictionary:
    def __init__(self, counts: dict[str, int]):
        self.counts = counts

    # loads a file with a word and its count, separated by a tab, on every line
    @classmethod
    def load(cls, path: str) -> "Dictionary":
        counts = {}
        with open(path, encoding="utf8") as inf:
            for idx, line in enumerate(inf, 1):
                splits = line.strip().split("\t")
                if len(splits) != 2:
                    raise ValueError(
                        "expected two tab separated values for every line in dictionary file, "
                        f"but got '{line.rstrip()}' on line {idx}"
                    )
                counts[splits[0]] = int(splits[1])
        return cls(counts)

    def contains(self, word: str) -> bool:
        return text.normalize(word) in self.counts
