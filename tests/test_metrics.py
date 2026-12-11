import random

import pytest

from text_correction_benchmarks import metrics
from text_correction_benchmarks.metrics import DELETE, INSERT, KEEP, REPLACE

# the expected values of most tests are taken from the tests of dtpu, the former rust implementation
PRED_SEQUENCES = ["this is a test", "we do no match", "Just a wrong sequence", "one last examples"]
TARGET_SEQUENCES = ["this is a test", "we do not match", "just a wrong sequence", "one last example"]


def test_accuracy() -> None:
    assert metrics.accuracy(PRED_SEQUENCES, TARGET_SEQUENCES) == pytest.approx(0.25)
    assert metrics.accuracy([" this  is\ta test "], ["this is a test"]) == 1.0


def test_binary_f1() -> None:
    f1 = metrics.binary_f1([True, True, False, False], [True, False, True, False])
    assert f1 == pytest.approx((0.5, 0.5, 0.5))


def test_f1_from_counts() -> None:
    counts = [(True, 0, 0, 0), (False, 1, 1, 0), (False, 0, 0, 2)]
    assert metrics.f1_from_counts(counts, sequence_averaged=False) == pytest.approx((0.4, 0.5, 1 / 3))
    assert metrics.f1_from_counts(counts, sequence_averaged=True) == pytest.approx((5 / 9, 0.5, 2 / 3))


def test_edit_distance() -> None:
    assert metrics.edit_distance(list("this is a test"), list("tihsi s a test")) == 4
    assert metrics.edit_distance(list("kitten"), list("sitting")) == 3
    assert metrics.edit_distance([], list("test")) == 4
    assert metrics.edit_distance(list("test"), []) == 4
    assert metrics.edit_distance([], []) == 0
    # unlike in the edit operations, whitespaces can be replaced
    assert metrics.edit_distance(list("a b"), list("axb")) == 1
    # grapheme clusters are compared as a whole
    assert metrics.edit_distance(["e\u0301"], ["\u00e9"]) == 1
    assert metrics.edit_distance(["e\u0301", "a"], ["e\u0301", "b"]) == 1


def test_mean_normalized_edit_distance() -> None:
    mned = metrics.mean_normalized_edit_distance(PRED_SEQUENCES, TARGET_SEQUENCES)
    assert mned == pytest.approx((1 / 15 + 1 / 21 + 1 / 17 + 0) / 4)


# applies edit operations to a
def apply_operations(a: list[str], b: list[str], ops: list[tuple[int, int, int]]) -> list[str]:
    out = []
    a_idx = 0
    for op, i, j in ops:
        out.extend(a[a_idx:i])
        a_idx = i
        if op != DELETE:
            out.append(b[j])
        if op != INSERT:
            a_idx += 1
    out.extend(a[a_idx:])
    return out


def test_edit_operations() -> None:
    assert metrics.edit_operations(list("this is a test"), list("tihsi s a test")) == [
        (INSERT, 1, 1), (INSERT, 2, 3), (DELETE, 3, 5), (DELETE, 5, 6)
    ]
    assert metrics.edit_operations(list("thyis is a texst"), list("thxis is a teyst")) == [
        (REPLACE, 2, 2), (REPLACE, 13, 13)
    ]
    assert metrics.edit_operations([], list("ab")) == [(INSERT, 0, 0), (INSERT, 0, 1)]
    assert metrics.edit_operations(list("ab"), []) == [(DELETE, 0, 0), (DELETE, 1, 0)]
    assert metrics.edit_operations(list("ab"), list("ab")) == []
    assert metrics.edit_operations(list("ab"), list("cd")) == [(REPLACE, 0, 0), (REPLACE, 1, 1)]
    assert metrics.edit_operations(list("a b"), list("ab")) == [(DELETE, 1, 1)]
    assert metrics.edit_operations(list("ab"), list("a b")) == [(INSERT, 1, 1)]
    # whitespaces are never replaced
    assert metrics.edit_operations(list("a b"), list("axb")) == [(INSERT, 1, 1), (DELETE, 1, 2)]
    assert metrics.edit_operations(list("a b"), list("abb")) == [(DELETE, 1, 1), (INSERT, 3, 2)]
    # ties are broken like in dtpu, delete before insert before keep and replace
    assert metrics.edit_operations(list("ab"), list("ba")) == [(INSERT, 0, 0), (DELETE, 1, 2)]
    assert metrics.edit_operations(list("aa"), list("a")) == [(DELETE, 1, 1)]
    assert metrics.edit_operations(list("abab"), list("baba")) == [(INSERT, 0, 0), (DELETE, 3, 4)]
    rng = random.Random(22)
    for _ in range(1000):
        a = [rng.choice(["a", "b", " ", "e\u0301"]) for _ in range(rng.randint(0, 40))]
        b = [rng.choice(["a", "b", " ", "e\u0301"]) for _ in range(rng.randint(0, 40))]
        ops = metrics.edit_operations(a, b)
        assert apply_operations(a, b, ops) == b
        assert ops == sorted(ops, key=lambda op: (op[1], op[2]))
        assert all(op != REPLACE or " " not in (a[i], b[j]) for op, i, j in ops)
        assert len(ops) >= metrics.edit_distance(a, b)
        if " " not in a and " " not in b:
            assert len(ops) == metrics.edit_distance(a, b)


def test_banded_edit_matrices() -> None:
    # a band as wide as the longer sequence covers the full matrices, and the
    # narrower bands of edit_matrices must give the same distances and operations
    rng = random.Random(22)
    for _ in range(1000):
        a = [rng.choice(["a", "b", " "]) for _ in range(rng.randint(0, 40))]
        b = [rng.choice(["a", "b", " "]) for _ in range(rng.randint(0, 40))]
        n = len(a)
        m = len(b)
        for whitespace_insert_delete_only in [False, True]:
            k = max(n, m, 1)
            full_dist, full_ops = metrics.banded_edit_matrices(a, b, k, whitespace_insert_delete_only)
            distance, ops, band_k = metrics.edit_matrices(a, b, whitespace_insert_delete_only)
            assert distance == full_dist[n][m - n + k + 1]
            for i in range(n + 1):
                for j in range(m + 1):
                    if full_dist[i][j - i + k + 1] <= band_k and abs(i - j) <= band_k:
                        assert ops[i][j - i + band_k + 1] == full_ops[i][j - i + k + 1]


def test_whitespace_operations() -> None:
    assert metrics.whitespace_operations("t h isis a test", "this is a test") == [
        KEEP, DELETE, KEEP, DELETE, KEEP, KEEP, INSERT, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP, KEEP
    ]
    assert metrics.whitespace_operations("this is", "this is") == [KEEP] * 7
    with pytest.raises(ValueError):
        metrics.whitespace_operations("this is", "thus is")


def test_split_words() -> None:
    assert metrics.split_words("this is  a\ttest") == ["this", "is", "a", "test"]
    assert metrics.split_words("a\x0bb\xa0c\u3000d") == ["a", "b", "c", "d"]
    assert metrics.split_words(" ") == []


def test_match_words() -> None:
    assert metrics.match_words("this is a test", "This is also a test") == ([(1, 1), (2, 3), (3, 4)], 4, 5)
    assert metrics.match_words("a b a", "a a") == ([(0, 0), (2, 1)], 3, 2)
    assert metrics.match_words("a b", "b a") == ([(1, 0)], 2, 2)
    assert metrics.match_words("", "a") == ([], 0, 1)


def test_edited_words() -> None:
    assert metrics.edited_words("th s is a test", "this is a test") == ({0, 1}, {0})
    assert metrics.edited_words("we do no match", "we do not match") == ({2}, {2})
    assert metrics.edited_words("Just a rwong sequence", "just a wrong sequence") == ({0, 2}, {0, 2})
    assert metrics.edited_words("one last example", "one last last last example here") == (set(), {1, 2, 5})
    assert metrics.edited_words("final last example", "last example here") == ({0}, {2})


def test_word_boundaries() -> None:
    assert metrics.word_boundaries(list("this is a test sentence")) == [(0, 4), (5, 7), (8, 9), (10, 14), (15, 23)]
    assert metrics.word_boundaries(list("  this\t is \n a test sentence  ")) == [
        (2, 6), (8, 10), (13, 14), (15, 19), (20, 28)
    ]


def test_spelling_correction_f1() -> None:
    # example from Matthias Hertel's master's thesis
    # https://ad-publications.cs.uni-freiburg.de/theses/Master_Matthias_Hertel_2019.pdf
    inputs = ["Te cute cteats delicious fi sh."]
    predictions = ["The cute act eats delicate fi sh."]
    targets = ["The cute cat eats delicious fish."]
    assert metrics.spelling_correction_counts(inputs, predictions, targets) == [(False, 2, 2, 2)]
    assert metrics.spelling_correction_f1(inputs, predictions, targets) == pytest.approx((0.5, 0.5, 0.5))


def test_whitespace_correction_f1() -> None:
    inputs = ["thisisatest", "we do not ma tch", "just awrong seq uence", "o n e l a s t e x a m p l e"]
    predictions = ["this is a test", "we do not match", "justa wrong sequence", "onelast example"]
    targets = ["this is a test", "we do not match", "just a wrong sequence", "one last example"]
    assert metrics.whitespace_correction_counts(inputs, predictions, targets) == [
        (False, 3, 0, 0), (False, 1, 0, 0), (False, 2, 1, 0), (False, 11, 1, 0)
    ]
    f1, precision, recall = metrics.whitespace_correction_f1(inputs, predictions, targets, sequence_averaged=False)
    assert f1 == pytest.approx(0.9444, abs=1e-4)
    assert precision == pytest.approx(17 / 19)
    assert recall == 1.0
    f1, precision, recall = metrics.whitespace_correction_f1(inputs, predictions, targets)
    assert f1 == pytest.approx(0.9391, abs=1e-4)
    assert precision == pytest.approx(0.8958, abs=1e-4)
    assert recall == 1.0
