import re
from bisect import bisect_left
from collections import Counter

from text_correction_benchmarks import text

# (f1, precision, recall)
F1 = tuple[float, float, float]
# (no errors and no changes, true positives, false positives, false negatives)
Counts = tuple[bool, int, int, int]

# words like rust's split_ascii_whitespace, which unlike python does not split on \x0b
WORD = re.compile(r"[^ \t\n\x0c\r]+")

# edit and whitespace operations
KEEP = 0
INSERT = 1
DELETE = 2
REPLACE = 3


def prepare(s: str) -> str:
    return text.normalize(text.clean(s))


# fraction of predictions that equal their target after cleaning and normalizing
def accuracy(predictions: list[str], targets: list[str]) -> float:
    assert len(predictions) == len(targets), "expected the same number of predictions and targets"
    return sum(prepare(p) == prepare(t) for p, t in zip(predictions, targets)) / max(1, len(predictions))


def f1_score(tp: int, fp: int, fn: int) -> F1:
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f1, precision, recall


def binary_f1(predictions: list[bool], targets: list[bool]) -> F1:
    assert len(predictions) == len(targets), "expected the same number of predictions and targets"
    tp = sum(p and t for p, t in zip(predictions, targets))
    fp = sum(p and not t for p, t in zip(predictions, targets))
    fn = sum(not p and t for p, t in zip(predictions, targets))
    return f1_score(tp, fp, fn)


# micro or sequence-averaged f1, sequence-averaged counts a sequence
# without errors and changes as perfect
def f1_from_counts(counts: list[Counts], sequence_averaged: bool) -> F1:
    if not sequence_averaged:
        return f1_score(sum(c[1] for c in counts), sum(c[2] for c in counts), sum(c[3] for c in counts))
    scores = [(1.0, 1.0, 1.0) if empty else f1_score(tp, fp, fn) for empty, tp, fp, fn in counts]
    num = max(1, len(scores))
    return sum(s[0] for s in scores) / num, sum(s[1] for s in scores) / num, sum(s[2] for s in scores) / num


# distance and operation matrices of an alignment of a and b like in dtpu, but only with
# the cells (i, j) where j is at most k away from i; on ties delete wins over insert and
# insert over keep and replace
def banded_edit_matrices(
    a: list[str], b: list[str], k: int, whitespace_insert_delete_only: bool
) -> tuple[list[list[int]], list[list[int]]]:
    n = len(a)
    m = len(b)
    # row i holds cell (i, j) at index j - i + k + 1, and one more cell on both sides
    # of the band that keeps this distance, so it is never chosen
    inf = n + m + 1
    dist = [[inf] * (2 * k + 3) for _ in range(n + 1)]
    ops = [[KEEP] * (2 * k + 3) for _ in range(n + 1)]
    for j in range(min(m, k) + 1):
        dist[0][j + k + 1] = j
        ops[0][j + k + 1] = INSERT
    a_ws = [whitespace_insert_delete_only and text.is_whitespace(c) for c in a]
    b_ws = [whitespace_insert_delete_only and text.is_whitespace(c) for c in b]
    for i in range(1, n + 1):
        prev = dist[i - 1]
        cur = dist[i]
        if i <= k:
            cur[k + 1 - i] = i
            ops[i][k + 1 - i] = DELETE
        for j in range(max(1, i - k), min(m, i + k) + 1):
            # cell (i, j) is at idx in row i, (i - 1, j) at idx + 1 and (i - 1, j - 1)
            # at idx in row i - 1, and (i, j - 1) at idx - 1 in row i
            idx = j - i + k + 1
            best = prev[idx + 1] + 1
            op = DELETE
            if cur[idx - 1] + 1 < best:
                best = cur[idx - 1] + 1
                op = INSERT
            if a[i - 1] == b[j - 1]:
                if prev[idx] < best:
                    best = prev[idx]
                    op = KEEP
            elif not a_ws[i - 1] and not b_ws[j - 1]:
                if prev[idx] + 1 < best:
                    best = prev[idx] + 1
                    op = REPLACE
            cur[idx] = best
            ops[i][idx] = op
    return dist, ops


# distance and operations (in rows as above) of an alignment of a and b, and the band width k;
# every path to a cell with distance at most k stays in the band, so if the distance of a
# and b is at most k, the band gives the same alignment as the full matrices
def edit_matrices(
    a: list[str], b: list[str], whitespace_insert_delete_only: bool
) -> tuple[int, list[list[int]], int]:
    n = len(a)
    m = len(b)
    # the distance is at least the length difference
    k = max(1, abs(n - m))
    while True:
        dist, ops = banded_edit_matrices(a, b, k, whitespace_insert_delete_only)
        distance = dist[n][m - n + k + 1]
        if distance <= k:
            return distance, ops, k
        k *= 2


# levenshtein distance between a and b
def edit_distance(a: list[str], b: list[str]) -> int:
    distance, _, _ = edit_matrices(a, b, whitespace_insert_delete_only=False)
    return distance


# mean edit distance between the cleaned and normalized sequences and
# targets, normalized by the length of the longer one
def mean_normalized_edit_distance(sequences: list[str], targets: list[str]) -> float:
    assert len(sequences) == len(targets), "expected the same number of sequences and targets"
    total = 0.0
    for s, t in zip(sequences, targets):
        s_chars = text.graphemes(prepare(s))
        t_chars = text.graphemes(prepare(t))
        total += edit_distance(s_chars, t_chars) / max(len(s_chars), len(t_chars), 1)
    return total / max(1, len(sequences))


# edit operations (operation, index in a, index in b) that turn a into b,
# where whitespaces can only be inserted or deleted, not replaced
def edit_operations(a: list[str], b: list[str]) -> list[tuple[int, int, int]]:
    _, ops, k = edit_matrices(a, b, whitespace_insert_delete_only=True)
    edit_ops = []
    i = len(a)
    j = len(b)
    while i > 0 or j > 0:
        op = ops[i][j - i + k + 1]
        if op == INSERT:
            j -= 1
        elif op == DELETE:
            i -= 1
        else:
            i -= 1
            j -= 1
        if op != KEEP:
            edit_ops.append((op, i, j))
    edit_ops.reverse()
    return edit_ops


# whitespace operations (KEEP, INSERT or DELETE) for every character of from_str
# that turn it into to_str, both must be cleaned and differ only in whitespace
def whitespace_operations(from_str: str, to_str: str) -> list[int]:
    from_chars = text.graphemes(from_str)
    to_chars = text.graphemes(to_str)
    ops = []
    to_idx = 0
    for from_char in from_chars:
        to_char = to_chars[to_idx] if to_idx < len(to_chars) else None
        if to_char is not None and from_char == to_char:
            ops.append(KEEP)
            to_idx += 1
        elif to_char is not None and text.is_whitespace(to_char):
            ops.append(INSERT)
            to_idx += 2
        elif text.is_whitespace(from_char):
            ops.append(DELETE)
        else:
            raise ValueError(
                "inputs must only differ in whitespace and must not contain multiple "
                "consecutive, leading or trailing whitespaces, clean them first:\n"
                f"from: '{from_str}'\nto  : '{to_str}'"
            )
    return ops


def split_words(s: str) -> list[str]:
    return WORD.findall(s)


# matching words (index in a, index in b) of a longest common subsequence
# of the words in a and b, and the number of words in both
def match_words(a: str, b: str) -> tuple[list[tuple[int, int]], int, int]:
    a_words = split_words(a)
    b_words = split_words(b)
    n = len(a_words)
    m = len(b_words)
    if a_words == b_words:
        # with the tie-breaking below, equal words are always matched
        return [(i, i) for i in range(n)], n, m
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    # KEEP is a match, REPLACE two words that do not match
    ops = [[REPLACE] + [INSERT] * m] + [[DELETE] + [REPLACE] * m for _ in range(n)]
    for i in range(1, n + 1):
        prev = dist[i - 1]
        cur = dist[i]
        cur_ops = ops[i]
        a_word = a_words[i - 1]
        for j in range(1, m + 1):
            # on ties, the last of delete, insert and (no) match wins
            matching = a_word == b_words[j - 1]
            best = prev[j]
            op = DELETE
            if cur[j - 1] >= best:
                best = cur[j - 1]
                op = INSERT
            if prev[j - 1] + matching >= best:
                best = prev[j - 1] + matching
                op = KEEP if matching else REPLACE
            cur[j] = best
            cur_ops[j] = op

    matches = []
    i = n
    j = m
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == DELETE:
            i -= 1
        elif op == INSERT:
            j -= 1
        else:
            i -= 1
            j -= 1
            if op == KEEP:
                matches.append((i, j))
    matches.reverse()
    return matches, n, m


# indices of the words in a and in b that are not part of the word matching
def edited_words(a: str, b: str) -> tuple[set[int], set[int]]:
    matches, n, m = match_words(a, b)
    return set(range(n)) - {i for i, _ in matches}, set(range(m)) - {j for _, j in matches}


# (start, end) of every word in a list of characters
def word_boundaries(chars: list[str]) -> list[tuple[int, int]]:
    boundaries = []
    start = None
    for idx, char in enumerate(chars):
        if text.is_whitespace(char):
            if start is not None:
                boundaries.append((start, idx))
                start = None
        elif start is None:
            start = idx
    if start is not None:
        boundaries.append((start, len(chars)))
    return boundaries


# input words that were correctly predicted, taking into account
# that the prediction can split and merge input words
def group_words(ipt: str, pred: str, matching_pred: set[int]) -> set[int]:
    input_chars = text.graphemes(ipt)
    pred_chars = text.graphemes(pred)
    input_words = word_boundaries(input_chars)
    input_word_ends = [end for _, end in input_words]
    merged_with_next = set()
    num_whitespaces_inserted: Counter[int] = Counter()
    for op, input_idx, pred_idx in edit_operations(input_chars, pred_chars):
        word_idx = bisect_left(input_word_ends, input_idx)
        if op == DELETE and text.is_whitespace(input_chars[input_idx]):
            merged_with_next.add(word_idx)
        if op == INSERT and text.is_whitespace(pred_chars[pred_idx]):
            num_whitespaces_inserted[word_idx] += 1

    correct = set()
    input_idx = 0
    pred_idx = 0
    while input_idx < len(input_words):
        first_idx = input_idx
        total_whitespaces_inserted = num_whitespaces_inserted[input_idx]
        while input_idx in merged_with_next:
            input_idx += 1
            total_whitespaces_inserted += num_whitespaces_inserted[input_idx]

        num_pred_words = total_whitespaces_inserted + 1
        if matching_pred.issuperset(range(pred_idx, pred_idx + num_pred_words)):
            correct.update(range(first_idx, input_idx + 1))

        input_idx += 1
        pred_idx += num_pred_words

    assert input_idx == len(input_words) and pred_idx == len(word_boundaries(pred_chars))
    return correct


# per sequence: misspelled words that were restored (true positives), changed words
# that are not correct (false positives) and misspelled words not restored (false negatives)
def spelling_correction_counts(inputs: list[str], predictions: list[str], targets: list[str]) -> list[Counts]:
    assert len(inputs) == len(predictions) == len(targets), \
        "expected the same number of input, predicted and target sequences"
    counts = []
    for ipt, pred, tgt in zip(inputs, predictions, targets):
        ipt, pred, tgt = prepare(ipt), prepare(pred), prepare(tgt)
        _, misspelled = edited_words(ipt, tgt)
        changed, _ = edited_words(ipt, pred)
        matching_pred_target, _, _ = match_words(pred, tgt)
        matching_pred = {pred_idx for pred_idx, _ in matching_pred_target}
        restored = {tgt_idx for _, tgt_idx in matching_pred_target}
        correct = group_words(ipt, pred, matching_pred)
        counts.append((
            not misspelled and not changed,
            len(misspelled & restored),
            len(changed - correct),
            len(misspelled - restored),
        ))
    return counts


def spelling_correction_f1(
    inputs: list[str],
    predictions: list[str],
    targets: list[str],
    sequence_averaged: bool = True
) -> F1:
    return f1_from_counts(spelling_correction_counts(inputs, predictions, targets), sequence_averaged)


# per sequence: correctly predicted (true positives), wrongly predicted (false positives)
# and missed (false negatives) whitespace insertions and deletions
def whitespace_correction_counts(inputs: list[str], predictions: list[str], targets: list[str]) -> list[Counts]:
    assert len(inputs) == len(predictions) == len(targets), \
        "expected the same number of input, predicted and target sequences"
    counts = []
    for ipt, pred, tgt in zip(inputs, predictions, targets):
        ipt, pred, tgt = prepare(ipt), prepare(pred), prepare(tgt)
        gt = {(i, op) for i, op in enumerate(whitespace_operations(ipt, tgt)) if op != KEEP}
        pr = {(i, op) for i, op in enumerate(whitespace_operations(ipt, pred)) if op != KEEP}
        counts.append((not gt and not pr, len(gt & pr), len(pr - gt), len(gt - pr)))
    return counts


def whitespace_correction_f1(
    inputs: list[str],
    predictions: list[str],
    targets: list[str],
    sequence_averaged: bool = True
) -> F1:
    return f1_from_counts(whitespace_correction_counts(inputs, predictions, targets), sequence_averaged)
