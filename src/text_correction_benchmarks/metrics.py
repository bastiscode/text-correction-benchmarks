import re
from bisect import bisect_left
from collections import Counter

from text_correction_benchmarks import text

# (f1, precision, recall)
F1 = tuple[float, float, float]
# (no errors and no changes, true positives, false positives, false negatives)
Counts = tuple[bool, int, int, int]

_ASCII_WHITESPACE = re.compile(r"[ \t\n\x0c\r]+")

# edit operations
_KEEP = 0
_DELETE = 1
_INSERT = 2
_REPLACE = 3


def _prepare(s: str) -> str:
    return text.normalize(text.clean(s))


def accuracy(predictions: list[str], targets: list[str]) -> float:
    """
    Fraction of predictions that equal their target (after cleaning and normalizing).
    """
    assert len(predictions) == len(targets), "expected the same number of predictions and targets"
    return sum(_prepare(p) == _prepare(t) for p, t in zip(predictions, targets)) / max(1, len(predictions))


def _f1(tp: int, fp: int, fn: int) -> F1:
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f1, precision, recall


def binary_f1(predictions: list[bool], targets: list[bool]) -> F1:
    assert len(predictions) == len(targets), "different number of predictions and targets"
    tp = sum(p and t for p, t in zip(predictions, targets))
    fp = sum(p and not t for p, t in zip(predictions, targets))
    fn = sum(not p and t for p, t in zip(predictions, targets))
    return _f1(tp, fp, fn)


def f1_from_counts(counts: list[Counts], sequence_averaged: bool) -> F1:
    """
    Micro-averaged or sequence-averaged F1, precision and recall from the
    counts of every sequence. In the sequence-averaged case, a sequence without
    errors and changes counts as perfect.
    """
    if not sequence_averaged:
        return _f1(sum(c[1] for c in counts), sum(c[2] for c in counts), sum(c[3] for c in counts))
    scores = [(1.0, 1.0, 1.0) if empty else _f1(tp, fp, fn) for empty, tp, fp, fn in counts]
    num = max(1, len(scores))
    return sum(s[0] for s in scores) / num, sum(s[1] for s in scores) / num, sum(s[2] for s in scores) / num


def edit_distance(a: list[str], b: list[str]) -> int:
    """
    Levenshtein distance between two sequences, computed with
    the bit-parallel algorithm of Myers (1999).
    """
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    peq: dict[str, int] = {}
    for i, c in enumerate(b):
        peq[c] = peq.get(c, 0) | (1 << i)
    full = (1 << m) - 1
    last = 1 << (m - 1)
    pv = full
    mv = 0
    score = m
    for c in a:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & full
        mh = pv & xh
        if ph & last:
            score += 1
        elif mh & last:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = (mh | ~(xv | ph)) & full
        mv = ph & xv
    return score


def mean_normalized_edit_distance(sequences: list[str], targets: list[str]) -> float:
    """
    Mean edit distance between the sequences and their targets (after cleaning
    and normalizing), normalized by the length of the longer one.
    """
    assert len(sequences) == len(targets), "expected the same number of sequences and targets"
    total = 0.0
    for s, t in zip(sequences, targets):
        s_chars = text.graphemes(_prepare(s))
        t_chars = text.graphemes(_prepare(t))
        total += edit_distance(s_chars, t_chars) / max(len(s_chars), len(t_chars), 1)
    return total / max(1, len(sequences))


def _banded_edit_operations(a: list[str], b: list[str], k: int) -> list[tuple[int, int, int]] | None:
    # edit operations of a minimal alignment, computed only for cells with
    # |i - j| <= k; returns None if the distance is larger than k (then the
    # alignment could leave the band). Cells with a distance <= k are exact
    # in the band, so the tie-breaking below is the same as for the full matrix.
    n = len(a)
    m = len(b)
    if abs(n - m) > k:
        return None
    inf = n + m + 1
    width = 2 * k + 1
    # row i holds the cells j in [i - k, i + k] at index j - i + k
    dist = [[inf] * width for _ in range(n + 1)]
    ops = [[_KEEP] * width for _ in range(n + 1)]
    for j in range(min(m, k) + 1):
        dist[0][j + k] = j
        ops[0][j + k] = _INSERT
    ops[0][k] = _KEEP
    a_ws = [text.is_whitespace(c) for c in a]
    b_ws = [text.is_whitespace(c) for c in b]
    for i in range(1, n + 1):
        prev = dist[i - 1]
        cur = dist[i]
        cur_ops = ops[i]
        a_char = a[i - 1]
        a_char_ws = a_ws[i - 1]
        j_start = max(0, i - k)
        j_end = min(m, i + k)
        for j in range(j_start, j_end + 1):
            idx = j - i + k
            if j == 0:
                cur[idx] = i
                cur_ops[idx] = _DELETE
                continue
            # prev row is shifted by one: cell (i - 1, j) is at idx + 1
            # and cell (i - 1, j - 1) at idx
            best = (prev[idx + 1] if idx + 1 < width else inf) + 1
            op = _DELETE
            cost = (cur[idx - 1] if idx > 0 else inf) + 1
            if cost < best:
                best = cost
                op = _INSERT
            if a_char == b[j - 1]:
                cost = prev[idx]
                if cost < best:
                    best = cost
                    op = _KEEP
            elif not a_char_ws and not b_ws[j - 1]:
                # whitespaces can only be inserted or deleted, not replaced
                cost = prev[idx] + 1
                if cost < best:
                    best = cost
                    op = _REPLACE
            cur[idx] = best
            cur_ops[idx] = op

    if dist[n][m - n + k] > k:
        return None

    edit_ops = []
    i = n
    j = m
    while i > 0 or j > 0:
        op = ops[i][j - i + k]
        if op == _KEEP:
            i -= 1
            j -= 1
        elif op == _INSERT:
            j -= 1
            edit_ops.append((_INSERT, i, j))
        elif op == _DELETE:
            i -= 1
            edit_ops.append((_DELETE, i, j))
        else:
            i -= 1
            j -= 1
            edit_ops.append((_REPLACE, i, j))
    edit_ops.reverse()
    return edit_ops


def edit_operations(a: list[str], b: list[str]) -> list[tuple[int, int, int]]:
    """
    Edit operations (operation, index in a, index in b) of a minimal
    alignment of a and b, where whitespaces can only be inserted or deleted.
    Ties are broken like in dtpu, preferring delete over insert over keep and replace.
    """
    # a common prefix does not change the distances or the ties in the rest of the matrix
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    a = a[prefix:]
    b = b[prefix:]
    if not a and not b:
        return []
    # the levenshtein distance is a lower bound of the distance here, and
    # two times it an upper bound, because a replacement can always
    # be done by a deletion and an insertion
    k = max(1, edit_distance(a, b))
    while (edit_ops := _banded_edit_operations(a, b, k)) is None:
        k *= 2
    return [(op, i + prefix, j + prefix) for op, i, j in edit_ops]


def _words(s: str) -> list[str]:
    return [w for w in _ASCII_WHITESPACE.split(s) if w]


def match_words(a: str, b: str) -> tuple[list[tuple[int, int]], int, int]:
    """
    Matching words (index in a, index in b) of a longest common
    subsequence of the words in a and b, and the number of words in both.
    """
    a_words = _words(a)
    b_words = _words(b)
    n = len(a_words)
    m = len(b_words)
    if a_words == b_words:
        # with the tie-breaking below, equal words are always matched
        return [(i, i) for i in range(n)], n, m
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    # 0 = delete, 1 = insert, 2 = match, 3 = no match
    ops = [[3] + [1] * m] + [[0] + [3] * m for _ in range(n)]
    for i in range(1, n + 1):
        prev = dist[i - 1]
        cur = dist[i]
        cur_ops = ops[i]
        a_word = a_words[i - 1]
        for j in range(1, m + 1):
            # on ties, the last of delete, insert and (no) match wins
            matching = a_word == b_words[j - 1]
            best = prev[j]
            op = 0
            if cur[j - 1] >= best:
                best = cur[j - 1]
                op = 1
            if prev[j - 1] + matching >= best:
                best = prev[j - 1] + matching
                op = 2 if matching else 3
            cur[j] = best
            cur_ops[j] = op

    matches = []
    i = n
    j = m
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == 0:
            i -= 1
        elif op == 1:
            j -= 1
        else:
            i -= 1
            j -= 1
            if op == 2:
                matches.append((i, j))
    matches.reverse()
    return matches, n, m


def edited_words(a: str, b: str) -> tuple[set[int], set[int]]:
    """
    Indices of the words in a and in b that are not part of the word matching.
    """
    matches, n, m = match_words(a, b)
    return set(range(n)) - {i for i, _ in matches}, set(range(m)) - {j for _, j in matches}


def _word_boundaries(chars: list[str]) -> list[tuple[int, int]]:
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


def _group_words(input: str, predicted: str, matching_pred: set[int]) -> set[int]:
    # input words that were correctly predicted, taking into account
    # that the prediction can split and merge input words
    input_chars = text.graphemes(input)
    pred_chars = text.graphemes(predicted)
    input_words = _word_boundaries(input_chars)
    input_word_ends = [end for _, end in input_words]
    merged_with_next = set()
    num_whitespaces_inserted: Counter[int] = Counter()
    for op, input_idx, pred_idx in edit_operations(input_chars, pred_chars):
        word_idx = bisect_left(input_word_ends, input_idx)
        if op == _DELETE and text.is_whitespace(input_chars[input_idx]):
            merged_with_next.add(word_idx)
        if op == _INSERT and text.is_whitespace(pred_chars[pred_idx]):
            num_whitespaces_inserted[word_idx] += 1

    correct = set()
    input_idx = 0
    pred_idx = 0
    while input_idx < len(input_words):
        merged_word = {input_idx}
        total_whitespaces_inserted = num_whitespaces_inserted[input_idx]
        while input_idx in merged_with_next:
            input_idx += 1
            merged_word.add(input_idx)
            total_whitespaces_inserted += num_whitespaces_inserted[input_idx]

        if all(idx in matching_pred for idx in range(pred_idx, pred_idx + total_whitespaces_inserted + 1)):
            correct.update(merged_word)

        input_idx += 1
        pred_idx += total_whitespaces_inserted + 1

    assert input_idx == len(input_words) and pred_idx == len(_word_boundaries(pred_chars))
    return correct


def _spelling_correction_counts(input: str, predicted: str, target: str) -> Counts:
    _, misspelled = edited_words(input, target)
    changed, _ = edited_words(input, predicted)
    matching_pred_target, _, _ = match_words(predicted, target)
    matching_pred = {pred_idx for pred_idx, _ in matching_pred_target}
    restored = {target_idx for _, target_idx in matching_pred_target}
    correct = _group_words(input, predicted, matching_pred)
    return (
        not misspelled and not changed,
        len(misspelled & restored),
        len(changed - correct),
        len(misspelled - restored),
    )


def spelling_correction_counts(inputs: list[str], predictions: list[str], targets: list[str]) -> list[Counts]:
    """
    Counts of the misspelled words that were restored (true positives), the
    changed words that were not correct (false positives), and the misspelled
    words that were not restored (false negatives) for every sequence.
    """
    assert len(inputs) == len(predictions) == len(targets), \
        "expected the same number of input, predicted and target sequences"
    return [
        _spelling_correction_counts(_prepare(ipt), _prepare(pred), _prepare(tgt))
        for ipt, pred, tgt in zip(inputs, predictions, targets)
    ]


def spelling_correction_f1(
    inputs: list[str],
    predictions: list[str],
    targets: list[str],
    sequence_averaged: bool = True
) -> F1:
    return f1_from_counts(spelling_correction_counts(inputs, predictions, targets), sequence_averaged)


def _whitespace_correction_counts(input: str, predicted: str, target: str) -> Counts:
    gt = {(i, op) for i, op in enumerate(text.whitespace_operations(input, target)) if op != 0}
    pr = {(i, op) for i, op in enumerate(text.whitespace_operations(input, predicted)) if op != 0}
    return not gt and not pr, len(gt & pr), len(pr - gt), len(gt - pr)


def whitespace_correction_counts(inputs: list[str], predictions: list[str], targets: list[str]) -> list[Counts]:
    """
    Counts of the correctly predicted (true positives), wrongly predicted (false
    positives) and missed (false negatives) whitespace insertions and deletions
    for every sequence.
    """
    assert len(inputs) == len(predictions) == len(targets), \
        "expected the same number of input, predicted and target sequences"
    return [
        _whitespace_correction_counts(_prepare(ipt), _prepare(pred), _prepare(tgt))
        for ipt, pred, tgt in zip(inputs, predictions, targets)
    ]


def whitespace_correction_f1(
    inputs: list[str],
    predictions: list[str],
    targets: list[str],
    sequence_averaged: bool = True
) -> F1:
    return f1_from_counts(whitespace_correction_counts(inputs, predictions, targets), sequence_averaged)
