import re
import unicodedata

import regex

# characters with the Unicode White_Space property, str.isspace() would
# additionally treat the separators \x1c-\x1f as whitespace
WHITESPACE = (
    "\t\n\x0b\x0c\r \x85\xa0 "
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "    　"
)
_WHITESPACE_SET = frozenset(WHITESPACE)
_ASCII_WHITESPACE = re.compile(r"[\t\n\x0b\x0c\r ]+")
_GRAPHEME = regex.compile(r"\X")


def graphemes(s: str) -> list[str]:
    """
    Splits a string into extended grapheme clusters.
    """
    # in ascii text every character is its own grapheme cluster,
    # except for \r\n which is a single cluster
    if s.isascii() and "\r\n" not in s:
        return list(s)
    return _GRAPHEME.findall(s)


def is_whitespace(g: str) -> bool:
    return all(c in _WHITESPACE_SET for c in g)


def clean(s: str) -> str:
    """
    Removes leading and trailing whitespace and replaces
    all other whitespace runs with a single space.
    """
    if s.isascii():
        return " ".join(part for part in _ASCII_WHITESPACE.split(s) if part)

    output = []
    last_was_whitespace = False
    for g in graphemes(s):
        if is_whitespace(g):
            last_was_whitespace = True
            continue
        elif last_was_whitespace and output:
            output.append(" ")
        last_was_whitespace = False
        output.append(g.strip(WHITESPACE))
    return "".join(output)


def normalize(s: str, form: str = "NFKC") -> str:
    """
    Applies the given unicode normalization (NFC, NFD, NFKC or NFKD)
    to every grapheme cluster individually.
    """
    form = form.upper()
    if form not in {"NFC", "NFD", "NFKC", "NFKD"}:
        raise ValueError(f"unknown normalization {form}")
    if s.isascii():
        return s
    return "".join(unicodedata.normalize(form, g) for g in graphemes(s))


def whitespace_operations(from_str: str, to_str: str) -> list[int]:
    """
    Returns the whitespace operations (0 = keep, 1 = insert, 2 = delete)
    that turn from_str into to_str. Both strings must be cleaned.
    """
    from_chars = graphemes(from_str)
    to_chars = graphemes(to_str)
    ops = []
    to_idx = 0
    for from_char in from_chars:
        to_char = to_chars[to_idx] if to_idx < len(to_chars) else None
        if to_char is not None and from_char == to_char:
            ops.append(0)
            to_idx += 1
        elif to_char is not None and is_whitespace(to_char):
            ops.append(1)
            to_idx += 2
        elif is_whitespace(from_char):
            ops.append(2)
        else:
            raise ValueError(
                "inputs must only differ in whitespace and must not contain multiple "
                "consecutive, leading or trailing whitespaces, clean them first:\n"
                f"from: \"{from_str}\"\nto  : \"{to_str}\""
            )
    return ops
