import re
import unicodedata

import regex

# characters with the unicode White_Space property, str.isspace() would
# additionally treat the separators \x1c-\x1f as whitespace
WHITESPACE = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680"
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "\u2028\u2029\u202f\u205f\u3000"
)
WHITESPACE_SET = frozenset(WHITESPACE)
ASCII_WORD = re.compile(r"[^\t\n\x0b\x0c\r ]+")
GRAPHEME = regex.compile(r"\X")
NORMALIZATIONS = {"NFC", "NFD", "NFKC", "NFKD"}


# extended grapheme clusters of a string
def graphemes(s: str) -> list[str]:
    # in ascii text every character is its own grapheme cluster, except for \r\n
    if s.isascii() and "\r\n" not in s:
        return list(s)
    return GRAPHEME.findall(s)


def is_whitespace(g: str) -> bool:
    return WHITESPACE_SET.issuperset(g)


# removes leading and trailing whitespace and replaces all other whitespace runs with a single space
def clean(s: str) -> str:
    if s.isascii():
        return " ".join(ASCII_WORD.findall(s))

    output = []
    last_was_whitespace = False
    for g in graphemes(s):
        stripped = g.strip(WHITESPACE)
        if not stripped:
            last_was_whitespace = True
            continue
        if last_was_whitespace and output:
            output.append(" ")
        last_was_whitespace = False
        output.append(stripped)
    return "".join(output)


# applies the unicode normalization to every grapheme cluster individually
def normalize(s: str, form: str = "NFKC") -> str:
    form = form.upper()
    if form not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {form}")
    if s.isascii():
        return s
    return "".join(unicodedata.normalize(form, g) for g in graphemes(s))
