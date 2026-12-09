import pytest

from text_correction_benchmarks import text


def test_graphemes() -> None:
    assert text.graphemes("a test") == ["a", " ", "t", "e", "s", "t"]
    assert text.graphemes("a\r\nb") == ["a", "\r\n", "b"]
    assert text.graphemes("a\u0308b\U0001f44b\U0001f3fd") == ["a\u0308", "b", "\U0001f44b\U0001f3fd"]
    assert text.graphemes("") == []


def test_is_whitespace() -> None:
    whitespaces = [" ", "\t", "\n", "\r\n", "\xa0",
                   "\u1680", "\u2003", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"]
    assert all(text.is_whitespace(c) for c in whitespaces)
    assert not any(text.is_whitespace(c) for c in ["a", "\x1c", "\u200b", "a "])


def test_clean() -> None:
    assert text.clean("  this\t is \n a test sentence  ") == "this is a test sentence"
    assert text.clean("\u3000this\xa0is \u2028 \xe4\u2003test\u205f") == "this is \xe4 test"
    assert text.clean("") == ""


def test_normalize() -> None:
    assert text.normalize("\ufb01 \u2460 \u212b") == "fi 1 \xc5"
    assert text.normalize("\xc5", "nfd") == "A\u030a"
    with pytest.raises(ValueError):
        text.normalize("test", "NFX")
