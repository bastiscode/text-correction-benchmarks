import math
import sys

# bold yellow in terminals
HIGHLIGHT_START = "\x1b[1;33m"
HIGHLIGHT_END = "\x1b[0m"


# markdown table with one or more header rows, the cells (row, column) in
# highlight are highlighted if stdout is a terminal
def generate_table(
    headers: list[list[str]],
    data: list[list[str]],
    alignments: list[str] | None = None,
    highlight: set[tuple[int, int]] | None = None,
    max_column_width: int = 48
) -> str:
    assert headers, "expected at least one header row"
    assert len({len(header) for header in headers}) == 1, "expected all header rows to have the same length"
    header_length = len(headers[0])
    assert all(header_length == len(item) for item in data), \
        f"expected all data rows to have length {header_length}, but got {[len(item) for item in data]}"

    if alignments is None:
        alignments = ["left"] + ["right"] * (header_length - 1)
    if highlight is None or not sys.stdout.isatty():
        highlight = set()
    max_column_width = max(10, max_column_width)

    # markdown needs at least three - for a proper horizontal line
    column_widths = [
        min(max_column_width, max(3, *(len(h[i]) for h in headers), *(len(d[i]) for d in data)))
        for i in range(header_length)
    ]

    lines = [
        table_row(header, [False] * header_length, alignments, column_widths, max_column_width)
        for header in headers
    ]
    lines.append("| " + " | ".join("-" * w for w in column_widths) + " |")
    for i, item in enumerate(data):
        highlighted = [(i, j) in highlight for j in range(len(item))]
        lines.append(table_row(item, highlighted, alignments, column_widths, max_column_width))
    return "\n".join(lines)


def table_cell(s: str, alignment: str, width: int) -> str:
    if alignment == "left":
        return s.ljust(width)
    elif alignment == "right":
        return s.rjust(width)
    else:
        return s.center(width)


# cells longer than max_width are wrapped over multiple lines
def table_row(data: list[str], highlight: list[bool], alignments: list[str], widths: list[int], max_width: int) -> str:
    num_lines = max(math.ceil(len(d) / max_width) for d in data)
    lines = []
    for i in range(num_lines):
        cells = []
        for d, h, a, w in zip(data, highlight, alignments, widths):
            cell = table_cell(d[i * max_width:(i + 1) * max_width], a, w)
            cells.append(f"{HIGHLIGHT_START}{cell}{HIGHLIGHT_END}" if h else cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
