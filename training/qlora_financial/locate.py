"""Find where a number sits in a report table, for the v4 answer format's "Values:" lines
("- net sales, 2019 = 276"): the row's label (its first cell) and the column's label (the nearest
heading above it). Tables are lists of rows of cell strings, as in FinQA / ConvFinQA / TAT-QA.
"""

import math
import re

_CELL = re.compile(r"^\(?-?\d[\d,]*\.?\d*\)?$")


def cell_value(cell: str):
    """'$ 1,276' -> 1276.0, '(14,299)' -> -14299.0 (brackets = negative), '12.5%' -> 12.5;
    None for text, '-' or an empty cell."""
    s = re.sub(r"[$\s%]|million|billion|thousand", "", str(cell), flags=re.I)
    if not _CELL.match(s):
        return None
    value = float(s.strip("()").replace(",", ""))
    return -value if s.startswith("(") and s.endswith(")") else value


def find_cells(number: float, table, rows=None) -> list:
    """(row, column) of every data cell equal to `number` in size (programs drop the brackets),
    first column excluded (it holds labels); `rows` narrows the search to known rows."""
    out = []
    for i, row in enumerate(table):
        if rows is not None and i not in rows:
            continue
        for j, cell in enumerate(row[1:], 1):
            v = cell_value(cell)
            if v is not None and math.isclose(abs(v), abs(number), rel_tol=1e-9, abs_tol=1e-12):
                out.append((i, j))
    return out


def _clean_label(text: str) -> str:
    """v4.1: no numbers in a label except years ('2019') and dates ('12/31/2012'): a stray '$ 201808' or '( 1 )' footnote in
    a label taught the v4 model to pick wrong numbers."""
    words = [w for w in str(text).split() if not re.search(r"\d", w) or re.fullmatch(r"((19|20)\d\d|\d{1,2}/\d{1,2}/\d{2,4})[,.:]?", w)]
    s = re.sub(r"\(\s*\)|(?<!\S)\$(?!\S)", " ", " ".join(words))
    return " ".join(s.split())


def label(table, i: int, j: int) -> str:
    """'<row label>, <column heading>': the column heading is the nearest non-empty cell above, in
    a heading row (empty first cell) or the top row."""
    heading = ""
    for k in range(i - 1, -1, -1):
        cell = str(table[k][j]).strip() if j < len(table[k]) else ""
        if cell and (k == 0 or not str(table[k][0]).strip()):
            heading = cell
            break
    return f"{_clean_label(table[i][0])}, {_clean_label(heading)}".strip(", ")


def _in_text(number: float, text: str):
    """The few words up to and including `number` in the text, or None."""
    words = text.split()
    for k, w in enumerate(words):
        v = cell_value(w.rstrip(".,;:"))
        if v is not None and math.isclose(abs(v), abs(number), rel_tol=1e-9):
            return " ".join(words[max(0, k - 4):k + 1]).rstrip(".,;:")
    return None


def values_lines(numbers, table, text: str = "", rows=None) -> list:
    """v4 'Values:' lines for the numbers a calculation uses, as written ('5,829', '6.625%'):
    '- <row>, <column> = n' when exactly one table cell holds it (`rows`, e.g. FinQA's gold rows,
    decides between several), '- from the text = n' when only the text has it, else
    '- n' (several cells and nothing to decide, or not found: no guess)."""
    out = []
    for s in numbers:
        n = float(s.replace(",", "").rstrip("%"))
        cells = (find_cells(n, table, rows) if rows else []) or find_cells(n, table)
        if len(cells) == 1:
            out.append(f"- {label(table, *cells[0])} = {s}")
        elif not cells and _in_text(n, text):
            out.append(f"- from the text = {s}")  # v4.1: no quote (quotes carried other numbers)
        else:
            out.append(f"- {s}")
    return out
