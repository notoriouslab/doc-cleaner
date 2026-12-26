"""
Plain text (.txt) read as a book: hard-wrapped lines joined into paragraphs.

A .txt comes in two shapes. Most Chinese novels keep a paragraph on one line.
Others (Project Gutenberg, old BBS files) break every line at a fixed width;
shown line by line on a small screen, each breaks again and ends ragged.

The test and its numbers are Witch Reader's (lib/Txt/TxtScan.cpp, MIT), which
measured them on nine books. In doubt the lines stay as they are: a poem run
together is worse than a paragraph left in its lines.
"""
import re
import unicodedata

_MIN_LINES = 20
_MIN_COLUMNS = 60           # verse is as even as wrapped prose, but narrower
_MAX_COLUMNS = 100
_COUNT_CAP = 127
# A file may mark no paragraphs at all: past this many characters a paragraph
# ends with a sentence. The longest real one measured has 13,870.
_LONG_PARAGRAPH = 20_000
_SENTENCE_ENDS = tuple("。！？」』”.!?")

SPACE = " \t\u3000\u00a0\ufeff"
_WIDE = "WF"


def _columns(line):
    """Width of a line, at most _COUNT_CAP: two for an East Asian wide character."""
    n = 0
    for ch in line:
        n += 2 if unicodedata.east_asian_width(ch) in _WIDE else 0 if unicodedata.combining(ch) else 1
        if n >= _COUNT_CAP:
            return _COUNT_CAP
    return n


# Space inside a line that is not the double space after a sentence: columns.
_COLUMN_GAP_RE = re.compile(r"[^\s.!?:;\"”'’)][ \t]{2,}[^\s]")


def _looks_tabular(lines):
    """True for logs and tables: many lines open with a digit or mark, or have columns."""
    text = [ln.strip(SPACE) for ln in lines if ln.strip(SPACE)]
    marked = sum(1 for ln in text if ln[0] in "0123456789[|+#<{")
    columns = sum(1 for ln in text if _COLUMN_GAP_RE.search(ln[:200]))
    return marked * 2 >= len(text) or columns * 4 >= len(text)


def is_wrapped(lines):
    """True when the lines were broken at a fixed width of 60 to 100 columns."""
    widths = sorted(_columns(ln.rstrip()) for ln in lines if ln.strip(SPACE))
    if len(widths) < _MIN_LINES:
        return False
    wide = widths[min(len(widths) * 9 // 10, len(widths) - 1)]
    if _looks_tabular(lines):
        return False
    near = sum(1 for w in widths if 85 * wide <= 100 * w <= 110 * wide)
    return _MIN_COLUMNS <= wide <= _MAX_COLUMNS and near * 2 >= len(widths)


def join_wrapped(text, is_heading):
    """`text` with one line per paragraph, when it is hard-wrapped; else unchanged.

    A paragraph begins after a blank line, at a line that starts with space,
    after a short line that ends a sentence, and at a line `is_heading`
    accepts, which stays a line of its own. Two
    lines meet with a space, or with nothing next to a wide character.
    """
    lines = text.split("\n")
    if not is_wrapped(lines):
        return text
    widths = sorted(_columns(ln.rstrip()) for ln in lines if ln.strip(SPACE))
    short = widths[len(widths) * 9 // 10] * 3 // 4
    out, parts, size = [], [], 0

    def close():
        if parts:
            out.append("".join(parts))
            parts.clear()

    for line in lines:
        body = line.rstrip().strip(SPACE)
        if not body:
            close()
            out.append("")
        elif is_heading(re.sub(r"\s+", " ", body)):
            close()
            out.append(body)
        elif (not parts or line[0] in SPACE
              or size > _LONG_PARAGRAPH and parts[-1].endswith(_SENTENCE_ENDS)):
            close()
            parts.append(body)
            size = len(body)
        else:
            wide = (unicodedata.east_asian_width(parts[-1][-1]) in _WIDE
                    or unicodedata.east_asian_width(body[0]) in _WIDE)
            parts.append(body if wide else " " + body)
            size += len(body)
        if parts and body and body.endswith(_SENTENCE_ENDS) and _columns(line.rstrip()) < short:
            close()
    close()
    return "\n".join(out)
