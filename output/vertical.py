"""
Vertical novel EPUB renderer: Chinese text set top-to-bottom, columns and
pages running right to left.

Input is the plain text a parser produced: either Markdown-headed (the EPUB
parser emits `# title`, `作者：…`, then one `## heading` per chapter) or a raw
`.txt` novel whose chapters start with lines such as `第12章 標題`. The book is
split into volumes and chapters (any Chinese conversion was already done
upstream, see output/zhconvert.py) and written as an EPUB 3 with:

- one XHTML file per chapter, plus a title page and one page per volume;
- a two-level table of contents (volume → chapter) in nav.xhtml and toc.ncx;
- `page-progression-direction="rtl"` on the spine and `writing-mode:
  vertical-rl` in the stylesheet, so readers that honour either set it
  vertically (Witch Reader needs a CJK language tag plus one of the two);
- curly quotes mapped to corner brackets; ： ； and Latin/digit runs of up to
  3 characters set upright in one cell (`text-combine-upright`), longer
  numbers in fullwidth forms, longer words left sideways, and three or more
  dots as ⋯⋯ (see _upright).

Paragraphs are escaped and wrapped in `<p>` directly. They never go through
the Markdown renderer: a novel line that starts with `#`, `-` or `1.` is text.
Standard library only; opencc is reached through zhconvert when a conversion runs.
"""
import datetime
import io
import itertools
import os
import re
import uuid
import zipfile

from output import images as pictures
from output.epub import _xml_escape
from output.plaintext import head_author, verse_test
from output.zhconvert import convert as zh_convert
from output.zhconvert import script_of

# Digits a chapter or volume number can be written with (Arabic, full-width,
# Chinese in both scripts).
_NUM = "0-9０-９零〇○一二三四五六七八九十百千两兩廿卅"

# What may follow a heading's number: a separator and a title of up to 40
# characters, or (第一章空屋) a short title with no punctuation, so a sentence
# such as 第一回合發出的…… or 第二節課後…… is not taken for a heading.
_HEADING_TAIL = r"(?:$|[\s　:：·、.．-].{0,40}$|[^\s　，。、！？；：,.!?;:…—]{1,12}$)"
# A chapter heading line: 第12章 / 第十二回 / 第0001章 標題 / 第一章：標題.
CHAPTER_RE = re.compile(rf"^第[{_NUM}]+[章回节節]" + _HEADING_TAIL)
# Headings without a number: 序章 / 楔子 / 尾聲 / 後記 / 完本感言 / 番外 / 番外三.
SPECIAL_RE = re.compile(rf"^(?:序章|楔子|引子|尾声|尾聲|后记|後記|终章|終章|完本感言|完结感言|完結感言|番外[{_NUM}]*)" + _HEADING_TAIL)
# A volume line: 第一卷 / 第2部 標題 / 第一部小丑 / 第一部分 (部分 is one word).
VOLUME_RE = re.compile(rf"^第[{_NUM}]+(?:部分|[卷部篇集])" + _HEADING_TAIL)
# 第一部完 closes a volume; it is text, not a new volume.
_VOLUME_END_RE = re.compile(rf"^第[{_NUM}]+[卷部篇集]\s*(?:完|终|終|完结|完結|结束|結束|大结局|大結局)$")
# A heading line with nothing after the unit (第一章, 第一部, 番外), whose title
# a .txt may put on the next line.
_BARE_HEADING_RE = re.compile(
    rf"^(?:第[{_NUM}]+[章回节節卷部篇集]|序章|楔子|引子|尾声|尾聲|后记|後記|终章|終章|完本感言|完结感言|完結感言|番外[{_NUM}]*)$"
)
# Space between number and title (第一部小丑 → 第一部 小丑)
_NUMBER_TITLE_RE = re.compile(rf"^(第[{_NUM}]+(?:部分|部(?!分)|[章回节節卷篇集]))(?=[^\s:：·、.．-])")
# A title may hold commas (一個恩賜，或者，一個詛咒) but not a full stop.
_TITLE_LINE_BAD = set("。；")
# Chapter titles may end in ？ ！ 」 (第62章 送命題？), so only these mark a sentence.
_SENTENCE_END = ("。", "，", "；")

# More headings a .txt may use, after Witch Reader's lib/Txt/TxtHeading.cpp
# (MIT). Only for .txt: in a report 前言 or "Chapter 1" may be anything. What
# follows the number or word is checked closely (第三話, not 第三幕僚).
_TXT_TAIL = rf"[{_NUM}]{{0,4}}(?:$|[\s　:：(（].{{0,40}}$)"
_ROMAN = r"(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
# After the number: the end, a colon, or a title, which has no lower-case start
# ("Chapter 1 was the longest" and "part of it" are text).
_EN_TAIL = r"(?:$|[:：\]]|[.–—\s-]+(?![.–—\s-])(?![(\"'“‘]*[a-zà-ÿ]))"
_EN_NUM = rf"\s+(?:\d+|{_ROMAN}|{_ROMAN.lower()}){_EN_TAIL}"
_TXT_CHAPTER_RE = re.compile(
    rf"^(?:第[{_NUM}]+[话話幕折則则](?:$|[\s　:：·、.．—(（-].{{0,40}}$|[《「『“][^》」』”]{{1,40}}[》」』”]$)"
    rf"|(?:序幕|序言|序|前言|番外篇){_TXT_TAIL}"
    rf"|(?:Chapter|CHAPTER|chapter){_EN_NUM}"
    r"|(?:Prologue|PROLOGUE|Epilogue|EPILOGUE|Preface|PREFACE)(?:$|[:：.]\s*$|[:：.\s]+(?![:：.\s])(?![a-zà-ÿ])))")
_TXT_VOLUME_RE = re.compile(rf"^(?:Part|PART|part|Book|BOOK|book){_EN_NUM}")
_TXT_HEADING_COLUMNS = 80
# What two headings of one chapter share, however the title is written.
_HEADING_NUMBER_RE = re.compile(rf"^(?:第[{_NUM}]+\w|[A-Za-z]+\s+[0-9A-Za-z]+)")
# Volume lines from wide to narrow: 第一部 over 第一卷, Book over Part.
_VOLUME_RANKS = ((3, re.compile(rf"^(?:第[{_NUM}]+部|Book\b)", re.IGNORECASE)),
                 (2, re.compile(rf"^(?:第[{_NUM}]+卷|Part\b)", re.IGNORECASE)))


def _volume_rank(line):
    return next((rank for rank, pattern in _VOLUME_RANKS if pattern.match(line)), 1)


def _heading_number(title):
    m = _HEADING_NUMBER_RE.match(title)
    return m.group(0).lower() if m else None


def _is_txt_heading(line, pattern):
    return (len(line) <= _TXT_HEADING_COLUMNS and bool(pattern.match(line))
            and not line.endswith(_SENTENCE_END + (",", ";", "、")))


_TOC_TITLE_RE = re.compile(r"^(目[录錄]|contents?)", re.IGNORECASE)

# “ ” ‘ ’ → 「 」『 』. An apostrophe between two Latin letters (don’t) stays.
_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])’(?=[A-Za-z])")
_APOSTROPHE_MARK = "\uE000"
_QUOTE_MAP = str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』"})

# Latin letters, digits and ASCII marks run sideways in a vertical column (UAX
# #50 class R), and so do ： and ； (class Tr: a reader without vertical forms,
# such as Witch Reader, turns them on their side). A short ASCII run is set
# upright in one cell (tate-chu-yoko): any run of up to 3 characters with a
# letter or digit in it (NFT, 23%, 1.5), so a run is treated the same whatever
# it holds. A longer one with a letter in it is a word and keeps running
# sideways; any other (numbers, marks) goes fullwidth, one upright character
# per cell. ： and ； get a cell of their own, upright, as Taiwan sets them.
# Witch Reader combines a run of at most 4 characters whose width fits in
# 2 em and leaves a wider one sideways itself; Apple Books squeezes any run
# into the cell. Three or more dots are an ellipsis, set as ⋯⋯ (two cells),
# not a column of fullwidth full stops.
_ASCII_RUN_RE = re.compile(r"[!-~]+(?:’[!-~]+)*|[：；]")
_TCY_MAX = 3
_DOTS_RE = re.compile(r"\.{3,}")
# , ; ! ? at either end of a run belong to the sentence, not to the run: they
# are set apart, fullwidth, so "FB," is FB in its cell and then ，.
_EDGE_MARKS_RE = re.compile(r"^([,;!?]*)(.*?)([,;!?]*)$", re.DOTALL)
_FULLWIDTH = {c: c + 0xFEE0 for c in range(0x21, 0x7F)}

_LEADING_ZEROS_RE = re.compile(r"^第0+(?=\d)")
_SPACES_RE = re.compile(r"[\s\u3000]+")

FRONT_TITLE = "前言"

# In a vertical column a picture in the text is as wide as the column.
_PICTURE_CSS = """\
img.inline {
  width: 1em;
  height: auto;
}
"""

# A line with no letter, digit or CJK character (* * *, ———, ～～～) is decoration.
_DECORATION_RE = re.compile(r"^[^\w\u3400-\u9fff]+$")

class Chapter:
    def __init__(self, title, start=None):
        self.title = title
        self.paras = []
        self.start = start        # index of its heading among raw_lines(text)


class Verse(str):
    """A paragraph that is a line of verse (output/plaintext.py)."""


class Volume:
    def __init__(self, name):
        self.name = name          # None: chapters that belong to no named volume
        self.chapters = []


class Book:
    def __init__(self, title, author=""):
        self.title = title
        self.author = author
        self.front = []           # paragraphs before the first chapter
        self.volumes = []
        # Where the structure sits in raw_lines(text), for a writer that keeps
        # the original lines (the regular EPUB): every chapter in the order it
        # was found, dropped contents listings included, and the indexes of
        # lines the structure took (volume lines, titles joined to a heading).
        self.found = []
        self.taken = set()

    def chapters(self):
        return [c for v in self.volumes for c in v.chapters]


# ── text conversion ─────────────────────────────────────────────────────────────

def convert_quotes(text):
    """Map curly quotes to corner brackets, character by character."""
    text = _APOSTROPHE_RE.sub(_APOSTROPHE_MARK, text)
    return text.translate(_QUOTE_MAP).replace(_APOSTROPHE_MARK, "’")


def _clean_heading(title):
    title = _SPACES_RE.sub(" ", title).strip()
    title = _LEADING_ZEROS_RE.sub("第", title)
    return _NUMBER_TITLE_RE.sub(r"\1 ", title)


def _is_chapter_line(line, txt=False):
    """Whether a line heads a chapter; `txt` adds the headings of a .txt."""
    return (bool(CHAPTER_RE.match(line) or SPECIAL_RE.match(line)) and not line.endswith(_SENTENCE_END)
            or txt and _is_txt_heading(line, _TXT_CHAPTER_RE))


def _is_volume_line(line, txt=False):
    return (bool(VOLUME_RE.match(line)) and not _VOLUME_END_RE.match(line)
            and not line.endswith(_SENTENCE_END)
            or txt and _is_txt_heading(line, _TXT_VOLUME_RE))


def join_wrapped_txt(text):
    """The text of a .txt with hard-wrapped lines joined (output/plaintext.py)."""
    from output.plaintext import join_wrapped
    return join_wrapped("\n".join(raw_lines(text)),
                        lambda ln: _is_chapter_line(ln, True) or _is_volume_line(ln, True))


def _is_title_line(line, txt=False):
    """A short line that can be the title under a bare heading (第一章 / 绯红)."""
    return (len(line) <= 20 and not (_TITLE_LINE_BAD & set(line))
            and not _is_chapter_line(line, txt) and not _is_volume_line(line, txt)
            and not _DECORATION_RE.match(line)
            # Markdown structure (a table row, list item, fence or heading) is no title
            and not re.match(r"^(\||#|```|[*\-+]\s|\d+\.\s)", line))


def _join_split_headings(lines, where=None, txt=False):
    """Join a bare heading with the title on its next line: 第一章 / 绯红 → 第一章 绯红.

    Decided for the whole book: only when at least three bare headings exist
    and four in five of them are followed by a title-like line, so a book whose
    chapters simply have no title keeps its first lines (痛！) as text.
    """
    bare = [i for i, ln in enumerate(lines) if _BARE_HEADING_RE.match(ln)]
    titled = [i for i in bare if i + 1 < len(lines) and (
        _is_title_line(lines[i + 1], txt)
        # 第三十九章 / 尾聲: a numbered chapter titled with a heading word
        or (CHAPTER_RE.match(lines[i]) and SPECIAL_RE.match(lines[i + 1]))
    )]
    where = list(range(len(lines))) if where is None else where
    if len(bare) < 3 or len(titled) < 0.8 * len(bare):
        return lines, where, set()
    joined, joined_where, taken, skip = [], [], set(), set()
    titled = set(titled)
    for i, ln in enumerate(lines):
        if i in skip:
            continue
        joined_where.append(where[i])
        if i in titled:
            joined.append(f"{ln} {lines[i + 1]}")
            skip.add(i + 1)
            taken.add(where[i + 1])
        else:
            joined.append(ln)
    return joined, joined_where, taken


def raw_lines(text):
    """The lines of `text` as split_book counts them."""
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")


# ── structure ───────────────────────────────────────────────────────────────────

def split_book(text, default_title, txt=False, markdown=True):
    """Split novel text into a Book of volumes and chapters.

    Markdown mode (two or more `## ` lines) takes chapters from those headings;
    otherwise chapter lines are matched with CHAPTER_RE. A volume line opens a
    new volume: when it is the first paragraph of a chapter that chapter is the
    volume's first, otherwise (the line closes the previous chapter) the volume
    starts at the next chapter. Text with no chapter at all becomes one chapter.
    `txt`: the text is a .txt, which has more kinds of heading. `markdown=False`:
    never take `## ` lines for headings.
    """
    raw = raw_lines(text)
    is_verse = verse_test(raw) if txt else lambda line: False
    numbered = [(i, _SPACES_RE.sub(" ", ln).strip()) for i, ln in enumerate(raw)]
    numbered = [(i, Verse(ln) if is_verse(raw[i]) else ln) for i, ln in numbered if ln]
    where = [i for i, _ in numbered]
    lines = [ln for _, ln in numbered]
    md_mode = markdown and sum(1 for ln in lines if ln.startswith("## ")) >= 2

    book = Book(default_title)
    if not md_mode:
        lines, where, book.taken = _join_split_headings(lines, where, txt)
    current = None                # Chapter being filled
    pending_volume = None         # volume name waiting for its first chapter
    pending_at = []               # its lines
    pending_rank = 0
    seen_chapter = False
    titled = False

    def new_volume(name):
        vol = Volume(name)
        book.volumes.append(vol)
        return vol

    def hold_volume(line, at):
        """Keep a volume name for the next chapter; in a .txt a narrower one
        right under it (第一部 / 第一卷) joins it instead of replacing it."""
        nonlocal pending_volume, pending_at, pending_rank
        name, rank = _clean_heading(line), _volume_rank(line)
        if txt and pending_volume is not None and rank < pending_rank:
            pending_volume, pending_at = f"{pending_volume} {name}", pending_at + [at]
        else:
            pending_volume, pending_at = name, [at]
        pending_rank = rank

    def start_chapter(title, at):
        nonlocal current, pending_volume, seen_chapter
        if pending_volume is not None or not book.volumes:
            new_volume(pending_volume)
            if pending_volume is not None:
                book.taken.update(pending_at)
            pending_volume = None
        current = Chapter(_clean_heading(title), start=at)
        book.volumes[-1].chapters.append(current)
        book.found.append(current)
        seen_chapter = True

    for i, line in enumerate(lines):
        if md_mode and line.startswith("# ") and not seen_chapter and not titled:
            book.title = line[2:].strip() or default_title
            titled = True
            continue
        if not seen_chapter and not book.author:
            m = re.match(r"^作者\s*[:：]\s*(.+)$", line) or re.match(r"^(\S.{0,30}?)\s*著$", line)
            if m:
                book.author = m.group(1).strip()
                continue

        heading = None
        if md_mode:
            if line.startswith("## "):
                heading = line[3:].strip()
        elif _is_chapter_line(line, txt):
            heading = line

        if heading is not None and _is_volume_line(heading, txt):
            hold_volume(heading, where[i])
            continue
        if (heading is not None and _BARE_HEADING_RE.match(heading) and SPECIAL_RE.match(heading)
                and i + 1 < len(lines) and _is_chapter_line(lines[i + 1], txt)):
            # 番外 / 番外 一個普通人的日常: a bare heading word over chapters
            # groups them, like a volume.
            pending_volume, pending_at, pending_rank = _clean_heading(heading), [where[i]], 0
            continue
        if heading is not None:
            start_chapter(heading, where[i])
            continue

        if _is_volume_line(line, txt):
            name = _clean_heading(line)
            opened = book.volumes[-1] if book.volumes else None
            if (current is not None and not current.paras
                    and not (txt and opened.name is not None and opened.chapters == [current])):
                # Volume line right under the chapter heading: move that
                # chapter into the new volume.
                book.volumes[-1].chapters.pop()
                if not book.volumes[-1].chapters:
                    book.volumes.pop()
                vol = new_volume(name)
                vol.chapters.append(current)
                book.taken.add(where[i])
            else:
                hold_volume(line, where[i])
            continue

        if md_mode:
            line = line.lstrip("#").strip() or line
        if current is None:
            if not _DECORATION_RE.match(line):
                book.front.append(line)
        else:
            current.paras.append(line)

    if not book.volumes:
        # No chapter found: the whole text is one chapter.
        chapter = Chapter(book.title)
        chapter.paras = book.front
        book.front = []
        new_volume(pending_volume).chapters.append(chapter)
    elif pending_volume is not None:
        # A volume line after the last chapter has nothing to open.
        book.volumes[-1].chapters[-1].paras.append(pending_volume)

    _drop_toc_pages(book, txt)
    return book


def _drop_toc_pages(book, txt=False):
    """Remove a contents listing the book carries as text.

    Three shapes: a chapter whose title says 目录/Contents and whose paragraphs
    are chapter lines (EPUB books), empty chapters whose title appears
    again later with text (a listing at the top of a .txt), and in a .txt a
    listing whose titles differ from those in the text.
    """
    for vol in book.volumes:
        kept = []
        for ch in vol.chapters:
            listed = [p for p in ch.paras if _is_chapter_line(p, txt) or _is_volume_line(p, txt)]
            if _TOC_TITLE_RE.match(ch.title) and ch.paras and len(listed) >= 0.8 * len(ch.paras):
                continue
            kept.append(ch)
        vol.chapters = kept

    with_text = {}
    order = book.chapters()
    for i, ch in enumerate(order):
        if ch.paras:
            with_text[ch.title] = i
    drop = {id(ch) for i, ch in enumerate(order)
            if not ch.paras and with_text.get(ch.title, -1) > i}
    if txt:
        # A listing whose titles are written otherwise than in the text: three
        # or more headings before any text, whose numbers all come again with
        # text. An outline or a book with missing chapters keeps its headings.
        start = next((i for i, ch in enumerate(order) if ch.paras), len(order))
        numbers = {_heading_number(ch.title) for ch in order[start:] if ch.paras}
        listed = [_heading_number(ch.title) for ch in order[:start]]
        in_volume = any(v.name is not None and v.chapters and not v.chapters[0].paras for v in book.volumes)
        if len(listed) >= 3 and not in_volume and all(n is not None and n in numbers for n in listed):
            drop.update(id(ch) for ch in order[:start])
    for vol in book.volumes:
        vol.chapters = [c for c in vol.chapters if id(c) not in drop]
    book.volumes = [v for v in book.volumes if v.chapters]


# ── XHTML ───────────────────────────────────────────────────────────────────────

def _tcy(text):
    return f'<span class="tcy">{_xml_escape(text)}</span>'


def _upright(run):
    """XHTML for one ASCII run (or a lone ： ；) that stands upright."""
    if run in ("：", "；"):
        return _tcy(run)
    lead, core, tail = _EDGE_MARKS_RE.match(run).groups()
    if core and (lead or tail):
        return _upright_marks(lead) + _upright(core) + _upright_marks(tail)
    if len(run) <= _TCY_MAX and any(c.isalnum() for c in run):
        return _tcy(run)
    if any(c.isalpha() for c in run):  # a word: sideways, as the reader sets it
        return _xml_escape(run)
    return _upright_marks(run)  # ： and ； come out of this too


def _upright_marks(marks):
    wide = marks.translate(_FULLWIDTH)
    return "".join(_tcy(c) if c in "：；" else c for c in wide)


def _inline(s):
    """Escape a line for XHTML, with Latin, digits, ： and ； set upright."""
    s = _DOTS_RE.sub("⋯⋯", s)
    out, pos = [], 0
    for m in _ASCII_RUN_RE.finditer(s):
        out.append(_xml_escape(s[pos:m.start()]))
        out.append(_upright(m.group(0)))
        pos = m.end()
    out.append(_xml_escape(s[pos:]))
    return "".join(out)


def _page(title, body, language):
    lang = _xml_escape(language)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{lang}" xml:lang="{lang}">\n'
        '<head>\n'
        f'  <title>{_xml_escape(title)}</title>\n'
        '  <meta charset="utf-8" />\n'
        '  <link rel="stylesheet" href="../styles.css" type="text/css" />\n'
        '</head>\n'
        f'<body>\n{body}\n</body>\n'
        '</html>'
    )


STYLES_CSS = """\
html {
  writing-mode: vertical-rl;
  -webkit-writing-mode: vertical-rl;
  -epub-writing-mode: vertical-rl;
}
body {
  margin: 0;
  padding: 0;
  font-family: serif;
  line-height: 1.7;
}
p {
  margin: 0;
  text-indent: 2em;
  text-align: justify;
}
div.verse {
  margin: 0 0.5em;
}
p.verse {
  margin: 4em 0 0 0;
  text-indent: -1em;
}
h1, h2 {
  font-weight: bold;
  text-indent: 0;
}
h2.chapter {
  font-size: 1.3em;
  margin: 0 0 0 1em;
}
section.titlepage h1 {
  font-size: 1.8em;
  margin: 3em 0 0 1em;
}
section.titlepage p.author {
  text-indent: 0;
  margin-top: 5em;
}
section.volume h1 {
  font-size: 1.6em;
  margin: 4em 0 0 0;
}
.tcy {
  text-combine-upright: all;
  -webkit-text-combine: horizontal;
  -epub-text-combine: horizontal;
}
"""


# ── EPUB ────────────────────────────────────────────────────────────────────────

def guess_chinese_tag(text):
    """zh-CN when Simplified-only characters outnumber Traditional-only ones, else zh-TW."""
    return "zh-CN" if script_of(text) == "simplified" else "zh-TW"


def _is_cjk_tag(language):
    return isinstance(language, str) and language.lower().split("-")[0] in ("zh", "ja", "ko")


def render_vertical_epub(text, filename, language=None, zh=None, zh_dict=None, images=None, txt=False):
    """Render novel text to vertical EPUB bytes.

    `text` comes already converted (process_file runs the Chinese conversion
    for every format); `zh` is the mode it was converted with ('s2t',
    's2twp', 't2s' or None) and is applied here to the title taken from
    `filename`, with the `zh_dict` pairs. The book is tagged zh-TW after a
    conversion to Traditional and zh-CN after one to Simplified. Otherwise
    `language` is used when it is a Chinese, Japanese or Korean tag; anything
    else (unset, or a non-CJK tag a reader would set horizontally) is
    replaced by zh-CN or zh-TW guessed from the text.

    `images` ({name: bytes}, from the EPUB parser) holds the pictures the
    text's markers name; a cover gets a page of its own before the title.
    `txt`: the text is a .txt; hard-wrapped lines are joined.
    """
    if zh:
        language = "zh-CN" if zh == "t2s" else "zh-TW"
    elif not _is_cjk_tag(language):
        language = guess_chinese_tag(text)
    if txt:
        text = join_wrapped_txt(text)
    text = convert_quotes(text)
    title = os.path.splitext(os.path.basename(filename))[0] or filename
    if zh:
        title = zh_convert(title, zh, zh_dict)
    images = images or {}
    cover = next((n for n in images if pictures.is_cover(n)), None)
    if cover:
        # the cover has its own page: not a second time in the text
        text = pictures.MARKER_RE.sub(lambda m: "" if m.group(2) == cover else m.group(0), text)
    book = split_book(text, convert_quotes(title), txt=txt)
    if txt:
        book.author = book.author or head_author(text)
    return build_epub(book, language, images=images, cover=cover)


def _para(p, images):
    """XHTML for one paragraph; a paragraph of pictures alone is a figure."""
    if pictures.only_pictures(p):
        body = pictures.render_line(p, images, lambda s: "", inline=False)
        return f'  <div class="figure">{body}</div>' if body else ""
    tag = '<p class="verse">' if isinstance(p, Verse) else "<p>"
    return f"  {tag}{pictures.render_line(p, images, _inline, inline=True)}</p>"


def _paras(paras, para):
    """XHTML blocks for paragraphs, lines of verse that follow each other in one <div>."""
    blocks = []
    for verse, group in itertools.groupby(paras, key=lambda p: isinstance(p, Verse)):
        html = list(filter(None, map(para, group)))
        blocks += ['  <div class="verse">', *html, "  </div>"] if verse and html else html
    return blocks


def build_epub(book, language="zh-TW", images=None, cover=None):
    """Write a Book as EPUB 3 bytes."""
    images = images or {}
    used = set()

    def para(p):
        used.update(pictures.used_names(p, images))
        return _para(p, images)

    esc = _xml_escape
    book_uuid = str(uuid.uuid4())
    modified = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    files = []        # (zip path under OEBPS/, manifest id, content)
    spine = []        # manifest ids in reading order
    toc = []          # [(label, href, [(label, href), ...])]

    if cover:
        files.append(("text/cover.xhtml", "cover", _page(book.title, pictures.cover_body(cover), language)))
        spine.append("cover")

    # Title page
    body = ['<section class="titlepage">', f'  <h1>{_inline(book.title)}</h1>']
    if book.author:
        body.append(f'  <p class="author">{_inline(book.author)}</p>')
    body.append('</section>')
    files.append(("text/title.xhtml", "titlepage", _page(book.title, "\n".join(body), language)))
    spine.append("titlepage")

    if book.front:
        paras = "\n".join(_paras(book.front, para))
        files.append(("text/front.xhtml", "front", _page(FRONT_TITLE, f"<section>\n{paras}\n</section>", language)))
        spine.append("front")
        if not all(pictures.only_pictures(p) for p in book.front):
            # pictures alone (a title page drawn as a picture) are no 前言
            toc.append((FRONT_TITLE, "text/front.xhtml", []))

    n = 0
    for vi, vol in enumerate(book.volumes, 1):
        children = []
        if vol.name:
            href = f"text/v{vi:02d}.xhtml"
            vid = f"v{vi:02d}"
            body = f'<section class="volume">\n  <h1>{_inline(vol.name)}</h1>\n</section>'
            files.append((href, vid, _page(vol.name, body, language)))
            spine.append(vid)
        for ch in vol.chapters:
            n += 1
            cid = f"c{n:05d}"
            href = f"text/{cid}.xhtml"
            parts = ['<section class="chapter">', f'  <h2 class="chapter">{_inline(ch.title)}</h2>']
            parts += _paras(ch.paras, para)
            parts.append('</section>')
            files.append((href, cid, _page(ch.title, "\n".join(parts), language)))
            spine.append(cid)
            children.append((ch.title, href))
        if vol.name:
            toc.append((vol.name, f"text/v{vi:02d}.xhtml", children))
        else:
            toc.extend((label, href, []) for label, href in children)

    depth = 2 if any(kids for _, _, kids in toc) else 1

    # nav.xhtml (kept out of the spine so a long contents list is no reading page)
    nav_items = []
    for label, href, kids in toc:
        if kids:
            sub = "\n".join(f'        <li><a href="{esc(h)}">{esc(lb)}</a></li>' for lb, h in kids)
            nav_items.append(f'    <li><a href="{esc(href)}">{esc(label)}</a>\n      <ol>\n{sub}\n      </ol>\n    </li>')
        else:
            nav_items.append(f'    <li><a href="{esc(href)}">{esc(label)}</a></li>')
    nav_body = ('<nav epub:type="toc" id="toc">\n  <h1>目錄</h1>\n  <ol>\n'
                + "\n".join(nav_items) + '\n  </ol>\n</nav>')
    nav_xhtml = _page(book.title, nav_body, language).replace('href="../styles.css"', 'href="styles.css"')

    # toc.ncx
    play = 0
    points = []
    for i, (label, href, kids) in enumerate(toc, 1):
        play += 1
        inner = []
        for j, (lb, h) in enumerate(kids, 1):
            play += 1
            inner.append(
                f'      <navPoint id="np{i}_{j}" playOrder="{play}">'
                f'<navLabel><text>{esc(lb)}</text></navLabel><content src="{esc(h)}"/></navPoint>'
            )
        kids_xml = ("\n" + "\n".join(inner) + "\n    ") if inner else ""
        points.append(
            f'    <navPoint id="np{i}" playOrder="{play - len(kids)}">'
            f'<navLabel><text>{esc(label)}</text></navLabel><content src="{esc(href)}"/>{kids_xml}</navPoint>'
        )
    toc_ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        '  <head>\n'
        f'    <meta name="dtb:uid" content="urn:uuid:{book_uuid}"/>\n'
        f'    <meta name="dtb:depth" content="{depth}"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        '  </head>\n'
        f'  <docTitle><text>{esc(book.title)}</text></docTitle>\n'
        '  <navMap>\n' + "\n".join(points) + '\n  </navMap>\n'
        '</ncx>'
    )

    creator = f'    <dc:creator id="creator">{esc(book.author)}</dc:creator>\n' if book.author else ""
    manifest = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="styles.css" media-type="text/css"/>',
    ] + [f'    <item id="{mid}" href="{path}" media-type="application/xhtml+xml"/>' for path, mid, _ in files]
    kept = [n for n in images if n == cover or n in used]
    manifest += [
        f'    <item id="img-{name.split(".")[0]}" href="images/{name}" '
        f'media-type="{pictures.MEDIA_TYPES[name[name.rindex("."):]]}"'
        f'{pictures.COVER_PROPERTY if name == cover else ""}/>'
        for name in kept]
    cover_meta = '    <meta name="cover" content="img-cover"/>\n' if cover else ""
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="pub-id" version="3.0">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="pub-id">urn:uuid:{book_uuid}</dc:identifier>\n'
        f'    <dc:title>{esc(book.title)}</dc:title>\n'
        f'    <dc:language>{esc(language)}</dc:language>\n'
        f'{creator}'
        f'    <meta property="dcterms:modified">{modified}</meta>\n'
        '    <meta name="primary-writing-mode" content="vertical-rl"/>\n'
        f'{cover_meta}'
        '  </metadata>\n'
        '  <manifest>\n' + "\n".join(manifest) + '\n  </manifest>\n'
        '  <spine toc="ncx" page-progression-direction="rtl">\n'
        + "\n".join(f'    <itemref idref="{mid}"/>' for mid in spine) +
        '\n  </spine>\n'
        '</package>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            '  <rootfiles>\n'
            '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            '  </rootfiles>\n'
            '</container>',
        )
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/toc.ncx", toc_ncx)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        zf.writestr("OEBPS/styles.css", STYLES_CSS + (pictures.CSS + _PICTURE_CSS if kept else ""))
        for path, _, content in files:
            zf.writestr(f"OEBPS/{path}", content)
        for name in kept:
            # pictures are compressed already
            zf.writestr(f"OEBPS/images/{name}", images[name], compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()
