"""
Vertical novel EPUB renderer: Chinese text set top-to-bottom, columns and
pages running right to left.

Input is the plain text a parser produced: either Markdown-headed (the EPUB
parser emits `# title`, `作者：…`, then one `## heading` per chapter) or a raw
`.txt` novel whose chapters start with lines such as `第12章 標題`. The book is
split into volumes and chapters, optionally converted from Simplified to
Taiwan Traditional Chinese (OpenCC `s2twp`), and written as an EPUB 3 with:

- one XHTML file per chapter, plus a title page and one page per volume;
- a two-level table of contents (volume → chapter) in nav.xhtml and toc.ncx;
- `page-progression-direction="rtl"` on the spine and `writing-mode:
  vertical-rl` in the stylesheet, so readers that honour either set it
  vertically (Witch Reader needs a CJK language tag plus one of the two);
- curly quotes mapped to corner brackets; ： ； and short Latin/digit runs set
  upright in one cell (`text-combine-upright`), longer numbers in fullwidth
  forms, longer words left sideways (see _upright).

Paragraphs are escaped and wrapped in `<p>` directly. They never go through
the Markdown renderer: a novel line that starts with `#`, `-` or `1.` is text.
Zero dependencies apart from the optional `opencc`, imported only when the
conversion is asked for.
"""
import datetime
import io
import logging
import os
import re
import uuid
import zipfile

from output.epub import _xml_escape

logger = logging.getLogger(__name__)

# Digits a chapter or volume number can be written with (Arabic, full-width,
# Chinese in both scripts).
_NUM = "0-9０-９零〇一二三四五六七八九十百千两兩"

# What may follow a heading's number: a separator and a title of up to 40
# characters, or (第一章空屋) a short title with no punctuation, so a sentence
# such as 第一回合發出的…… or 第二節課後…… is not taken for a heading.
_HEADING_TAIL = r"(?:$|[\s　:：·、.．-].{0,40}$|[^\s　，。、！？；：,.!?;:…—]{1,12}$)"
# A chapter heading line: 第12章 / 第十二回 / 第0001章 標題 / 第一章：標題.
CHAPTER_RE = re.compile(rf"^第[{_NUM}]+[章回节節]" + _HEADING_TAIL)
# Headings without a number: 序章 / 楔子 / 尾聲 / 後記 / 完本感言 / 番外 / 番外三.
SPECIAL_RE = re.compile(rf"^(?:序章|楔子|引子|尾声|尾聲|后记|後記|终章|終章|完本感言|完结感言|完結感言|番外[{_NUM}]*)" + _HEADING_TAIL)
# A volume line: 第一卷 / 第2部 標題 / 第一部小丑.
VOLUME_RE = re.compile(rf"^第[{_NUM}]+[卷部篇集]" + _HEADING_TAIL)
# 第一部完 closes a volume; it is text, not a new volume.
_VOLUME_END_RE = re.compile(rf"^第[{_NUM}]+[卷部篇集]\s*(?:完|终|終|完结|完結|结束|結束|大结局|大結局)$")
# A heading line with nothing after the unit (第一章, 第一部, 番外), whose title
# a .txt may put on the next line.
_BARE_HEADING_RE = re.compile(
    rf"^(?:第[{_NUM}]+[章回节節卷部篇集]|序章|楔子|引子|尾声|尾聲|后记|後記|终章|終章|完本感言|完结感言|完結感言|番外[{_NUM}]*)$"
)
# Space between number and title (第一部小丑 → 第一部 小丑)
_NUMBER_TITLE_RE = re.compile(rf"^(第[{_NUM}]+[章回节節卷部篇集])(?=[^\s:：·、.．-])")
# A title may hold commas (一個恩賜，或者，一個詛咒) but not a full stop.
_TITLE_LINE_BAD = set("。；")
# Chapter titles may end in ？ ！ 」 (第62章 送命題？), so only these mark a sentence.
_SENTENCE_END = ("。", "，", "；")
_TOC_TITLE_RE = re.compile(r"^(目[录錄]|contents?)", re.IGNORECASE)

# “ ” ‘ ’ → 「 」『 』. An apostrophe between two Latin letters (don’t) stays.
_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])’(?=[A-Za-z])")
_APOSTROPHE_MARK = "\uE000"
_QUOTE_MAP = str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』"})

# Latin letters, digits and ASCII marks run sideways in a vertical column (UAX
# #50 class R), and so do ： and ； (class Tr: a reader without vertical forms,
# such as Witch Reader, turns them on their side). A short ASCII run is set
# upright in one cell (tate-chu-yoko). A longer one with a letter in it is a
# word and keeps running sideways; any other (numbers, marks) goes fullwidth,
# one upright character per cell. ： and ； get a cell of their own, upright,
# as Taiwan sets them. Witch Reader combines a run of at most 4 characters
# whose width fits in 2 em: three digits fit, two letters fit.
_ASCII_RUN_RE = re.compile(r"[!-~]+(?:’[!-~]+)*|[：；]")
_TCY_MAX_DIGITS = 3
_TCY_MAX_OTHER = 2
_FULLWIDTH = {c: c + 0xFEE0 for c in range(0x21, 0x7F)}

_LEADING_ZEROS_RE = re.compile(r"^第0+(?=\d)")
_SPACES_RE = re.compile(r"[\s\u3000]+")

FRONT_TITLE = "前言"

# A line with no letter, digit or CJK character (* * *, ———, ～～～) is decoration.
_DECORATION_RE = re.compile(r"^[^\w\u3400-\u9fff]+$")

# Common characters written differently in the two scripts, for tagging an
# unconverted book zh-CN or zh-TW (the tag steers the reader's font choice).
_SIMPLIFIED_ONLY = frozenset("们这个来说时会为过对没还样么将从发经现进见问长开关头听")
_TRADITIONAL_ONLY = frozenset("們這個來說時會為過對沒還樣麼將從發經現進見問長開關頭聽")


class Chapter:
    def __init__(self, title):
        self.title = title
        self.paras = []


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

    def chapters(self):
        return [c for v in self.volumes for c in v.chapters]


# ── text conversion ─────────────────────────────────────────────────────────────

BUILTIN_FIXES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2t_fixes.txt")


def load_s2t_dict(path):
    """Read a correction dictionary: one `source<TAB>target` pair per line.

    The format is OpenCC's own dictionary format; a comma also separates the
    pair (the CSV some converters export). Blank lines and lines starting with
    `#` are skipped, and a later line for the same source wins. The source is
    usually the Simplified term (无面人), but a wrong Traditional result
    (無麵人) works too. Raises ValueError on a malformed line, OSError when
    the file cannot be read.
    """
    entries = {}
    with open(path, encoding="utf-8-sig") as f:
        for n, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            sep = "\t" if "\t" in line else ","
            src, _, dst = line.partition(sep)
            src, dst = src.strip(), dst.strip()
            if not src or not dst or sep not in line or " " in src or " " in dst:
                raise ValueError(f"{path}:{n}: expected 'source<TAB>target', got {line!r}")
            entries[src] = dst
    return list(entries.items())


def _opencc_share_dir(opencc_module):
    """Directory holding the packaged s2twp.json and its .ocd2 dictionaries."""
    base = os.path.dirname(opencc_module.__file__)
    for root, _dirs, files in os.walk(base):
        if "s2twp.json" in files:
            return root
    return None


def _absolute_dict_paths(node, share_dir):
    if isinstance(node, dict):
        if node.get("type") == "ocd2" and "file" in node:
            node["file"] = os.path.join(share_dir, node["file"])
        for value in node.values():
            _absolute_dict_paths(value, share_dir)
    elif isinstance(node, list):
        for value in node:
            _absolute_dict_paths(value, share_dir)


_converters = {}


def _converter(fixes):
    """OpenCC s2twp with the correction dictionaries layered in front.

    The dictionaries join OpenCC's segmentation as well as its first
    conversion step, so an entry applies only where the text segments into
    it (征和 the era name never fires inside 特征和). `fixes` (the user's
    pairs, a tuple) come first, then the built-in list. Built once per
    distinct `fixes`.
    """
    if fixes in _converters:
        return _converters[fixes]
    import json

    import opencc

    share = _opencc_share_dir(opencc)
    if share is None:  # unknown package layout: stock conversion
        conv = opencc.OpenCC("s2twp")
        _converters[fixes] = conv
        return conv
    with open(os.path.join(share, "s2twp.json"), encoding="utf-8") as f:
        config = json.load(f)
    _absolute_dict_paths(config, share)
    try:
        conv = _layered_converter(opencc, config, fixes)
    except Exception as e:  # noqa: BLE001 - any failure here must not stop the book
        # OpenCC's C++ core opens these paths itself; a path it cannot open
        # (possible with non-ASCII paths on Windows) loses the corrections,
        # not the conversion.
        logger.warning(f"s2t corrections not applied ({e}); converting with plain OpenCC s2twp")
        conv = opencc.OpenCC("s2twp")
    _converters[fixes] = conv
    return conv


def _layered_converter(opencc, config, fixes):
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        layers = []
        if fixes:
            user_path = os.path.join(tmp, "user.txt")
            with open(user_path, "w", encoding="utf-8") as f:
                f.writelines(f"{src}\t{dst}\n" for src, dst in fixes)
            layers.append({"type": "text", "file": user_path})
        if os.path.isfile(BUILTIN_FIXES_PATH):
            layers.append({"type": "text", "file": BUILTIN_FIXES_PATH})
        config["segmentation"]["dict"]["dicts"][:0] = layers
        config["conversion_chain"][0]["dict"]["dicts"][:0] = layers
        config_path = os.path.join(tmp, "s2twp_fixes.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False)
        return opencc.OpenCC(config_path)  # dictionaries are read here


def to_traditional(text, fixes=None):
    """Simplified → Taiwan Traditional with Taiwan phrasing (OpenCC s2twp).

    The built-in corrections (s2t_fixes.txt) always apply; `fixes` is a list
    of (source, target) pairs from load_s2t_dict that take precedence. Like
    OpenCC's own entries they follow its segmentation: an entry applies where
    the text segments into it, and a longer word wins over a shorter entry.
    A pair whose source OpenCC leaves unchanged (a wrong Traditional result
    such as 無麵人) is also applied to the output.
    """
    try:
        import opencc
    except ImportError as e:
        raise ImportError(
            "Simplified-to-Traditional conversion requires opencc. "
            "Install with: pip install opencc==1.4.1"
        ) from e
    fixes = tuple(fixes or ())
    stock = opencc.OpenCC("s2twp")
    on_output = {s: d for s, d in fixes if s != d and stock.convert(s) == s}
    out = _fix_noodle_face(_converter(fixes).convert(text))
    if on_output:
        pattern = re.compile("|".join(re.escape(s) for s in sorted(on_output, key=len, reverse=True)))
        out = pattern.sub(lambda m: on_output[m.group(0)], out)
    return out


# OpenCC segments 白面具 as 白面 (flour) + 具, 和面对 as 和面 (knead) + 对 and
# 这里面包括 as 这里 + 面包 (bread) + 括, so 面 "face/side" comes out as 麵
# "noodle". 麵 followed by these is always the face word (面具 面對 面前 …)
# or 面 + 包括: put 面 back.
_NOODLE_FACE_RE = re.compile("麵(?=[具對孔臨容貌頰龐紗前談朝積]|包括)")


def _fix_noodle_face(text):
    return _NOODLE_FACE_RE.sub("面", text)


def convert_quotes(text):
    """Map curly quotes to corner brackets, character by character."""
    text = _APOSTROPHE_RE.sub(_APOSTROPHE_MARK, text)
    return text.translate(_QUOTE_MAP).replace(_APOSTROPHE_MARK, "’")


def _clean_heading(title):
    title = _SPACES_RE.sub(" ", title).strip()
    title = _LEADING_ZEROS_RE.sub("第", title)
    return _NUMBER_TITLE_RE.sub(r"\1 ", title)


def _is_chapter_line(line):
    return bool(CHAPTER_RE.match(line) or SPECIAL_RE.match(line)) and not line.endswith(_SENTENCE_END)


def _is_volume_line(line):
    return (bool(VOLUME_RE.match(line)) and not _VOLUME_END_RE.match(line)
            and not line.endswith(_SENTENCE_END))


def _is_title_line(line):
    """A short line that can be the title under a bare heading (第一章 / 绯红)."""
    return (len(line) <= 20 and not (_TITLE_LINE_BAD & set(line))
            and not _is_chapter_line(line) and not _is_volume_line(line)
            and not _DECORATION_RE.match(line))


def _join_split_headings(lines):
    """Join a bare heading with the title on its next line: 第一章 / 绯红 → 第一章 绯红.

    Decided for the whole book: only when at least three bare headings exist
    and four in five of them are followed by a title-like line, so a book whose
    chapters simply have no title keeps its first lines (痛！) as text.
    """
    bare = [i for i, ln in enumerate(lines) if _BARE_HEADING_RE.match(ln)]
    titled = [i for i in bare if i + 1 < len(lines) and (
        _is_title_line(lines[i + 1])
        # 第三十九章 / 尾聲: a numbered chapter titled with a heading word
        or (CHAPTER_RE.match(lines[i]) and SPECIAL_RE.match(lines[i + 1]))
    )]
    if len(bare) < 3 or len(titled) < 0.8 * len(bare):
        return lines
    joined, skip = [], set()
    titled = set(titled)
    for i, ln in enumerate(lines):
        if i in skip:
            continue
        if i in titled:
            joined.append(f"{ln} {lines[i + 1]}")
            skip.add(i + 1)
        else:
            joined.append(ln)
    return joined


# ── structure ───────────────────────────────────────────────────────────────────

def split_book(text, default_title):
    """Split novel text into a Book of volumes and chapters.

    Markdown mode (two or more `## ` lines) takes chapters from those headings;
    otherwise chapter lines are matched with CHAPTER_RE. A volume line opens a
    new volume: when it is the first paragraph of a chapter that chapter is the
    volume's first, otherwise (the line closes the previous chapter) the volume
    starts at the next chapter. Text with no chapter at all becomes one chapter.
    """
    text = text.lstrip("\ufeff")
    lines = [_SPACES_RE.sub(" ", ln).strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [ln for ln in lines if ln]
    md_mode = sum(1 for ln in lines if ln.startswith("## ")) >= 2
    if not md_mode:
        lines = _join_split_headings(lines)

    book = Book(default_title)
    current = None                # Chapter being filled
    pending_volume = None         # volume name waiting for its first chapter
    seen_chapter = False
    titled = False

    def new_volume(name):
        vol = Volume(name)
        book.volumes.append(vol)
        return vol

    def start_chapter(title):
        nonlocal current, pending_volume, seen_chapter
        if pending_volume is not None or not book.volumes:
            new_volume(pending_volume)
            pending_volume = None
        current = Chapter(_clean_heading(title))
        book.volumes[-1].chapters.append(current)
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
        elif _is_chapter_line(line):
            heading = line

        if heading is not None and _is_volume_line(heading):
            pending_volume = _clean_heading(heading)
            continue
        if (heading is not None and _BARE_HEADING_RE.match(heading) and SPECIAL_RE.match(heading)
                and i + 1 < len(lines) and _is_chapter_line(lines[i + 1])):
            # 番外 / 番外 一個普通人的日常: a bare heading word over chapters
            # groups them, like a volume.
            pending_volume = _clean_heading(heading)
            continue
        if heading is not None:
            start_chapter(heading)
            continue

        if _is_volume_line(line):
            name = _clean_heading(line)
            if current is not None and not current.paras:
                # Volume line right under the chapter heading: move that
                # chapter into the new volume.
                book.volumes[-1].chapters.pop()
                if not book.volumes[-1].chapters:
                    book.volumes.pop()
                vol = new_volume(name)
                vol.chapters.append(current)
            else:
                pending_volume = name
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

    _drop_toc_pages(book)
    return book


def _drop_toc_pages(book):
    """Remove a contents listing the book carries as text.

    Two shapes: a chapter whose title says 目录/Contents and whose paragraphs
    are chapter lines (EPUB books), and empty chapters whose title appears
    again later with text (a listing at the top of a .txt).
    """
    for vol in book.volumes:
        kept = []
        for ch in vol.chapters:
            listed = [p for p in ch.paras if _is_chapter_line(p) or _is_volume_line(p)]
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
    has_alnum = any(c.isalnum() for c in run)
    if (run.isdigit() and len(run) <= _TCY_MAX_DIGITS) or (has_alnum and len(run) <= _TCY_MAX_OTHER):
        return _tcy(run)
    if any(c.isalpha() for c in run):  # a word: sideways, as the reader sets it
        return _xml_escape(run)
    wide = run.translate(_FULLWIDTH)  # ： and ； come out of this too
    return "".join(_tcy(c) if c in "：；" else c for c in wide)


def _inline(s):
    """Escape a line for XHTML, with Latin, digits, ： and ； set upright."""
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
    sample = text[:200_000]
    simplified = sum(1 for ch in sample if ch in _SIMPLIFIED_ONLY)
    traditional = sum(1 for ch in sample if ch in _TRADITIONAL_ONLY)
    return "zh-CN" if simplified > traditional else "zh-TW"


def _is_cjk_tag(language):
    return isinstance(language, str) and language.lower().split("-")[0] in ("zh", "ja", "ko")


def render_vertical_epub(text, filename, s2t=False, language=None, s2t_dict=None):
    """Render novel text to vertical EPUB bytes.

    `filename` gives the title when the text names none. With `s2t` the whole
    text, title included, is converted with OpenCC s2twp, corrected with the
    `s2t_dict` pairs (see to_traditional), and the book is tagged zh-TW.
    Otherwise `language` is used when it is a Chinese, Japanese
    or Korean tag; anything else (unset, or a non-CJK tag a reader would set
    horizontally) is replaced by zh-CN or zh-TW guessed from the text.
    """
    if s2t:
        text = to_traditional(text, s2t_dict)
        language = "zh-TW"
    elif not _is_cjk_tag(language):
        language = guess_chinese_tag(text)
    text = convert_quotes(text)
    title = os.path.splitext(os.path.basename(filename))[0] or filename
    if s2t:
        title = to_traditional(title, s2t_dict)
    book = split_book(text, convert_quotes(title))
    return build_epub(book, language)


def build_epub(book, language="zh-TW"):
    """Write a Book as EPUB 3 bytes."""
    esc = _xml_escape
    book_uuid = str(uuid.uuid4())
    modified = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    files = []        # (zip path under OEBPS/, manifest id, content)
    spine = []        # manifest ids in reading order
    toc = []          # [(label, href, [(label, href), ...])]

    # Title page
    body = ['<section class="titlepage">', f'  <h1>{_inline(book.title)}</h1>']
    if book.author:
        body.append(f'  <p class="author">{_inline(book.author)}</p>')
    body.append('</section>')
    files.append(("text/title.xhtml", "titlepage", _page(book.title, "\n".join(body), language)))
    spine.append("titlepage")

    if book.front:
        paras = "\n".join(f"  <p>{_inline(p)}</p>" for p in book.front)
        files.append(("text/front.xhtml", "front", _page(FRONT_TITLE, f"<section>\n{paras}\n</section>", language)))
        spine.append("front")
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
            parts += [f"  <p>{_inline(p)}</p>" for p in ch.paras]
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
        zf.writestr("OEBPS/styles.css", STYLES_CSS)
        for path, _, content in files:
            zf.writestr(f"OEBPS/{path}", content)
    return buf.getvalue()
