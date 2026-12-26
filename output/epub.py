"""
EPUB output renderer — generates structured EPUB 3 files.

Uses Python's standard `zipfile` library to assemble the EPUB, and a single
built-in Markdown→XHTML renderer (zero dependencies) targeting the constructs
doc-cleaner itself generates: headings, pipe tables, lists, and code blocks.
One rendering path means identical output in CLI, development, and packaged
apps.
"""
import collections
import datetime
import uuid
import re
import zipfile
import io
import logging
import os

from output import images as pictures
from output.plaintext import head_author, verse_test

logger = logging.getLogger(__name__)

# Characters forbidden in XML 1.0 element content: C0 controls (except \t\n\r),
# lone surrogates (reachable via surrogateescape-decoded input; they also make
# UTF-8 encoding raise), and the two noncharacters.
_XML_INVALID = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\ud800-\udfff\ufffe\uffff]")


def _xml_escape(value):
    """Coerce to str, drop XML-invalid characters, escape markup. Never raises."""
    s = _XML_INVALID.sub("", str(value))
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ── inline markup ───────────────────────────────────────────────────────────────

_CODE_RUN_RE = re.compile(r"`+")
_TAGS = {1: "em", 2: "strong"}


def _can_open_close(char, before, after):
    """Whether a run of `*` or `_` may open and may close emphasis.

    `*` opens before anything but space and closes after anything but space, so
    **「重點」**說明 works; between two digits it is a sign (3*4*5). `_` inside a
    word is part of it (my_file_name).
    """
    opens = bool(after) and not after.isspace()
    closes = bool(before) and not before.isspace()
    if opens and closes:
        if char == "*" and before.isdigit() and after.isdigit():
            return False, False
        if char == "_":
            return not before.isalnum(), not after.isalnum()
    return opens, closes


class _Run:
    """A run of `*` or `_`: the tags it turned into, and what is left of it."""

    def __init__(self, char, count, opens, closes):
        self.char, self.count, self.length = char, count, count
        self.opens, self.closes = opens, closes
        self.end_tags, self.start_tags = "", ""

    def __str__(self):
        return self.end_tags + self.char * self.count + self.start_tags


def _emphasis(s, escape):
    """`s` escaped, with `*` and `_` runs paired into <em> and <strong>.

    Pairs are made with a stack (CommonMark's rule), so tags always nest; a
    run without a partner stays as it was typed.
    """
    out, stack, pos = [], [], 0
    floor = {}        # below this height the stack holds no partner for such a run
    for m in re.finditer(r"\*+|_+", s):
        out.append(escape(s[pos:m.start()]))
        pos = m.end()
        char = m.group(0)[0]
        run = _Run(char, len(m.group(0)),
                   *_can_open_close(char, s[m.start() - 1:m.start()], s[pos:pos + 1]))
        out.append(run)
        key = (char, run.opens, run.length % 3)
        while run.closes and run.count:
            at = len(stack) - 1
            while at >= floor.get(key, 0):
                other = stack[at]
                if other.char == char and not (
                        (other.closes or run.opens) and (other.length + run.length) % 3 == 0
                        and (other.length % 3 or run.length % 3)):
                    break
                at -= 1
            else:
                floor[key] = len(stack)
                break
            opener = stack[at]
            n = 2 if opener.count >= 2 and run.count >= 2 else 1
            opener.count -= n
            run.count -= n
            opener.start_tags = f"<{_TAGS[n]}>" + opener.start_tags
            run.end_tags += f"</{_TAGS[n]}>"
            del stack[at + 1 if opener.count else at:]
            floor = {k: min(v, len(stack)) for k, v in floor.items()}
        if run.opens and run.count:
            stack.append(run)
    out.append(escape(s[pos:]))
    return "".join(map(str, out))


def _inline_xhtml(s, images=None, inline=True):
    """XHTML for a line of Markdown text: pictures, code, bold and italic.

    What a picture or a code span holds is set aside first, so no mark inside
    it pairs with one outside.
    """
    held = []

    def hold(html):
        held.append(html)
        return "\x00"            # not a character of the text: _xml_escape drops it

    def picture(m):
        name = m.group(2)
        if not images or name not in images:
            return ""
        return hold(pictures.img_tag(name, m.group(1), inline))

    s = pictures.MARKER_RE.sub(picture, s.replace("\x00", ""))
    runs = list(_CODE_RUN_RE.finditer(s))
    closers = collections.defaultdict(collections.deque)
    for k, m in enumerate(runs):
        closers[len(m.group(0))].append(k)
    images_held, held = held, []
    out, pos, k = [], 0, 0
    pieces = iter(images_held)
    while k < len(runs):
        m = runs[k]
        same = closers[len(m.group(0))]
        while same and same[0] <= k:
            same.popleft()
        if not same:
            k += 1
            continue
        end = runs[same[0]]
        out.append(s[pos:m.start()])
        held += [next(pieces) for _ in range(out[-1].count("\x00"))]
        code = s[m.end():end.start()]
        for _ in range(code.count("\x00")):
            next(pieces)          # a picture inside a code span is not shown
        out.append(hold(f"<code>{_xml_escape(code)}</code>"))
        pos = end.end()
        k = same[0] + 1
    out.append(s[pos:])
    held += list(pieces)
    html = _emphasis("".join(out), lambda t: "\x00".join(_xml_escape(p) for p in t.split("\x00")))
    parts = html.split("\x00")
    return "".join(a + b for a, b in zip(parts, held + [""]))


# ── tables and lists ────────────────────────────────────────────────────────────

def _table_cells(row):
    """The cells of a pipe-table row. `\\|` and `\\\\` are a pipe and a backslash,
    as parsers/_tableutil.escape_cell writes them."""
    cells, cur, k = [], [], 0
    while k < len(row):
        c = row[k]
        if c == "\\" and row[k + 1:k + 2] in ("|", "\\"):
            cur.append(row[k + 1])
            k += 2
            continue
        if c == "|":
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        k += 1
    cells.append("".join(cur).strip())
    if cells[0] == "":
        cells = cells[1:]
    if cells and cells[-1] == "":
        cells = cells[:-1]
    return cells


def _is_separator(row):
    """True for the |---|:--:| row under a table's header."""
    cells = _table_cells(row)
    return bool(cells) and all(re.fullmatch(r":?-+:?", c) for c in cells)


def _table_xhtml(rows, inline):
    header, align = None, []
    if len(rows) > 1 and _is_separator(rows[1]):
        header, rows, marks = rows[0], rows[2:], _table_cells(rows[1])
        align = ["center" if c[0] == c[-1] == ":" and len(c) > 1 else "right" if c[-1] == ":" else ""
                 for c in marks]

    def cells(row, tag):
        out = []
        for k, cell in enumerate(_table_cells(row)):
            cls = f' class="{align[k]}"' if k < len(align) and align[k] else ""
            out.append(f"<{tag}{cls}>{inline(cell)}</{tag}>")
        return "".join(out)

    html = ["<table>"]
    if header is not None:
        html.append(f"<thead><tr>{cells(header, 'th')}</tr></thead>")
    if rows:
        html.append("<tbody>")
        html += [f"<tr>{cells(row, 'td')}</tr>" for row in rows]
        html.append("</tbody>")
    html.append("</table>")
    return "\n".join(html)


_LIST_ITEM_RE = re.compile(r"^(\s*)(?:[*\-+]|\d+(\.))\s+(.*)$")
_LIST_MAX_DEPTH = 6


def _list_xhtml(items):
    """Nested <ul>/<ol> for [(indent, tag, html)], at most _LIST_MAX_DEPTH deep."""
    out, open_lists = [], []            # open_lists: [(indent, tag)], each with an open <li>
    for indent, tag, html in items:
        while len(open_lists) > 1 and indent < open_lists[-1][0]:
            out.append(f"</li>\n</{open_lists.pop()[1]}>\n")
        if open_lists and indent >= open_lists[-1][0] + 2 and len(open_lists) < _LIST_MAX_DEPTH:
            out.append("\n")
        elif open_lists:
            out.append("</li>\n")
            if open_lists[-1][1] == tag:
                out.append(f"<li>{html}")
                continue
            out.append(f"</{open_lists.pop()[1]}>\n")
        open_lists.append((indent, tag))
        out.append(f"<{tag}>\n<li>{html}")
    while open_lists:
        out.append(f"</li>\n</{open_lists.pop()[1]}>" + ("\n" if open_lists else ""))
    return "".join(out)


# ── blocks ──────────────────────────────────────────────────────────────────────

def fallback_markdown_to_xhtml(text, images=None):
    """
    A lightweight Markdown to XHTML converter.
    Guarantees valid XML output and zero external dependencies.

    Picture markers (output.images) become <img> when their name is in
    `images` and are dropped otherwise; a line of pictures alone is a figure.
    """
    def inline(s, in_line=True):
        return _inline_xhtml(s, images, in_line)

    blocks = []
    code = None           # the lines of the open code block
    items = []            # the list being read
    table = []            # the table being read

    def flush():
        if items:
            blocks.append(_list_xhtml(items))
            items.clear()
        if table:
            blocks.append(_table_xhtml(table, inline))
            table.clear()

    def close_code():
        blocks.append("<pre><code>" + "\n".join(map(_xml_escape, code)) + "</code></pre>")

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("```"):
            flush()
            if code is None:
                code = []
            else:
                close_code()
                code = None
            continue
        if code is not None:
            code.append(line)
            continue

        if stripped.startswith("|"):
            if items:
                flush()
            table.append(stripped)
            continue

        item = _LIST_ITEM_RE.match(line)
        header = re.match(r"^(#{1,6})\s+(.*)$", line)
        if item:
            if table:
                flush()
            items.append((len(item.group(1).expandtabs(4)), "ol" if item.group(2) else "ul",
                          inline(item.group(3).rstrip())))
            continue

        flush()
        if header:
            level = len(header.group(1))
            blocks.append(f"<h{level}>{inline(header.group(2))}</h{level}>")
        elif stripped.startswith(">"):
            blocks.append(f"<blockquote>{inline(stripped[1:].strip())}</blockquote>")
        elif not stripped:
            continue
        elif pictures.only_pictures(stripped):
            content = inline(stripped, False)
            if content.strip():
                blocks.append(f'<div class="figure">{content}</div>')
        else:
            blocks.append(f"<p>{inline(line)}</p>")

    flush()
    if code is not None:          # the text ends inside a code block
        close_code()
    return "\n".join(blocks)


def markdown_to_xhtml(text, images=None):
    """Convert markdown text to valid XHTML string (single built-in renderer)."""
    return fallback_markdown_to_xhtml(text, images)


def _plain_xhtml(lines, images=None, heading=False, strip=False, is_verse=None):
    """XHTML for lines of plain text: a paragraph each, nothing read as markup.

    With `heading` the first line is a `#` / `##` heading the splitter made.
    `strip` drops the spaces typed before a paragraph (the style indents it).
    Lines `is_verse` accepts get a style of their own, in one <div> a group.
    """
    def inline(s):
        return pictures.render_line(s, images, _xml_escape, True) if images else _xml_escape(s)

    blocks = []
    if heading:
        marks, title = _MD_HEADING_RE.match(lines[0]).groups()
        tag = f"h{len(marks)}"
        blocks.append(f"<{tag}>{inline(title)}</{tag}>")
        lines = lines[1:]
    in_verse = False
    for line in lines:
        text = line.strip()
        if not text:
            continue
        verse = is_verse is not None and is_verse(line)
        if verse != in_verse:
            blocks.append('<div class="verse">' if verse else "</div>")
            in_verse = verse
        if verse:
            blocks.append(f'<p class="verse">{inline(text)}</p>')
            continue
        if images and pictures.only_pictures(text):
            body = pictures.render_line(text, images, lambda s: "", inline=False)
            if body:
                blocks.append(f'<div class="figure">{body}</div>')
            continue
        blocks.append(f"<p>{inline(text if strip else line.rstrip())}</p>")
    if in_verse:
        blocks.append("</div>")
    return "\n".join(blocks)


# ── splitting into files ────────────────────────────────────────────────────────
#
# A reader opens one spine file at a time, and a whole book in one XHTML file
# (14 MB for a 1,400-chapter novel) is more than Apple Books will open. The
# Markdown is cut into one file per section:
#
# - A novel (chapter lines such as 第12章 / 番外, as bare text or as the `##`
#   headings of a parsed EPUB) is cut where the vertical novel EPUB cuts it,
#   from the same split_book, so both have the same volumes and chapters.
# - Other Markdown is cut at its `#` and `##` headings.
# - A part still over _MAX_PART_BYTES is cut again between paragraphs.
#
# Only the structure comes from split_book; every file holds the original
# Markdown lines, so tables, lists and code render as before. Cuts never fall
# inside a code block, a table or a list.

_MAX_PART_BYTES = 64_000
_MD_HEADING_RE = re.compile(r"^(#{1,2})\s+(.*)$")
_NOVEL_MIN_CHAPTERS = 2
# Line breaks str.splitlines() knows beyond \n and \r. The renderer splits on
# them, so they are made \n first: the cutter and the renderer see the same lines.
_OTHER_LINE_BREAKS_RE = re.compile("[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_NOVEL_HEADING_SHARE = 0.5


class _Section:
    def __init__(self, title, level, lines):
        self.title = title        # plain text, for the contents
        self.level = level        # 1: groups the level-2 sections after it
        self.lines = lines        # Markdown, heading line included


def _md_heading_lines(lines):
    """Indexes of `#` / `##` heading lines outside code blocks."""
    heads, fence = [], False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            fence = not fence
        elif not fence and _MD_HEADING_RE.match(line):
            heads.append(i)
    return heads


def _novel_sections(markdown_text, md_heads, lines, source=None):
    """(preamble, sections, author) from split_book, or None when the text is not a novel."""
    from output import vertical  # imported here: output.vertical imports this module

    if md_heads:
        # Markdown headings make it a novel only when they are chapter lines
        # (a parsed EPUB), never because some paragraph reads 第三章 …
        h2 = [lines[i][3:].strip() for i in md_heads if lines[i].startswith("## ")]
        novel = [t for t in h2 if vertical._is_chapter_line(t) or vertical._is_volume_line(t)]
        if len(h2) < 2 or len(novel) < _NOVEL_HEADING_SHARE * len(h2):
            return None
    txt = source == "txt"
    book = vertical.split_book(markdown_text, "", txt=txt, markdown=not txt)
    if len([c for c in book.found if c.start is not None]) < _NOVEL_MIN_CHAPTERS:
        return None
    fenced = set() if source else _fenced(lines)
    if any(c.start in fenced for c in book.found) or book.taken & fenced:
        return None               # split_book cannot see code blocks: cut at headings instead

    kept = {id(c) for c in book.chapters()}
    volume_of = {}
    for vol in book.volumes:
        if vol.name is not None and vol.chapters:
            volume_of[id(vol.chapters[0])] = vol.name
    starts = [c.start for c in book.found] + [len(lines)]
    sections = []
    preamble = [ln for j, ln in enumerate(lines[:starts[0]]) if j not in book.taken]
    for k, chapter in enumerate(book.found):
        if id(chapter) not in kept:
            # A contents listing the text carries: its listing lines go, any
            # other text (a note such as 本書由…整理) stays where it was.
            rest = [ln for j, ln in enumerate(lines[chapter.start + 1:starts[k + 1]], chapter.start + 1)
                    if j not in book.taken and not _listing_line(vertical, ln, txt)]
            (sections[-1].lines if sections else preamble).extend(rest)
            continue
        if id(chapter) in volume_of:
            name = volume_of[id(chapter)]
            sections.append(_Section(name, 1, [f"# {name}"]))
        body = [ln for j, ln in enumerate(lines[chapter.start + 1:starts[k + 1]], chapter.start + 1)
                if j not in book.taken]
        sections.append(_Section(chapter.title, 2, [f"## {chapter.title}"] + body))
    return preamble, sections, book.author


def _listing_line(vertical, line, txt=False):
    text = line.strip().lstrip("#").strip()
    return vertical._is_chapter_line(text, txt) or vertical._is_volume_line(text, txt)


def _heading_sections(lines, md_heads):
    """Sections at `#` / `##` headings; a lone leading `#` is the title."""
    level_one = [i for i in md_heads if lines[i].startswith("# ")]
    if len(level_one) == 1 and md_heads[0] == level_one[0]:
        md_heads = md_heads[1:]       # the document title stays on the first page
        level_one = []
    preamble = lines[:md_heads[0]] if md_heads else lines
    sections = []
    for k, i in enumerate(md_heads):
        end = md_heads[k + 1] if k + 1 < len(md_heads) else len(lines)
        marks, title = _MD_HEADING_RE.match(lines[i]).groups()
        sections.append(_Section(title.strip(), 1 if marks == "#" and level_one else 2, lines[i:end]))
    return preamble, sections


def _split_sections(markdown_text, source=None):
    """(preamble lines, [_Section], whether it is a novel, its author) of a document."""
    from output.vertical import raw_lines

    markdown_text = _OTHER_LINE_BREAKS_RE.sub("\n", markdown_text)
    lines = raw_lines(markdown_text)
    if source == "txt":
        md_heads = []             # a # in a .txt is text
    elif source == "epub":        # the parser's headings; the rest is text, ``` too
        md_heads = [i for i, ln in enumerate(lines) if _MD_HEADING_RE.match(ln)]
    else:
        md_heads = _md_heading_lines(lines)
    novel = _novel_sections(markdown_text, md_heads, lines, source)
    if novel:
        preamble, sections, author = novel
        return preamble, sections, True, author
    return (*_heading_sections(lines, md_heads), False, "")


def _fenced(lines):
    """Indexes of lines inside a code block, fences included."""
    inside, fence = set(), False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            inside.add(i)
            fence = not fence
        elif fence:
            inside.add(i)
    return inside


def _cut_points_ok(lines):
    """For each line, whether a file may start at it (outside code, tables, lists)."""
    ok, fence = [], False
    for i, line in enumerate(lines):
        stripped = line.strip()
        prev = lines[i - 1].strip() if i else ""
        inside = (fence or stripped.startswith("|") or prev.startswith("|")
                  or re.match(r"^([*\-+]|\d+\.)\s", stripped) is not None)
        ok.append(not inside)
        if stripped.startswith("```"):
            fence = not fence
    return ok


def _size(line):
    return len(line.encode("utf-8", "replace")) + 1  # a lone surrogate counts, never raises


def _cut_plain(lines):
    """Split lines of plain text into parts of at most about _MAX_PART_BYTES."""
    parts, current, size = [], [], 0
    for line in lines:
        n = _size(line)
        if current and size + n > _MAX_PART_BYTES:
            parts.append(current)
            current, size = [], 0
        current.append(line)
        size += n
    if current:
        parts.append(current)
    return parts


def _cut_by_size(lines):
    """Split Markdown lines into parts of at most about _MAX_PART_BYTES.

    Cuts fall between blocks. A table, list or code block too big for one file
    (twice the limit) is cut inside as well, between rows, items or lines: the
    next part repeats the table's header rows, or reopens the code block.
    """
    ok = _cut_points_ok(lines)
    parts, current, size = [], [], 0
    fence = None          # the opening line while inside a code block
    table = []            # the rows of the table being read, up to its header
    for i, line in enumerate(lines):
        n = _size(line)
        stripped = line.strip()
        closing = fence is not None and stripped.startswith("```")
        if current and size + n > _MAX_PART_BYTES and ok[i]:
            parts.append(current)
            current, size = [], 0
        elif current and size + n > 2 * _MAX_PART_BYTES and not closing:
            carry = []
            if fence is not None:
                current.append("```")
                carry = [fence]
            elif stripped.startswith("|") and len(table) == 2:
                carry = list(table)
            parts.append(current)
            current, size = carry, sum(_size(ln) for ln in carry)
        current.append(line)
        size += n
        if stripped.startswith("```"):
            fence = None if fence is not None else line
        elif fence is None:
            if not stripped.startswith("|"):
                table = []
            elif not table or (len(table) == 1 and _is_separator(stripped)):
                table.append(line)
    if current:
        parts.append(current)
    return parts


# A novel's paragraphs, set as in print. It comes after the rules for documents.
_BOOK_CSS = """\
p {{
  margin: 0;
  text-indent: {indent};
}}
div.verse {{
  margin: 0.5em 0;
}}
p.verse {{
  margin: 0 0 0 4em;
  text-indent: -1em;
}}
p.author {{
  margin-bottom: 1em;
  text-indent: 0;
}}
"""


def _take_book_head(text):
    """(title, author, the rest) of a parsed EPUB, which opens with them."""
    m = re.match(r"# (.+)\n(?:作者：(.+)\n)?", text + "\n")
    if m:
        return m.group(1).strip(), (m.group(2) or "").strip(), text[m.end():]
    m = re.match(r"作者：(.+)\n", text + "\n")
    return "", m.group(1).strip() if m else "", text[m.end():] if m else text


def create_epub_archive(title, content_html="", summary="", tags=None, language="zh-TW",
                        content_md=None, images=None, author="", source=None):
    """
    Generate the EPUB binary data as a zip archive in memory.

    With `content_md` (Markdown) the document is split into one file per
    heading (see _split_sections) and the contents list those headings;
    `content_html` is then ignored. Without it, `content_html` goes into the
    first file as is.

    `images` ({name: bytes}, from the EPUB parser) holds the pictures the
    Markdown's markers name. Those it uses go into the book; a cover gets a
    page of its own at the front and is marked as the book's cover.

    `source` is "txt" or "epub" when `content_md` is the text of such a file,
    not Markdown: its lines are paragraphs and `*`, `_`, `|` … are text. A
    novel, or a .txt that was hard-wrapped, is then set like a printed book:
    indented paragraphs with no space between them.
    """
    images = images or {}
    cover = next((n for n in images if pictures.is_cover(n)), None)
    if content_md is not None and images:
        if cover:
            # the cover has its own page: not a second time in the text
            content_md = pictures.MARKER_RE.sub(
                lambda m: "" if m.group(2) == cover else m.group(0), content_md)
        used = pictures.used_names(content_md, images)
    else:
        used = []
    if cover:
        used.insert(0, cover)
    kept = {n: images[n] for n in used}

    as_book = own_title = False
    is_verse = None
    if content_md is not None:
        if source == "txt":
            from output.vertical import join_wrapped_txt  # output.vertical imports this module
            content_md = content_md.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
            joined = join_wrapped_txt(content_md)
            as_book = joined != content_md
            content_md = joined
        preamble, sections, novel, found_author = _split_sections(content_md, source)
        as_book = as_book or (novel and source is not None)
        if source == "txt":
            author = author or found_author or head_author(content_md)
            if as_book:
                is_verse = verse_test(content_md.split("\n"))
        first = next((k for k, ln in enumerate(preamble) if ln.strip()), None)
        if first is not None:
            line = preamble[first].strip()
            heading = re.match(r"#\s+(\S.*)$", line) if source is None else None
            if heading and not (summary or tags) and heading.group(1) != title:
                own_title = True                  # the text brings its own title
            elif (heading.group(1) if heading else line.strip("《》") if source else None) == title:
                preamble = preamble[:first] + preamble[first + 1:]

    epub_buf = io.BytesIO()
    
    with zipfile.ZipFile(epub_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. mimetype (MUST be the first file and stored uncompressed)
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        
        # 2. META-INF/container.xml
        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            '  <rootfiles>\n'
            '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            '  </rootfiles>\n'
            '</container>'
        )
        zf.writestr("META-INF/container.xml", container_xml)
        
        # Metadata fields
        book_uuid = str(uuid.uuid4())
        modified_time = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        
        xml_esc = _xml_escape

        esc_title = xml_esc(title)
        
        lang = xml_esc(language)
        chinese = str(language).lower().startswith("zh")

        def page(page_title, body_html):
            return (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE html>\n'
                f'<html xmlns="http://www.w3.org/1999/xhtml" lang="{lang}" xml:lang="{lang}">\n'
                '<head>\n'
                f'  <title>{xml_esc(page_title)}</title>\n'
                '  <meta charset="utf-8" />\n'
                '  <link rel="stylesheet" href="../styles.css" type="text/css" />\n'
                '</head>\n'
                '<body>\n'
                '  <section class="chapter">\n'
                f'    {body_html}\n'
                '  </section>\n'
                '</body>\n'
                '</html>'
            )

        # Split the document: the first file holds the title, the metadata and
        # what comes before the first heading; then one file per heading, and a
        # part too long for one file continues in the next.
        parts = []        # (manifest id, href, page title, body html)
        toc = []          # [label, href, [(label, href), ...]]
        if content_md is not None:
            cut = _cut_plain if source else _cut_by_size

            def render(lines, heading=False):
                if source:
                    return _plain_xhtml(lines, kept, heading, strip=as_book, is_verse=is_verse)
                return markdown_to_xhtml("\n".join(lines), kept)

            pre_chunks = cut(preamble) or [[]]
            first_html = render(pre_chunks[0])
            pieces = [(None, 0, chunk) for chunk in pre_chunks[1:]]
            for sec in sections:
                pieces += [(sec if k == 0 else None, sec.level, chunk)
                           for k, chunk in enumerate(cut(sec.lines))]
            group = None
            for n, (sec, level, chunk) in enumerate(pieces, 1):
                href = f"text/s{n:05d}.xhtml"
                parts.append((f"s{n:05d}", href, sec.title if sec else title,
                              render(chunk, heading=sec is not None)))
                if sec is None:
                    continue
                entry = [sec.title, href, []]
                if level == 1:
                    toc.append(entry)
                    group = entry
                elif group is not None:
                    group[2].append((sec.title, href))
                else:
                    toc.append(entry)
        else:
            first_html = content_html

        # 3. OEBPS/content.opf (the contents page is not a reading page: a
        # reader shows it from its own menu, and a long one would open the book)
        manifest = "".join(
            f'    <item id="{mid}" href="{href}" media-type="application/xhtml+xml"/>\n'
            for mid, href, _, _ in parts)
        spine = "".join(f'    <itemref idref="{mid}"/>\n' for mid, _, _, _ in parts)
        manifest += "".join(
            f'    <item id="img-{name.split(".")[0]}" href="images/{name}" '
            f'media-type="{pictures.MEDIA_TYPES[name[name.rindex("."):]]}"'
            f'{pictures.COVER_PROPERTY if name == cover else ""}/>\n'
            for name in kept)
        cover_meta = cover_item = cover_ref = ""
        if cover:
            cover_meta = '    <meta name="cover" content="img-cover"/>\n'
            cover_item = '    <item id="cover" href="text/cover.xhtml" media-type="application/xhtml+xml"/>\n'
            cover_ref = '    <itemref idref="cover"/>\n'

        creator = f'    <dc:creator id="creator">{xml_esc(author)}</dc:creator>\n' if author else ""
        content_opf = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="pub-id" version="3.0">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'    <dc:identifier id="pub-id">urn:uuid:{book_uuid}</dc:identifier>\n'
            f'    <dc:title>{esc_title}</dc:title>\n'
            f'    <dc:language>{lang}</dc:language>\n'
            f'{creator}'
            f'    <meta property="dcterms:modified">{modified_time}</meta>\n'
            f'{cover_meta}'
            '  </metadata>\n'
            '  <manifest>\n'
            '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
            '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>\n'
            f'{cover_item}'
            '    <item id="content" href="text/content.xhtml" media-type="application/xhtml+xml"/>\n'
            f'{manifest}'
            '    <item id="css" href="styles.css" media-type="text/css"/>\n'
            '  </manifest>\n'
            '  <spine toc="ncx">\n'
            f'{cover_ref}'
            '    <itemref idref="content"/>\n'
            f'{spine}'
            '  </spine>\n'
            '</package>'
        )
        zf.writestr("OEBPS/content.opf", content_opf)

        # 4. OEBPS/toc.ncx
        play = 1
        points = [
            '    <navPoint id="navpoint-1" playOrder="1">\n'
            f'      <navLabel><text>{esc_title}</text></navLabel>\n'
            '      <content src="text/content.xhtml"/>\n'
            '    </navPoint>\n'
        ]
        for label, href, kids in toc:
            play += 1
            own = play
            inner = ""
            for kid_label, kid_href in kids:
                play += 1
                inner += (f'      <navPoint id="navpoint-{play}" playOrder="{play}">'
                          f'<navLabel><text>{xml_esc(kid_label)}</text></navLabel>'
                          f'<content src="{kid_href}"/></navPoint>\n')
            points.append(
                f'    <navPoint id="navpoint-{own}" playOrder="{own}">\n'
                f'      <navLabel><text>{xml_esc(label)}</text></navLabel>\n'
                f'      <content src="{href}"/>\n'
                f'{inner}'
                '    </navPoint>\n'
            )
        depth = 2 if any(kids for _, _, kids in toc) else 1
        toc_ncx = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
            '  <head>\n'
            f'    <meta name="dtb:uid" content="urn:uuid:{book_uuid}"/>\n'
            f'    <meta name="dtb:depth" content="{depth}"/>\n'
            '    <meta name="dtb:totalPageCount" content="0"/>\n'
            '    <meta name="dtb:maxPageNumber" content="0"/>\n'
            '  </head>\n'
            '  <docTitle>\n'
            f'    <text>{esc_title}</text>\n'
            '  </docTitle>\n'
            '  <navMap>\n'
            f'{"".join(points)}'
            '  </navMap>\n'
            '</ncx>'
        )
        zf.writestr("OEBPS/toc.ncx", toc_ncx)

        # 5. OEBPS/nav.xhtml
        nav_items = [f'      <li><a href="text/content.xhtml">{esc_title}</a></li>\n']
        for label, href, kids in toc:
            if kids:
                sub = "".join(f'          <li><a href="{h}">{xml_esc(lb)}</a></li>\n' for lb, h in kids)
                nav_items.append(f'      <li><a href="{href}">{xml_esc(label)}</a>\n'
                                 f'        <ol>\n{sub}        </ol>\n      </li>\n')
            else:
                nav_items.append(f'      <li><a href="{href}">{xml_esc(label)}</a></li>\n')
        nav_xhtml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE html>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{lang}" xml:lang="{lang}">\n'
            '<head>\n'
            f'  <title>{esc_title}</title>\n'
            '  <meta charset="utf-8" />\n'
            '  <link rel="stylesheet" href="styles.css" type="text/css" />\n'
            '</head>\n'
            '<body>\n'
            '  <nav epub:type="toc" id="toc">\n'
            f'    <h1>{"目錄" if chinese else "Contents"}</h1>\n'
            '    <ol>\n'
            f'{"".join(nav_items)}'
            '    </ol>\n'
            '  </nav>\n'
            '</body>\n'
            '</html>'
        )
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)

        # 6. OEBPS/styles.css
        styles_css = (
            'body {\n'
            '  font-family: "Outfit", "Inter", "Helvetica Neue", Helvetica, Arial, "PingFang TC", "Microsoft JhengHei", sans-serif;\n'
            '  line-height: 1.6;\n'
            '  color: #333333;\n'
            '  margin: 0;\n'
            '  padding: 1.5em;\n'
            '}\n'
            'h1, h2, h3, h4, h5, h6 {\n'
            '  color: #111111;\n'
            '  font-weight: 700;\n'
            '  margin-top: 1.5em;\n'
            '  margin-bottom: 0.5em;\n'
            '}\n'
            'h1 {\n'
            '  font-size: 1.8em;\n'
            '  border-bottom: 1px solid #eaeaea;\n'
            '  padding-bottom: 0.3em;\n'
            '}\n'
            'h2 {\n'
            '  font-size: 1.4em;\n'
            '  border-bottom: 1px solid #f0f0f0;\n'
            '  padding-bottom: 0.2em;\n'
            '}\n'
            'h3 {\n'
            '  font-size: 1.2em;\n'
            '}\n'
            'p {\n'
            '  margin-top: 0;\n'
            '  margin-bottom: 1em;\n'
            '  text-align: justify;\n'
            '}\n'
            'blockquote {\n'
            '  margin: 1.5em 0;\n'
            '  padding: 0 1em;\n'
            '  color: #666666;\n'
            '  border-left: 4px solid #dddddd;\n'
            '}\n'
            'code {\n'
            '  font-family: Consolas, Monaco, "Andale Mono", monospace;\n'
            '  background-color: #f6f8fa;\n'
            '  padding: 0.2em 0.4em;\n'
            '  border-radius: 3px;\n'
            '  font-size: 0.9em;\n'
            '}\n'
            'pre {\n'
            '  background-color: #f6f8fa;\n'
            '  padding: 1em;\n'
            '  border-radius: 6px;\n'
            '  overflow-x: auto;\n'
            '}\n'
            'pre code {\n'
            '  background-color: transparent;\n'
            '  padding: 0;\n'
            '  border-radius: 0;\n'
            '  font-size: 0.85em;\n'
            '}\n'
            'table {\n'
            '  border-collapse: collapse;\n'
            '  width: 100%;\n'
            '  margin: 1.5em 0;\n'
            '  font-size: 0.9em;\n'
            '}\n'
            'th, td {\n'
            '  border: 1px solid #dddddd;\n'
            '  padding: 8px 12px;\n'
            '  text-align: left;\n'
            '}\n'
            'th.right, td.right {\n'
            '  text-align: right;\n'
            '}\n'
            'th.center, td.center {\n'
            '  text-align: center;\n'
            '}\n'
            'th {\n'
            '  background-color: #f2f2f2;\n'
            '  font-weight: bold;\n'
            '}\n'
            'tr:nth-child(even) {\n'
            '  background-color: #fafafa;\n'
            '}\n'
            '.tags {\n'
            '  margin-top: 1.5em;\n'
            '  font-size: 0.85em;\n'
            '  color: #666666;\n'
            '}\n'
            '.tag {\n'
            '  display: inline-block;\n'
            '  background-color: #e1ecf4;\n'
            '  color: #39739d;\n'
            '  padding: 2px 6px;\n'
            '  border-radius: 3px;\n'
            '  margin-right: 5px;\n'
            '  margin-bottom: 5px;\n'
            '}\n'
            '.metadata-block {\n'
            '  background-color: #fafafa;\n'
            '  border-left: 3px solid #0066cc;\n'
            '  padding: 0.8em 1em;\n'
            '  margin-bottom: 2em;\n'
            '  border-radius: 0 4px 4px 0;\n'
            '}\n'
            '.metadata-title {\n'
            '  font-weight: bold;\n'
            '  font-size: 0.95em;\n'
            '  color: #555555;\n'
            '  margin-bottom: 0.3em;\n'
            '}\n'
            '.metadata-value {\n'
            '  font-size: 0.9em;\n'
            '  color: #666666;\n'
            '  margin-bottom: 0.5em;\n'
            '}\n'
            + (_BOOK_CSS.format(indent="2em" if chinese or lang[:2] in ("ja", "ko") else "1.5em")
               if as_book else "")
            + pictures.CSS
        )
        zf.writestr("OEBPS/styles.css", styles_css)
        
        # 7. OEBPS/text/content.xhtml, then the split parts
        body_parts = [] if own_title else [f"<h1>{esc_title}</h1>"]
        if author and source == "epub":       # a .txt keeps its own line
            body_parts.append(f'<p class="author">{xml_esc(author)}</p>')

        if summary or tags:
            body_parts.append('<div class="metadata-block">')
            if summary:
                body_parts.append(f'  <div class="metadata-title">{"摘要" if chinese else "Summary"}</div>')
                body_parts.append(f'  <div class="metadata-value">{xml_esc(summary)}</div>')
            if tags:
                body_parts.append(f'  <div class="metadata-title">{"標籤" if chinese else "Tags"}</div>')
                tag_spans = "".join(f'<span class="tag">{xml_esc(t)}</span>' for t in tags)
                body_parts.append(f'  <div class="metadata-value">{tag_spans}</div>')
            body_parts.append('</div>')

        body_parts.append(first_html)
        zf.writestr("OEBPS/text/content.xhtml", page(title, "\n".join(body_parts)))
        for _, href, page_title, body_html in parts:
            zf.writestr(f"OEBPS/{href}", page(page_title, body_html))
        if cover:
            zf.writestr("OEBPS/text/cover.xhtml", page(title, pictures.cover_body(cover)))
        for name, data in kept.items():
            # pictures are compressed already
            zf.writestr(f"OEBPS/images/{name}", data, compress_type=zipfile.ZIP_STORED)

    return epub_buf.getvalue()


def _file_title(filename):
    return os.path.splitext(filename)[0] or filename


def render_ai_epub(data, filename, language="zh-TW", images=None):
    """Render structured AI JSON response to EPUB byte content."""
    return create_epub_archive(
        title=data.get("title") or _file_title(filename),
        content_md=data.get("refined_markdown") or "",
        summary=data.get("summary") or "",
        tags=data.get("tags") or [],
        language=language,
        images=images,
    )


def render_raw_epub(text, filename, language="zh-TW", images=None, title=None, source=None):
    """Render extracted text to EPUB byte content.

    `text` is Markdown, or the text of a .txt or an EPUB when `source` says so
    (see create_epub_archive). A parsed EPUB brings its title and author;
    otherwise the title is `title`, or the file name without its extension.
    """
    author = ""
    if source == "epub":
        own_title, author, text = _take_book_head(text)
        title = own_title or title
    return create_epub_archive(
        title=title or _file_title(filename),
        content_md=text,
        language=language,
        images=images,
        author=author,
        source=source,
    )
