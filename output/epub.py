"""
EPUB output renderer — generates structured EPUB 3 files.

Uses Python's standard `zipfile` library to assemble the EPUB, and a single
built-in Markdown→XHTML renderer (zero dependencies) targeting the constructs
doc-cleaner itself generates: headings, pipe tables, lists, and code blocks.
One rendering path means identical output in CLI, development, and packaged
apps.
"""
import datetime
import uuid
import re
import zipfile
import io
import logging

from output import images as pictures

logger = logging.getLogger(__name__)

# Characters forbidden in XML 1.0 element content: C0 controls (except \t\n\r),
# lone surrogates (reachable via surrogateescape-decoded input; they also make
# UTF-8 encoding raise), and the two noncharacters.
_XML_INVALID = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\ud800-\udfff\ufffe\uffff]")


def _xml_escape(value):
    """Coerce to str, drop XML-invalid characters, escape markup. Never raises."""
    s = _XML_INVALID.sub("", str(value))
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def fallback_markdown_to_xhtml(text, images=None):
    """
    A lightweight, regex-based Markdown to XHTML converter.
    Guarantees valid XML output and zero external dependencies.

    Picture markers (output.images) become <img> when their name is in
    `images` and are dropped otherwise; a line of pictures alone is a figure.
    """
    xml_escape = _xml_escape

    def picture(m, inline):
        name = m.group(2)
        if not images or name not in images:
            return ""
        return pictures.img_tag(name, m.group(1), inline)

    def inline_format(s, inline=True):
        # Pictures first: their tags carry no * _ or ` for the rules below
        s = pictures.MARKER_RE.sub(lambda m: picture(m, inline), s)
        # Escaping code snippets separately first to avoid formatting conflicts
        # Inline code `code`
        s = re.sub(r"`([^`]+)`", lambda m: f"<code>{xml_escape(m.group(1))}</code>", s)
        # Bold **
        s = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", s)
        # Italic * or _
        s = re.sub(r"\*(.*?)\*", r"<em>\1</em>", s)
        s = re.sub(r"_(.*?)_", r"<em>\1</em>", s)
        return s

    lines = text.splitlines()
    blocks = []
    in_code_block = False
    in_list = None  # 'ul', 'ol', or None
    in_table = False
    table_rows = []

    def flush_list():
        nonlocal in_list
        if in_list:
            blocks.append(f"</{in_list}>")
            in_list = None

    def flush_table():
        nonlocal in_table, table_rows
        if in_table:
            if len(table_rows) > 0:
                html = ["<table>"]
                has_header = False
                if len(table_rows) > 1:
                    second_row = table_rows[1].strip()
                    if re.match(r"^\|?\s*(:?-+:?\s*\|?\s*)+$", second_row):
                        has_header = True
                
                start_idx = 0
                if has_header:
                    header_cells = [c.strip() for c in table_rows[0].split("|")]
                    if header_cells and header_cells[0] == "":
                        header_cells = header_cells[1:]
                    if header_cells and header_cells[-1] == "":
                        header_cells = header_cells[:-1]
                    
                    html.append("<thead><tr>")
                    for cell in header_cells:
                        html.append(f"<th>{inline_format(xml_escape(cell))}</th>")
                    html.append("</tr></thead>")
                    start_idx = 2  # skip header and separator
                
                html.append("<tbody>")
                for row_idx in range(start_idx, len(table_rows)):
                    row = table_rows[row_idx]
                    cells = [c.strip() for c in row.split("|")]
                    if cells and cells[0] == "":
                        cells = cells[1:]
                    if cells and cells[-1] == "":
                        cells = cells[:-1]
                    
                    html.append("<tr>")
                    for cell in cells:
                        html.append(f"<td>{inline_format(xml_escape(cell))}</td>")
                    html.append("</tr>")
                html.append("</tbody>")
                html.append("</table>")
                blocks.append("\n".join(html))
            
            table_rows = []
            in_table = False

    for line in lines:
        stripped = line.strip()

        # Code blocks
        if stripped.startswith("```"):
            flush_list()
            flush_table()
            if in_code_block:
                blocks.append("</code></pre>")
                in_code_block = False
            else:
                blocks.append("<pre><code>")
                in_code_block = True
            continue

        if in_code_block:
            blocks.append(xml_escape(line))
            continue

        # Tables
        if stripped.startswith("|") and not in_code_block:
            flush_list()
            in_table = True
            table_rows.append(line)
            continue
        elif in_table:
            flush_table()

        # Headers
        header_match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if header_match:
            flush_list()
            level = len(header_match.group(1))
            content = inline_format(xml_escape(header_match.group(2)))
            blocks.append(f"<h{level}>{content}</h{level}>")
            continue

        # Blockquotes
        if stripped.startswith(">"):
            flush_list()
            content = inline_format(xml_escape(stripped[1:].strip()))
            blocks.append(f"<blockquote>{content}</blockquote>")
            continue

        # Bullet lists
        list_match = re.match(r"^([*\-+])\s+(.*)$", stripped)
        if list_match:
            if in_list != "ul":
                flush_list()
                blocks.append("<ul>")
                in_list = "ul"
            content = inline_format(xml_escape(list_match.group(2)))
            blocks.append(f"<li>{content}</li>")
            continue

        # Ordered lists
        ol_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ol_match:
            if in_list != "ol":
                flush_list()
                blocks.append("<ol>")
                in_list = "ol"
            content = inline_format(xml_escape(ol_match.group(2)))
            blocks.append(f"<li>{content}</li>")
            continue

        # Empty lines
        if not stripped:
            flush_list()
            continue

        # A line of pictures alone
        if pictures.only_pictures(stripped):
            flush_list()
            content = inline_format(xml_escape(stripped), inline=False)
            if content.strip():
                blocks.append(f'<div class="figure">{content}</div>')
            continue

        # Regular paragraphs
        flush_list()
        content = inline_format(xml_escape(line))
        blocks.append(f"<p>{content}</p>")

    flush_list()
    flush_table()

    return "\n".join(blocks)


def markdown_to_xhtml(text, images=None):
    """Convert markdown text to valid XHTML string (single built-in renderer)."""
    return fallback_markdown_to_xhtml(text, images)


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

_MAX_PART_BYTES = 250_000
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


def _novel_sections(markdown_text, md_heads, lines):
    """Sections from split_book, or None when the text is not a novel."""
    from output import vertical  # imported here: output.vertical imports this module

    if md_heads:
        # Markdown headings make it a novel only when they are chapter lines
        # (a parsed EPUB), never because some paragraph reads 第三章 …
        h2 = [lines[i][3:].strip() for i in md_heads if lines[i].startswith("## ")]
        novel = [t for t in h2 if vertical._is_chapter_line(t) or vertical._is_volume_line(t)]
        if len(h2) < 2 or len(novel) < _NOVEL_HEADING_SHARE * len(h2):
            return None
    book = vertical.split_book(markdown_text, "")
    if len([c for c in book.found if c.start is not None]) < _NOVEL_MIN_CHAPTERS:
        return None
    fenced = _fenced(lines)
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
                    if j not in book.taken and not _listing_line(vertical, ln)]
            (sections[-1].lines if sections else preamble).extend(rest)
            continue
        if id(chapter) in volume_of:
            name = volume_of[id(chapter)]
            sections.append(_Section(name, 1, [f"# {name}"]))
        body = [ln for j, ln in enumerate(lines[chapter.start + 1:starts[k + 1]], chapter.start + 1)
                if j not in book.taken]
        sections.append(_Section(chapter.title, 2, [f"## {chapter.title}"] + body))
    return preamble, sections


def _listing_line(vertical, line):
    text = line.strip().lstrip("#").strip()
    return vertical._is_chapter_line(text) or vertical._is_volume_line(text)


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


def _split_sections(markdown_text):
    """(preamble lines, [_Section]) for the Markdown of a document."""
    from output.vertical import raw_lines

    markdown_text = _OTHER_LINE_BREAKS_RE.sub("\n", markdown_text)
    lines = raw_lines(markdown_text)
    md_heads = _md_heading_lines(lines)
    return _novel_sections(markdown_text, md_heads, lines) or _heading_sections(lines, md_heads)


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


_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*(:?-+:?\s*\|?\s*)+$")


def _size(line):
    return len(line.encode("utf-8", "replace")) + 1  # a lone surrogate counts, never raises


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
            elif not table or (len(table) == 1 and _TABLE_SEPARATOR_RE.match(stripped)):
                table.append(line)
    if current:
        parts.append(current)
    return parts


def create_epub_archive(title, content_html="", summary="", tags=None, source_path="", language="zh-TW",
                        content_md=None, images=None):
    """
    Generate the EPUB binary data as a zip archive in memory.

    With `content_md` (Markdown) the document is split into one file per
    heading (see _split_sections) and the contents list those headings;
    `content_html` is then ignored. Without it, `content_html` goes into the
    first file as is.

    `images` ({name: bytes}, from the EPUB parser) holds the pictures the
    Markdown's markers name. Those it uses go into the book; a cover gets a
    page of its own at the front and is marked as the book's cover.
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
            preamble, sections = _split_sections(content_md)
            pre_chunks = _cut_by_size(preamble) or [[]]
            first_html = markdown_to_xhtml("\n".join(pre_chunks[0]), kept)
            pieces = [(None, 0, chunk) for chunk in pre_chunks[1:]]
            for sec in sections:
                pieces += [(sec if k == 0 else None, sec.level, chunk)
                           for k, chunk in enumerate(_cut_by_size(sec.lines))]
            group = None
            for n, (sec, level, chunk) in enumerate(pieces, 1):
                href = f"text/s{n:05d}.xhtml"
                parts.append((f"s{n:05d}", href, sec.title if sec else title,
                              markdown_to_xhtml("\n".join(chunk), kept)))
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

        content_opf = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="pub-id" version="3.0">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'    <dc:identifier id="pub-id">urn:uuid:{book_uuid}</dc:identifier>\n'
            f'    <dc:title>{esc_title}</dc:title>\n'
            f'    <dc:language>{lang}</dc:language>\n'
            '    <dc:creator id="creator">doc-cleaner</dc:creator>\n'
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
            f'  <title>{esc_title} - Table of Contents</title>\n'
            '  <meta charset="utf-8" />\n'
            '  <link rel="stylesheet" href="styles.css" type="text/css" />\n'
            '</head>\n'
            '<body>\n'
            '  <nav epub:type="toc" id="toc">\n'
            '    <h1>Table of Contents</h1>\n'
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
            '  font-style: italic;\n'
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
            + pictures.CSS
        )
        zf.writestr("OEBPS/styles.css", styles_css)
        
        # 7. OEBPS/text/content.xhtml, then the split parts
        body_parts = [f"<h1>{esc_title}</h1>"]

        if summary or source_path or tags:
            body_parts.append('<div class="metadata-block">')
            if source_path:
                body_parts.append('  <div class="metadata-title">Source File</div>')
                body_parts.append(f'  <div class="metadata-value">{xml_esc(source_path)}</div>')
            if summary:
                body_parts.append('  <div class="metadata-title">Summary</div>')
                body_parts.append(f'  <div class="metadata-value">{xml_esc(summary)}</div>')
            if tags:
                body_parts.append('  <div class="metadata-title">Tags</div>')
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


def render_ai_epub(data, filename, source_path=None, language="zh-TW", images=None):
    """Render structured AI JSON response to EPUB byte content."""
    title = data.get("title") or filename
    summary = data.get("summary") or ""
    refined_markdown = data.get("refined_markdown") or ""
    tags = data.get("tags") or []
    
    return create_epub_archive(
        title=title,
        content_md=refined_markdown,
        summary=summary,
        tags=tags,
        source_path=source_path or filename,
        language=language,
        images=images,
    )


def render_raw_epub(text, filename, source_path=None, language="zh-TW", images=None):
    """Render raw extracted text to EPUB byte content."""
    return create_epub_archive(
        title=filename,
        content_md=text,
        summary="Raw extraction",
        tags=[],
        source_path=source_path or filename,
        language=language,
        images=images,
    )
