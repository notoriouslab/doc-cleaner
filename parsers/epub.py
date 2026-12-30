"""
EPUB e-book parser — self-parsed ZIP + OPF + XHTML (no external EPUB library).

EbookLib is deliberately avoided: it is AGPL-licensed, incompatible with this
project's MIT license and binary distribution. EPUB structure is simple enough
to parse directly with stdlib `zipfile` + `lxml` (already a dependency):

  META-INF/container.xml  → declares the OPF package path
  OPF <manifest>          → id → href map of every resource
  OPF <spine>             → ordered itemrefs = reading order (EPUB 2 and 3)
  each spine XHTML         → one chapter, plus headings linked within it by the EPUB 3 TOC

All XML is namespaced (container, OPF/IDPF, Dublin Core), so every lookup uses
`local-name()` XPath rather than a hard-coded prefix/nsmap. hrefs are fragment-
stripped and percent-decoded before resolving against the OPF directory. Output
is `# <title>` / author head + one `## <heading>` section per chapter, each
passed through the shared noise cleaner (consistency with the .pdf/iWork paths).
"""
import logging
import os
import posixpath
import urllib.parse
import zipfile

from lxml import etree
from lxml import html as lxml_html

from classifiers.noise import clean_text
from output import images as images_mod
from output.images import MARKER_RE, strip_markers

logger = logging.getLogger(__name__)

MAX_DECOMPRESSED_SIZE = 500 * 1024 * 1024  # 500MB, mirrors parsers.pptx
OBJECT_REPLACEMENT = "￼"  # ￼ placeholder for images/embeds in the XHTML
CONTAINER_PATH = "META-INF/container.xml"
ENCRYPTION_PATH = "META-INF/encryption.xml"
# block-level tags whose text becomes a paragraph
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCK_TAGS = ("p", "div", "section", *_HEADINGS,
               "li", "blockquote", "pre", "td", "th", "dd", "dt", "figcaption")


def parse(filepath: str, images=None) -> str:
    """Extract chapter text from an .epub in spine reading order.

    Returns the cleaned Markdown string, or "" on any failure (oversize, DRM,
    corrupt/missing container or OPF, pipeline error). No parse-level exception
    propagates to the caller.

    With `images` (a dict) the pictures are kept: a marker goes where each one
    was (see output.images) and the dict is filled with {name: bytes}, the
    cover first under the name cover.<ext>. Without it pictures are dropped.
    """
    name = os.path.basename(filepath)
    try:
        with zipfile.ZipFile(filepath, "r") as zf:
            names = set(zf.namelist())

            # D6 — ZIP-bomb guard: declared-size sweep before reading
            total = sum(i.file_size for i in zf.infolist())
            if total > MAX_DECOMPRESSED_SIZE:
                logger.warning(
                    f"EPUB decompressed size ({total / 1024 / 1024:.0f}MB) "
                    f"exceeds {MAX_DECOMPRESSED_SIZE / 1024 / 1024:.0f}MB in {name}"
                )
                return ""

            # D7 — DRM: reject only if content (OPF/XHTML) is encrypted
            if ENCRYPTION_PATH in names and _content_is_encrypted(zf):
                logger.warning(
                    f"{name} is DRM-protected (encrypted content); not supported"
                )
                return ""

            opf_path = _locate_opf(zf, names)
            if not opf_path or opf_path not in names:
                logger.warning(f"No readable OPF package found in {name}")
                return ""

            opf = etree.fromstring(zf.read(opf_path))
            opf_dir = posixpath.dirname(opf_path)

            title, creator = _read_metadata(opf)
            manifest = _read_manifest(opf)            # id -> href
            spine = _read_spine(opf)                   # [(idref, linear_bool)]
            nav_ids = _nav_ids(opf)                    # EPUB3 nav/TOC docs to skip

            collector = None
            if images is not None:
                cover = _cover_entry(opf, opf_dir)
                collector = _ImageCollector(zf, names, images, cover, name)

            lead, sections = _read_chapters(
                zf, names, spine, manifest, nav_ids, opf_dir, name, collector
            )
            if collector is not None and collector.cover and not collector.cover_used:
                # a cover listed in the OPF but shown on no page goes first
                mark = collector.marker(collector.cover)
                if mark:
                    lead.insert(0, mark)
            if not sections and not lead:
                logger.warning(f"No chapter text extracted from {name}")
                return ""

            head = []
            if title:
                head.append(f"# {title}")
            if creator:
                head.append(f"作者：{creator}")
            head_str = ("\n".join(head) + "\n\n") if head else ""
            return head_str + "\n\n".join(lead + sections)

    except zipfile.BadZipFile as e:
        logger.warning(f"Not a valid EPUB ZIP archive {name}: {e}")
        return ""
    except Exception as e:
        logger.warning(f"EPUB parse failed for {name}: {e}")
        return ""


# ── DRM / encryption ───────────────────────────────────────────────────────────

def _content_is_encrypted(zf):
    """True only if encryption.xml encrypts the OPF or an XHTML content doc.

    Font-obfuscation (the other use of encryption.xml) encrypts only font files,
    leaving content plaintext — those EPUBs extract fine, so are not rejected.
    """
    try:
        enc = etree.fromstring(zf.read(ENCRYPTION_PATH))
    except Exception:
        return False
    uris = enc.xpath("//*[local-name()='CipherReference']/@URI")
    for uri in uris:
        path = urllib.parse.unquote(uri.split("#", 1)[0]).lower()
        if path.endswith((".opf", ".xhtml", ".html", ".htm")):
            return True
    return False


# ── container / OPF location ─────────────────────────────────────────────────────

def _locate_opf(zf, names):
    """Read META-INF/container.xml and return the declared OPF rootfile path."""
    if CONTAINER_PATH not in names:
        return None
    try:
        container = etree.fromstring(zf.read(CONTAINER_PATH))
    except Exception:
        return None
    paths = container.xpath("//*[local-name()='rootfile']/@full-path")
    return paths[0] if paths else None


# ── OPF parsing (namespace-agnostic via local-name) ─────────────────────────────

def _read_metadata(opf):
    """Return (title, creator) from OPF Dublin Core metadata; '' if absent."""
    def first(tag):
        vals = opf.xpath(
            "//*[local-name()='metadata']/*[local-name()=$t]/text()", t=tag
        )
        return vals[0].strip() if vals else ""
    return first("title"), first("creator")


def _read_manifest(opf):
    """Return {id: href} from the OPF manifest."""
    out = {}
    for item in opf.xpath("//*[local-name()='manifest']/*[local-name()='item']"):
        item_id = item.get("id")
        href = item.get("href")
        if item_id and href:
            out[item_id] = href
    return out


def _read_spine(opf):
    """Return ordered [(idref, linear)] from the OPF spine."""
    spine = []
    for ref in opf.xpath("//*[local-name()='spine']/*[local-name()='itemref']"):
        idref = ref.get("idref")
        if idref:
            spine.append((idref, (ref.get("linear", "yes") or "").strip().lower() != "no"))
    return spine


def _nav_ids(opf):
    """IDs of EPUB 3 navigation documents (manifest item properties='nav').

    The nav/TOC document is in the spine reading order but is a table of contents,
    not prose — extracting it would dump the whole TOC into the output.
    """
    ids = set()
    for item in opf.xpath("//*[local-name()='manifest']/*[local-name()='item']"):
        if "nav" in (item.get("properties") or "").split() and item.get("id"):
            ids.add(item.get("id"))
    return ids


# ── chapter extraction ──────────────────────────────────────────────────────────

def _toc_fragments(zf, manifest, nav_ids, opf_dir):
    """Collect intra-document targets from the contents, not page lists or landmarks."""
    targets = {}
    for item in nav_ids:
        if item not in manifest:
            continue
        path = _resolve_href(opf_dir, manifest[item])
        try:
            doc = lxml_html.fromstring(zf.read(path), parser=lxml_html.HTMLParser(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"Cannot read EPUB navigation {path}: {e}")
            continue
        for nav in doc.iter("nav"):
            if "toc" not in nav.get("epub:type", "").split():
                continue
            for href in nav.xpath(".//a/@href"):
                target, _, fragment = href.partition("#")
                if target and fragment:
                    entry = _resolve_href(posixpath.dirname(path), target)
                    targets.setdefault(entry, set()).add(urllib.parse.unquote(fragment))
    return targets


def _read_chapters(zf, names, spine, manifest, nav_ids, opf_dir, name, collector=None):
    """Walk linear spine items in order.

    Returns (lead, sections): `## heading\\n\\ntext` sections, and the pictures
    of untitled picture-only pages (a cover, an illustration plate) found
    before the first section; later ones join the section before them.
    """
    lead = []
    sections = []
    targets = _toc_fragments(zf, manifest, nav_ids, opf_dir)
    chapter_no = 0
    for idref, linear in spine:
        if not linear or idref in nav_ids:
            continue  # skip non-linear items and EPUB3 nav/TOC documents
        chapter_no += 1  # consume a number even if this item is skipped/empty

        href = manifest.get(idref)
        if not href:
            logger.debug(f"{name}: spine idref '{idref}' not in manifest; skipping")
            continue
        entry = _resolve_href(opf_dir, href)
        if entry not in names:
            logger.debug(f"{name}: resolved entry '{entry}' missing; skipping")
            continue

        image_marker = None
        if collector is not None:
            base = posixpath.dirname(entry)

            def image_marker(src, alt, _base=base):
                return collector.marker(_resolve_href(_base, src), alt)
        try:
            heading, body = _xhtml_to_text(zf.read(entry), image_marker, targets.get(entry))
        except Exception as e:
            logger.debug(f"{name}: failed to read chapter {entry}: {e}")
            continue
        body = clean_text(body)
        if not body.strip():
            continue
        if collector is not None:
            body = images_mod.split_figures(body, collector.out)
        if not heading and images_mod.only_pictures(body):
            if sections:
                sections[-1] += f"\n\n{body}"
            else:
                lead.append(body)
            continue
        sections.append(f"## {heading or f'章節 {chapter_no}'}\n\n{body}")
    return lead, sections


def _resolve_href(opf_dir, href):
    """Resolve a manifest href to a ZIP entry path: strip fragment, decode, join."""
    path = urllib.parse.unquote(href.split("#", 1)[0])
    joined = posixpath.join(opf_dir, path) if opf_dir else path
    return posixpath.normpath(joined)


def _xhtml_to_text(xhtml_bytes, image_marker=None, toc_ids=None):
    """Return (heading, body_text) from an XHTML chapter via lxml.html.

    EPUB content documents are UTF-8 (per spec); force the parser to UTF-8 so
    libxml2's HTML default of latin-1 doesn't mojibake CJK text.

    `image_marker(src, alt)` gives the text that stands for a picture (an
    <img>, or an SVG <image> such as a cover page uses); without it pictures
    are dropped. A page that holds only pictures and has no heading element
    gets an empty heading, so the caller can keep its pictures without
    inventing a chapter for them.
    """
    parser = lxml_html.HTMLParser(encoding="utf-8")
    doc = lxml_html.fromstring(xhtml_bytes, parser=parser)
    for bad in doc.xpath("//*[local-name()='script' or local-name()='style']"):
        bad.getparent().remove(bad)
    if image_marker is not None:  # without it the text is read exactly as before
        _replace_pictures(doc, image_marker)

    # Track the main heading so it is not repeated in the body.
    heading = ""
    heading_el = None
    heading_pictures = []
    # any heading level (h1-h6): some books title chapters with h3 etc. and put
    # the (repeated) book name in <title>, so prefer a real heading element over
    # the <title> fallback to avoid every chapter sharing the book-name heading
    for tag in _HEADINGS:
        for el in doc.xpath(f"//*[local-name()='{tag}']"):
            raw = el.text_content().replace(OBJECT_REPLACEMENT, " ")
            t = " ".join(strip_markers(raw).split())
            if t:
                heading, heading_el = t, el
                heading_pictures = [m.group(0) for m in MARKER_RE.finditer(raw)]
                break
        if heading_el is not None:
            break
    if not heading:
        ttext = doc.xpath("//*[local-name()='title']//text()")
        if ttext:
            heading = " ".join(" ".join(ttext).replace(OBJECT_REPLACEMENT, " ").split())

    # Some books keep several chapters in a single spine item. Split only at
    # headings identified by the TOC, leaving ordinary subheadings as prose.
    toc_headings = set()
    if toc_ids:
        for target in doc.xpath("//*[@id]"):
            if target.get("id") not in toc_ids:
                continue
            if target.tag in _HEADINGS:
                toc_headings.add(target)
            elif target.tag in ("section", "article", "div"):
                for child in target.iterchildren(*_HEADINGS):
                    toc_headings.add(child)
                    break

    # body: text of block-level elements (one paragraph each), skipping the
    # element already used as the heading
    cond = " or ".join(f"local-name()='{t}'" for t in _BLOCK_TAGS)
    parts = []
    if heading_pictures:          # a picture inside the heading leads the body
        parts.append(" ".join(heading_pictures))
    # leaf blocks only — a block with no block-level descendant. This avoids
    # double-counting nested blocks (blockquote>p, div>p, li>p) whose parent and
    # child carry the same text_content, and lets div/section-wrapped prose be
    # captured (the wrapping div is non-leaf, its innermost block is the leaf).
    # Text that sits loose in <body> or between the blocks of a container (a
    # line some books leave outside any <p>) is its own paragraph too. The XPath
    # union returns blocks and loose text together in document order.
    loose = (f"//text()[normalize-space()][parent::*[local-name()='body']"
             f" or parent::*[{cond}][.//*[{cond}]]]")
    for b in doc.xpath(f"//*[{cond}][not(.//*[{cond}])] | {loose}"):
        if isinstance(b, str):
            txt = " ".join(str(b).replace(OBJECT_REPLACEMENT, " ").split())
            if txt and txt != heading:
                parts.append(txt)
            continue
        if b is heading_el:
            continue
        txt = " ".join(b.text_content().replace(OBJECT_REPLACEMENT, " ").split())
        if b in toc_headings:
            title = " ".join(strip_markers(txt).split())
            if title:
                parts.append(f"## {title}")
                txt = " ".join(m.group(0) for m in MARKER_RE.finditer(txt))
        # drop blocks identical to the heading — cover/title/half-title pages
        # repeat the book/chapter title as both heading and body
        if txt and txt != heading:
            parts.append(txt)
    if not parts and heading_el is None:  # no headings, no leaf blocks
        # fall back to <body> text only (never <head>/<title>)
        body_els = doc.xpath("//*[local-name()='body']")
        src = body_els[0] if body_els else doc
        whole = " ".join(src.text_content().replace(OBJECT_REPLACEMENT, " ").split())
        if whole and whole != heading:
            parts.append(whole)
    body = "\n\n".join(parts)
    if heading_el is None and images_mod.only_pictures(body):
        heading = ""              # the <title> of a picture page names no chapter
    return heading, body


# ── pictures ─────────────────────────────────────────────────────────────────────

_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def _replace_pictures(doc, image_marker):
    """Put the marker of each picture in the text where the picture was.

    An <img> is replaced by its marker. An SVG <image> (the usual cover page)
    is replaced together with the <svg> around it, whose other content is
    drawing, not text. A picture that cannot be kept leaves no text.
    """
    targets = {}                      # element to replace -> [marker, ...]
    order = []
    for el in doc.xpath("//*[local-name()='img' or local-name()='image']"):
        if el.tag.rsplit("}", 1)[-1].lower() == "img":
            src, target = el.get("src"), el
        else:
            src = el.get(_XLINK_HREF) or el.get("xlink:href") or el.get("href")
            svgs = el.xpath("ancestor::*[local-name()='svg']")
            target = svgs[0] if svgs else el
        mark = ""
        if src and not src.startswith("data:"):
            mark = image_marker(src, el.get("alt") or "")
        if target not in targets:
            targets[target] = []
            order.append(target)
        if mark:
            targets[target].append(mark)
    for target in order:
        if any(t is not target and target in t.iterancestors() for t in order):
            continue                  # inside another replaced element
        _replace_with_text(target, "".join(targets[target]))


def _replace_with_text(el, text):
    parent = el.getparent()
    if parent is None:
        return
    add = text + (el.tail or "")
    prev = el.getprevious()
    if prev is not None:
        prev.tail = (prev.tail or "") + add
    else:
        parent.text = (parent.text or "") + add
    parent.remove(el)


def _cover_entry(opf, opf_dir):
    """ZIP path of the cover picture the OPF names (EPUB 3 or EPUB 2), or None."""
    items = opf.xpath("//*[local-name()='manifest']/*[local-name()='item']")
    for item in items:
        if "cover-image" in (item.get("properties") or "").split() and item.get("href"):
            return _resolve_href(opf_dir, item.get("href"))
    ids = opf.xpath("//*[local-name()='metadata']/*[local-name()='meta']"
                    "[@name='cover']/@content")
    if ids:
        for item in items:
            if item.get("id") == ids[0] and item.get("href"):
                return _resolve_href(opf_dir, item.get("href"))
    return None


class _ImageCollector:
    """Reads each picture once and names it; the names go into the text."""

    def __init__(self, zf, names, out, cover, book):
        self.zf, self.names, self.out = zf, names, out
        self.cover = cover            # ZIP path of the cover, or None
        self.cover_used = False
        self.book = book
        self.by_entry = {}            # ZIP path -> name, "" when not kept
        self.count = 0

    def marker(self, entry, alt=""):
        if entry == self.cover:
            self.cover_used = True
        name = self.by_entry.get(entry)
        if name is None:
            name = self.by_entry[entry] = self._read(entry)
        return images_mod.marker(name, alt) if name else ""

    def _read(self, entry):
        if entry not in self.names:
            logger.debug(f"{self.book}: picture '{entry}' not in the archive")
            return ""
        try:
            data = self.zf.read(entry)
        except Exception as e:
            logger.debug(f"{self.book}: picture '{entry}' unreadable: {e}")
            return ""
        ext = images_mod.sniff_ext(data)
        if ext is None:
            logger.debug(f"{self.book}: '{entry}' is not a JPEG/PNG/GIF/WebP picture; dropped")
            return ""
        if entry == self.cover:
            name = f"cover{ext}"
        else:
            self.count += 1
            name = f"img{self.count:04d}{ext}"
        self.out[name] = data
        return name
