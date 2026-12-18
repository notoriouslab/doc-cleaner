"""
Pictures carried from a source EPUB to the outputs.

The EPUB parser puts a marker in the text where each picture was:

    ![alt](epub-img:img0001.jpg)      the cover is named cover.<ext>

and fills a dict {name: bytes}. The name is made by the parser (never taken
from the book), so it is always a plain ASCII file name. Each output turns the
markers into its own form: the Markdown writer into a link to a folder of
pictures beside the .md, the EPUB writers into <img> tags. A marker whose name
is not in the dict is dropped, so text from elsewhere can never pull a file in.

A picture on a line of its own is a figure; one inside a line of text (a small
icon or a glyph drawn as a picture) stays in the line at the size of the text.
A large picture inside a paragraph (Pages and iBooks Author books put their
illustrations right after the text) is moved onto a line of its own by
split_figures, so it shows as a figure too.
"""
import io
import re

MARKER_RE = re.compile(
    r"!\[([^\]\n]*)\]\(epub-img:((?:img\d{4,}|cover)\.(?:jpg|png|gif|webp))\)"
)

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

COVER_PROPERTY = ' properties="cover-image"'

# Characters that would break the marker or the Markdown/XHTML it turns into.
_ALT_DROP_RE = re.compile(r"[\[\]()*_`\"'<>&\\\x00-\x1f\x7f]")


def sniff_ext(data):
    """File extension for raster image bytes, or None (SVG and others are not kept)."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def clean_alt(alt):
    """Alt text safe in a marker, in Markdown and in an XHTML attribute."""
    return " ".join(_ALT_DROP_RE.sub("", alt or "").split())


def marker(name, alt=""):
    return f"![{clean_alt(alt)}](epub-img:{name})"


def strip_markers(text):
    return MARKER_RE.sub("", text)


def only_pictures(text):
    """True when the text holds at least one marker and nothing else."""
    return bool(MARKER_RE.search(text)) and not strip_markers(text).strip()


# The longer side, in pixels, from which a picture inside a paragraph is an
# illustration rather than an icon. Measured 2026-12-18: of 8 real books, two
# set pictures inside text: 28 px icons, and illustrations of 2198 px and up;
# the 71 test books of an EPUB reader set icons of up to 280 px inside text.
# A wide, short picture inside a sentence (a 280 x 28 ornament drawn at 2x)
# would be moved out too.
FIGURE_MIN_SIDE = 400


def pixel_size(data):
    """(width, height) of a picture, or None when it cannot be read."""
    try:
        from PIL import Image  # reads the header only; the picture is not decoded
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "GIF", "WEBP")) as im:
            return im.size
    except Exception:
        return None


def is_figure(data):
    """True for a picture large enough to stand on its own (see FIGURE_MIN_SIDE).

    A picture whose size cannot be read is not one: it stays where it is."""
    size = pixel_size(data)
    return size is not None and max(size) >= FIGURE_MIN_SIDE


def split_figures(text, images):
    """Move each large picture inside a line of text onto a line of its own.

    Small pictures stay where they are; a picture whose size cannot be read
    stays too, as before. Each picture's size is read once, however many
    markers point at it."""
    figure = {}

    def is_big(name):
        if name not in figure:
            figure[name] = is_figure(images.get(name, b""))
        return figure[name]

    out = []
    for line in text.split("\n"):
        marks = list(MARKER_RE.finditer(line))
        big = {m.start() for m in marks if is_big(m.group(2))}
        if not big or only_pictures(line):
            out.append(line)
            continue
        pieces, cur, pos = [], "", 0
        for m in marks:
            if m.start() in big:
                cur += line[pos:m.start()]
                if cur.strip():
                    pieces.append(cur.strip())
                pieces.append(m.group(0))
                cur = ""
            else:
                cur += line[pos:m.end()]
            pos = m.end()
        cur += line[pos:]
        if cur.strip():
            pieces.append(cur.strip())
        out.append("\n\n".join(pieces))
    return "\n".join(out)


# The longest side, in pixels, of a picture inside an EPUB we write. Witch
# Reader on the Xteink X4 refuses a PNG wider than 2048 or taller than 3072
# px and draws an empty frame instead; 1600 px is still sharp on a tablet,
# and keeps the book small and quick to page through on e-paper.
EBOOK_MAX_SIDE = 1600
# A picture of more pixels than this is left as it is: decoding it to scale it
# would take hundreds of MB (a small file can declare a huge canvas).
EBOOK_MAX_PIXELS = 50_000_000


def for_ebook(images, max_side=EBOOK_MAX_SIDE):
    """A copy of `images` with each picture larger than max_side scaled down.

    PNG, JPEG and WebP keep their format (and name). GIF, which may be
    animated, and any picture that cannot be read are kept as they are."""
    out = dict(images)
    for name, data in images.items():
        size = pixel_size(data)
        if (size is None or max(size) <= max_side or name.endswith(".gif")
                or size[0] * size[1] > EBOOK_MAX_PIXELS):
            continue
        try:
            out[name] = _scaled(data, max_side)
        except Exception:
            pass  # keep the original: a large picture beats none
    return out


def _scaled(data, max_side):
    from PIL import Image
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as im:
        fmt = im.format
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif fmt == "JPEG" and im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        if fmt == "JPEG":
            im.save(buf, "JPEG", quality=85)
        else:
            im.save(buf, fmt)
        return buf.getvalue()


def is_cover(name):
    return name.startswith("cover.")


def used_names(text, images):
    """Names of the pictures the text refers to, in order of first use."""
    seen = []
    for m in MARKER_RE.finditer(text or ""):
        name = m.group(2)
        if images and name in images and name not in seen:
            seen.append(name)
    return seen


def to_markdown(text, images, folder):
    """Point the markers at `folder` (relative to the .md); drop unknown ones."""
    target = folder.replace("\\", "/")
    if any(c.isspace() or c in "()<>" for c in target):
        def link(name):
            return f"<{target}/{name}>"
    else:
        def link(name):
            return f"{target}/{name}"

    def sub(m):
        name = m.group(2)
        if not images or name not in images:
            return ""
        return f"![{m.group(1)}]({link(name)})"
    return MARKER_RE.sub(sub, text)


def img_tag(name, alt, inline, prefix="../images/"):
    cls = ' class="inline"' if inline else ""
    return f'<img src="{prefix}{name}" alt="{clean_alt(alt)}"{cls}/>'


def cover_body(name):
    return f'<div class="cover">{img_tag(name, "", inline=False)}</div>'


# Shared by both EPUB writers. A figure is shown at its own size, never wider
# than the page; a picture in a line of text is as tall as the text.
CSS = """\
div.figure {
  text-align: center;
  text-indent: 0;
  margin: 1em 0;
}
div.figure img, div.cover img {
  max-width: 100%;
  max-height: 100%;
  height: auto;
}
div.cover {
  text-align: center;
  text-indent: 0;
  margin: 0;
  padding: 0;
}
img.inline {
  height: 1em;
  width: auto;
  vertical-align: middle;
}
"""


def render_line(line, images, render_text, inline):
    """XHTML for a line: text pieces through `render_text`, markers as <img>.

    The alt text in a marker carries no markup characters (see marker()).
    """
    out, pos = [], 0
    for m in MARKER_RE.finditer(line):
        out.append(render_text(line[pos:m.start()]))
        name = m.group(2)
        if images and name in images:
            out.append(img_tag(name, m.group(1), inline))
        pos = m.end()
    out.append(render_text(line[pos:]))
    return "".join(out)
