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
"""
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
    if any(c in target for c in " ()<>"):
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
