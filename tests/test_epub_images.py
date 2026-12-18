"""Pictures of a source EPUB kept in every output (keep-epub-images).

The fixture book is built in memory with the real namespaces and the shapes
real books use: an SVG-wrapped cover page (xlink:href), a cover named only in
the OPF, inline icons inside a paragraph, a picture-only paragraph between
text, an illustration page with no heading, an <img> pointing at a missing
file, an SVG file and a data: URI (both dropped), and alt text carrying
Markdown/XML characters.
"""
import io
import os
import posixpath
import re
import struct
import zipfile
import zlib

import pytest
from lxml import etree

from cleaner import load_config, process_file
from output import images as pictures
from output.epub import create_epub_archive
from output.vertical import render_vertical_epub
from parsers import epub

CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
XHTML_NS = "http://www.w3.org/1999/xhtml"


def _png(seed=0):
    """A valid 1x1 PNG; `seed` changes the pixel so files differ."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = b"\x00" + bytes([seed % 256, 0, 0])
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _sized(w, h, fmt="PNG"):
    """A real picture of w x h pixels (solid colour, so it stays small)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 120, 100)).save(buf, fmt)
    return buf.getvalue()


JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 32
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


def _page(body, title="花錢的藝術"):
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="{XHTML_NS}" xmlns:epub="http://www.idpf.org/2007/ops">'
        f"<head><title>{title}</title></head><body>{body}</body></html>"
    )


COVER_PAGE = _page(
    '<div style="text-align: center;">'
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
    ' viewBox="0 0 1480 2100"><image width="1480" height="2100" xlink:href="image/cover.jpg"/>'
    "</svg></div>"
)
CHAPTER_1 = _page(
    "<h6>推薦序</h6><h1>了解錢的作用</h1>"
    '<p class="end"><span class="sans">暢銷財經作家 '
    '<img style="width: 1em;" src="image/icon1.png" alt="" /> 綠角</span></p>'
    "<p>第一段文字。</p>"
    '<p><img src="image/icon2.png" alt="" /></p>'
    "<p>第二段文字。</p>"
    '<div class="pic"><img src="../OEBPS/image/pic01.png" alt="圖 1 *粗* _斜_ [x](y) &quot;引&quot;" /></div>'
    '<p>缺圖 <img src="image/missing.png" alt="" /> 之後。</p>'
    '<p><img src="image/vector.svg" alt="" /><img src="data:image/png;base64,AAAA" alt="" />向量。</p>'
)
PLATE = _page('<div><img src="image/pic01.png" alt=""/><img src="image/pic02.png" alt=""/></div>')
CHAPTER_2 = _page("<h1>第二章</h1><p>第二章內容。</p>")


def _opf(cover_style="epub3"):
    manifest = [
        ("cover", "cover.xhtml", "application/xhtml+xml", ""),
        ("c1", "ch1.xhtml", "application/xhtml+xml", ""),
        ("plate", "plate.xhtml", "application/xhtml+xml", ""),
        ("c2", "ch2.xhtml", "application/xhtml+xml", ""),
        ("cover.jpg", "image/cover.jpg", "image/jpeg",
         ' properties="cover-image"' if cover_style == "epub3" else ""),
    ]
    items = "".join(f'<item id="{i}" href="{h}" media-type="{t}"{p}/>' for i, h, t, p in manifest)
    spine = ["c1", "plate", "c2"] if cover_style == "epub2-not-in-spine" else ["cover", "c1", "plate", "c2"]
    refs = "".join(f'<itemref idref="{r}"/>' for r in spine)
    meta = '<meta name="cover" content="cover.jpg"/>' if cover_style.startswith("epub2") else ""
    return (
        f'<?xml version="1.0"?><package xmlns="{OPF_NS}" version="3.0" unique-identifier="id">'
        f'<metadata xmlns:dc="{DC_NS}"><dc:title>花錢的藝術</dc:title>'
        f"<dc:creator>摩根．豪瑟</dc:creator>{meta}</metadata>"
        f"<manifest>{items}</manifest><spine>{refs}</spine></package>"
    )


def _book(tmp_path, cover_style="epub3", name="book.epub", chapter2=None, extra=None):
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml",
                    f'<?xml version="1.0"?><container version="1.0" xmlns="{CONTAINER_NS}">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                    'media-type="application/oebps-package+xml"/></rootfiles></container>')
        zf.writestr("OEBPS/content.opf", _opf(cover_style))
        zf.writestr("OEBPS/cover.xhtml", COVER_PAGE)
        zf.writestr("OEBPS/ch1.xhtml", CHAPTER_1)
        zf.writestr("OEBPS/plate.xhtml", PLATE)
        zf.writestr("OEBPS/ch2.xhtml", chapter2 or CHAPTER_2)
        zf.writestr("OEBPS/image/cover.jpg", JPEG)
        zf.writestr("OEBPS/image/icon1.png", _png(1))
        zf.writestr("OEBPS/image/icon2.png", _png(2))
        zf.writestr("OEBPS/image/pic01.png", _png(3))
        zf.writestr("OEBPS/image/pic02.png", _png(4))
        zf.writestr("OEBPS/image/vector.svg", SVG)
        for entry, data in (extra or {}).items():
            zf.writestr(entry, data)
    return str(p)


def _parse(path):
    found = {}
    return epub.parse(path, images=found), found


# ── parser ─────────────────────────────────────────────────────────────────────

class TestParser:
    def test_cover_and_pictures_collected_once(self, tmp_path):
        text, found = _parse(_book(tmp_path))
        assert list(found) == ["cover.jpg", "img0001.png", "img0002.png", "img0003.png", "img0004.png"]
        assert found["cover.jpg"] == JPEG
        assert found["img0003.png"] == _png(3)          # pic01, referenced twice, read once
        assert text.count("epub-img:img0003.png") == 2

    def test_cover_page_becomes_lead_not_a_chapter(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        head, rest = text.split("## ", 1)
        assert "![](epub-img:cover.jpg)" in head      # under the title, before chapter 1
        assert "章節" not in text                       # no invented 章節 N heading

    def test_inline_icon_stays_in_its_line(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        assert "暢銷財經作家 ![](epub-img:img0001.png) 綠角" in text

    def test_picture_paragraph_is_its_own_line(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        lines = text.split("\n")
        i = lines.index("![](epub-img:img0002.png)")
        assert "第一段文字。" in lines[i - 2] and "第二段文字。" in lines[i + 2]

    def test_untitled_plate_joins_previous_chapter(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        ch1 = text.split("## 第二章")[0]
        assert "![](epub-img:img0003.png)![](epub-img:img0004.png)" in ch1

    def test_alt_text_cannot_break_markup(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        assert "![圖 1 粗 斜 xy 引](epub-img:img0003.png)" in text

    def test_missing_svg_and_data_uri_dropped(self, tmp_path):
        text, found = _parse(_book(tmp_path))
        assert "缺圖 之後。" in text
        assert "向量。" in text
        assert not any(n.endswith(".svg") for n in found)
        assert "data:" not in text and "svg" not in text

    def test_epub2_cover_not_in_spine_goes_first(self, tmp_path):
        text, found = _parse(_book(tmp_path, cover_style="epub2-not-in-spine"))
        assert "cover.jpg" in found
        assert text.index("epub-img:cover.jpg") < text.index("## ")

    def test_without_images_dict_no_markers(self, tmp_path):
        text = epub.parse(_book(tmp_path))
        assert "epub-img:" not in text and "![" not in text
        assert "暢銷財經作家 綠角" in text


# ── Markdown links ─────────────────────────────────────────────────────────────

class TestToMarkdown:
    def test_folder_with_space_uses_angle_brackets(self):
        out = pictures.to_markdown("a ![x](epub-img:img0001.png) b", {"img0001.png": b""}, "my book_images")
        assert out == "a ![x](<my book_images/img0001.png>) b"

    def test_folder_with_tab_uses_angle_brackets(self):
        out = pictures.to_markdown("![c](epub-img:cover.jpg)", {"cover.jpg": b""}, "a\tb_images")
        assert out == "![c](<a\tb_images/cover.jpg>)"

    def test_unknown_name_dropped(self):
        assert pictures.to_markdown("![](epub-img:img0009.png)", {}, "f") == ""

    def test_other_links_untouched(self):
        s = "![](https://example.com/a.png) ![](../etc/passwd)"
        assert pictures.to_markdown(s, {"img0001.png": b""}, "f") == s


# ── EPUB writers ───────────────────────────────────────────────────────────────

def _zip(data):
    return zipfile.ZipFile(io.BytesIO(data))


def _check_book(zf):
    """Every XHTML parses, every <img> resolves, manifest == files."""
    names = set(zf.namelist())
    opf = etree.fromstring(zf.read("OEBPS/content.opf"))
    hrefs = {i.get("href") for i in opf.xpath("//*[local-name()='item']")}
    assert {f"OEBPS/{h}" for h in hrefs} <= names
    assert {n[6:] for n in names if n.startswith("OEBPS/")} - {"content.opf"} == hrefs
    srcs = []
    for n in names:
        if n.endswith(".xhtml"):
            doc = etree.fromstring(zf.read(n))     # raises on malformed XML
            for src in doc.xpath("//*[local-name()='img']/@src"):
                # zip member names always use "/", on Windows too
                assert posixpath.normpath(posixpath.join(posixpath.dirname(n), src)) in names
                srcs.append(src)
            assert b"epub-img:" not in zf.read(n)
    return opf, srcs


class TestHorizontalEpub:
    def test_book_with_pictures(self, tmp_path):
        text, found = _parse(_book(tmp_path))
        zf = _zip(create_epub_archive("花錢的藝術", content_md=text, images=found))
        opf, srcs = _check_book(zf)
        assert opf.xpath("//*[@properties='cover-image']/@href") == ["images/cover.jpg"]
        assert opf.xpath("//*[local-name()='itemref']/@idref")[0] == "cover"
        assert opf.xpath("//*[local-name()='meta'][@name='cover']/@content") == ["img-cover"]
        assert srcs.count("../images/cover.jpg") == 1   # its own page only
        assert zf.getinfo("OEBPS/images/img0001.png").compress_type == zipfile.ZIP_STORED

    def test_inline_and_figure_classes(self, tmp_path):
        text, found = _parse(_book(tmp_path))
        zf = _zip(create_epub_archive("書", content_md=text, images=found))
        html = "".join(zf.read(n).decode() for n in zf.namelist() if n.endswith(".xhtml"))
        assert '暢銷財經作家 <img src="../images/img0001.png" alt="" class="inline"/> 綠角' in html
        assert '<div class="figure"><img src="../images/img0002.png" alt=""/></div>' in html
        assert "img.inline" in zf.read("OEBPS/styles.css").decode()

    def test_unused_and_unknown_pictures_left_out(self):
        md = "# T\n\n![](epub-img:img0001.png)\n\n![](epub-img:img0007.png)\n\n文字"
        zf = _zip(create_epub_archive("T", content_md=md,
                                      images={"img0001.png": _png(), "img0002.png": _png(9)}))
        _check_book(zf)
        assert "OEBPS/images/img0001.png" in zf.namelist()
        assert "OEBPS/images/img0002.png" not in zf.namelist()

    def test_ai_alt_with_markdown_chars_stays_valid_xml(self):
        md = "![a_b_ *c*](epub-img:img0001.png) 文字 _斜_"
        zf = _zip(create_epub_archive("T", content_md=md, images={"img0001.png": _png()}))
        _check_book(zf)

    def test_no_images_no_picture_items(self):
        zf = _zip(create_epub_archive("T", content_md="# T\n\n![](epub-img:img0001.png)\n\n文字"))
        opf, srcs = _check_book(zf)
        assert srcs == [] and not opf.xpath("//*[@properties='cover-image']")


class TestVerticalEpub:
    def test_book_with_pictures(self, tmp_path):
        text, found = _parse(_book(tmp_path))
        zf = _zip(render_vertical_epub(text, "花錢的藝術.epub", images=found))
        opf, srcs = _check_book(zf)
        assert opf.xpath("//*[local-name()='itemref']/@idref")[:2] == ["cover", "titlepage"]
        assert srcs.count("../images/cover.jpg") == 1
        chapter = "".join(zf.read(n).decode() for n in zf.namelist() if "/c0" in n)
        assert 'class="inline"' in chapter and 'class="figure"' in chapter
        assert "width: 1em" in zf.read("OEBPS/styles.css").decode()

    def test_without_images_markers_dropped(self, tmp_path):
        text, _ = _parse(_book(tmp_path))
        zf = _zip(render_vertical_epub(text, "書.epub"))
        _, srcs = _check_book(zf)
        assert srcs == []
        assert "img" not in zf.read("OEBPS/styles.css").decode()

    def test_picture_only_front_not_in_contents(self):
        text = "# 書\n\n![](epub-img:img0001.png)\n\n## 第一章\n\n內容。\n\n## 第二章\n\n內容。"
        zf = _zip(render_vertical_epub(text, "書.epub", images={"img0001.png": _png()}))
        _check_book(zf)
        assert "前言" not in zf.read("OEBPS/nav.xhtml").decode()


# ── process_file ───────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    return load_config(None)


class TestProcessFile:
    def test_md_writes_picture_folder(self, tmp_path, config):
        out = tmp_path / "out"
        status, md = process_file(_book(tmp_path, name="我的 書.epub"), None, None, config, str(out))
        assert status == "ok"
        folder = out / "我的 書_images"
        assert sorted(os.listdir(folder)) == ["cover.jpg", "img0001.png", "img0002.png",
                                              "img0003.png", "img0004.png"]
        content = open(md, encoding="utf-8").read()
        assert "![](<我的 書_images/cover.jpg>)" in content
        assert "epub-img:" not in content

    def test_both_formats(self, tmp_path, config):
        out = tmp_path / "out"
        status, _ = process_file(_book(tmp_path), None, None, config, str(out), output_format="both")
        assert status == "ok"
        _check_book(zipfile.ZipFile(out / "book.epub"))
        assert "OEBPS/images/cover.jpg" in zipfile.ZipFile(out / "book.epub").namelist()
        assert (out / "book_images" / "cover.jpg").exists()

    def test_both_beside_the_source_never_overwrites_it(self, tmp_path, config):
        src = _book(tmp_path)
        before = open(src, "rb").read()
        status, md = process_file(src, None, None, config, str(tmp_path), output_format="both")
        assert status == "ok"
        assert open(src, "rb").read() == before
        assert os.path.basename(md) == "book_1.md"
        assert (tmp_path / "book_1.epub").exists() and (tmp_path / "book_1_images").is_dir()

    def test_epub_only_writes_no_folder(self, tmp_path, config):
        out = tmp_path / "out"
        process_file(_book(tmp_path), None, None, config, str(out), output_format="epub")
        assert os.listdir(out) == ["book.epub"]

    def test_vertical(self, tmp_path, config):
        out = tmp_path / "out"
        status, path = process_file(_book(tmp_path), None, None, config, str(out), output_format="vertical")
        assert status == "ok"
        assert "OEBPS/images/cover.jpg" in zipfile.ZipFile(path).namelist()

    @pytest.mark.parametrize("value", [False, "false", "0", 0, "off", None])
    def test_keep_images_off(self, tmp_path, config, value):
        config.setdefault("output", {})["keep_images"] = value
        out = tmp_path / "out"
        status, md = process_file(_book(tmp_path), None, None, config, str(out), output_format="both")
        assert status == "ok"
        assert sorted(os.listdir(out)) == ["book.epub", "book.md"]
        assert "![" not in open(md, encoding="utf-8").read()
        assert not any("/images/" in n for n in zipfile.ZipFile(out / "book.epub").namelist())

    def test_second_run_gets_its_own_folder(self, tmp_path, config):
        out = tmp_path / "out"
        src = _book(tmp_path)
        process_file(src, None, None, config, str(out))
        status, md = process_file(src, None, None, config, str(out))
        assert status == "ok" and md.endswith("book_1.md")
        assert "](book_1_images/cover.jpg)" in open(md, encoding="utf-8").read()

    def test_pii_and_zh_conversion_keep_markers(self, tmp_path, config):
        pytest.importorskip("opencc")
        src = _book(tmp_path)
        _, plain = process_file(src, None, None, config, str(tmp_path / "plain"))
        config["pii"] = {"enabled": True}
        config.setdefault("output", {})["zh_convert"] = "t2s"
        status, md = process_file(src, None, None, config, str(tmp_path / "out"))
        assert status == "ok"
        # targets only: the alt text is converted along with the rest
        links = re.compile(r"!\[[^\]]*\]\((book_images/[^)]+)\)")
        expected = links.findall(open(plain, encoding="utf-8").read())
        assert len(expected) == 6       # cover, icon1, icon2, pic01, and pic01 + pic02 on the plate
        assert links.findall(open(md, encoding="utf-8").read()) == expected


# ── a large picture inside a paragraph (Pages / iBooks Author books) ───────────

BIG_IN_TEXT = _page(
    "<h1>第二章</h1>"
    '<p>藍籌率 34%。<span style="display:inline-block;width:32em">'
    '<img src="image/big.png" alt="小島別墅" style="width:100%"/></span>之後的文字。</p>'
)


class TestLargePictureInText:
    @pytest.mark.parametrize("w,h,fmt,expected", [
        (2198, 1815, "PNG", True), (400, 10, "PNG", True), (10, 400, "JPEG", True),
        (399, 399, "PNG", False), (280, 28, "GIF", False), (28, 28, "WEBP", False),
    ])
    def test_is_figure_by_longer_side(self, w, h, fmt, expected):
        assert pictures.pixel_size(_sized(w, h, fmt)) == (w, h)
        assert pictures.is_figure(_sized(w, h, fmt)) is expected

    def test_unreadable_size_is_not_a_figure(self):
        assert pictures.pixel_size(JPEG) is None
        assert pictures.is_figure(b"not a picture") is False

    def test_split_figures(self):
        imgs = {"img0001.png": _sized(2000, 1500), "img0002.png": _png(), "img0003.jpg": JPEG}
        big, icon, odd = (pictures.marker(n) for n in imgs)
        text = f"前文 {big} 後文 {icon} 尾。\n\n{big}\n\n文字 {odd} 文字"
        assert pictures.split_figures(text, imgs) == (
            f"前文\n\n{big}\n\n後文 {icon} 尾。\n\n{big}\n\n文字 {odd} 文字")

    def test_parser_puts_the_picture_on_its_own_line(self, tmp_path):
        text, found = _parse(_book(tmp_path, chapter2=BIG_IN_TEXT,
                                   extra={"OEBPS/image/big.png": _sized(2198, 1815)}))
        name = next(n for n, d in found.items() if d == _sized(2198, 1815))
        assert f"藍籌率 34%。\n\n{pictures.marker(name, '小島別墅')}\n\n之後的文字。" in text

    @pytest.mark.parametrize("fmt", ["epub", "vertical"])
    def test_epub_outputs_show_it_as_a_figure(self, tmp_path, config, fmt):
        src = _book(tmp_path, chapter2=BIG_IN_TEXT, extra={"OEBPS/image/big.png": _sized(2198, 1815)})
        status, path = process_file(src, None, None, config, str(tmp_path / "out"), output_format=fmt)
        assert status == "ok"
        zf = zipfile.ZipFile(path)
        pages = "".join(zf.read(n).decode() for n in zf.namelist() if n.endswith(".xhtml"))
        big = re.findall(r'<img src="\.\./images/(img\d+\.png)" alt="小島別墅"([^>]*)>', pages)
        assert big and all('class="inline"' not in attrs for _, attrs in big)
        assert 'class="inline"' in pages      # the 1x1 icon in chapter 1 stays inline


# ── pictures in an EPUB are no larger than an e-reader decodes ─────────────────

class TestEbookSize:
    def test_large_png_and_jpeg_are_scaled_to_1600(self):
        out = pictures.for_ebook({"img0001.png": _sized(2914, 1369), "img0002.jpg": _sized(1200, 2400, "JPEG")})
        assert pictures.pixel_size(out["img0001.png"]) == (1600, 752)
        assert pictures.sniff_ext(out["img0001.png"]) == ".png"
        assert pictures.pixel_size(out["img0002.jpg"]) == (800, 1600)
        assert pictures.sniff_ext(out["img0002.jpg"]) == ".jpg"

    def test_small_gif_and_unreadable_pictures_are_untouched(self):
        small, gif = _sized(1600, 900), _sized(2000, 100, "GIF")
        src = {"img0001.png": small, "img0002.gif": gif, "img0003.jpg": JPEG}
        out = pictures.for_ebook(src)
        assert out == src and out is not src

    def test_palette_png_keeps_its_transparency(self):
        from PIL import Image
        im = Image.new("P", (2000, 2000), 0)
        im.info["transparency"] = 0
        buf = io.BytesIO()
        im.save(buf, "PNG")
        out = pictures.for_ebook({"img0001.png": buf.getvalue()})["img0001.png"]
        with Image.open(io.BytesIO(out)) as small:
            assert small.size == (1600, 1600) and small.mode == "RGBA"
            assert small.getpixel((0, 0))[3] == 0

    @pytest.mark.parametrize("fmt", ["both", "vertical"])
    def test_epub_gets_the_small_copy_markdown_the_original(self, tmp_path, config, fmt):
        big = _sized(2914, 1369)
        src = _book(tmp_path, chapter2=BIG_IN_TEXT, extra={"OEBPS/image/big.png": big})
        status, path = process_file(src, None, None, config, str(tmp_path / "out"), output_format=fmt)
        assert status == "ok"
        epub_path = path if fmt == "vertical" else path[:-3] + ".epub"
        zf = zipfile.ZipFile(epub_path)
        sizes = [pictures.pixel_size(zf.read(n)) for n in zf.namelist() if n.endswith(".png")]
        assert (1600, 752) in sizes and (2914, 1369) not in sizes
        if fmt == "both":
            folder = tmp_path / "out" / "book_images"
            assert big in [p.read_bytes() for p in folder.iterdir()]


class TestPictureSizeIsReadOnce:
    def test_split_figures_reads_each_picture_once(self, monkeypatch):
        calls = []
        real = pictures.pixel_size
        monkeypatch.setattr(pictures, "pixel_size", lambda d: (calls.append(1), real(d))[1])
        imgs = {"img0001.png": _sized(2000, 1000)}
        m = pictures.marker("img0001.png")
        pictures.split_figures(f"字 {m} 字 {m}\n\n字 {m}", imgs)
        assert len(calls) == 1

    def test_huge_pixel_count_is_not_scaled(self, monkeypatch):
        monkeypatch.setattr(pictures, "EBOOK_MAX_PIXELS", 1000)
        big = _sized(2000, 1000)
        assert pictures.for_ebook({"img0001.png": big})["img0001.png"] is big
