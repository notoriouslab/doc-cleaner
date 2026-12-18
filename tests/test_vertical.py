"""Vertical novel EPUB output (output/vertical.py) and its wiring.

Fixtures copy the shape of a real web novel (十日终焉): a .txt with a header
block, zero-padded chapter numbers, volume names either under the chapter
heading (volume 1) or closing the previous chapter (volume 2 on), full-width
indentation and CRLF; and the text the EPUB parser emits for the same book,
with a 内容简介 section, a 目录 listing carried as text, and an afterword.
"""
import io
import os
import sys
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree

from cleaner import load_config, process_file
from output.vertical import (
    _inline,
    build_epub,
    convert_quotes,
    render_vertical_epub,
    split_book,
)
from output.zhconvert import BUILTIN_FIXES_PATH, load_dict
from output.zhconvert import convert as zh_convert


def to_traditional(text, fixes=None):
    """Simplified → Traditional with Taiwan wording, the novel mode."""
    return zh_convert(text, "s2twp", fixes)

TXT_NOVEL = (
    "十日终焉·已完结·291.00万字\r\n"
    "杀虫队队员 著\r\n"
    "* * *\r\n"
    "第0001章 空屋\r\n"
    "\r\n"
    "第一卷 我听到了你们\r\n"
    "\r\n"
    "　　一个老旧的钨丝灯被黑色的电线悬在屋子中央。\r\n"
    "　　“早安，九位。”山羊头说，“分针与时针同时指向了「十二」。”\r\n"
    "　　第一回合发出的「哀」有四十把，那么……最终剩余几把？\r\n"
    "　　现在是3点，房间里有12个人，桌上有135张牌，概率是1.5。\r\n"
    "第0002章 说谎\r\n"
    "　　# 不是标题\r\n"
    "　　- 也不是列表 <b>&\r\n"
    "　　既然不是强制的，那我一分钱都不捐。\r\n"
    "\r\n"
    "第二卷 我看到了你们\r\n"
    "第0092章 裂缝\r\n"
    "　　齐夏拿着一张支票走出了彩票中心。\r\n"
    "第0093章 送命题？\r\n"
    "　　‘你说什么？’他问。\r\n"
)

EPUB_PARSED = (
    "# 十日终焉\n作者：杀虫队队员\n\n"
    "## 内容简介:\n\n十个人醒来在一个房间里。\n\n"
    "## 目录Content\n\n第0001章 空屋\n\n第0002章 说谎\n\n第一卷 我听到了你们\n\n第0092章 裂缝\n\n"
    "## 第0001章 空屋\n\n第一卷 我听到了你们\n\n一个老旧的钨丝灯。\n\n"
    "## 第0002章 说谎\n\n既然不是强制的。\n\n第二卷 我看到了你们\n\n"
    "## 第0092章 裂缝\n\n齐夏拿着一张支票。\n\n"
    "## 完结感言\n\n谢谢大家。"
)


def _zip(data):
    return zipfile.ZipFile(io.BytesIO(data))


# ── structure ───────────────────────────────────────────────────────────────────

class TestSplitTxt:
    def test_volumes_and_chapters(self):
        book = split_book(TXT_NOVEL, "十日终焉")
        assert [v.name for v in book.volumes] == ["第一卷 我听到了你们", "第二卷 我看到了你们"]
        assert [[c.title for c in v.chapters] for v in book.volumes] == [
            ["第1章 空屋", "第2章 说谎"],
            ["第92章 裂缝", "第93章 送命题？"],
        ]

    def test_header_block(self):
        book = split_book(TXT_NOVEL, "十日终焉")
        assert book.title == "十日终焉"
        assert book.author == "杀虫队队员"
        assert book.front == ["十日终焉·已完结·291.00万字"]  # "* * *" is decoration

    def test_volume_line_closing_a_chapter_is_not_text(self):
        book = split_book(TXT_NOVEL, "x")
        ch2 = book.volumes[0].chapters[1]
        assert ch2.paras[-1] == "既然不是强制的，那我一分钱都不捐。"

    def test_sentence_starting_like_a_heading_stays_text(self):
        book = split_book(TXT_NOVEL, "x")
        assert "第一回合发出的「哀」有四十把，那么……最终剩余几把？" in book.volumes[0].chapters[0].paras

    def test_markdown_looking_lines_stay_literal(self):
        book = split_book(TXT_NOVEL, "x")
        assert book.volumes[0].chapters[1].paras[:2] == ["# 不是标题", "- 也不是列表 <b>&"]

    def test_no_chapters_is_one_chapter(self):
        book = split_book("只有一段。\n\n又一段。", "短文")
        assert len(book.volumes) == 1
        (ch,) = book.chapters()
        assert ch.title == "短文"
        assert ch.paras == ["只有一段。", "又一段。"]
        assert book.front == []

    def test_contents_listing_at_top_is_dropped(self):
        text = "目录\n第1章 开始\n第2章 结束\n\n第1章 开始\n正文一。\n第2章 结束\n正文二。\n"
        book = split_book(text, "x")
        assert [(c.title, c.paras) for c in book.chapters()] == [
            ("第1章 开始", ["正文一。"]),
            ("第2章 结束", ["正文二。"]),
        ]


class TestSplitParsedEpub:
    def test_title_author_and_toc_page(self):
        book = split_book(EPUB_PARSED, "file")
        assert book.title == "十日终焉"
        assert book.author == "杀虫队队员"
        titles = [c.title for c in book.chapters()]
        assert "目录Content" not in titles
        assert titles == ["内容简介:", "第1章 空屋", "第2章 说谎", "第92章 裂缝", "完结感言"]

    def test_volumes(self):
        book = split_book(EPUB_PARSED, "file")
        assert [(v.name, [c.title for c in v.chapters]) for v in book.volumes] == [
            (None, ["内容简介:"]),
            ("第一卷 我听到了你们", ["第1章 空屋", "第2章 说谎"]),
            ("第二卷 我看到了你们", ["第92章 裂缝", "完结感言"]),
        ]
        assert book.volumes[1].chapters[0].paras == ["一个老旧的钨丝灯。"]


# ── text conversion ─────────────────────────────────────────────────────────────

class TestQuotesAndDigits:
    def test_curly_quotes_become_corner_brackets(self):
        assert convert_quotes("“早安，‘九位’。”") == "「早安，『九位』。」"

    def test_unbalanced_quotes_map_one_by_one(self):
        assert convert_quotes("“没有结尾") == "「没有结尾"

    def test_apostrophe_between_letters_stays(self):
        assert convert_quotes("don’t “go”") == "don’t 「go」"

    @pytest.mark.parametrize("text,html", [
        ("3点", '<span class="tcy">3</span>点'),
        ("135张", '<span class="tcy">135</span>张'),
        ("第1358章", "第１３５８章"),
        ("X光", '<span class="tcy">X</span>光'),
        ("UFO来了", '<span class="tcy">UFO</span>来了'),   # up to 3 characters: one cell
        ("A12", '<span class="tcy">A12</span>'),
        ("1.5倍", '<span class="tcy">1.5</span>倍'),
        ("23%", '<span class="tcy">23%</span>'),
        ("NFTs", "NFTs"),               # a longer word keeps running sideways
        ("0.5ETH", "0.5ETH"),
        ("62.9", "６２．９"),             # a longer number goes fullwidth
        ("3,000个", "３，０００个"),
        ("12:30", '１２<span class="tcy">：</span>３０'),
        ("他说：好；行", '他说<span class="tcy">：</span>好<span class="tcy">；</span>行'),
        ("a<b", '<span class="tcy">a&lt;b</span>'),
        ("等等...", "等等⋯⋯"),           # three or more dots: an ellipsis
        ("卖完 ....）", "卖完 ⋯⋯）"),
        ("wait....), 好", "wait⋯⋯）， 好"),
        ("ArkDev.wrld", "ArkDev.wrld"),
        ("..", "．．"),
        ("FB, IG", '<span class="tcy">FB</span>， <span class="tcy">IG</span>'),   # a mark at either end
        ("NFT, 好", '<span class="tcy">NFT</span>， 好'),                        # is not part of the run
        ("Meeting?", "Meeting？"),
        (",3,000", "，３，０００"),
        ("OK;", '<span class="tcy">OK</span><span class="tcy">；</span>'),
        ("?!", "？！"),
        ("Tom & Jerry", '<span class="tcy">Tom</span> ＆ Jerry'),
        ("<&>", "＜＆＞"),
    ])
    def test_latin_digits_and_colons_stand_upright(self, text, html):
        """Short runs share one upright cell, longer numbers go fullwidth,
        longer words stay sideways, and
        ： ； get an upright cell (a reader without vertical forms would turn
        them on their side)."""
        assert _inline(text) == html


# ── EPUB ────────────────────────────────────────────────────────────────────────

class TestEpubStructure:
    @pytest.fixture
    def epub(self):
        return _zip(render_vertical_epub(TXT_NOVEL, "十日终焉.txt"))

    def test_mimetype_first_and_stored(self, epub):
        first = epub.infolist()[0]
        assert first.filename == "mimetype"
        assert first.compress_type == zipfile.ZIP_STORED

    def test_every_xml_file_parses(self, epub):
        for name in epub.namelist():
            if name.endswith((".xhtml", ".opf", ".ncx", ".xml")):
                etree.fromstring(epub.read(name))

    def test_opf_asks_for_vertical(self, epub):
        opf = epub.read("OEBPS/content.opf").decode()
        assert 'page-progression-direction="rtl"' in opf
        assert "<dc:language>zh-CN</dc:language>" in opf
        assert "<dc:creator id=\"creator\">杀虫队队员</dc:creator>" in opf

    def test_nav_is_not_a_reading_page(self, epub):
        opf = etree.fromstring(epub.read("OEBPS/content.opf"))
        idrefs = opf.xpath("//*[local-name()='itemref']/@idref")
        assert "nav" not in idrefs
        assert idrefs[:2] == ["titlepage", "front"]

    def test_one_file_per_chapter_in_reading_order(self, epub):
        opf = etree.fromstring(epub.read("OEBPS/content.opf"))
        idrefs = opf.xpath("//*[local-name()='itemref']/@idref")
        assert idrefs[2:] == ["v01", "c00001", "c00002", "v02", "c00003", "c00004"]

    def test_stylesheet_sets_vertical_rl(self, epub):
        css = epub.read("OEBPS/styles.css").decode()
        assert "writing-mode: vertical-rl" in css
        assert "text-combine-upright: all" in css

    def test_toc_has_two_levels(self, epub):
        ncx = epub.read("OEBPS/toc.ncx").decode()
        assert '<meta name="dtb:depth" content="2"/>' in ncx
        nav = etree.fromstring(epub.read("OEBPS/nav.xhtml"))
        vol_items = nav.xpath("//*[local-name()='nav']/*[local-name()='ol']/*[local-name()='li']")
        labels = [li.xpath("./*[local-name()='a']/text()")[0] for li in vol_items]
        assert labels == ["前言", "第一卷 我听到了你们", "第二卷 我看到了你们"]
        assert vol_items[1].xpath(".//*[local-name()='li']/*[local-name()='a']/text()") == ["第1章 空屋", "第2章 说谎"]

    def test_ncx_play_order_is_sequential(self, epub):
        ncx = etree.fromstring(epub.read("OEBPS/toc.ncx"))
        orders = [int(p) for p in ncx.xpath("//*[local-name()='navPoint']/@playOrder")]
        assert sorted(orders) == list(range(1, len(orders) + 1))

    def test_chapter_text_escaped_and_upright_digits(self, epub):
        ch1 = epub.read("OEBPS/text/c00001.xhtml").decode()
        assert '<h2 class="chapter">第<span class="tcy">1</span>章 空屋</h2>' in ch1
        assert "现在是<span class=\"tcy\">3</span>点，房间里有<span class=\"tcy\">12</span>个人，桌上有<span class=\"tcy\">135</span>张牌" in ch1
        assert "「早安，九位。」山羊头说" in ch1
        ch2 = epub.read("OEBPS/text/c00002.xhtml").decode()
        assert "<p>＃ 不是标题</p>" in ch2
        assert "<p>－ 也不是列表 &lt;b&gt;&amp;</p>" in ch2  # a word: sideways, escaped

    def test_book_without_volumes_has_flat_toc(self):
        data = render_vertical_epub("第1章 一\n甲。\n第2章 二\n乙。\n", "x.txt")
        ncx = _zip(data).read("OEBPS/toc.ncx").decode()
        assert '<meta name="dtb:depth" content="1"/>' in ncx

    def test_language_passes_through_without_conversion(self):
        book = split_book("第1章 一\n甲。\n", "x")
        opf = _zip(build_epub(book, language="zh-CN")).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-CN</dc:language>" in opf


class TestSimplifiedToTraditional:
    def test_converts_title_and_tags_zh_tw(self):
        """process_file converts the text; render converts the title and tags."""
        pytest.importorskip("opencc")
        text = to_traditional(TXT_NOVEL)
        z = _zip(render_vertical_epub(text, "十日终焉.txt", zh="s2twp", language="zh-CN"))
        opf = z.read("OEBPS/content.opf").decode()
        assert "<dc:title>十日終焉</dc:title>" in opf
        assert "<dc:language>zh-TW</dc:language>" in opf
        ch1 = z.read("OEBPS/text/c00001.xhtml").decode()
        assert "一個老舊的鎢絲燈被黑色的電線懸在屋子中央" in ch1
        assert to_traditional("软件和鼠标") == "軟體和滑鼠"

    def test_off_keeps_simplified(self):
        z = _zip(render_vertical_epub(TXT_NOVEL, "十日终焉.txt"))
        assert "一个老旧的钨丝灯" in z.read("OEBPS/text/c00001.xhtml").decode()

    def test_t2s_tags_zh_cn(self):
        pytest.importorskip("opencc")
        z = _zip(render_vertical_epub("第1章 一\n這是。\n", "十日終焉.txt", zh="t2s", language="zh-TW"))
        opf = z.read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-CN</dc:language>" in opf
        assert "<dc:title>十日终焉</dc:title>" in opf

    def test_missing_opencc_says_how_to_install(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "opencc", None)
        with pytest.raises(ImportError, match="pip install opencc"):
            to_traditional("简体")


# ── process_file / core / CLI ───────────────────────────────────────────────────

@pytest.fixture
def novel(tmp_path):
    path = tmp_path / "十日终焉.txt"
    path.write_bytes(TXT_NOVEL.encode("utf-8"))
    out = tmp_path / "out"
    out.mkdir()
    return str(path), str(out)


class TestProcessFile:
    def test_writes_suffixed_epub_without_ai(self, novel):
        src, out = novel
        ai = MagicMock()
        status, path = process_file(src, ai, "prompt", load_config(None), out, output_format="vertical")
        assert status == "ok"
        assert os.path.basename(path) == "十日终焉_直排.epub"
        ai.call.assert_not_called()
        assert os.listdir(out) == ["十日终焉_直排.epub"]

    def test_conversion_comes_from_config(self, novel):
        pytest.importorskip("opencc")
        src, out = novel
        config = load_config(None)
        config.setdefault("output", {})["zh_convert"] = "s2twp"
        status, path = process_file(src, None, None, config, out, output_format="vertical")
        assert status == "ok"
        assert "一個老舊" in _zip(open(path, "rb").read()).read("OEBPS/text/c00001.xhtml").decode()

    def test_pii_redaction_does_not_touch_the_novel(self, novel):
        src, out = novel
        config = load_config(None)
        config["pii"] = {"enabled": True}
        with patch("classifiers.pii.redact", side_effect=AssertionError("redact called")):
            status, _ = process_file(src, None, None, config, out, output_format="vertical")
        assert status == "ok"

    def test_empty_text_is_no_content(self, tmp_path):
        src = tmp_path / "empty.txt"
        src.write_text("   \n\n", encoding="utf-8")
        status, path = process_file(str(src), None, None, load_config(None), str(tmp_path), output_format="vertical")
        assert (status, path) == ("no_content", None)

    def test_dry_run_names_the_epub(self, novel):
        src, out = novel
        status, path = process_file(src, None, None, load_config(None), out, output_format="vertical", dry_run=True)
        assert status == "dry_run"
        assert path.endswith("十日终焉_直排.epub")
        assert os.listdir(out) == []

    def test_run_one_has_no_preview(self, novel):
        from core import _run_one
        src, out = novel
        result = _run_one(src, None, None, load_config(None), out, output_format="vertical")
        assert result["status"] == "ok"
        assert result["preview"] is None
        assert result["output"].endswith("十日终焉_直排.epub")


class TestCli:
    def _main(self, argv, monkeypatch):
        import cleaner
        seen = {}

        def fake_convert_files(files, **kw):
            seen.update(kw)
            return []

        monkeypatch.setattr(sys, "argv", ["cleaner.py"] + argv)
        with patch("core.convert_files", side_effect=fake_convert_files):
            try:
                cleaner.main()
            except SystemExit:
                pass
        return seen

    def test_vertical_forces_ai_off(self, novel, monkeypatch):
        src, out = novel
        seen = self._main(["-i", src, "-o", out, "-f", "vertical", "--ai", "gemini"], monkeypatch)
        assert seen["ai"] == "none"
        assert seen["output_format"] == "vertical"
        assert "zh_convert" not in seen["config"].get("output", {})

    @pytest.mark.parametrize("fmt", ["vertical", "md", "epub", "both"])
    @pytest.mark.parametrize("mode", ["s2t", "s2twp", "t2s"])
    def test_zh_flag_sets_config_for_every_format(self, novel, monkeypatch, fmt, mode):
        pytest.importorskip("opencc")
        src, out = novel
        seen = self._main(["-i", src, "-o", out, "-f", fmt, "--ai", "none", "--zh", mode], monkeypatch)
        assert seen["config"]["output"]["zh_convert"] == mode


class TestEdgeInputs:
    def test_utf8_bom_does_not_hide_the_first_chapter(self):
        book = split_book("﻿第1章 空屋\n正文。\n第2章 二\n乙。", "x")
        assert [c.title for c in book.chapters()] == ["第1章 空屋", "第2章 二"]
        assert book.front == []

    def test_decoration_lines_leave_the_front_matter(self):
        book = split_book("书名\n* * *\n———\n～～～\n第1章 一\n甲。", "x")
        assert book.front == ["书名"]

    @pytest.mark.parametrize("line", [
        "第二节课后……",
        "第三回合——开始",
    ])
    def test_ellipsis_or_dash_right_after_the_unit_is_a_sentence(self, line):
        book = split_book(f"第1章 一\n{line}\n甲。", "x")
        assert line in book.chapters()[0].paras


class TestLanguageTag:
    def test_unconverted_simplified_is_zh_cn(self):
        opf = _zip(render_vertical_epub(TXT_NOVEL, "x.txt")).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-CN</dc:language>" in opf

    def test_unconverted_traditional_is_zh_tw(self):
        text = "第1章 空屋\n他們這個時候來了，說還沒有開門。\n"
        opf = _zip(render_vertical_epub(text, "x.txt")).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-TW</dc:language>" in opf

    @pytest.mark.parametrize("bad", ["en", "fr-FR", "", 123])
    def test_non_cjk_tag_is_replaced(self, bad):
        opf = _zip(render_vertical_epub(TXT_NOVEL, "x.txt", language=bad)).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-CN</dc:language>" in opf

    def test_cjk_tag_is_kept(self):
        opf = _zip(render_vertical_epub(TXT_NOVEL, "x.txt", language="zh-HK")).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-HK</dc:language>" in opf

    def test_config_language_reaches_the_book(self, novel):
        src, out = novel
        config = load_config(None)
        config.setdefault("output", {})["epub_language"] = "en"
        status, path = process_file(src, None, None, config, out, output_format="vertical")
        opf = _zip(open(path, "rb").read()).read("OEBPS/content.opf").decode()
        assert "<dc:language>zh-CN</dc:language>" in opf


# Shape of 诡秘之主: number and title on separate lines, 第N部完 closing a
# volume, chapter numbers restarting per volume, a chapter titled with a
# heading word (尾声), a 番外 group heading over its own chapters, and an
# afterword after 全书完.
SPLIT_TXT = (
    "制作说明\n书名：诡秘之主\n作者：爱潜水的乌贼\n\n\n"
    "第一部\n\n小丑\n\n\n"
    "第一章\n\n\n绯红\n\n\n痛！\n\n好痛！\n\n"
    "第二章\n\n情况\n\n他醒了。\n\n"
    "第三章\n\n尾声\n\n一切结束。\n\n第一部完\n\n\n"
    "第二部\n\n无面人\n\n"
    "第一章\n\n一个恩赐，或者，一个诅咒\n\n新的开始。\n\n全书完\n\n"
    "完本感言（上）\n\n谢谢大家。\n\n"
    "番外\n\n番外\n\n一个普通人的日常（1）\n\n日常。\n\n"
    "番外\n\n那个角落（上）\n\n角落。\n"
)

SPLIT_EPUB_PARSED = (
    "# 诡秘之主\n作者：爱潜水的乌贼\n\n## 简介\n\n蒸汽与机械。\n\n"
    "## 第一部小丑\n\n## 第一章 绯红\n\n痛！\n\n## 第二章 情况\n\n他醒了。\n\n"
    "## 第二部无面人\n\n## 第一章 希望之地\n\n新的开始。"
)


class TestSplitHeadings:
    def test_number_and_title_lines_are_joined(self):
        book = split_book(SPLIT_TXT, "x")
        assert [(v.name, [c.title for c in v.chapters]) for v in book.volumes] == [
            ("第一部 小丑", ["第一章 绯红", "第二章 情况", "第三章 尾声"]),
            ("第二部 无面人", ["第一章 一个恩赐，或者，一个诅咒", "完本感言（上）"]),
            ("番外", ["番外 一个普通人的日常（1）", "番外 那个角落（上）"]),
        ]

    def test_short_first_line_stays_text_when_titles_are_not_split(self):
        book = split_book(SPLIT_TXT, "x")
        assert book.volumes[0].chapters[0].paras == ["痛！", "好痛！"]

    def test_volume_end_marker_is_text(self):
        book = split_book(SPLIT_TXT, "x")
        assert book.volumes[0].chapters[2].paras == ["一切结束。", "第一部完"]
        assert book.volumes[1].chapters[0].paras[-1] == "全书完"

    def test_front_matter_before_first_volume(self):
        book = split_book(SPLIT_TXT, "x")
        assert book.author == "爱潜水的乌贼"
        assert book.front == ["制作说明", "书名：诡秘之主"]

    def test_books_without_split_titles_keep_first_lines(self):
        text = "第一章\n痛！\n好痛！\n第二章\n醒了\n天亮。\n第三章\n又来\n天黑。\n第四章\n走吧。\n"
        book = split_book(text, "x")
        # Only two of four bare headings are followed by a title-like line
        assert [c.title for c in book.chapters()] == ["第一章", "第二章", "第三章", "第四章"]

    def test_unspaced_volume_heading_in_parsed_epub(self):
        book = split_book(SPLIT_EPUB_PARSED, "x")
        assert [(v.name, [c.title for c in v.chapters]) for v in book.volumes] == [
            (None, ["简介"]),
            ("第一部 小丑", ["第一章 绯红", "第二章 情况"]),
            ("第二部 无面人", ["第一章 希望之地"]),
        ]


def test_face_words_after_flour_like_prefixes():
    pytest.importorskip("opencc")
    assert to_traditional("和面对面，买了白面包") == "和面對面，買了白麵包"


class TestCorrectionDictionary:
    def _dict(self, tmp_path, body):
        p = tmp_path / "fix.txt"
        p.write_text(body, encoding="utf-8")
        return str(p)

    def test_load_tab_comma_comments_and_bom(self, tmp_path):
        path = tmp_path / "fix.txt"
        path.write_bytes("﻿# 註解\n\n无面人\t無面人\n黑面草,黑面草\n无面人\t無面者\n".encode("utf-8"))
        assert load_dict(str(path)) == [("无面人", "無面者"), ("黑面草", "黑面草")]

    def test_load_rejects_malformed_line(self, tmp_path):
        with pytest.raises(ValueError, match=":2:"):
            load_dict(self._dict(tmp_path, "无面人\t無面人\n只有一欄\n"))

    def test_simplified_key_is_protected_from_opencc(self):
        pytest.importorskip("opencc")
        assert to_traditional("“无面人”来了") == "“無麵人”來了"  # the OpenCC error itself
        assert to_traditional("“无面人”来了", [("无面人", "無面人")]) == "“無面人”來了"

    def test_traditional_key_fixes_the_output(self):
        pytest.importorskip("opencc")
        assert to_traditional("黑面草", [("黑麵草", "黑面草")]) == "黑面草"

    def test_entries_follow_segmentation(self):
        """An entry fires only where the text segments into it: 征和 (an era
        name) stays out of 特征和, and a one-character entry does not beat
        the word 吃面."""
        pytest.importorskip("opencc")
        fixes = [("征和", "征和"), ("面", "面"), ("无面人", "無面者")]
        assert to_traditional("征和二年，特征和数量", fixes) == "征和二年，特徵和數量"
        assert to_traditional("无面人吃面", fixes) == "無面者吃麵"

    @pytest.mark.parametrize("text,expected", [
        ("戴着白面具", "戴著白面具"),
        ("在王子面前跳舞", "在王子面前跳舞"),
        ("从资料和面谈得知", "從資料和面談得知"),
        ("这里面包括克莱恩", "這裡面包括克萊恩"),
        ("吃白面包和炒面", "吃白麵包和炒麵"),
    ])
    def test_face_words_after_noodle_segmentation(self, text, expected):
        pytest.importorskip("opencc")
        assert to_traditional(text) == expected

    def test_cli_passes_dictionary_path(self, novel, monkeypatch, tmp_path):
        path = self._dict(tmp_path, "无面人\t無面人\n")
        seen = TestCli()._main(["-i", novel[0], "-o", novel[1], "-f", "vertical", "--zh", "s2twp", "--zh-dict", path],
                               monkeypatch)
        assert seen["config"]["output"]["zh_dict"] == os.path.abspath(path)

    def test_cli_missing_dictionary_is_a_config_error(self, novel, monkeypatch, tmp_path):
        import cleaner
        monkeypatch.setattr(sys, "argv", ["cleaner.py", "-i", novel[0], "-o", novel[1], "-f", "vertical",
                                          "--zh", "s2twp", "--zh-dict", str(tmp_path / "nope.txt")])
        with pytest.raises(SystemExit) as e:
            cleaner.main()
        assert e.value.code == 2

    def test_cli_malformed_dictionary_is_a_config_error(self, novel, monkeypatch, tmp_path, caplog):
        import cleaner
        path = self._dict(tmp_path, "无面人\t無面人\n只有一欄\n")
        monkeypatch.setattr(sys, "argv", ["cleaner.py", "-i", novel[0], "-o", novel[1], "-f", "vertical",
                                          "--zh", "s2twp", "--zh-dict", path])
        with pytest.raises(SystemExit) as e:
            cleaner.main()
        assert e.value.code == 2
        assert ":2:" in caplog.text  # the bad line is named

    def test_cli_zh_without_opencc_is_a_config_error(self, novel, monkeypatch):
        import cleaner
        monkeypatch.setitem(sys.modules, "opencc", None)  # import opencc → ImportError
        monkeypatch.setattr(sys, "argv", ["cleaner.py", "-i", novel[0], "-o", novel[1], "-f", "vertical", "--zh", "s2twp"])
        with pytest.raises(SystemExit) as e:
            cleaner.main()
        assert e.value.code == 2

    def test_process_file_applies_dictionary(self, novel, tmp_path):
        pytest.importorskip("opencc")
        src, out = novel
        config = load_config(None)
        config.setdefault("output", {}).update(zh_convert="s2twp", zh_dict=self._dict(tmp_path, "钨丝灯\t鎢絲燈泡\n"))
        status, path = process_file(src, None, None, config, out, output_format="vertical")
        assert status == "ok"
        assert "鎢絲燈泡" in _zip(open(path, "rb").read()).read("OEBPS/text/c00001.xhtml").decode()


class TestBuiltinFixes:
    def test_file_parses_and_cites_sources(self):
        entries = load_dict(BUILTIN_FIXES_PATH)
        assert len(entries) > 150
        header = open(BUILTIN_FIXES_PATH, encoding="utf-8").read(3000)
        assert "Apache-2.0" in header and "sts-lib" in header

    @pytest.mark.parametrize("text,expected", [
        ("可以去补领这周的薪水", "可以去補領這週的薪水"),    # upstream after 1.4.1
        ("有上千年历史的组织", "有上千年歷史的組織"),        # issue #886
        ("把骰子丢进海里", "把骰子丟進海裡"),                # issue #886
        ("多个旧识", "多個舊識"),                            # sts-lib #3
        ("一个中年人", "一個中年人"),                        # sts-lib #3
        ("一个人制造出围攻的效果", "一個人製造出圍攻的效果"),  # novel check
    ])
    def test_corrections_apply(self, text, expected):
        pytest.importorskip("opencc")
        assert to_traditional(text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("那周围杂草倒伏", "那周圍雜草倒伏"),      # upstream 那周 left out
        ("知道冲锋会失败", "知道衝鋒會失敗"),      # upstream 道冲 left out
        ("一道冲击波", "一道衝擊波"),
    ])
    def test_rejected_upstream_entries_stay_out(self, text, expected):
        pytest.importorskip("opencc")
        assert to_traditional(text) == expected

    def test_unopenable_dictionaries_fall_back_to_plain_opencc(self, monkeypatch, caplog):
        """If OpenCC cannot open the layered config, the book still converts,
        without corrections, and the loss is logged."""
        pytest.importorskip("opencc")
        import output.zhconvert as v

        def boom(*_a, **_k):
            raise RuntimeError("x.json not found or not accessible.")

        monkeypatch.setattr(v, "_layered_converter", boom)
        monkeypatch.setattr(v, "_converters", {})
        assert v.convert("可以去补领这周的薪水", "s2twp") == "可以去補領這周的薪水"  # stock s2twp
        assert "Chinese corrections not applied" in caplog.text
