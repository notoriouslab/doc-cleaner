"""The regular EPUB is split into one file per heading (output/epub.py)."""
import io
import re
import zipfile
import xml.etree.ElementTree as ET

import pytest

from output.epub import _MAX_PART_BYTES, render_raw_epub
from output.vertical import FRONT_TITLE, render_vertical_epub


def _book(data):
    zf = zipfile.ZipFile(io.BytesIO(data))
    opf = zf.read("OEBPS/content.opf").decode()
    spine = re.findall(r'<itemref idref="([^"]+)"/>', opf)
    hrefs = dict(re.findall(r'<item id="([^"]+)" href="([^"]+)"', opf))
    pages = [zf.read("OEBPS/" + hrefs[i]).decode() for i in spine]
    nav = zf.read("OEBPS/nav.xhtml").decode()
    ncx = zf.read("OEBPS/toc.ncx").decode()
    for doc in pages + [nav, ncx, opf]:
        ET.fromstring(doc)  # every file stands on its own
    for href in re.findall(r'href="(text/[^"]+)"', nav) + re.findall(r'src="(text/[^"]+)"', ncx):
        assert "OEBPS/" + href in zf.namelist(), href
    return spine, pages, nav, ncx


def _nav_tree(nav):
    """[(label, [child labels])] from nav.xhtml, the document title first."""
    root = ET.fromstring(nav)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    ol = root.find(".//x:nav/x:ol", ns)
    return [(li.find("x:a", ns).text, [a.text for a in li.findall("x:ol/x:li/x:a", ns)])
            for li in ol.findall("x:li", ns)]


def test_short_document_stays_one_file():
    spine, pages, nav, _ = _book(render_raw_epub("一段文字。\n\n另一段。", "短.txt"))
    assert spine == ["content"]
    assert "<p>一段文字。</p>" in pages[0]
    assert _nav_tree(nav) == [("短.txt", [])]


def test_nav_is_not_a_reading_page():
    spine, _, _, _ = _book(render_raw_epub("# 一\n\n甲\n\n# 二\n\n乙", "x.md"))
    assert "nav" not in spine


def test_markdown_headings_open_files_and_group_in_two_levels():
    md = "前言。\n\n# 第一部\n\n## 甲章\n\n甲。\n\n## 乙章\n\n乙。\n\n# 第二部\n\n## 丙章\n\n丙。"
    spine, pages, nav, ncx = _book(render_raw_epub(md, "書.md"))
    assert len(pages) == 1 + 5          # 第一部, 甲章, 乙章, 第二部, 丙章
    assert "<p>前言。</p>" in pages[0]
    assert "<h2>乙章</h2>" in pages[3] and "<p>乙。</p>" in pages[3]
    assert _nav_tree(nav) == [("書.md", []), ("第一部", ["甲章", "乙章"]), ("第二部", ["丙章"])]
    assert '<meta name="dtb:depth" content="2"/>' in ncx
    orders = [int(n) for n in re.findall(r'playOrder="(\d+)"', ncx)]
    assert sorted(orders) == list(range(1, len(orders) + 1))


# Shapes taken from real books (see tests/test_vertical.py for the same rules).
# 十日终焉.txt: a contents listing comes first, and the volume line sits right
# under the first chapter heading.
TXT_NOVEL = """十日终焉·已完结

杀虫队队员 著

* * *

第0001章 空屋
第0002章 说谎

第0001章 空屋

第一卷 我听到了你们

一个老旧的钨丝灯被黑色的电线悬在屋子中央。

第0002章 说谎

“既然不是强制的，那我一分钱都不捐。”

第二卷 我看到了你们

第0003章 裂缝

裂缝。
"""

# 诡秘之主.txt: bare headings with the title on the next line, 番外 over chapters.
SPLIT_TXT = """作者：爱潜水的乌贼

第一部
小丑
第一章
绯红
痛！
第二章
情况
醒了。
第二部
无面人
第三章
希望之地
天亮。
番外
番外 一个普通人的日常（1）
日常。
番外 那个角落（上）
角落。
"""

# 十日终焉.epub as parsed: `##` chapters, volumes as plain lines between them.
EPUB_PLAIN_VOLUMES = """# 十日终焉
作者：杀虫队队员

## 内容简介:

杀虫队队员 著

## 第0001章 空屋

第一卷 我听到了你们

一个老旧的钨丝灯被黑色的电线悬在屋子中央。

## 第0002章 说谎

捐款。

第二卷 我看到了你们

## 第0003章 裂缝

裂缝。
"""

# 诡秘之主.epub as parsed: volumes are `##` headings with no space (第七部倒吊人).
EPUB_HEADING_VOLUMES = """# 诡秘之主

作者：爱潜水的乌贼

## 简介

蒸汽与机械。

## 第一部小丑

## 第一章 绯红

痛！

## 第二章 情况

醒了。

## 第二部无面人

万物皆有神性。

## 第三章 欢迎

欢迎。
"""

NOVELS = {
    "txt_volume_under_heading": (TXT_NOVEL, [
        ("第一卷 我听到了你们", ["第1章 空屋", "第2章 说谎"]),
        ("第二卷 我看到了你们", ["第3章 裂缝"]),
    ]),
    "txt_split_headings": (SPLIT_TXT, [
        ("第一部 小丑", ["第一章 绯红", "第二章 情况"]),
        ("第二部 无面人", ["第三章 希望之地"]),
        ("番外", ["番外 一个普通人的日常（1）", "番外 那个角落（上）"]),
    ]),
    "epub_plain_volumes": (EPUB_PLAIN_VOLUMES, [
        ("内容简介:", []),
        ("第一卷 我听到了你们", ["第1章 空屋", "第2章 说谎"]),
        ("第二卷 我看到了你们", ["第3章 裂缝"]),
    ]),
    "epub_heading_volumes": (EPUB_HEADING_VOLUMES, [
        ("简介", []),
        ("第一部 小丑", ["第一章 绯红", "第二章 情况"]),
        ("第二部 无面人", ["第三章 欢迎"]),
    ]),
}


@pytest.mark.parametrize("name", NOVELS)
def test_novel_contents(name):
    text, expected = NOVELS[name]
    _, _, nav, _ = _book(render_raw_epub(text, "书.txt"))
    assert _nav_tree(nav)[1:] == expected


@pytest.mark.parametrize("name", NOVELS)
def test_novel_matches_the_vertical_epub(name):
    """Same volumes and chapters as the vertical novel EPUB of the same text."""
    text, _ = NOVELS[name]
    _, _, nav, _ = _book(render_raw_epub(text, "书.txt"))
    _, _, vnav, _ = _book(render_vertical_epub(text, "书.txt"))
    vertical = [entry for entry in _nav_tree(vnav) if entry[0] != FRONT_TITLE]
    assert _nav_tree(nav)[1:] == vertical


def test_novel_text_is_kept_and_structure_lines_are_not_repeated():
    _, pages, _, _ = _book(render_raw_epub(TXT_NOVEL, "书.txt"))
    body = "".join(p.split("<body>")[1] for p in pages)
    assert "一个老旧的钨丝灯被黑色的电线悬在屋子中央。" in pages[2]   # 第1章, after 第一卷
    assert body.count("我听到了你们") == 1                          # the volume heading only
    assert "<p>第0001章 空屋</p>" not in body                       # the listing is gone
    assert "杀虫队队员 著" in pages[0]


def test_novel_split_title_line_is_not_repeated():
    _, pages, _, _ = _book(render_raw_epub(SPLIT_TXT, "书.txt"))
    body = "".join(p.split("<body>")[1] for p in pages)
    assert body.count("绯红") == 1 and "<h2>第一章 绯红</h2>" in body
    assert "<p>痛！</p>" in body


def test_lone_title_heading_stays_on_the_first_page():
    md = "# 報告\n\n摘要。\n\n## 方法\n\n甲。\n\n## 結果\n\n乙。"
    _, pages, nav, _ = _book(render_raw_epub(md, "x.md"))
    assert "<h1>報告</h1>" in pages[0]
    assert _nav_tree(nav) == [("x.md", []), ("方法", []), ("結果", [])]


def test_document_with_a_stray_chapter_mention_is_not_a_novel():
    md = "## 背景\n\n第三章介紹方法\n\n## 方法\n\n第四章說明結果\n\n## 結論\n\n完。"
    _, pages, nav, _ = _book(render_raw_epub(md, "x.md"))
    assert _nav_tree(nav)[1:] == [("背景", []), ("方法", []), ("結論", [])]
    assert "<p>第三章介紹方法</p>" in "".join(pages)


def test_part_heading_keeps_its_word():
    text = "第一部分\n甲。\n第1章 一\n丙。\n第二部分\n乙。\n第2章 二\n丁。"
    _, _, nav, _ = _book(render_raw_epub(text, "x.txt"))
    assert [t for t, _ in _nav_tree(nav)[1:]] == ["第一部分", "第二部分"]


def test_headings_in_code_blocks_do_not_split():
    md = "## 說明\n\n```\n# 不是標題\n## 也不是\n```\n\n結尾。"
    spine, pages, _, _ = _book(render_raw_epub(md, "x.md"))
    assert len(spine) == 2
    assert "# 不是標題" in pages[1]


def test_long_text_is_cut_between_paragraphs():
    para = "長" * 1000
    lines = [para] * 600                                   # ~1.8 MB, no heading
    # A small table and list stay whole; ones bigger than a file are cut.
    lines[300:300] = ["| a | b |", "|---|---|"] + [f"| {'表' * 100} | 2 |"] * 50
    lines[100:100] = [f"- {'項' * 100}"] * 50
    _, pages, _, _ = _book(render_raw_epub("\n".join(lines), "長.txt"))
    assert len(pages) > 5
    assert max(len(p.encode()) for p in pages) < 2 * _MAX_PART_BYTES
    assert sum(p.count("<table>") for p in pages) == 1
    assert sum(p.count("<ul>") for p in pages) == 1
    assert sum(p.count("長" * 1000) for p in pages) == 600  # nothing lost


def test_block_bigger_than_a_file_is_cut_inside_and_repaired():
    table = ["| 欄一 | 欄二 |", "|---|---|"] + [f"| {k} | {'表' * 300} |" for k in range(2000)]
    code = ["```python"] + [f"x{k} = '{'碼' * 300}'" for k in range(2000)] + ["```"]
    items = [f"- {'項' * 300}{k}" for k in range(2000)]
    _, pages, _, _ = _book(render_raw_epub("\n".join(table + [""] + code + [""] + items), "大.md"))
    assert max(len(p.encode()) for p in pages) < 3 * _MAX_PART_BYTES
    tables = [p for p in pages if "<table>" in p]
    assert len(tables) > 1 and all("<th>欄一</th>" in p for p in tables)   # header repeated
    assert sum(p.count("<tr>") for p in tables) == 2000 + len(tables)       # every row once
    assert sum(p.count("x") for p in pages if "<pre>" in p) >= 2000
    assert all(p.count("<pre>") == p.count("</pre>") for p in pages)
    assert sum(p.count("<li>") for p in pages) == 2000


def test_chapter_lines_inside_code_do_not_cut():
    md = "## 第一章 甲\n文\n```\n## 第二章 code\nx\n```\n## 第三章 丙\n文\n"
    _, pages, _, _ = _book(render_raw_epub(md, "x.md"))   # _book parses every file
    assert any("## 第二章 code" in p for p in pages)


def test_other_line_breaks_do_not_hide_a_fence():
    md = "## A\nfoo\u2028```\ncode\n## not-heading\n```\n## B\nend\n"
    _, pages, nav, _ = _book(render_raw_epub(md, "x.md"))
    assert [t for t, _ in _nav_tree(nav)[1:]] == ["A", "B"]


def test_text_beside_a_contents_listing_is_kept():
    md = ("## 目录\n第一章 甲\n第二章 乙\n第三章 丙\n第四章 丁\n本书由某某整理，仅供交流\n"
          "## 第一章 甲\n正文一\n## 第二章 乙\n正文二\n")
    _, pages, nav, _ = _book(render_raw_epub(md, "x.md"))
    body = "".join(pages)
    assert "本书由某某整理" in body and "<p>第三章 丙</p>" not in body
    assert [t for t, _ in _nav_tree(nav)[1:]] == ["第一章 甲", "第二章 乙"]


def test_a_table_row_is_never_a_chapter_title():
    text = "第一章\n| a | b |\n|---|---|\n| 1 | 2 |\n第二章\n乙\n文\n第三章\n丙\n文\n第四章\n丁\n文\n"
    _, pages, nav, _ = _book(render_raw_epub(text, "x.txt"))
    assert _nav_tree(nav)[1][0] == "第一章"
    assert "<th>a</th>" in pages[1]


def test_regulation_chapters_split_and_keep_their_markdown():
    """A heading-less document with 第N章 lines is cut there; its tables stay tables."""
    text = ("組織章程\n\n第一章 總則\n\n第1條 本會名稱。\n\n| 職稱 | 人數 |\n|---|---|\n| 理事 | 9 |\n\n"
            "第二章 組織\n\n第5條 理事會。\n\n- 召集\n- 表決\n")
    _, pages, nav, _ = _book(render_raw_epub(text, "章程.pdf"))
    assert _nav_tree(nav)[1:] == [("第一章 總則", []), ("第二章 組織", [])]
    assert "<table>" in pages[1] and "<th>職稱</th>" in pages[1]
    assert "<li>表決</li>" in pages[2] and "<p>第5條 理事會。</p>" in pages[2]


@pytest.mark.parametrize("others, novel", [(2, True), (3, False)])
def test_markdown_is_read_as_a_novel_when_half_its_headings_are_chapters(others, novel):
    md = "".join(f"## 附錄{k}\n\n文。\n\n" for k in range(others))
    md += "## 第0001章 一\n\n第一卷 上\n\n甲。\n\n## 第0002章 二\n\n乙。\n"
    _, _, nav, _ = _book(render_raw_epub(md, "x.md"))
    titles = [t for t, _ in _nav_tree(nav)]
    assert ("第一卷 上" in titles) is novel          # the plain volume line groups
    assert ("第1章 一" in str(_nav_tree(nav))) is novel


def test_markup_in_headings_is_escaped_everywhere():
    text = "第1章 <script>x</script>&]]>\n甲。\n第2章 \"二\" 'b'\n乙。\n"
    md = "## a<b>&amp;\n\n甲。\n\n## </h2><script>\n\n乙。"
    for data in (render_raw_epub(text, "x.txt"), render_raw_epub(md, "y.md")):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                if name.endswith((".xhtml", ".ncx", ".opf")):
                    doc = zf.read(name).decode()
                    ET.fromstring(doc)
                    assert "<script>" not in doc
