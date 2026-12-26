"""EPUBs that read well on small e-paper readers (output/epub.py, output/plaintext.py)."""
import io
import random
import re
import xml.etree.ElementTree as ET
import zipfile

import pytest

import cleaner
from output.epub import _MAX_PART_BYTES, _take_book_head, markdown_to_xhtml, render_ai_epub, render_raw_epub
from output.plaintext import is_wrapped, join_wrapped
from output.vertical import _is_chapter_line, _is_volume_line, render_vertical_epub
from output.zhconvert import language_of


def _files(data):
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        files = {n: zf.read(n).decode() for n in zf.namelist() if n.endswith(("xhtml", "opf", "ncx", "css"))}
    for name, text in files.items():
        if not name.endswith("css"):
            ET.fromstring(text)
    return files


def _body(data):
    files = _files(data)
    opf = files["OEBPS/content.opf"]
    hrefs = dict(re.findall(r'<item id="([^"]+)" href="([^"]+)"', opf))
    names = re.findall(r'<itemref idref="([^"]+)"/>', opf)
    return "".join(files[f"OEBPS/{hrefs[n]}"].split("<body>")[1] for n in names)


def _titles(data):
    return re.findall(r"<text>(.*?)</text>", _files(data)["OEBPS/toc.ncx"])[2:]


# ── inline markup ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, html", [
    ("***粗斜***", "<em><strong>粗斜</strong></em>"),
    ("***a** b*", "<em><strong>a</strong> b</em>"),
    ("**a *b* c**", "<strong>a <em>b</em> c</strong>"),
    ("**a *b** c*", "<em><em>a <em>b</em></em> c</em>"),   # as CommonMark
    ("**「重點」**說明", "<strong>「重點」</strong>說明"),
    ("*** START ***", "*** START ***"),
    ("my_file_name_v2 _斜_", "my_file_name_v2 <em>斜</em>"),
    ("3*4*5", "3*4*5"),
    ("他說**就走了", "他說**就走了"),
    ("`a*b` 與 *c*", "<code>a*b</code> 與 <em>c</em>"),
    ("`x_y` `z_w`", "<code>x_y</code> <code>z_w</code>"),
    ("**粗 `a*b` 字**", "<strong>粗 <code>a*b</code> 字</strong>"),
    ("``a`b`` `落單", "<code>a`b</code> `落單"),
    ("`<b>` & <i>", "<code>&lt;b&gt;</code> &amp; &lt;i&gt;"),
])
def test_inline_markup(text, html):
    assert markdown_to_xhtml(text) == f"<p>{html}</p>"


def test_any_mix_of_marks_is_well_formed():
    rnd = random.Random(20261226)
    pieces = ["*", "**", "***", "_", "__", "`", "``", "|", " ", "\\", "字", "a", "1", "<", "&", "。", "\n", "- ",
              "  - ", "# ", "> ", "```", "\n```\n", "1. ", "|--|:-:|\n", "\x00", "![x](epub-img:img0001.jpg)"]
    for _ in range(2000):
        text = "".join(rnd.choices(pieces, k=rnd.randint(1, 40)))
        xhtml = markdown_to_xhtml(text, {"img0001.jpg": b"x"})
        try:
            ET.fromstring(f"<r>{xhtml}</r>")
        except ET.ParseError as e:
            pytest.fail(f"{text!r} -> {xhtml!r}: {e}")


@pytest.mark.parametrize("text", ["*a " * 40000, "a* *b_ " * 20000, "`" * 3 + " x`" * 60000, "_a*" * 40000,
                                  "|" + "-" * 50000 + "x|\n" * 2, "| a |\n|" + "--" * 20000 + "x|"])
def test_long_lines_do_not_stall(text):
    ET.fromstring(f"<r>{markdown_to_xhtml(text)}</r>")


# ── blocks ──────────────────────────────────────────────────────────────────────

def test_code_block_has_no_blank_first_line_and_always_closes():
    assert markdown_to_xhtml("```py\nif x:\n    y\n```") == "<pre><code>if x:\n    y</code></pre>"
    assert markdown_to_xhtml("```\na") == "<pre><code>a</code></pre>"


def test_nested_lists():
    html = markdown_to_xhtml("- 一\n  - 二\n    1. 三\n  - 四\n- 五\n\n1. 六\n2. 七")
    root = ET.fromstring(f"<r>{html}</r>")
    assert [li.text.strip() for li in root.findall("ul/li")] == ["一", "五"]
    assert [li.text.strip() for li in root.findall("ul/li/ul/li")] == ["二", "四"]
    assert [li.text for li in root.findall("ul/li/ul/li/ol/li")] == ["三"]
    assert [li.text for li in root.findall("ol/li")] == ["六", "七"]


def test_table_alignment_and_escaped_pipes():
    html = markdown_to_xhtml("| 項 | 額 | 註 |\n|---|---:|:-:|\n| a\\|b | 1 | c\\\\d |")
    assert '<th class="right">額</th>' in html and '<td class="right">1</td>' in html
    assert '<td class="center">c\\d</td>' in html and "<td>a|b</td>" in html


def test_quotes_are_not_italic():
    css = _files(render_raw_epub("> 引用", "x.md"))["OEBPS/styles.css"]
    assert "italic" not in css


# ── plain text ──────────────────────────────────────────────────────────────────

def test_txt_is_never_read_as_markdown():
    text = "他罵***就走了，她說**混蛋**。\n# 不是標題\n- 破折\n| 格 |\n```\nmy_file_name\n1. 一"
    body = _body(render_raw_epub(text, "x.txt", source="txt"))
    for line in text.split("\n"):
        assert f"<p>{line}</p>" in body


def test_epub_text_is_not_markdown_but_keeps_its_headings():
    text = "# 書名\n作者：某人\n\n## 甲\n\n**遮**字 a_b_c\n\n```\n\n## 乙\n\n文"
    data = render_raw_epub(text, "檔.epub", source="epub")
    assert "<p>**遮**字 a_b_c</p>" in _body(data) and _titles(data)[-2:] == ["甲", "乙"]


WRAPPED = ("第一回　靈根育孕源流出　　心性修持大道生\n\n" + "話" * 34 + "，\n" + ("說" * 35 + "\n") * 30 + "完了。\n"
           + "　　" + "新" * 33 + "\n段落。\n第二回　悟徹菩提真妙理\n" + "又" * 35 + "\n再。\n")


def test_wrapped_lines_become_paragraphs():
    assert is_wrapped(WRAPPED.split("\n"))
    data = render_raw_epub(WRAPPED, "x.txt", source="txt")
    paragraphs = re.findall(r"<p>(.*?)</p>", _body(data))
    assert paragraphs == ["話" * 34 + "，" + "說" * 35 * 30 + "完了。", "新" * 33 + "段落。", "又" * 35 + "再。"]
    assert len(_titles(data)) == 2 and _titles(data)[-1].startswith("第二回")


def test_latin_lines_meet_with_a_space():
    line = "It was a bright cold day in April, and the clocks were striking thir"
    joined = join_wrapped("\n".join([line] * 25), lambda ln: False)
    assert joined == " ".join([line] * 25)


@pytest.mark.parametrize("lines", [
    ["短句。"] * 50,                                        # verse
    ["一" * 35] * 10,                                       # too few to tell
    ["一" * n for n in range(5, 200, 3)],                   # a paragraph on each line
])
def test_other_shapes_keep_their_lines(lines):
    text = "\n".join(lines)
    assert join_wrapped(text, lambda ln: False) == text


def test_text_with_no_paragraph_marks_is_not_one_paragraph():
    text = "\n".join(["說" * 34 + "。"] * 4000)
    parts = join_wrapped(text, lambda ln: False).split("\n")
    assert max(map(len, parts)) < 21000 and "".join(parts) == text.replace("\n", "")


def test_contents_listing_with_other_titles_is_dropped():
    titles = ["Down the Hole", "The Pool", "A Race", "The Bill"]
    text = "Contents\n\n" + "\n".join(f"CHAPTER {k}.  {t}" for k, t in enumerate(titles, 1))
    text += "\n\n" + "\n".join(f"CHAPTER {k}.\n{t}\n\nText." for k, t in enumerate(titles, 1))
    data = render_raw_epub(text, "x.txt", source="txt")
    assert _titles(data)[-4:] == [f"CHAPTER {k}." for k in range(1, 5)] and len(_titles(data)) == 4


@pytest.mark.parametrize("text, kept", [
    ("前言\n大綱說明。\n第一章 甲\n第二章 乙\n第三章 丙", ["第一章 甲", "第二章 乙", "第三章 丙"]),
    ("第一則 學而時習之，不亦說乎？\n第二則 溫故而知新！\n第三則 知之為知之\n第四則\n文。", ["溫故而知新"]),
    ("第一卷 起\n第一章 甲\n第二章 乙\n第三章 丙\n第二卷 承\n第一章 丁\n文。\n第二章 戊\n文。\n第三章 己\n文。",
     ["第一卷 起", "第一章 甲", "第三章 丙"]),
    ("第一卷 上\n第一章 甲\n第二卷 下\n第二章 乙\n文。", ["第一卷 上", "第一章 甲", "第二卷 下", "第二章 乙"]),
])
def test_headings_without_text_are_kept(text, kept):
    for data in (render_raw_epub(text, "x.txt", source="txt"), render_vertical_epub(text, "x.txt", txt=True)):
        toc = "".join(_titles(data)) + _files(data)["OEBPS/toc.ncx"]
        assert all(k in toc for k in kept)


def test_volume_under_a_wider_one_keeps_both_names():
    text = "BOOK I\nPART I\nChapter 1\nText.\nPART II\nChapter 2\nText."
    for data in (render_raw_epub(text, "x.txt", source="txt"), render_vertical_epub(text, "x.txt", txt=True)):
        assert "BOOK I PART I" in _titles(data) or "BOOK I PART I" in _files(data)["OEBPS/toc.ncx"]
        assert "PART II" in _files(data)["OEBPS/toc.ncx"]


@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_bom_does_not_make_a_note_a_book(bom):
    data = render_raw_epub(bom + "　　會議記錄\n一。\n二。", "x.txt", source="txt")
    assert "text-indent: 2em" not in _files(data)["OEBPS/styles.css"] and "<p>　　會議記錄</p>" in _body(data)


def test_logs_and_tables_are_not_joined():
    log = "\n".join(f"2026-12-26 11:02:{k:02d} [INFO] request {k:05d} served from the cache in 12 ms" for k in range(30))
    table = "\n".join(f"item{k:03d}          {k:010d}          warehouse north          open" for k in range(30))
    for text in (log, table):
        assert join_wrapped(text, lambda ln: False) == text


def test_short_line_that_ends_a_sentence_ends_the_paragraph():
    text = "\n".join(["說" * 35, "說" * 35, "說" * 35, "完了。"] * 10)
    assert join_wrapped(text, lambda ln: False) == "\n".join(["說" * 105 + "完了。"] * 10)


def test_picture_markup_typed_in_a_txt_is_text():
    line = "![圖](epub-img:img0001.jpg)"
    assert f"<p>{line}</p>" in _body(render_raw_epub(line, "x.txt", source="txt"))


def test_ai_title_is_shown_once_and_above_the_summary():
    for heading, count in (("題", 1), ("別的", 1)):
        page = _body(render_ai_epub({"title": "題", "summary": "摘", "refined_markdown": f"# {heading}\n\n文"}, "x.pdf"))
        assert page.count("<h1>題</h1>") == count and page.index("<h1>題</h1>") < page.index("摘要")


def test_vertical_joins_a_wrapped_txt_only():
    assert "說完了。</p>" in _body(render_vertical_epub(WRAPPED, "x.txt", txt=True))
    assert "說完了。</p>" not in _body(render_vertical_epub(WRAPPED, "x.epub"))


# ── novels ──────────────────────────────────────────────────────────────────────

NOVEL = "第1章 雨\n　　他推開門。\n　　她說。\n第2章 晴\n　　完。\n"


@pytest.mark.parametrize("source, name, novel", [
    ("txt", "x.txt", True), ("epub", "x.epub", True), (None, "x.pdf", False)])
def test_only_books_get_the_novel_style(source, name, novel):
    text = NOVEL if source != "epub" else "# 書\n\n## 第1章 雨\n\n甲。\n\n## 第2章 晴\n\n乙。"
    data = render_raw_epub(text, name, source=source)
    css = _files(data)["OEBPS/styles.css"]
    assert ("text-indent: 2em" in css) is novel
    if source == "txt":
        assert "<p>他推開門。</p>" in _body(data)      # the typed indent would double it


def test_txt_without_chapters_keeps_its_look():
    data = render_raw_epub("　　甲。\n乙。", "x.txt", source="txt")
    assert "text-indent: 2em" not in _files(data)["OEBPS/styles.css"]
    assert "<p>　　甲。</p>" in _body(data)


@pytest.mark.parametrize("line", [
    "第3話 雨", "第三則", "第十二幕：終", "序", "序言", "前言", "番外篇 一", "Chapter 1", "CHAPTER IV. The Rabbit",
    "Chapter 12: It", "Prologue", "PREFACE."])
def test_txt_chapter_lines(line):
    assert _is_chapter_line(line, True) and not _is_chapter_line(line)


def test_circle_zero_and_old_numerals_count_as_numbers():
    # Romance of the Three Kingdoms on Gutenberg (23950) writes 第一○二回
    assert _is_chapter_line("第一○二回：司馬懿戰北原渭橋") and _is_chapter_line("第廿一章 雨")


@pytest.mark.parametrize("line", ["Part II", "BOOK 1", "Part 2: The Sea"])
def test_txt_volume_lines(line):
    assert _is_volume_line(line, True) and not _is_volume_line(line)


@pytest.mark.parametrize("line", [
    "第三幕僚長", "第一話說完", "序列號是多少", "前言不搭後語", "Chapter 1 was the longest", "Chapter Did", "Chapter Mild",
    "part of it", "Part I—though I say it", "Prologue to it all", "Chapter 3,", "第一話，他說", "Bookish 1",
    "Chapter 1. " + "Long " * 20, "Chapter 1. was the longest", "Chapter 1 - was the longest", "part I. it was",
    "chapter 3 (see the table) gives the", "前言一出，全場嘩然！", "序幕一拉開，觀眾就鼓掌！", "第一話「你好」他說"])
def test_txt_text_lines(line):
    assert not _is_chapter_line(line, True) and not _is_volume_line(line, True)


def test_long_text_without_chapters_is_cut_small():
    data = render_raw_epub("\n".join(["長" * 100] * 1000), "x.txt", source="txt")
    pages = [t for n, t in _files(data).items() if "/text/" in n]
    assert len(pages) >= 5 and max(len(p.encode()) for p in pages) < 1.3 * _MAX_PART_BYTES
    assert sum(p.count("<p>") for p in pages) == 1000


# ── title, author, language ─────────────────────────────────────────────────────

def test_title_and_author_come_from_the_book():
    data = render_raw_epub("# 書名\n作者：某人\n\n## 甲\n\n文", "a.epub", source="epub")
    opf = _files(data)["OEBPS/content.opf"]
    assert "<dc:title>書名</dc:title>" in opf and ">某人</dc:creator>" in opf
    assert _body(data).count("書名") == 1 and _body(data).count("某人") == 1


def test_no_author_is_better_than_a_wrong_one():
    files = _files(render_raw_epub("文", "報告.v2.pdf"))
    assert "<dc:title>報告.v2</dc:title>" in files["OEBPS/content.opf"]
    assert "creator" not in files["OEBPS/content.opf"]
    page = files["OEBPS/text/content.xhtml"]
    assert "Raw extraction" not in page and "Source File" not in page


def test_txt_author_line():
    data = render_raw_epub("作者：某人\n" + NOVEL, "x.txt", source="txt")
    assert ">某人</dc:creator>" in _files(data)["OEBPS/content.opf"]
    assert _body(data).count("某人") == 1


def test_ai_summary_and_tags_stay():
    page = _body(render_ai_epub({"title": "題", "summary": "摘", "tags": ["標"], "refined_markdown": "文"}, "x.pdf"))
    assert "摘要" in page and ">摘<" in page and '<span class="tag">標</span>' in page


@pytest.mark.parametrize("text, head", [
    ("# 書\n作者：人\n\n文", ("書", "人", "\n文")), ("作者：人\n\n文", ("", "人", "\n文")), ("文\n", ("", "", "文\n")),
    ("# 書", ("書", "", ""))])
def test_take_book_head(text, head):
    assert _take_book_head(text) == head


@pytest.mark.parametrize("text, tag", [
    ("這個時候他們說", "zh-TW"), ("这个时候他们说", "zh-CN"), ("天地玄黃", "zh-TW"), ("The quick brown fox", "en"),
    ("これはペンです", "ja"), ("안녕하세요 여러분", "ko"), ("", "zh-TW"), ("123 456", "zh-TW"),
    ("été déjà là où même", "und"), ("Привет как дела", "und"),
    ("# 漫畫\n\n![](epub-img:img0001.jpg)\n\n![](epub-img:img0002.jpg)", "zh-TW"),
    ("使用 Python 與 pytest 執行這個測試，並檢查 output 目錄", "zh-TW")])
def test_language_of(text, tag):
    assert language_of(text) == tag


# ── through process_file ────────────────────────────────────────────────────────

@pytest.fixture
def convert(tmp_path):
    def run(name, text, fmt="epub", **out):
        src = tmp_path / name
        src.write_text(text, encoding="utf-8")
        status, path = cleaner.process_file(str(src), "none", "", {"output": out}, str(tmp_path / "out"), fmt)
        assert status == "ok"
        with open(path, "rb") as f:
            return f.read()
    return run


def test_txt_and_md_take_their_own_path(convert):
    assert "<p>**a**</p>" in _body(convert("a.txt", "**a**"))
    assert "<strong>a</strong>" in _body(convert("b.md", "**a**"))


def test_vertical_joins_from_process_file(convert):
    assert "說完了。</p>" in _body(convert("w.txt", WRAPPED, "vertical"))


def test_language_reaches_the_book(convert):
    assert "<dc:language>en<" in _files(convert("a.txt", "Just some English text."))["OEBPS/content.opf"]
    assert "<dc:language>ja<" in _files(convert("b.txt", "Text.", epub_language="ja"))["OEBPS/content.opf"]


# ── verse and author ────────────────────────────────────────────────────────────

_IN = "　" * 4
VERSE = ("第一回　甲\n\n" + ("說" * 35 + "\n") * 30 + "完了。詩曰：\n"
         + _IN + "混沌未分天地亂，茫茫渺渺無人見。\n" + _IN + "自從盤古破鴻濛，開闢從茲清濁辨。\n\n"
         + "說" * 35 + "\n完。\n"
         + _IN + "迅" * 25 + "，逍遙四季無人管。」\n漁翁道：「" + "你" * 30 + "\n好。」\n"
         + _IN + "靈" * 30 + "，元\n氣流通天地遠。\n第二回　乙\n" + "又" * 35 + "\n再。\n")


def _renders(text, name="x.txt"):
    return (_files(render_raw_epub(text, name, source="txt")),
            _files(render_vertical_epub(text, name, txt=True)))


def test_verse_has_its_own_style_and_keeps_its_lines():
    for files in _renders(VERSE):
        body = "".join(v for k, v in files.items() if k.startswith("OEBPS/text/"))
        verse = re.findall(r'<p class="verse">(.*?)</p>', body)
        assert verse == ["混沌未分天地亂，茫茫渺渺無人見。", "自從盤古破鴻濛，開闢從茲清濁辨。",
                         "迅" * 25 + "，逍遙四季無人管。」", "靈" * 30 + "，元氣流通天地遠。"]
        assert body.count('<div class="verse">') == 3       # the two lines share one
        assert re.search(r"<p>漁翁道", body) and "p.verse" in files["OEBPS/styles.css"]


def test_prose_set_in_everywhere_is_not_verse():
    text = "第一章 甲\n" + (_IN + "這一段是正文。\n") * 5 + "第二章 乙\n" + (_IN + "這也是正文。\n") * 5
    for files in _renders(text):
        assert not any('class="verse"' in v for v in files.values() if isinstance(v, str))


def test_verse_only_in_a_book():
    body = _body(render_raw_epub("採購清單\n" + _IN + "蘋果\n結束\n謝謝", "x.txt", source="txt"))
    assert "verse" not in body


@pytest.mark.parametrize("head, author", [
    ("Title: 西遊記\n\nAuthor: Cheng'en Wu\n\n", "Cheng&#x27;en Wu"),
    ("commit 1\nAuthor: Jane Doe\n\n", None),               # a log
    ("作者：吳承恩\n", "吳承恩"),
])
def test_author_from_the_head_of_a_txt(head, author):
    for files in _renders(head + "第一章 甲\n文。\n第二章 乙\n文。"):
        found = re.findall(r"<dc:creator[^>]*>(.*?)</dc:creator>", files["OEBPS/content.opf"])
        assert [f.replace("&#x27;", "'") for f in found] == ([author.replace("&#x27;", "'")] if author else [])
