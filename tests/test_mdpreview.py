"""Unit tests for macapp/mdpreview.py — Markdown → safe HTML renderer (D2–D4)."""

import pytest

from macapp import mdpreview
from macapp.mdpreview import render


def r(md):
    return mdpreview.render(md)


class TestBlocks:
    def test_heading_levels(self):
        for level in range(1, 7):
            out = r("#" * level + " Title")
            assert f"<h{level}>Title</h{level}>" in out

    def test_paragraph(self):
        out = r("hello world\nsecond line")
        assert "<p>hello world second line</p>" in out

    def test_paragraphs_split_on_blank(self):
        out = r("para one\n\npara two")
        assert "<p>para one</p>" in out and "<p>para two</p>" in out

    def test_pipe_table_real_delimiter(self):
        md = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        out = r(md)
        assert "<table>" in out
        assert "<th>A</th>" in out and "<th>B</th>" in out
        assert "<td>1</td>" in out and "<td>2</td>" in out

    def test_table_empty_header_row(self):
        md = "| | |\n| --- | --- |\n| x | y |"
        out = r(md)
        assert "<table>" in out
        assert "<th></th>" in out  # empty cell, table not broken
        assert "<td>x</td>" in out

    def test_escaped_pipe_in_cell_kept_as_one_cell(self):
        # parsers escape '|' inside cells as '\\|' — preview must not split on it
        md = "| A | B |\n| --- | --- |\n| a\\|b | c |"
        out = r(md)
        assert "<td>a|b</td>" in out
        assert "<td>c</td>" in out
        assert "<td>a\\</td>" not in out

    def test_escaped_backslash_then_delimiter(self):
        # cell ending in a literal backslash: rendered as '\\\\' + real delimiter
        md = "| P | V |\n| --- | --- |\n| C:\\\\ | x |"
        out = r(md)
        assert "<td>C:\\</td>" in out
        assert "<td>x</td>" in out

    def test_unordered_list(self):
        out = r("- one\n- two")
        assert "<ul>" in out and "<li>one</li>" in out and "<li>two</li>" in out

    def test_ordered_list(self):
        out = r("1. one\n2. two")
        assert "<ol>" in out and "<li>one</li>" in out and "<li>two</li>" in out

    def test_blockquote(self):
        out = r("> quoted text")
        assert "<blockquote>quoted text</blockquote>" in out

    def test_fenced_code(self):
        out = r("```\ncode line\n```")
        assert "<pre><code>code line</code></pre>" in out

    def test_horizontal_rule(self):
        out = r("a\n\n---\n\nb")
        assert "<hr>" in out


class TestInline:
    def test_bold(self):
        assert "<strong>x</strong>" in r("**x**")
        assert "<strong>y</strong>" in r("__y__")

    def test_italic(self):
        assert "<em>x</em>" in r("*x*")

    def test_inline_code(self):
        assert "<code>foo</code>" in r("`foo`")

    def test_code_protects_emphasis(self):
        # asterisks inside code must NOT become <em>
        out = r("`a*b*c`")
        assert "<code>a*b*c</code>" in out
        assert "<em>" not in out

    def test_valid_link(self):
        out = r("[site](https://e.com)")
        assert '<a href="https://e.com">site</a>' in out

    def test_mailto_link(self):
        out = r("[mail](mailto:a@b.com)")
        assert '<a href="mailto:a@b.com">mail</a>' in out


class TestSecurity:
    def test_script_tag_escaped(self):
        out = r("hello <script>alert(1)</script> world")
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_script_in_table_cell_escaped(self):
        md = "| A | B |\n| --- | --- |\n| <script>x</script> | ok |"
        out = r(md)
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_script_in_code_block_escaped(self):
        out = r("```\n<script>x</script>\n```")
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_javascript_link_neutralized(self):
        out = r("[click](javascript:alert(1))")
        # No anchor element at all; the text may appear inert but is not a link.
        assert "<a" not in out
        assert "href" not in out

    def test_href_quote_breakout_neutralized(self):
        # scheme is valid (https) but the URL contains a quote → suspicious,
        # so no anchor is emitted, and any quote present is escaped.
        out = r('[x](https://e.com" onmouseover="alert(1))')
        assert "<a" not in out                 # no link emitted for a dirty URL
        assert 'onmouseover="' not in out      # no real (raw-quote) attribute
        assert "&quot;" in out                 # the quote is escaped, not raw

    def test_data_uri_link_neutralized(self):
        out = r("[x](data:text/html,<script>1</script>)")
        assert "<a" not in out


class TestFrontmatter:
    SAMPLE = (
        '---\n'
        'title: "My Doc"\n'
        'description: "Raw extraction"\n'
        'pubDate: "2026-06-12 00:00+08:00"\n'
        'draft: true\n'
        'tags: []\n'
        'sourcePath: "/x/y.txt"\n'
        '---\n'
        '# My Doc\n\nBody text here.'
    )

    def test_title_shown_frontmatter_hidden(self):
        out = r(self.SAMPLE)
        assert "My Doc" in out
        assert "pubDate:" not in out  # raw frontmatter line hidden
        assert "sourcePath:" not in out
        assert "Body text here." in out

    def test_no_frontmatter_renders_from_top(self):
        out = r("# Heading\n\ntext")
        assert "<h1>Heading</h1>" in out

    def test_unterminated_frontmatter_treated_as_body(self):
        # opening --- but no closing --- → do not hang, render as body
        out = r("---\ntitle: x\nstill going")
        assert out != ""  # produced something, no exception/hang


class TestEdge:
    def test_empty_string(self):
        assert r("") == ""

    def test_whitespace_only(self):
        assert r("   \n  \n").strip() == ""

    def test_nul_byte_does_not_crash(self):
        # \x00 is used internally as a code-span sentinel; a literal \x00 in the
        # source (incl. a fake "\x00<digit>\x00" placeholder) must not IndexError.
        assert isinstance(r("a \x000\x00 b"), str)
        assert isinstance(r("real `code` and \x005\x00 fake"), str)

    def test_pathological_unclosed_brackets_is_fast(self):
        # ReDoS guard: a huge single run of "[a](" must not hang (O(n^2) link
        # regex backtracking) — the oversized run is escaped, not parsed.
        out = r("[a](" * 60000)  # ~240KB single line, within byte cap
        assert isinstance(out, str) and len(out) > 0


# ── pictures (redesign-app-two-pane D6) ─────────────────────────────────────

_PNG_URI = "data:image/png;base64,iVBORw0KGgo="


class _Loader:
    """A fake image_loader that records every path it is asked for."""

    def __init__(self, answer=_PNG_URI):
        self.answer = answer
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return self.answer


class TestImages:
    def test_valid_data_uri_becomes_img(self):
        out = render("![封面](book_images/cover.png)", image_loader=_Loader())
        assert f'<img src="{_PNG_URI}" alt="封面">' in out

    def test_angle_bracket_path_with_ampersand_reaches_loader_raw(self):
        loader = _Loader()
        out = render("![](<Q&A book_images/a.png>)", image_loader=loader)
        assert loader.paths == ["Q&A book_images/a.png"]
        assert "<img" in out

    @pytest.mark.parametrize("answer", [
        "javascript:alert(1)",
        'data:image/png;base64,x" onerror="a',
        "data:image/svg+xml;base64,PHN2Zz4=",
        "https://e.com/a.png",
        None,
        "",
    ])
    def test_anything_but_a_clean_data_uri_shows_alt_only(self, answer):
        out = render("![alt text](a.png)", image_loader=_Loader(answer))
        assert "<img" not in out
        assert "alt text" in out
        assert "onerror" not in out and "javascript" not in out

    def test_alt_is_escaped(self):
        out = render('![<script>x</script>"](a.png)', image_loader=_Loader())
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_alt_is_escaped_when_not_loaded(self):
        out = render("![<b>x</b>](a.png)", image_loader=_Loader(None))
        assert "<b>" not in out and "&lt;b&gt;" in out

    def test_without_loader_no_img(self):
        out = render("![alt](a.png)")
        assert "<img" not in out and "alt" in out

    def test_links_unchanged(self):
        out = render("[x](https://e.com)", image_loader=_Loader())
        assert '<a href="https://e.com">x</a>' in out

    def test_picture_inside_a_link(self):
        out = render("[![a](p.png)](https://e.com)", image_loader=_Loader())
        assert '<a href="https://e.com"><img' in out

    def test_code_span_is_not_a_picture(self):
        loader = _Loader()
        out = render("see `![x](a.png)` here", image_loader=loader)
        assert loader.paths == []
        assert "<code>![x](a.png)</code>" in out

    def test_control_char_in_source_does_not_collide(self):
        out = render("a\x011\x01 ![x](a.png)", image_loader=_Loader())
        assert out.count("<img") == 1
        assert "\x01" not in out

    def test_pictures_in_table_cells_and_list_items_reach_loader(self):
        loader = _Loader()
        md = "| a | b |\n| --- | --- |\n| ![t](t.png) | x |\n\n- ![l](l.png)\n\n1. ![o](o.png)\n\n> ![q](q.png)\n\n# ![h](h.png)"
        out = render(md, image_loader=loader)
        assert loader.paths == ["t.png", "l.png", "o.png", "q.png", "h.png"]
        assert out.count("<img") == 5

    def test_emphasis_around_a_picture(self):
        out = render("![x](a.png) _y_", image_loader=_Loader("data:image/png;base64,ab+cd/ef=="))
        assert "<em>y</em>" in out and 'src="data:image/png;base64,ab+cd/ef=="' in out


class TestPlaceholdersNeverReachAnHref:
    """A picture or code span inside a link URL must not land in href."""

    @pytest.mark.parametrize("md", [
        "[x](https://e.com/![a](p.png))",
        "[x](https://e.com/`code`)",
    ])
    def test_no_markup_inside_href(self, md):
        out = render(md, image_loader=_Loader())
        assert "<a " not in out


class TestPictureParsingStaysLinear:
    """Red team 2026-12-19: an unclosed `![a](<` run made picture parsing quadratic."""

    def test_unclosed_picture_runs_render_quickly(self):
        import time
        t = time.monotonic()
        out = render("![a](<" * 8000, image_loader=_Loader())
        assert time.monotonic() - t < 1.0
        assert "<img" not in out

    def test_unclosed_link_runs_render_quickly(self):
        import time
        t = time.monotonic()
        render("[a](" * 12000)
        render("[a](x" * 9000)
        assert time.monotonic() - t < 1.0

    def test_long_but_bounded_paths_still_load(self):
        loader = _Loader()
        path = "d" * 900 + "/a.png"
        assert "<img" in render(f"![x]({path})", image_loader=loader)
        assert loader.paths == [path]
