"""Chinese conversion (output/zhconvert.py) and its use by every output format."""
import os
import zipfile
from unittest.mock import MagicMock

import pytest

from cleaner import load_config, process_file
from output.zhconvert import already_in_target, convert, script_of

opencc = pytest.importorskip("opencc")


class TestModes:
    def test_s2t_changes_glyphs_not_wording(self):
        assert convert("我们的文件和用户都在台湾，软件的内存", "s2t") == "我們的文件和用戶都在臺灣，軟件的內存"

    def test_s2twp_also_uses_taiwan_wording(self):
        assert convert("我们的文件和用户，软件的内存", "s2twp") == "我們的檔案和使用者，軟體的記憶體"

    def test_t2s_changes_glyphs_not_wording(self):
        assert convert("我們的軟體和記憶體在臺灣，頭髮", "t2s") == "我们的软体和记忆体在台湾，头发"

    def test_builtin_fixes_apply_to_s2t_too(self):
        assert convert("补领这周的薪水", "s2t") == "補領這週的薪水"

    def test_user_dictionary_works_for_t2s(self):
        fixes = [("軟體", "软件"), ("無面者", "无面人")]
        assert convert("我們的軟體，無面者來了", "t2s", fixes) == "我们的软件，无面人来了"

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError):
            convert("文字", "s2hk")


class TestScriptGuard:
    @pytest.mark.parametrize("text,script", [
        ("这个人们说", "simplified"),
        ("這個人們說", "traditional"),
        ("abc 123", None),
    ])
    def test_script_of(self, text, script):
        assert script_of(text) == script

    def test_already_in_target(self):
        assert already_in_target("這個人們說", "s2t")
        assert already_in_target("這個人們說", "s2twp")
        assert not already_in_target("这个人们说", "s2t")
        assert already_in_target("这个人们说", "t2s")
        assert not already_in_target("abc", "s2t")  # nothing to tell by: convert


# ── process_file, every format ──────────────────────────────────────────────────

SIMPLIFIED_DOC = "这个文件说明了用户的权利。\n\n我们会保护你的数据。\n"
TRADITIONAL_DOC = "這個文件說明了用戶的權利。\n\n我們會保護你的資料。\n"


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return str(path), str(out)


def _config(mode):
    config = load_config(None)
    config.setdefault("output", {})["zh_convert"] = mode
    return config


def test_markdown_output_is_converted(tmp_path):
    src, out = _write(tmp_path, "doc.txt", SIMPLIFIED_DOC)
    status, path = process_file(src, None, None, _config("s2t"), out, output_format="md")
    assert status == "ok"
    md = open(path, encoding="utf-8").read()
    assert "這個文件說明了用戶的權利" in md  # s2t: wording kept


def test_conversion_runs_before_ai(tmp_path):
    src, out = _write(tmp_path, "doc.txt", SIMPLIFIED_DOC)
    ai = MagicMock()
    ai.call.side_effect = RuntimeError("offline")  # falls back to the raw text
    process_file(src, ai, "prompt", _config("s2twp"), out, output_format="md")
    sent = ai.call.call_args.kwargs["text"]
    assert "這個檔案說明了使用者的權利" in sent


def test_epub_output_is_converted_and_tagged(tmp_path):
    src, out = _write(tmp_path, "doc.txt", TRADITIONAL_DOC)
    status, path = process_file(src, None, None, _config("t2s"), out, output_format="epub")
    assert status == "ok"
    z = zipfile.ZipFile(path)
    body = "".join(z.read(n).decode() for n in z.namelist() if n.endswith(".xhtml"))
    assert "这个文件说明了用户的权利" in body
    assert "<dc:language>zh-CN</dc:language>" in z.read("OEBPS/content.opf").decode()


def test_text_already_in_target_is_left_alone(tmp_path, caplog):
    """A Traditional document with s2twp ticked keeps its wording (文件 stays)."""
    src, out = _write(tmp_path, "doc.txt", TRADITIONAL_DOC)
    status, path = process_file(src, None, None, _config("s2twp"), out, output_format="md")
    assert status == "ok"
    assert "這個文件說明了用戶的權利" in open(path, encoding="utf-8").read()
    assert "already in the target script" in caplog.text


def test_no_conversion_by_default(tmp_path):
    src, out = _write(tmp_path, "doc.txt", SIMPLIFIED_DOC)
    status, path = process_file(src, None, None, load_config(None), out, output_format="md")
    assert "这个文件" in open(path, encoding="utf-8").read()
    assert os.path.basename(path) == "doc.md"
