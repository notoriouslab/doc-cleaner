"""opendataloader-pdf must never write beside the user's PDF (parsers/pdf.py)."""
import os
import shutil
import sys
import types

import pytest

from parsers import pdf as pdfmod

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "special_chars.pdf")


def _user_folder(tmp_path):
    """A PDF beside the user's own report.md and report_images/."""
    pdf = tmp_path / "report.pdf"
    shutil.copy(FIXTURE, pdf)
    (tmp_path / "report.md").write_text("使用者自己的筆記", encoding="utf-8")
    (tmp_path / "report_images").mkdir()
    (tmp_path / "report_images" / "a.png").write_bytes(b"png")
    return pdf


def _untouched(tmp_path):
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "使用者自己的筆記"
    assert (tmp_path / "report_images" / "a.png").read_bytes() == b"png"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.md", "report.pdf", "report_images"]


def test_stand_in_odl_writes_only_into_its_own_folder(tmp_path, monkeypatch):
    seen = {}

    def convert(input_path, output_dir=None, format=None):
        # ODL's default is the input's folder: that is what must never happen.
        out = output_dir or os.path.dirname(input_path)
        seen["out"] = out
        stem = os.path.splitext(os.path.basename(input_path))[0]
        with open(os.path.join(out, stem + ".md"), "w", encoding="utf-8") as f:
            f.write("# 抽出的內容\n\n段落。")
        os.makedirs(os.path.join(out, stem + "_images"), exist_ok=True)

    monkeypatch.setitem(sys.modules, "opendataloader_pdf", types.SimpleNamespace(convert=convert))
    monkeypatch.setattr(pdfmod, "odl_available", lambda: True)
    monkeypatch.setattr(pdfmod, "_odl_system_python", None)
    pdf = _user_folder(tmp_path)

    text = pdfmod.extract_text_odl(str(pdf))

    assert "抽出的內容" in text
    _untouched(tmp_path)
    assert seen["out"] != str(tmp_path) and not os.path.exists(seen["out"])  # removed after


@pytest.mark.skipif(not pdfmod.odl_available(), reason="opendataloader-pdf and Java not installed")
def test_real_odl_leaves_the_users_files_alone(tmp_path):
    pdf = _user_folder(tmp_path)
    text = pdfmod.extract_text_odl(str(pdf))
    assert text
    _untouched(tmp_path)
