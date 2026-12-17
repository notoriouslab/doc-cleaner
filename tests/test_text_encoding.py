"""Encoding detection in parsers/text.py.

A GBK (Simplified Chinese) novel also decodes as Big5 without error, into
nonsense such as 菴1梒 諾挌. Detection must score the candidates instead of
taking the first legacy encoding that does not raise.
"""
from parsers.text import parse

SIMPLIFIED = (
    "第1章 空屋\r\n"
    "一个老旧的钨丝灯被黑色的电线悬在屋子中央，闪烁着昏暗的光芒。\r\n"
    "他们有的趴在桌面上，有的仰坐在椅子上，都沉沉地睡着。\r\n"
)
TRADITIONAL = (
    "第1章 空屋\r\n"
    "一個老舊的鎢絲燈被黑色的電線懸在屋子中央，閃爍昏暗的光芒。\r\n"
    "他們有的趴在桌面上，有的仰坐在椅子上，都沉沉地睡了。\r\n"
)


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_gbk_is_not_read_as_big5(tmp_path):
    raw = SIMPLIFIED.encode("gbk")
    raw.decode("big5")  # the trap: Big5 accepts these bytes
    assert parse(_write(tmp_path, "gbk.txt", raw)) == SIMPLIFIED.replace("\r\n", "\n")


def test_big5_still_big5(tmp_path):
    raw = TRADITIONAL.encode("big5")
    assert parse(_write(tmp_path, "big5.txt", raw)) == TRADITIONAL.replace("\r\n", "\n")


def test_utf8_first(tmp_path):
    assert parse(_write(tmp_path, "u8.txt", SIMPLIFIED.encode("utf-8"))) == SIMPLIFIED.replace("\r\n", "\n")


def test_utf16_with_bom(tmp_path):
    assert parse(_write(tmp_path, "u16.txt", TRADITIONAL.encode("utf-16"))) == TRADITIONAL.replace("\r\n", "\n")


def test_ascii_unchanged(tmp_path):
    assert parse(_write(tmp_path, "a.txt", b"hello\r\nworld\n")) == "hello\nworld\n"


def test_sample_cut_inside_a_character_still_scores(monkeypatch):
    """Whatever byte the 64 KB sample ends on, GBK must win over Big5."""
    import parsers.text as text_mod
    raw = (SIMPLIFIED * 20).encode("gbk")
    for cut in range(200, 400):
        monkeypatch.setattr(text_mod, "_SAMPLE_BYTES", cut)
        assert text_mod._detect_legacy(raw) == "gb18030", cut
