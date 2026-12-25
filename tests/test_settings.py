"""Unit tests for the GUI preferences layer (macapp/settings.py, D1)."""

import json
import os

import pytest

from macapp import settings


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point the settings module at an isolated app-data dir under tmp_path."""
    d = tmp_path / "appdata"
    monkeypatch.setattr(settings, "app_data_dir", lambda: str(d))
    return d


def test_defaults_shape():
    assert settings.DEFAULTS == {
        "version": settings.SCHEMA_VERSION,
        "output_mode": "sibling",
        "custom_output_dir": None,
        "last_input_dir": None,
        "output_format": "md",
        "lang": None,
        "zh_convert": "none",
        "tw_phrases": False,
        "keep_images": True,
        "auto_update_check": None,
        "last_update_check": None,
        "latest_version": None,
        "notified_version": None,
    }


def test_load_missing_returns_defaults(data_dir):
    assert not data_dir.exists()
    assert settings.load() == settings.DEFAULTS


def test_round_trip(data_dir):
    settings.save(
        {
            "version": 1,
            "output_mode": "custom",
            "custom_output_dir": "/tmp/out",
            "last_input_dir": "/tmp/in",
        }
    )
    loaded = settings.load()
    assert loaded["output_mode"] == "custom"
    assert loaded["custom_output_dir"] == "/tmp/out"
    assert loaded["last_input_dir"] == "/tmp/in"


def test_save_writes_under_app_data_dir(data_dir):
    settings.save(settings.DEFAULTS)
    written = data_dir / "settings.json"
    assert written.is_file()
    # No temp leftovers from the atomic write.
    leftovers = [p for p in os.listdir(data_dir) if p.startswith(".settings-")]
    assert leftovers == []


def test_save_only_persists_known_keys(data_dir):
    settings.save({"output_mode": "desktop", "bogus": 123})
    raw = json.loads((data_dir / "settings.json").read_text(encoding="utf-8"))
    assert "bogus" not in raw
    assert set(raw) == set(settings.DEFAULTS)
    assert raw["output_mode"] == "desktop"


def test_corrupt_json_returns_defaults(data_dir):
    data_dir.mkdir(parents=True)
    (data_dir / "settings.json").write_text("{not valid json", encoding="utf-8")
    assert settings.load() == settings.DEFAULTS  # no raise


def test_non_dict_root_returns_defaults(data_dir):
    data_dir.mkdir(parents=True)
    (data_dir / "settings.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert settings.load() == settings.DEFAULTS  # no raise


def test_bad_typed_value_falls_back_per_key(data_dir):
    data_dir.mkdir(parents=True)
    (data_dir / "settings.json").write_text(
        json.dumps(
            {
                "output_mode": "not_a_mode",   # invalid -> default "sibling"
                "custom_output_dir": 12345,      # invalid -> default None
                "last_input_dir": "/keep/me",    # valid -> kept
            }
        ),
        encoding="utf-8",
    )
    loaded = settings.load()
    assert loaded["output_mode"] == "sibling"
    assert loaded["custom_output_dir"] is None
    assert loaded["last_input_dir"] == "/keep/me"


def test_empty_object_returns_defaults(data_dir):
    data_dir.mkdir(parents=True)
    (data_dir / "settings.json").write_text("{}", encoding="utf-8")
    assert settings.load() == settings.DEFAULTS


def test_type_confused_value_does_not_raise(data_dir):
    # A value of an unhashable type (dict/list) for output_mode must NOT raise
    # (regression: `value in set` would TypeError on unhashable) — defaults instead.
    data_dir.mkdir(parents=True)
    (data_dir / "settings.json").write_text(
        json.dumps({"output_mode": {"nested": 1}, "last_input_dir": ["a", "b"]}),
        encoding="utf-8",
    )
    loaded = settings.load()  # must not raise
    assert loaded["output_mode"] == "sibling"
    assert loaded["last_input_dir"] is None


def test_app_data_dir_is_platform_path():
    # Smoke check: returns a non-empty path ending in the app name.
    p = settings.app_data_dir()
    assert p.endswith("Doc Cleaner")


def test_output_format_default_is_md(data_dir):
    assert settings.load()["output_format"] == "md"


def test_output_format_round_trip(data_dir):
    for fmt in ("epub", "both", "vertical", "md"):
        data = settings.load()
        data["output_format"] = fmt
        settings.save(data)
        assert settings.load()["output_format"] == fmt


def test_output_format_corrupt_values_fall_back(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for bad in (123, "pdf", None, ["md"], {"v": "epub"}, "", "MD", "Epub"):
        (data_dir / settings.SETTINGS_FILENAME).write_text(
            json.dumps({"version": 1, "output_format": bad}), encoding="utf-8")
        assert settings.load()["output_format"] == "md"


def test_lang_default_is_none(data_dir):
    assert settings.load()["lang"] is None


def test_lang_round_trip(data_dir):
    for code in ("zh", "en"):
        data = settings.load()
        data["lang"] = code
        settings.save(data)
        assert settings.load()["lang"] == code
    # None (auto-detect) survives a JSON null round-trip
    data = settings.load()
    data["lang"] = None
    settings.save(data)
    assert settings.load()["lang"] is None


def test_lang_corrupt_values_fall_back(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for bad in (123, "fr", [], {"l": "zh"}, "ZH"):
        (data_dir / settings.SETTINGS_FILENAME).write_text(
            json.dumps({"version": 1, "lang": bad}), encoding="utf-8")
        assert settings.load()["lang"] is None


def test_zh_defaults(data_dir):
    data = settings.load()
    assert data["zh_convert"] == "none" and data["tw_phrases"] is False


def test_zh_round_trip(data_dir):
    for value in ("s2t", "t2s", "none"):
        for tw in (True, False):
            data = settings.load()
            data.update(zh_convert=value, tw_phrases=tw)
            settings.save(data)
            loaded = settings.load()
            assert loaded["zh_convert"] == value and loaded["tw_phrases"] is tw


def test_zh_corrupt_values_fall_back(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for bad in ("s2twp", "S2T", 1, None, ["s2t"]):
        (data_dir / settings.SETTINGS_FILENAME).write_text(
            json.dumps({"version": 1, "zh_convert": bad, "tw_phrases": "yes"}), encoding="utf-8")
        data = settings.load()
        assert data["zh_convert"] == "none" and data["tw_phrases"] is False


def test_keep_images_round_trip(data_dir):
    assert settings.load()["keep_images"] is True
    for value in (False, True):
        data = settings.load()
        data["keep_images"] = value
        settings.save(data)
        assert settings.load()["keep_images"] is value


def test_keep_images_corrupt_values_fall_back(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for bad in ("no", "false", 0, 1, None, [], {"v": False}):
        (data_dir / settings.SETTINGS_FILENAME).write_text(
            json.dumps({"version": 1, "keep_images": bad}), encoding="utf-8")
        assert settings.load()["keep_images"] is True


# ── update check ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key,value", [
    ("auto_update_check", True),
    ("auto_update_check", False),
    ("last_update_check", 0),
    ("last_update_check", 1_800_000_000),
    ("latest_version", "1.10.0"),
    ("notified_version", "1.10.0"),
])
def test_update_keys_round_trip(data_dir, key, value):
    settings.save({**settings.DEFAULTS, key: value})
    loaded = settings.load()[key]
    assert loaded == value and type(loaded) is type(value)  # 1 == True


@pytest.mark.parametrize("key,bad", [
    ("auto_update_check", "yes"),
    ("auto_update_check", 1),
    ("last_update_check", -1),
    ("last_update_check", True),
    ("last_update_check", 1.5),
    ("last_update_check", "1"),
    ("latest_version", "abc"),
    ("latest_version", 190),
    ("notified_version", ["1.9.0"]),
    ("notified_version", "1.9.0-beta"),
])
def test_update_keys_bad_value_falls_back(data_dir, key, bad):
    data_dir.mkdir()
    (data_dir / "settings.json").write_text(json.dumps({key: bad}), encoding="utf-8")
    assert settings.load()[key] is None
