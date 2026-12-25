"""Unit tests for macapp.app — Python-JS bridge (tasks 3.1–3.5)."""
import json
import platform
import re
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Skip entire module when pywebview is not installed (e.g. CI without GUI deps)
pytest.importorskip("webview", reason="pywebview not installed")


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path_factory, monkeypatch):
    """Isolate preferences I/O to a temp dir so Api tests never touch the real
    user settings file (Api.__init__ loads, several methods save)."""
    from macapp import settings as _settings
    d = tmp_path_factory.mktemp("appdata")
    monkeypatch.setattr(_settings, "app_data_dir", lambda: str(d))


def _make_api():
    """Return an Api instance with a mocked window."""
    from macapp.app import Api
    api = Api()
    api._window = MagicMock()
    return api


# ── Task 3.1: pick_files returns real absolute paths ─────────────────────────

class TestPickFiles:
    def test_returns_paths_from_dialog(self, tmp_path):
        """pick_files returns the paths provided by create_file_dialog."""
        api = _make_api()
        expected = [str(tmp_path / "a.docx"), str(tmp_path / "b.xlsx")]
        api._window.create_file_dialog.return_value = expected

        result = api.pick_files()

        assert result == expected

    def test_uses_open_dialog_and_allow_multiple(self):
        """pick_files calls create_file_dialog with OPEN mode and allow_multiple=True."""
        import webview
        api = _make_api()
        api._window.create_file_dialog.return_value = []

        api.pick_files()

        _, kwargs = api._window.create_file_dialog.call_args
        assert kwargs.get("allow_multiple") is True
        # dialog_type should be the OPEN variant (positional arg 0 or kwarg)
        args, _ = api._window.create_file_dialog.call_args
        assert args[0] == webview.FileDialog.OPEN

    def test_returns_empty_list_when_cancelled(self):
        """pick_files returns [] when the user cancels the dialog (returns None)."""
        api = _make_api()
        api._window.create_file_dialog.return_value = None

        result = api.pick_files()

        assert result == []


# ── Task 3.2: background thread + progress pushes ────────────────────────────

class TestConvertBackgroundThread:
    def test_convert_ignored_if_batch_running(self, tmp_path):
        """Second convert() while first is running is silently ignored (no new thread)."""
        api = _make_api()
        # Pre-acquire the lock to simulate an in-progress batch
        api._batch_lock.acquire()

        batch_calls = []
        with patch.object(api, "_run_batch", side_effect=lambda *a: batch_calls.append(1)):
            api.convert([str(tmp_path / "a.docx")], "sibling")

        assert batch_calls == [], "_run_batch should NOT be called when lock is held"
        api._batch_lock.release()

    def test_convert_returns_immediately(self, tmp_path):
        """convert() starts work on a background thread and returns without blocking."""
        api = _make_api()
        started = threading.Event()
        finished = threading.Event()

        def _slow_batch(paths, mode, custom_dir=None, output_format="md"):
            started.set()
            finished.wait(timeout=5)

        with patch.object(api, "_run_batch", side_effect=_slow_batch):
            api.convert([str(tmp_path / "x.docx")], "sibling")
            assert started.wait(timeout=2), "background thread did not start"

        finished.set()  # unblock the guarded wrapper so lock is released

    def test_run_batch_pushes_progress_before_each_file(self, tmp_path):
        """_run_batch calls onProgress(n, total) before processing each file."""
        api = _make_api()
        paths = [str(tmp_path / "a.docx"), str(tmp_path / "b.docx")]

        fake_result = {"file": "a.docx", "input": paths[0],
                       "output": None, "status": "ok", "error": None}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", return_value=fake_result):
            api._run_batch(paths, "sibling")

        js_calls = [c[0][0] for c in api._window.evaluate_js.call_args_list]
        progress_calls = [c for c in js_calls if c.startswith("onProgress")]
        assert "onProgress(1, 2)" in progress_calls
        assert "onProgress(2, 2)" in progress_calls

    def test_run_batch_ends_with_oncomplete(self, tmp_path):
        """_run_batch calls onComplete() after all files are processed."""
        api = _make_api()
        fake = {"file": "f.docx", "input": "/f.docx",
                "output": None, "status": "ok", "error": None}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", return_value=fake):
            api._run_batch(["/f.docx"], "sibling")

        last_call = api._window.evaluate_js.call_args_list[-1][0][0]
        assert last_call == "onComplete()"


# ── Task 3.3: per-file ✅/❌ result display ──────────────────────────────────

class TestResultDisplay:
    def test_onresult_called_for_each_file(self, tmp_path):
        """_run_batch calls onResult once per file with a result dict."""
        api = _make_api()
        paths = [str(tmp_path / "ok.docx"), str(tmp_path / "err.docx")]

        def _fake_run_one(path, *args, **kwargs):
            if "err" in Path(path).name:
                return {"file": Path(path).name, "input": path,
                        "output": None, "status": "error", "error": "parse failed"}
            return {"file": Path(path).name, "input": path,
                    "output": str(Path(path).with_suffix(".md")), "status": "ok", "error": None}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", side_effect=_fake_run_one):
            api._run_batch(paths, "sibling")

        js_calls = [c[0][0] for c in api._window.evaluate_js.call_args_list]
        result_calls = [c for c in js_calls if c.startswith("onResult")]
        assert len(result_calls) == 2

        # Parse the result dicts from the JS calls
        parsed = [json.loads(re.search(r"onResult\((.+)\)$", c).group(1))
                  for c in result_calls]
        statuses = {r["file"]: r["status"] for r in parsed}
        assert statuses["ok.docx"] == "ok"
        assert statuses["err.docx"] == "error"

    def test_error_result_includes_message(self, tmp_path):
        """Error results carry the error message in the onResult payload."""
        api = _make_api()
        err_path = str(tmp_path / "bad.pdf")

        fake_err = {"file": "bad.pdf", "input": err_path,
                    "output": None, "status": "error", "error": "corrupted file"}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", return_value=fake_err):
            api._run_batch([err_path], "sibling")

        js_calls = [c[0][0] for c in api._window.evaluate_js.call_args_list]
        result_call = next(c for c in js_calls if c.startswith("onResult"))
        payload = json.loads(re.search(r"onResult\((.+)\)$", result_call).group(1))
        assert payload["error"] == "corrupted file"


# ── Task 3.4: reveal_in_finder + output-mode resolver ───────────────────────

class TestRevealInFinder:
    # reveal_in_finder delegates to parsers._platform.reveal_in_file_manager;
    # patch the subprocess there, not in macapp.app.

    @pytest.mark.skipif(
        platform.system() != "Darwin",
        reason="macOS-specific: open -R is not used on other platforms",
    )
    def test_reveal_calls_open_r(self, tmp_path):
        """reveal_in_finder runs /usr/bin/open -R <path> on macOS."""
        api = _make_api()
        test_path = str(tmp_path / "result.md")

        with patch("parsers._platform.subprocess.run") as mock_run:
            api.reveal_in_finder(test_path)

        mock_run.assert_called_once_with(
            ["/usr/bin/open", "-R", test_path], check=False
        )

    def test_reveal_rejects_relative_path(self):
        """reveal_in_finder silently ignores non-absolute paths."""
        api = _make_api()
        with patch("parsers._platform.subprocess.run") as mock_run:
            api.reveal_in_finder("relative/path/file.md")
        mock_run.assert_not_called()

    def test_reveal_rejects_url_scheme(self):
        """reveal_in_finder silently ignores paths with URL schemes."""
        api = _make_api()
        with patch("parsers._platform.subprocess.run") as mock_run:
            api.reveal_in_finder("smb://attacker.example.com/share")
        mock_run.assert_not_called()


class TestOutputModeResolver:
    def test_sibling_mode_writes_beside_source(self, tmp_path):
        """sibling mode: output_dir = parent of each source file."""
        api = _make_api()
        src = str(tmp_path / "docs" / "report.docx")

        captured_dirs = []

        def _fake_run_one(path, ai_backend, prompt, config, output_dir, **kw):
            captured_dirs.append(output_dir)
            return {"file": "report.docx", "input": path,
                    "output": None, "status": "ok", "error": None}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", side_effect=_fake_run_one):
            api._run_batch([src], "sibling")

        assert captured_dirs[0] == str(tmp_path / "docs")

    def test_desktop_mode_writes_to_desktop(self, tmp_path):
        """desktop mode: output_dir = ~/Desktop for every file."""
        api = _make_api()
        src = str(tmp_path / "deep" / "file.xlsx")

        captured_dirs = []

        def _fake_run_one(path, ai_backend, prompt, config, output_dir, **kw):
            captured_dirs.append(output_dir)
            return {"file": "file.xlsx", "input": path,
                    "output": None, "status": "ok", "error": None}

        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", side_effect=_fake_run_one):
            api._run_batch([src], "desktop")

        from pathlib import Path as _Path
        assert captured_dirs[0] == str(_Path.home() / "Desktop")


# ── Task 3.5: Traditional Chinese labels in HTML ─────────────────────────────

class TestTraditionalChineseUI:
    def test_required_labels_present(self):
        """All user-visible labels and buttons in _HTML are Traditional Chinese."""
        from macapp.app import _HTML

        required_tc = [
            "文件清洗工具",   # window title / h1
            "將文件拖放至此",  # drop zone
            "選擇檔案",       # pick button
            "清除選擇",       # clear button
            "輸出位置",       # output mode label
            "同資料夾",       # sibling radio
            "桌面",           # desktop radio
            "轉換",           # convert button
            "在 Finder 顯示", # reveal button
            "準備中",         # progress init
            "完成",           # onComplete
        ]
        for label in required_tc:
            assert label in _HTML, f"Missing Traditional Chinese label: {label!r}"

    def test_no_simplified_chinese_markers(self):
        """_HTML does not contain obvious Simplified Chinese substitutions."""
        from macapp.app import _HTML
        # Common Simplified replacements that differ from Traditional
        simplified = ["选择", "清除选", "转换", "桌面文件"]
        for s in simplified:
            assert s not in _HTML, f"Found Simplified Chinese: {s!r}"


# ── Phase A: preferences, custom output folder, recursive drop ───────────────

class TestPreferences:
    def test_get_prefs_returns_persisted(self):
        api = _make_api()
        api.set_output_mode("desktop")
        prefs = api.get_prefs()
        assert prefs["output_mode"] == "desktop"
        assert "custom_output_dir" in prefs and "last_input_dir" in prefs

    def test_set_output_mode_persists_across_instances(self):
        api = _make_api()
        api.set_output_mode("desktop")
        # A fresh Api should load the saved mode (same isolated settings dir).
        api2 = _make_api()
        assert api2.get_prefs()["output_mode"] == "desktop"

    def test_pick_output_folder_persists_custom(self, tmp_path):
        api = _make_api()
        api._window.create_file_dialog.return_value = [str(tmp_path)]
        chosen = api.pick_output_folder()
        assert chosen == str(tmp_path)
        prefs = api.get_prefs()
        assert prefs["output_mode"] == "custom"
        assert prefs["custom_output_dir"] == str(tmp_path)
        # seeded at the previously-saved dir (empty string on first use)
        args, kwargs = api._window.create_file_dialog.call_args
        import webview
        assert args[0] == webview.FileDialog.FOLDER

    def test_pick_output_folder_cancel_returns_empty(self):
        api = _make_api()
        api._window.create_file_dialog.return_value = None
        assert api.pick_output_folder() == ""
        # nothing persisted as custom
        assert api.get_prefs()["custom_output_dir"] is None

    def test_pick_output_folder_can_change_after_first_pick(self, tmp_path):
        """The '變更…' flow: picking a second folder replaces the first
        (regression for "first pick works but can't change it")."""
        api = _make_api()
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()

        api._window.create_file_dialog.return_value = [str(first)]
        api.pick_output_folder()
        assert api.get_prefs()["custom_output_dir"] == str(first)

        # Re-pick a different folder (what the Change… button triggers).
        api._window.create_file_dialog.return_value = [str(second)]
        api.pick_output_folder()
        assert api.get_prefs()["custom_output_dir"] == str(second)

        # Re-pick then cancel: keeps the current folder (no revert).
        api._window.create_file_dialog.return_value = None
        assert api.pick_output_folder() == ""
        assert api.get_prefs()["custom_output_dir"] == str(second)

    def test_pick_files_remembers_input_dir(self, tmp_path):
        api = _make_api()
        f = tmp_path / "a.docx"
        api._window.create_file_dialog.return_value = [str(f)]
        api.pick_files()
        assert api.get_prefs()["last_input_dir"] == str(tmp_path)


class TestCustomOutputResolver:
    def test_custom_dir_used_for_output(self, tmp_path):
        api = _make_api()
        src = tmp_path / "src"
        src.mkdir()
        out = tmp_path / "out"
        out.mkdir()
        captured = {}
        with patch("macapp.app._core._build_env", return_value=({}, None, "")), \
             patch("macapp.app._core._run_one",
                   side_effect=lambda p, ab, pr, cfg, od, **kwargs: captured.setdefault("od", od) or {"file": "x", "status": "ok", "output": None, "error": None}):
            api._run_batch([str(src / "a.docx")], "custom", str(out))
        assert captured["od"] == str(out)

    def test_missing_custom_dir_falls_back_to_sibling_and_notifies(self, tmp_path):
        api = _make_api()
        src = tmp_path / "doc.docx"
        gone = str(tmp_path / "deleted_folder")
        captured = {}
        with patch("macapp.app._core._build_env", return_value=({}, None, "")), \
             patch("macapp.app._core._run_one",
                   side_effect=lambda p, ab, pr, cfg, od, **kwargs: captured.setdefault("od", od) or {"file": "x", "status": "ok", "output": None, "error": None}):
            api._run_batch([str(src)], "custom", gone)
        # fell back to sibling (parent of source), and pushed the fallback notice
        assert captured["od"] == str(tmp_path)
        assert any("onNotice('fallbackSibling')" in str(c)
                   for c in api._window.evaluate_js.call_args_list)


class TestRecursiveDropExpansion:
    def _set_dnd(self, paths):
        from webview.dom import _dnd_state
        _dnd_state["paths"] = [(None, p) for p in paths]

    def test_dropped_folder_expands_recursively(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "top.md").write_text("x", encoding="utf-8")
        (tmp_path / "sub" / "deep.txt").write_text("x", encoding="utf-8")
        api = _make_api()
        self._set_dnd([str(tmp_path)])
        result = api.get_dropped_paths()
        names = sorted(Path(p).name for p in result)
        assert names == ["deep.txt", "top.md"]

    def test_dropped_loose_file_kept_if_supported(self, tmp_path):
        good = tmp_path / "a.csv"
        good.write_text("x", encoding="utf-8")
        bad = tmp_path / "b.bin"
        bad.write_text("x", encoding="utf-8")
        api = _make_api()
        self._set_dnd([str(good), str(bad)])
        result = api.get_dropped_paths()
        assert [Path(p).name for p in result] == ["a.csv"]

    def test_cap_fires_notice(self, tmp_path, monkeypatch):
        import cleaner
        monkeypatch.setattr(cleaner, "MAX_RECURSIVE_FILES", 2)
        for i in range(4):
            (tmp_path / f"f{i}.md").write_text("x", encoding="utf-8")
        api = _make_api()
        self._set_dnd([str(tmp_path)])
        result = api.get_dropped_paths()
        assert len(result) == 2
        assert any("onNotice('cap'" in str(c)
                   for c in api._window.evaluate_js.call_args_list)

    def test_exactly_cap_does_not_fire_notice(self, tmp_path, monkeypatch):
        # exactly MAX files loaded fully → NO "capped" notice (no false positive)
        import cleaner
        monkeypatch.setattr(cleaner, "MAX_RECURSIVE_FILES", 2)
        for i in range(2):
            (tmp_path / f"f{i}.md").write_text("x", encoding="utf-8")
        api = _make_api()
        self._set_dnd([str(tmp_path)])
        result = api.get_dropped_paths()
        assert len(result) == 2
        assert not any("onNotice('cap'" in str(c)
                       for c in api._window.evaluate_js.call_args_list)

    def test_dropped_folder_remembers_folder_itself(self, tmp_path):
        # last_input_dir for a dropped FOLDER is the folder itself, not its parent
        folder = tmp_path / "src"
        (folder).mkdir()
        (folder / "a.md").write_text("x", encoding="utf-8")
        api = _make_api()
        self._set_dnd([str(folder)])
        api.get_dropped_paths()
        assert api.get_prefs()["last_input_dir"] == str(folder)


# ── Markdown preview bridge (add-markdown-preview) ───────────────────────────

class TestPreviewMarkdown:
    def test_renders_real_md(self, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text("# Title\n\nHello **world**.", encoding="utf-8")
        api = _make_api()
        html = api.preview_markdown(str(md))
        assert "<h1>Title</h1>" in html
        assert "<strong>world</strong>" in html

    def test_missing_path_returns_error(self, tmp_path):
        api = _make_api()
        out = api.preview_markdown(str(tmp_path / "nope.md"))
        assert "Cannot preview" in out  # escaped error, no raise

    def test_relative_path_returns_error(self):
        api = _make_api()
        out = api.preview_markdown("relative/path.md")
        assert "Cannot preview" in out

    def test_directory_path_returns_error(self, tmp_path):
        api = _make_api()
        out = api.preview_markdown(str(tmp_path))
        assert "Cannot preview" in out

    def test_oversize_returns_error(self, tmp_path, monkeypatch):
        import macapp.mdpreview as mp
        monkeypatch.setattr(mp, "MAX_PREVIEW_BYTES", 10)
        big = tmp_path / "big.md"
        big.write_text("x" * 100, encoding="utf-8")
        api = _make_api()
        out = api.preview_markdown(str(big))
        assert "Cannot preview" in out

    def test_never_raises_on_garbage(self, tmp_path):
        # binary garbage decoded with errors=replace must still render, not raise
        f = tmp_path / "g.md"
        f.write_bytes(b"\xff\xfe\x00 not utf8 \x80")
        api = _make_api()
        out = api.preview_markdown(str(f))
        assert isinstance(out, str)  # produced something, no exception


class TestOpenGithub:
    def test_open_github_uses_constant(self):
        import sys
        import macapp.app as appmod
        api = _make_api()
        if sys.platform == "win32":
            with patch("macapp.app.os.startfile") as startfile:
                api.open_github()
            startfile.assert_called_once_with(appmod.GITHUB_URL)
        else:
            with patch("macapp.app.subprocess.run") as run:
                api.open_github()
            run.assert_called_once()
            args = run.call_args[0][0]
            expected_cmd = "/usr/bin/open" if sys.platform == "darwin" else "xdg-open"
            assert args == [expected_cmd, appmod.GITHUB_URL]


class TestOnResultWiring:
    """Static pin of the JS result-button gating (integrate-epub-output)."""

    def test_preview_gated_on_preview_field(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert "if (ok && result.preview)" in html
        assert "pv.dataset.path = result.preview;" in html

    def test_reveal_gated_on_output_field(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert "if (ok && result.output)" in html
        assert "btn.dataset.path = result.output;" in html


class TestDropWiringWindows:
    """Static pin of the WebView2 drop bridge (issue #6).

    On EdgeChromium, pywebview only captures dropped-file paths when JS posts
    'FilesDropped' with the File objects; the front-end must do so before
    calling get_dropped_paths(), or the bridge returns [] on Windows.
    """

    def test_posts_filesdropped_before_bridge_call(self):
        import macapp.app as appmod
        html = appmod._HTML
        post = html.index(
            "window.chrome.webview.postMessageWithAdditionalObjects('FilesDropped', e.dataTransfer.files)"
        )
        call = html.index("pywebview.api.get_dropped_paths()")
        assert post < call

    def test_gated_on_webview2_presence(self):
        import macapp.app as appmod
        assert (
            "typeof window.chrome.webview.postMessageWithAdditionalObjects === 'function'"
            in appmod._HTML
        )


class TestSetLang:
    """Language persistence bridge (route-pdf-tables-native)."""

    def test_valid_codes_persist(self):
        api = _make_api()
        with patch("macapp.app.settings.save") as save:
            api.set_lang("en")
        save.assert_called_once()
        assert api._settings["lang"] == "en"

    def test_invalid_codes_ignored(self):
        api = _make_api()
        api._settings["lang"] = None
        with patch("macapp.app.settings.save") as save:
            for bad in ("fr", "", None, 123, ["zh"], "ZH"):
                api.set_lang(bad)
        save.assert_not_called()
        assert api._settings["lang"] is None

    def test_toggle_wiring_calls_bridge(self):
        import macapp.app as appmod
        assert "pywebview.api.set_lang(newLang)" in appmod._HTML


class TestStartupLangResolution:
    def test_stored_lang_wins_over_locale(self):
        import macapp.app as appmod
        with patch("macapp.app.settings.load", return_value={"lang": "en"}), \
             patch("macapp.app._detect_lang", return_value="zh") as detect:
            stored = appmod.settings.load().get("lang")
            lang = stored if stored in ("zh", "en") else appmod._detect_lang()
        assert lang == "en"
        detect.assert_not_called()

    def test_none_falls_through_to_detection(self):
        import macapp.app as appmod
        with patch("macapp.app.settings.load", return_value={"lang": None}), \
             patch("macapp.app._detect_lang", return_value="zh"):
            stored = appmod.settings.load().get("lang")
            lang = stored if stored in ("zh", "en") else appmod._detect_lang()
        assert lang == "zh"


class TestChineseConversionOption:
    """Chinese conversion (every format): one choice of four, stored as two keys."""

    @pytest.mark.parametrize("choice,zh,tw", [
        ("none", "none", False), ("s2t", "s2t", False),
        ("s2twp", "s2t", True), ("t2s", "t2s", False),
    ])
    def test_set_zh_choice_writes_both_keys_in_one_save(self, choice, zh, tw):
        api = _make_api()
        api._settings.update(zh_convert="t2s", tw_phrases=True)
        with patch("macapp.app.settings.save") as save:
            api.set_zh_choice(choice)
        save.assert_called_once()
        assert api._settings["zh_convert"] == zh and api._settings["tw_phrases"] is tw

    def test_set_zh_choice_ignores_invalid_values(self):
        api = _make_api()
        api._settings.update(zh_convert="none", tw_phrases=False)
        with patch("macapp.app.settings.save") as save:
            for bad in ("s2tw", "S2T", "", None, 123, ["s2t"], {"v": "s2t"}):
                api.set_zh_choice(bad)
        save.assert_not_called()
        assert api._settings["zh_convert"] == "none" and api._settings["tw_phrases"] is False

    def test_get_prefs_returns_both(self):
        api = _make_api()
        api._settings.update(zh_convert="t2s", tw_phrases=True)
        prefs = api.get_prefs()
        assert prefs["zh_convert"] == "t2s" and prefs["tw_phrases"] is True

    @pytest.mark.parametrize("choice,tw,mode", [
        ("none", False, None), ("none", True, None),
        ("s2t", False, "s2t"), ("s2t", True, "s2twp"),
        ("t2s", False, "t2s"), ("t2s", True, "t2s"),  # Taiwan wording only goes with s2t
    ])
    def test_run_batch_passes_the_mode_in_config(self, tmp_path, choice, tw, mode):
        api = _make_api()
        api._settings.update(zh_convert=choice, tw_phrases=tw)
        config = {}
        fake_result = {"file": "a.txt", "input": "a.txt", "output": None, "status": "ok", "error": None}
        with patch("macapp.app._core._build_env", return_value=(config, None, None)), \
             patch("macapp.app._core._run_one", return_value=fake_result) as run_one:
            api._run_batch([str(tmp_path / "a.txt")], "sibling", None, "md")
        assert run_one.call_args[0][3]["output"]["zh_convert"] == mode

    def test_html_wiring(self):
        import macapp.app as appmod
        html = appmod._HTML
        for value in ("md", "epub", "both", "vertical"):
            assert f'<input type="radio" name="format" value="{value}"' in html
        assert "pywebview.api.set_output_format(this.value);" in html
        for value in ("none", "s2t", "s2twp", "t2s"):
            assert f'<option value="{value}" data-i18n=' in html
        assert "pywebview.api.set_zh_choice(this.value);" in html
        # an older version's s2t + Taiwan wording shows as the Taiwan-wording choice
        assert ("var zhChoice = (prefs.zh_convert === 's2t' && prefs.tw_phrases === true)"
                " ? 's2twp' : (prefs.zh_convert || 'none');") in html
        for value in ("sibling", "desktop", "custom"):
            assert f'<option value="{value}" data-i18n="output' in html
        assert "pywebview.api.set_output_mode(mode);" in html
        assert "document.getElementById('sel-output').value = 'sibling';" in html
        assert "pywebview.api.set_keep_images(this.checked);" in html
        assert "document.getElementById('opt-keep-images').checked = prefs.keep_images !== false;" in html
        # the retired widgets and bridge calls are gone
        for old in ("set_zh_convert", "set_tw_phrases", "opt-tw-phrases", "tw-phrases-row",
                    'name="zh"', 'name="mode"'):
            assert old not in html, old

    def test_strings_in_both_languages(self):
        import macapp.app as appmod
        for key in ("formatVertical", "zhLabel", "zhNone", "zhS2t", "zhS2twp", "zhT2s",
                    "keepImages", "keepImagesHint", "dropMore", "stQueued", "stRunning",
                    "stOk", "stSkipped", "stError", "stNotRun", "removeFile", "convertN"):
            assert appmod._HTML.count(f"        {key}:") == 2, key
        assert "optTwPhrases" not in appmod._HTML


class TestTwoPaneLayout:
    """The two-pane window and the file list that shows results (D1, D2, D5)."""

    def test_window_size(self):
        import inspect
        import macapp.app as appmod
        src = inspect.getsource(appmod.main)
        assert "width=880," in src and "height=600," in src and "min_size=(760, 540)," in src

    def test_whole_left_pane_is_the_drop_target(self):
        import macapp.app as appmod
        assert '<main class="pane" id="drop-zone">' in appmod._HTML

    def test_results_land_on_rows_by_batch_order(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert "batch = selectedPaths.slice();" in html
        assert "if (!batch || cursor >= batch.length) return;  // stray result" in html
        assert "rows[cursor] = { st: st, result: result };" in html

    def test_batch_end_marks_unreached_rows(self):
        import macapp.app as appmod
        assert ("if (row.st === 'queued' || row.st === 'running') "
                "{ row.st = 'error'; row.notRun = true; }") in appmod._HTML

    def test_settings_locked_while_busy(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert "document.querySelectorAll('.sidebar input, .sidebar select')" in html
        assert "if (busy) { renderFiles(); return; }  // no list changes mid-batch" in html

    def test_picture_toggle_is_greyed_out_and_locked_without_an_epub(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert '<input type="checkbox" id="opt-keep-images" checked>' in html
        assert "classList.toggle('dim', !hasEpub())" in html
        # greyed out means it cannot be switched, not only that it looks faint
        assert "document.getElementById('opt-keep-images').disabled = busy || !hasEpub();" in html
        assert "#keep-images-row.dim .toggle { cursor: default; }" in html
        # nor can its text be drag-selected
        assert "#keep-images-row.dim { user-select: none; -webkit-user-select: none; pointer-events: none; }" in html
        # setBusy unlocks every input, then renderFiles locks the switch again
        set_busy = html[html.index("function setBusy(b)"):]
        set_busy = set_busy[:set_busy.index("\n    }\n")]
        assert set_busy.index("el.disabled = b;") < set_busy.index("renderFiles();")


class TestKeepImagesOption:
    """The EPUB picture toggle: preference, bridge and conversion config."""

    def test_set_keep_images_persists_bools_only(self):
        api = _make_api()
        api._settings["keep_images"] = True
        with patch("macapp.app.settings.save") as save:
            for bad in ("x", "false", 0, None, [False]):
                api.set_keep_images(bad)
            save.assert_not_called()
            api.set_keep_images(False)
            save.assert_called_once()
        assert api._settings["keep_images"] is False

    def test_get_prefs_returns_keep_images(self):
        api = _make_api()
        api._settings["keep_images"] = False
        assert api.get_prefs()["keep_images"] is False

    @pytest.mark.parametrize("stored,expected", [(True, True), (False, False)])
    def test_run_batch_passes_keep_images_in_config(self, tmp_path, stored, expected):
        api = _make_api()
        api._settings["keep_images"] = stored
        fake_result = {"file": "a.epub", "input": "a.epub", "output": None, "status": "ok", "error": None}
        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", return_value=fake_result) as run_one:
            api._run_batch([str(tmp_path / "a.epub")], "sibling", None, "md")
        assert run_one.call_args[0][3]["output"]["keep_images"] is expected


class TestRunBatchAlwaysCompletes:
    """A batch always ends with onComplete(), whatever fails along the way."""

    @staticmethod
    def _calls(api):
        return [c.args[0] for c in api._window.evaluate_js.call_args_list]

    def test_failing_file_becomes_an_error_row_and_the_batch_goes_on(self, tmp_path):
        api = _make_api()
        good = {"file": "b.txt", "input": "b.txt", "output": "b.md", "preview": "b.md",
                "status": "ok", "error": None}
        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one", side_effect=[RuntimeError("boom"), good]):
            api._run_batch([str(tmp_path / "a.txt"), str(tmp_path / "b.txt")], "sibling", None, "md")
        calls = self._calls(api)
        assert [c.split("(")[0] for c in calls] == [
            "onProgress", "onResult", "onProgress", "onResult", "onComplete"]
        first = json.loads(calls[1][len("onResult("):-1])
        assert first["status"] == "error" and "boom" in first["error"]
        assert first["file"] == "a.txt" and first["output"] is None and first["preview"] is None
        assert set(first) == {"file", "input", "output", "preview", "status", "error"}

    def test_build_env_failure_still_completes(self, tmp_path):
        api = _make_api()
        with patch("macapp.app._core._build_env", side_effect=RuntimeError("env")), \
             patch("macapp.app._core._run_one") as run_one:
            with pytest.raises(RuntimeError):
                api._run_batch([str(tmp_path / "a.txt")], "sibling", None, "md")
        assert self._calls(api)[-1] == "onComplete()"
        run_one.assert_not_called()

    def test_window_failure_still_completes(self, tmp_path):
        api = _make_api()

        def fake_eval(code):
            if code.startswith("onProgress"):
                raise RuntimeError("window gone")
        api._window.evaluate_js.side_effect = fake_eval
        with patch("macapp.app._core._build_env", return_value=({}, None, None)), \
             patch("macapp.app._core._run_one") as run_one:
            with pytest.raises(RuntimeError):
                api._run_batch([str(tmp_path / "a.txt")], "sibling", None, "md")
        assert self._calls(api)[-1] == "onComplete()"
        run_one.assert_not_called()


# ── preview pictures (redesign-app-two-pane D6) ──────────────────────────────

_PNG_HEAD = b"\x89PNG\r\n\x1a\n"


def _png(path, size=64):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG_HEAD + b"\0" * (size - len(_PNG_HEAD)))
    return path


class TestPreviewPictures:
    def _book(self, tmp_path):
        root = tmp_path / "out"
        _png(root / "book_images" / "cover.png")
        (root / "book_images" / "fake.png").write_text("not a picture", encoding="utf-8")
        _png(tmp_path / "secret.png")
        return root

    def _preview(self, md_path, text):
        md_path.write_text(text, encoding="utf-8")
        return _make_api().preview_markdown(str(md_path))

    def test_only_the_local_picture_inside_the_folder_loads(self, tmp_path):
        root = self._book(tmp_path)
        (root / "book_images" / "out.png").symlink_to(tmp_path / "secret.png")
        md = "\n\n".join([
            "![cover](book_images/cover.png)",
            "![fake](book_images/fake.png)",
            "![up](../secret.png)",
            f"![abs]({tmp_path / 'secret.png'})",
            "![web](https://e.com/a.png)",
            "![file](<file:///etc/passwd>)",
            "![link](book_images/out.png)",
            "![gone](book_images/missing.png)",
        ])
        out = self._preview(root / "book.md", md)
        assert out.count("<img") == 1
        assert out.count("data:image/png;base64,") == 1
        assert 'alt="cover"' in out
        for alt in ("fake", "up", "abs", "web", "file", "link", "gone"):
            assert alt in out

    def test_angle_bracket_and_colon_folders(self, tmp_path):
        root = tmp_path / "out"
        _png(root / "my book_images" / "cover.png")
        _png(root / "Note: x_images" / "a.png")
        out = self._preview(root / "b.md",
                            "![a](<my book_images/cover.png>)\n\n![b](<Note: x_images/a.png>)")
        assert out.count("<img") == 2

    def test_bad_paths_never_break_the_whole_preview(self, tmp_path):
        root = self._book(tmp_path)
        (root / "l1").symlink_to(root / "l2")
        (root / "l2").symlink_to(root / "l1")
        out = self._preview(root / "book.md",
                            "# Title\n\n![loop](l1)\n\n![w](https://e.com/a.png)\n\n![c](book_images/cover.png)")
        assert "<h1>Title</h1>" in out
        assert out.count("<img") == 1

    def test_nul_path_returns_none(self, tmp_path):
        from macapp.app import _picture_loader
        assert _picture_loader(str(tmp_path))("a\x00b.png") is None

    def test_size_caps(self, tmp_path, monkeypatch):
        import builtins
        import macapp.app as appmod
        monkeypatch.setattr(appmod, "_PREVIEW_PICTURE_MAX", 100)
        monkeypatch.setattr(appmod, "_PREVIEW_PICTURES_TOTAL", 150)
        d = tmp_path / "b_images"
        _png(d / "big.png", 120)
        _png(d / "a.png", 80)
        _png(d / "b.png", 80)
        _png(d / "c.png", 60)
        opened = []
        real_open = builtins.open

        def spy(file, *a, **k):
            opened.append(str(file))
            return real_open(file, *a, **k)

        monkeypatch.setattr(builtins, "open", spy)
        load = appmod._picture_loader(str(tmp_path))
        assert load("b_images/big.png") is None
        assert not any(p.endswith("big.png") for p in opened)
        assert load("b_images/a.png") is not None   # total 80
        assert load("b_images/b.png") is None       # would reach 160
        assert load("b_images/c.png") is not None   # total 140

    def test_each_preview_has_its_own_total(self, tmp_path, monkeypatch):
        import macapp.app as appmod
        monkeypatch.setattr(appmod, "_PREVIEW_PICTURES_TOTAL", 100)
        _png(tmp_path / "i" / "a.png", 80)
        out1 = self._preview(tmp_path / "x.md", "![a](i/a.png)")
        out2 = self._preview(tmp_path / "x.md", "![a](i/a.png)")
        assert out1.count("<img") == 1 and out2.count("<img") == 1

    def test_jpeg_gets_its_mime_type(self, tmp_path):
        (tmp_path / "i").mkdir()
        (tmp_path / "i" / "p.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\0" * 20)
        out = self._preview(tmp_path / "x.md", "![p](i/p.jpg)")
        assert 'src="data:image/jpeg;base64,' in out


class TestQuitAfterPdf:
    """Quit (Cmd+Q) after a PDF must not crash in PyMuPDF's exit-time warning flush."""

    def test_unhooks_mupdf_python_callbacks(self):
        import pymupdf
        from macapp.app import _quiet_mupdf_at_exit
        with patch.object(pymupdf.mupdf, "fz_flush_warnings") as flush, \
             patch.object(pymupdf.mupdf, "fz_set_warning_callback") as warn, \
             patch.object(pymupdf.mupdf, "fz_set_error_callback") as err:
            _quiet_mupdf_at_exit()
        flush.assert_called_once_with()
        warn.assert_called_once_with(None)
        err.assert_called_once_with(None)

    def test_missing_pymupdf_is_fine(self):
        from macapp.app import _quiet_mupdf_at_exit
        with patch.dict(sys.modules, {"pymupdf": None}):
            _quiet_mupdf_at_exit()

    def test_main_unhooks_before_the_window_starts(self):
        import inspect
        import macapp.app as appmod
        src = inspect.getsource(appmod.main)
        assert 'if sys.platform == "darwin":  # the crash is in AppKit' in src
        assert 0 < src.index("_quiet_mupdf_at_exit()") < src.index("webview.start(")


class TestUpdateCheck:
    """Update check: consent, weekly interval, one notice per version (D3)."""

    NOW = 1_800_000_000
    DAY = 86400

    @pytest.fixture(autouse=True)
    def _clock(self, monkeypatch):
        monkeypatch.setattr("macapp.app.time.time", lambda: self.NOW + 0.7)

    def _api(self, version="1.9.0", **prefs):
        api = _make_api()
        api._app_info = {"version": version}
        api._settings.update(prefs)
        return api

    def _check(self, api, manual=False, found=("1.10.0", True)):
        """Run one check; return (result, requests made, saves made)."""
        with patch("macapp.app.updates.fetch_latest", return_value=found) as fetch, \
             patch("macapp.app.settings.save") as save:
            result = api.check_update(manual)
        return result, fetch.call_count, save.call_count

    def test_set_auto_update_check_persists_bools_only(self):
        api = self._api()
        with patch("macapp.app.settings.save") as save:
            for bad in ("true", 1, 0, None, [True]):
                api.set_auto_update_check(bad)
            save.assert_not_called()
            assert api.get_prefs()["auto_update_check"] is None
            for value in (True, False):
                api.set_auto_update_check(value)
                assert api.get_prefs()["auto_update_check"] is value
            assert save.call_count == 2

    def test_open_releases_opens_the_fixed_page(self):
        import macapp.app as appmod
        assert appmod.RELEASES_URL == "https://github.com/notoriouslab/doc-cleaner/releases/latest"
        assert appmod.RELEASES_URL in appmod._URL_WHITELIST
        api = self._api()
        with patch.object(api, "open_url") as open_url:
            api.open_releases()
        open_url.assert_called_once_with(appmod.RELEASES_URL)

    @pytest.mark.parametrize("consent", [None, False])
    @pytest.mark.parametrize("manual", [False, "true", 1])
    def test_no_request_without_consent(self, consent, manual):
        result, requests, saves = self._check(self._api(auto_update_check=consent), manual)
        assert (requests, saves) == (0, 0)
        assert result == {"status": "skipped", "newer": None, "notify": False}

    def test_no_request_within_a_week_but_known_version_is_shown(self):
        api = self._api(auto_update_check=True, last_update_check=self.NOW - 6 * self.DAY,
                        latest_version="1.10.0", notified_version="1.10.0")
        result, requests, _ = self._check(api)
        assert requests == 0
        assert result == {"status": "skipped", "newer": "1.10.0", "notify": False}

    def test_unknown_own_version_makes_no_request(self):
        api = self._api(version="unknown", auto_update_check=True)
        for manual in (False, True):
            result, requests, saves = self._check(api, manual)
            assert (requests, saves) == (0, 0)
            assert result == {"status": "failed", "newer": None, "notify": False}

    @pytest.mark.parametrize("last", [None, NOW - 7 * DAY])
    def test_new_version_is_announced_and_stored_in_one_save(self, last):
        api = self._api(auto_update_check=True, last_update_check=last)
        result, requests, saves = self._check(api)
        assert (requests, saves) == (1, 1)
        assert result == {"status": "checked", "newer": "1.10.0", "notify": True}
        assert api._settings["last_update_check"] == self.NOW
        assert type(api._settings["last_update_check"]) is int
        assert api._settings["latest_version"] == "1.10.0"
        assert api._settings["notified_version"] == "1.10.0"

    def test_same_version_is_announced_once_and_a_later_one_again(self):
        api = self._api(auto_update_check=True)
        assert self._check(api)[0]["notify"] is True
        api._settings["last_update_check"] = self.NOW - 7 * self.DAY
        assert self._check(api)[0] == {"status": "checked", "newer": "1.10.0", "notify": False}
        api._settings["last_update_check"] = self.NOW - 7 * self.DAY
        assert self._check(api, found=("1.11.0", True))[0] == {
            "status": "checked", "newer": "1.11.0", "notify": True}

    def test_manual_check_works_without_consent_and_counts_as_notified(self):
        api = self._api(auto_update_check=False)
        result, requests, _ = self._check(api, manual=True)
        assert requests == 1
        assert result == {"status": "checked", "newer": "1.10.0", "notify": False}
        assert api._settings["auto_update_check"] is False
        api._settings.update(auto_update_check=True, last_update_check=None)
        assert self._check(api)[0]["notify"] is False

    @pytest.mark.parametrize("found,status", [
        (None, "failed"),
        (("1.10.0", False), "pending"),  # release out, installer not uploaded yet
    ])
    @pytest.mark.parametrize("manual", [False, True])
    def test_failed_or_pending_changes_nothing(self, found, status, manual):
        api = self._api(auto_update_check=True)
        before = dict(api._settings)
        result, requests, saves = self._check(api, manual, found)
        assert (requests, saves) == (1, 0)
        assert result == {"status": status, "newer": None, "notify": False}
        assert api._settings == before

    def test_up_to_date(self):
        api = self._api(auto_update_check=True)
        # an installer is only required of a newer release
        result, _, _ = self._check(api, found=("1.9.0", False))
        assert result == {"status": "checked", "newer": None, "notify": False}
        assert api._settings["last_update_check"] == self.NOW
        assert api._settings["notified_version"] is None

    def test_after_updating_nothing_is_newer(self):
        api = self._api(version="1.10.0", latest_version="1.10.0")
        assert self._check(api)[0]["newer"] is None

    def test_html_wiring(self):
        import macapp.app as appmod
        html = appmod._HTML
        assert '<input type="checkbox" id="opt-auto-update">' in html  # off until the user says yes
        assert "if (prefs.auto_update_check === null) updateBar = 'ask';" in html
        assert "pywebview.api.set_auto_update_check(on).then(" in html
        assert "pywebview.api.check_update(manual).then(" in html
        assert html.count("pywebview.api.open_releases();") == 2
        assert "setAutoUpdate(this.checked);" in html
        assert "if (on) runUpdateCheck(false);" in html  # saying yes checks right away
        assert "runUpdateCheck(true);" in html

    def test_both_languages_have_the_same_strings(self):
        import macapp.app as appmod
        html = appmod._HTML
        zh = html[html.index("      zh: {"):html.index("      en: {")]
        en = html[html.index("      en: {"):html.index("var _lang = 'zh';")]
        keys = [re.findall(r"^        (\w+):", part, re.M) for part in (zh, en)]
        assert sorted(keys[0]) == sorted(keys[1])
        assert {"updAuto", "updCheckNow", "updAsk", "updYes", "updNo", "updDownload", "updLater",
                "updNewer", "updChecking", "updFailed", "updPending", "updCurrent"} <= set(keys[0])
