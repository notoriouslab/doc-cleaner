"""Unit tests for the update check (macapp/updates.py). No real network."""

import json
import ssl
import sys
import urllib.error

import pytest

from macapp import updates


# Cut down from the real v1.9.0 response (2026-12-25).
def _release(tag="v1.9.0", assets=("dmg", "msi"), state="uploaded"):
    return {
        "html_url": "https://github.com/notoriouslab/doc-cleaner/releases/tag/v1.9.0",
        "tag_name": tag,
        "draft": False,
        "prerelease": False,
        "assets": [{"name": f"Doc.Cleaner-1.9.0.{ext}", "state": state} for ext in assets],
        "body": "## 新功能\n\n- **EPUB 圖片保留** / EPUB pictures are kept | `--no-images`",
    }


class _Response:
    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        return self._data if n < 0 else self._data[:n]


@pytest.fixture
def github(monkeypatch):
    """Answer the request with .body (bytes, a JSON value or an exception); record the call."""
    class Server:
        body = _release()
        calls = []

    server = Server()
    server.calls = []

    def urlopen(request, **kwargs):
        server.calls.append((request, kwargs))
        if isinstance(server.body, Exception):
            raise server.body
        data = server.body
        return _Response(data if isinstance(data, bytes) else json.dumps(data).encode())

    monkeypatch.setattr(updates.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(updates, "_ssl_context", lambda: "ctx")
    return server


@pytest.mark.parametrize("text,expected", [
    ("v1.9.0", (1, 9, 0)),
    ("1.10.0", (1, 10, 0)),
    ("1.9", None),
    ("1.9.0-beta", None),
    ("1.9.0\n", None),
    ("１.9.0", None),
    ("99999.0.0", None),
    ("", None),
    (None, None),
    (190, None),
])
def test_parse_version(text, expected):
    assert updates.parse_version(text) == expected


@pytest.mark.parametrize("candidate,current,expected", [
    ("1.10.0", "1.9.0", True),   # numeric, not alphabetical
    ("1.9.0", "1.9.0", False),
    ("1.8.9", "1.9.0", False),
    ("1.10.0", "unknown", False),
    (None, "1.9.0", False),
])
def test_is_newer(candidate, current, expected):
    assert updates.is_newer(candidate, current) is expected


def test_is_due():
    now = 1_800_000_000
    assert updates.is_due(None, now)
    assert not updates.is_due(now - updates.CHECK_INTERVAL + 1, now)
    assert updates.is_due(now - updates.CHECK_INTERVAL, now)
    assert updates.is_due(now + 1, now)  # the clock was set back


@pytest.mark.parametrize("platform,assets,state,installer", [
    ("darwin", ("dmg", "msi"), "uploaded", True),
    ("darwin", ("msi",), "uploaded", False),   # CI adds the msi before the dmg exists
    ("win32", ("msi",), "uploaded", True),
    ("win32", (), "uploaded", False),
    ("darwin", ("dmg",), "starter", False),    # upload not finished
    ("linux", (), "uploaded", True),
])
def test_fetch_latest_looks_for_the_platform_installer(
        github, monkeypatch, platform, assets, state, installer):
    monkeypatch.setattr(updates.sys, "platform", platform)
    github.body = _release(assets=assets, state=state)
    assert updates.fetch_latest() == ("1.9.0", installer)


@pytest.mark.parametrize("body", [
    urllib.error.URLError("offline"),
    TimeoutError(),
    b"<html>login</html>",
    b"\xff\xfe",
    [],
    {"assets": []},
    {"tag_name": "v1.9.0", "assets": None},
    {"tag_name": "v1.9.0", "assets": ["x"]},
    _release(tag="v1.9.0-beta"),
    _release(tag="1.9"),
    _release(tag=190),
], ids=repr)
def test_fetch_latest_failures_return_none(github, monkeypatch, body):
    monkeypatch.setattr(updates.sys, "platform", "darwin")
    github.body = body
    assert updates.fetch_latest() is None


def test_fetch_latest_size_limit(github, monkeypatch):
    data = json.dumps(_release()).encode()
    github.body = data
    monkeypatch.setattr(updates, "MAX_BYTES", len(data))
    assert updates.fetch_latest() is not None
    github.body = data + b" "  # one byte over; cut at the limit it would still parse
    assert updates.fetch_latest() is None


def test_request_says_nothing_about_the_user(github):
    updates.fetch_latest()
    (request, kwargs), = github.calls
    assert request.full_url == "https://api.github.com/repos/notoriouslab/doc-cleaner/releases/latest"
    assert request.data is None
    assert dict(request.header_items()) == {
        "User-agent": "doc-cleaner",
        "Accept": "application/vnd.github+json",
    }
    assert kwargs == {"timeout": 10, "context": "ctx"}


@pytest.mark.skipif(sys.platform not in ("darwin", "win32"), reason="app platforms only")
def test_certificates_are_verified():
    context = updates._ssl_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    assert context.cert_store_stats()["x509_ca"] > 0
