"""
Update check: ask GitHub for the latest release of the app.

Pure logic plus one HTTPS request; no `webview` and no settings I/O here.
Whether a request may be made at all (the user's consent) is decided by the
caller, Api.check_update in app.py.
"""
import json
import logging
import re
import ssl
import sys
import urllib.request

logger = logging.getLogger(__name__)

LATEST_API = "https://api.github.com/repos/notoriouslab/doc-cleaner/releases/latest"
CHECK_INTERVAL = 7 * 86400  # seconds between successful automatic checks
TIMEOUT = 10
MAX_BYTES = 1_000_000

_VERSION = re.compile(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})", re.ASCII)
_INSTALLER_SUFFIX = {"darwin": ".dmg", "win32": ".msi"}


def parse_version(text):
    """Return "X.Y.Z" or "vX.Y.Z" as a tuple of ints; None for anything else."""
    match = _VERSION.fullmatch(text) if isinstance(text, str) else None
    return tuple(int(n) for n in match.groups()) if match else None


def is_newer(candidate, current):
    """True only when both parse and candidate is the later version."""
    a, b = parse_version(candidate), parse_version(current)
    return a is not None and b is not None and a > b


def is_due(last_check, now):
    """True when the last successful check is missing, a week old, or in the
    future (the clock was set back)."""
    return last_check is None or last_check > now or now - last_check >= CHECK_INTERVAL


def _ssl_context():
    # The Python inside the packaged macOS app comes with no CA certificates,
    # so point it at the ones macOS keeps. On Windows the default context
    # reads the system certificate store.
    if sys.platform == "darwin":
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


def fetch_latest():
    """Return (version, has_installer) of the latest release, or None on any failure.

    has_installer is False while the release holds no finished installer for
    this platform: CI creates the release with the .msi, and the .dmg is added
    after notarization."""
    # Nothing about the user or the app version is sent.
    request = urllib.request.Request(LATEST_API, headers={
        "User-Agent": "doc-cleaner",
        "Accept": "application/vnd.github+json",
    })
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT, context=_ssl_context()) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("response too large")
        release = json.loads(body)
        version = parse_version(release["tag_name"])
        if version is None:
            raise ValueError("unrecognised version")
        suffix = _INSTALLER_SUFFIX.get(sys.platform)
        has_installer = suffix is None or any(
            asset["state"] == "uploaded" and asset["name"].endswith(suffix)
            for asset in release["assets"]
        )
    except Exception as exc:  # offline, TLS, HTTP error, malformed answer
        logger.info("Update check failed: %s", exc)
        return None
    return ".".join(map(str, version)), has_installer
