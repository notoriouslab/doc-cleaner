"""
Text / Markdown parser — multi-encoding support for CJK documents.

Encoding detection: UTF-8 first. If that fails, the file is decoded as Big5,
CP950 and GB18030, and the decoding that reads as real Chinese wins: the one
with the most of a handful of very common characters (的 是 了 不 …, written
the same in both scripts). Text in the wrong legacy encoding decodes to rare
characters, so a GBK novel is no longer taken for Big5. On a tie the order
above stands, which keeps Big5/CP950 (Taiwan documents) the default. Then
UTF-16, then UTF-8 with error replacement as a last resort.
"""
import codecs
import os
import logging

logger = logging.getLogger(__name__)

# Legacy CJK encodings tried after UTF-8, in tie-break order
_LEGACY_ENCODINGS = ["big5", "cp950", "gb18030"]

# Frequent characters that look the same in Simplified and Traditional Chinese
_COMMON_CHARS = frozenset("的一是不了在人有我他你她中大上到以就出也可要和而子得自之年下天心生地好小手看用道")

# Bytes sampled for scoring: enough for a stable count, cheap on a 10 MB novel
_SAMPLE_BYTES = 64 * 1024


def _score(raw, encoding):
    """Count common characters in a sample decoded with `encoding`, or -1 if it fails.

    An incremental decoder without a final flush holds back a multi-byte
    character the sample cut splits, instead of failing on it.
    """
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    try:
        text = decoder.decode(raw[:_SAMPLE_BYTES], final=False)
    except UnicodeDecodeError:
        return -1
    return sum(1 for ch in text if ch in _COMMON_CHARS)


def _detect_legacy(raw):
    """Pick the legacy encoding whose decoding of `raw` reads as Chinese, or None."""
    best, best_score = None, -1
    for enc in _LEGACY_ENCODINGS:
        score = _score(raw, enc)
        if score > best_score:
            best, best_score = enc, score
    return best


def parse(filepath):
    """
    Read a text or Markdown file with automatic encoding detection.

    Tries UTF-8, then the best-scoring of Big5 / CP950 / GB18030, then UTF-16.
    Falls back to UTF-8 with error replacement as last resort.
    """
    with open(filepath, "rb") as f:
        raw = f.read()

    candidates = ["utf-8"]
    legacy = _detect_legacy(raw)
    if legacy:
        candidates.append(legacy)
    candidates += [enc for enc in _LEGACY_ENCODINGS if enc != legacy]
    candidates.append("utf-16")

    for enc in candidates:
        try:
            content = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        # Match text-mode reading: universal newlines
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        logger.info(f"Read {os.path.basename(filepath)} with encoding: {enc}")
        return content

    # Last resort: lossy UTF-8
    content = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    logger.warning(f"All encodings failed for {os.path.basename(filepath)}, fell back to UTF-8 lossy")
    return content
