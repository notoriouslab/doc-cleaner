"""
Chinese script conversion with OpenCC, for every output format.

Three modes (CLI --zh, the app's "中文" row):

- `s2t`   Simplified → Traditional, Taiwan standard glyphs (OpenCC s2tw):
          the characters change, the wording does not.
- `s2twp` Simplified → Traditional with Taiwan wording (OpenCC s2twp):
          软件 → 軟體, 内存 → 記憶體. Right for a mainland novel; it also
          rewrites words in documents (文件 → 檔案), hence opt-in.
- `t2s`   Traditional → Simplified (OpenCC t2s), wording unchanged.

A correction dictionary (one `source<TAB>target` pair per line, see
load_dict) can be layered in front of OpenCC's own dictionaries for any mode.
The built-in list `s2t_fixes.txt` is layered in for the two Simplified →
Traditional modes. `opencc` is imported only when a conversion runs.
"""
import json
import logging
import os
import re
import tempfile

logger = logging.getLogger(__name__)

# Mode → OpenCC configuration
MODES = {"s2t": "s2tw", "s2twp": "s2twp", "t2s": "t2s"}

BUILTIN_FIXES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2t_fixes.txt")

# Common characters written differently in the two scripts, for telling a
# text's script (the guard that skips a conversion the text does not need, and
# the vertical EPUB's language tag).
_SIMPLIFIED_ONLY = frozenset("们这个来说时会为过对没还样么将从发经现进见问长开关头听")
_TRADITIONAL_ONLY = frozenset("們這個來說時會為過對沒還樣麼將從發經現進見問長開關頭聽")
_SCRIPT_SAMPLE = 200_000

# OpenCC segments 白面具 as 白面 (flour) + 具, 和面对 as 和面 (knead) + 对 and
# 这里面包括 as 这里 + 面包 (bread) + 括, so 面 "face/side" comes out as 麵
# "noodle". 麵 followed by these is always the face word (面具 面對 面前 …)
# or 面 + 包括: put 面 back.
_NOODLE_FACE_RE = re.compile("麵(?=[具對孔臨容貌頰龐紗前談朝積]|包括)")


def script_of(text):
    """'simplified', 'traditional', or None when the sample shows neither."""
    sample = text[:_SCRIPT_SAMPLE]
    simplified = sum(1 for ch in sample if ch in _SIMPLIFIED_ONLY)
    traditional = sum(1 for ch in sample if ch in _TRADITIONAL_ONLY)
    if simplified > traditional:
        return "simplified"
    if traditional > simplified:
        return "traditional"
    return None


def language_of(text):
    """Language tag for a document, from the scripts of its letters.

    A reader picks its line breaking, punctuation and hyphenation by it. A CJK
    character counts as much as a word of another script; three in ten make a
    CJK text. Latin text is taken for English unless accented letters say it
    is something else; that, and any other script, is `und`. A text with no
    letters is zh-TW, the default.
    """
    from output.images import strip_markers
    sample = strip_markers(text[:_SCRIPT_SAMPLE])
    han = len(re.findall(r"[\u3400-\u9fff\uf900-\ufaff]", sample))
    kana = len(re.findall(r"[\u3041-\u30ff]", sample))
    hangul = len(re.findall(r"[\uac00-\ud7a3]", sample))
    cjk = han + kana + hangul
    words = re.findall(r"[^\W\d_\u3041-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7a3]+", sample)
    if not cjk and not words:
        return "zh-TW"
    if cjk >= 0.3 * (cjk + len(words)):
        if hangul * 2 > cjk:
            return "ko"
        if kana * 20 >= cjk:
            return "ja"
        return "zh-CN" if script_of(sample) == "simplified" else "zh-TW"
    foreign = sum(1 for w in words if not w.isascii())
    return "und" if foreign > 0.05 * len(words) else "en"


def already_in_target(text, mode):
    """True when `text` is already written in the script `mode` produces.

    A text with no telling characters is not, so it is converted.
    """
    target = "simplified" if mode == "t2s" else "traditional"
    return script_of(text) == target


def load_dict(path):
    """Read a correction dictionary: one `source<TAB>target` pair per line.

    The format is OpenCC's own dictionary format; a comma also separates the
    pair (the CSV some converters export). Blank lines and lines starting with
    `#` are skipped, and a later line for the same source wins. The source is
    usually the text before conversion (无面人), but a wrong converted result
    (無麵人) works too. Raises ValueError on a malformed line, OSError when
    the file cannot be read.
    """
    entries = {}
    with open(path, encoding="utf-8-sig") as f:
        for n, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            sep = "\t" if "\t" in line else ","
            src, _, dst = line.partition(sep)
            src, dst = src.strip(), dst.strip()
            if not src or not dst or sep not in line or " " in src or " " in dst:
                raise ValueError(f"{path}:{n}: expected 'source<TAB>target', got {line!r}")
            entries[src] = dst
    return list(entries.items())


def _import_opencc():
    try:
        import opencc
    except ImportError as e:
        raise ImportError(
            "Chinese conversion requires opencc. Install with: pip install opencc==1.4.1"
        ) from e
    return opencc


def _opencc_share_dir(opencc_module):
    """Directory holding the packaged OpenCC configs and .ocd2 dictionaries."""
    base = os.path.dirname(opencc_module.__file__)
    for root, _dirs, files in os.walk(base):
        if "s2twp.json" in files:
            return root
    return None


def _absolute_dict_paths(node, share_dir):
    if isinstance(node, dict):
        if node.get("type") == "ocd2" and "file" in node:
            node["file"] = os.path.join(share_dir, node["file"])
        for value in node.values():
            _absolute_dict_paths(value, share_dir)
    elif isinstance(node, list):
        for value in node:
            _absolute_dict_paths(value, share_dir)


_converters = {}


def _converter(mode, fixes):
    """OpenCC for `mode` with the correction dictionaries layered in front.

    The dictionaries join OpenCC's segmentation as well as its first
    conversion step, so an entry applies only where the text segments into
    it (征和 the era name never fires inside 特征和). `fixes` (the user's
    pairs, a tuple) come first, then the built-in list for s2t/s2twp. Built
    once per (mode, fixes).
    """
    key = (mode, fixes)
    if key in _converters:
        return _converters[key]
    opencc = _import_opencc()
    name = MODES[mode]
    layers_wanted = bool(fixes) or mode != "t2s"
    share = _opencc_share_dir(opencc) if layers_wanted else None
    if share is None:  # nothing to layer, or an unknown package layout
        conv = opencc.OpenCC(name)
    else:
        with open(os.path.join(share, f"{name}.json"), encoding="utf-8") as f:
            config = json.load(f)
        _absolute_dict_paths(config, share)
        try:
            conv = _layered_converter(opencc, config, mode, fixes)
        except Exception as e:  # noqa: BLE001 - any failure here must not stop the document
            # OpenCC's C++ core opens these paths itself; a path it cannot open
            # (possible with non-ASCII paths on Windows) loses the corrections,
            # not the conversion.
            logger.warning(f"Chinese corrections not applied ({e}); converting with plain OpenCC {name}")
            conv = opencc.OpenCC(name)
    _converters[key] = conv
    return conv


def _layered_converter(opencc, config, mode, fixes):
    first_step = config["conversion_chain"][0]["dict"]
    with tempfile.TemporaryDirectory() as tmp:
        layers = []
        if fixes:
            user_path = os.path.join(tmp, "user.txt")
            with open(user_path, "w", encoding="utf-8") as f:
                f.writelines(f"{src}\t{dst}\n" for src, dst in fixes)
            layers.append({"type": "text", "file": user_path})
        if mode != "t2s" and os.path.isfile(BUILTIN_FIXES_PATH):
            layers.append({"type": "text", "file": BUILTIN_FIXES_PATH})
        if "segmentation" not in config:
            # t2s has no segmentation of its own: segment with its phrase
            # dictionary (the first of its first step), as s2t* do.
            config["segmentation"] = {
                "type": "mmseg",
                "dict": {"type": "group", "match_policy": "union", "dicts": [dict(first_step["dicts"][0])]},
            }
        config["segmentation"]["dict"]["dicts"][:0] = layers
        first_step["dicts"][:0] = layers
        config_path = os.path.join(tmp, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False)
        return opencc.OpenCC(config_path)  # dictionaries are read here


def convert(text, mode, fixes=None):
    """Convert `text` with `mode` ('s2t', 's2twp' or 't2s').

    `fixes` is a list of (source, target) pairs from load_dict, ahead of the
    built-in list and OpenCC's dictionaries. Like OpenCC's own entries they
    follow its segmentation: an entry applies where the text segments into
    it, and a longer word wins over a shorter entry. A pair whose source
    OpenCC leaves unchanged (a wrong converted result such as 無麵人) is also
    applied to the output.
    """
    if mode not in MODES:
        raise ValueError(f"unknown Chinese conversion mode: {mode!r}")
    opencc = _import_opencc()
    fixes = tuple(fixes or ())
    stock = opencc.OpenCC(MODES[mode])
    on_output = {s: d for s, d in fixes if s != d and stock.convert(s) == s}
    out = _converter(mode, fixes).convert(text)
    if mode != "t2s":
        out = _NOODLE_FACE_RE.sub("面", out)
    if on_output:
        pattern = re.compile("|".join(re.escape(s) for s in sorted(on_output, key=len, reverse=True)))
        out = pattern.sub(lambda m: on_output[m.group(0)], out)
    return out
