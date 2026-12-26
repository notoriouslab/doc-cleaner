# Changelog

## Unreleased

### Fixes

- **Some chapters of an EPUB would not open**: text such as `***word***`, or code spans holding `*` or `_`, was written with crossed tags, which is not valid XHTML; a reader showed an error, or dropped the chapter or the rest of it. Bold, italic and code are now paired so that they always nest, and a mark without a partner stays as typed. `my_file_name` and `3*4*5` keep their characters
- **Marks in a novel are no longer taken for formatting**: a `.txt` or `.epub` source is plain text in EPUB output, so `**` that masks a word, a leading `#` or `-`, and `|` stay as they are. `.md` files, other documents and AI results are formatted as before

### Changes to EPUB output (Markdown output is the same)

- **Hard-wrapped .txt files read as paragraphs**: a file whose lines were broken at a fixed width (Project Gutenberg, old BBS files) has its lines joined, in the regular and the vertical EPUB. On a 480 x 800 e-reader *Journey to the West* takes 54% fewer pages
- **Verse stands apart from prose**: in a Chinese or Japanese `.txt` book, lines set in much deeper than the paragraphs keep their line breaks and are shown as an indented block, in the regular and the vertical EPUB. Verse the file itself runs on like prose stays as it is
- **Novels look like printed books**: indented paragraphs with no gap between them, for `.txt` and `.epub` sources with chapters. Reports and other documents keep the space between paragraphs
- **More chapter headings in .txt files**: 話, 幕, 折, 則, 序, 序言, 前言, 番外篇, `Chapter`/`Part`/`Book` with a number, Prologue, Epilogue and Preface, and numbers written with ○ or 廿. A contents list at the start is left out
- **Title and author**: the source book's own title and author, otherwise the file name without its extension; the `Author:` line of a Project Gutenberg `.txt` is read too; the author is no longer given as "doc-cleaner". The "Source File / Raw extraction" box on the first page is gone (an AI summary and tags stay)
- **The language tag follows the text** (Traditional or Simplified Chinese, Japanese, Korean, English) instead of always being zh-TW, so a reader picks the right punctuation and hyphenation. `epub_language` under `output` in the config still decides when set
- Table columns keep their alignment, nested lists stay nested, quotations are no longer slanted, code blocks have no blank first line, and long text without chapters is cut every 64 KB (was 250 KB)

## v1.9.1

### New Features

- **The app can tell you about a new version**: on first launch it asks whether to check automatically (about once a week); nothing is requested unless you agree, and the switch in the sidebar turns it off again. "Check now" checks at any time. A new version is announced once and then stays listed in the sidebar, with a button that opens the download page; the app never downloads or installs anything itself. The check only reads the version number from GitHub

### Changes

- The app window's minimum height is now 540 (was 520)

## v1.9.0

### New Features

- **EPUB pictures are kept**: converting an EPUB keeps its cover and illustrations. Markdown output gets a `<name>_images/` folder beside the `.md` with links to it; EPUB and vertical EPUB output carry the pictures inside the book, with the cover as the first page and the book's cover. Small icons inside a line of text stay in the line at text size; a large picture set inside a paragraph (as Pages and iBooks Author books do) is moved onto its own line, so it shows full width rather than as a small inline picture. `--no-images` (or `"keep_images": false` under `output` in the config) drops them as before
- **App redesign**: a wider window with two panes. The file list on the left shows each file's result in its own row (waiting, converting, done, skipped or failed, with preview and reveal buttons), and the settings stay in a sidebar on the right with the Convert button at its foot, so nothing is pushed out of view. Chinese conversion is one choice of four, including Simplified → Traditional with Taiwan wording; earlier preferences carry over. A switch keeps or drops EPUB covers and illustrations, and the preview shows the pictures of a converted EPUB
- **Vertical EPUB: one rule for short Latin and digit runs**: any run of up to 3 characters with a letter or digit in it now stands upright in one cell (NFT, 23%, 1.5), where before only up to 3 digits or 2 letters did, so 23% and NFT no longer differ from 250 and DC. Longer numbers stay fullwidth and longer words sideways. A comma or question mark after a word is set apart as fullwidth punctuation instead of sharing its cell, and three or more dots become ⋯⋯ rather than a column of full stops

### Fixes

- **A crafted Markdown file could freeze the app's preview for minutes**: an unclosed run such as `[a](` repeated made link (and picture) parsing quadratic. The patterns are now bounded, so parsing stays linear
- **Some PDFs lost their headings and lists**: opendataloader-pdf also cut out every picture, and a picture it could not cut out (`RasterFormatException`) failed the whole file, which then fell back to plain text. It is now run without picture output, which was never used
- **PDF text could carry look-alike radicals** (⼤ for 大, ⽉ for 月) from opendataloader-pdf: they read the same but break search and Chinese conversion. They are mapped back to the ideographs they stand for
- **Large pictures showed as empty frames on the Xteink X4**: Witch Reader decodes PNGs of at most 2048 x 3072 px. Pictures in EPUB and vertical EPUB output are now scaled down to 1600 px on the longer side (PNG, JPEG and WebP keep their format; GIFs are left as they are). The Markdown picture folder keeps the originals
- **An EPUB converted to "both" beside itself overwrote the source book**: only the `.md` name was checked for a clash, so the new `.epub` replaced the original. Every file a run writes is now checked
- **One file that crashed the converter stopped the app's batch** and left the window locked; it now shows as failed and the batch goes on
- **Quitting the app after converting a PDF could crash it** (macOS showed a "Python quit unexpectedly" report): PyMuPDF's exit-time warning flush called back into Python after it had shut down. The app now stops MuPDF calling into Python before the window opens

## v1.8.0

### New Features

- **Vertical Chinese novel EPUB**: `-f vertical` in the CLI and a format option in the app turn a txt/epub novel into a vertically set e-book. Volumes and chapters are detected (including titles on the line under a bare 第一章), the contents are two-level, curly quotes become corner brackets, and Latin letters, digits, ： and ； stand upright the way e-paper readers set them. The text never goes through AI
- **Simplified/Traditional Chinese conversion for every format**: `--zh s2t|s2twp|t2s` and an app option (Simplified → Traditional, optionally with Taiwan wording, or Traditional → Simplified). A text already in the target script is left alone, so Taiwan wording never rewrites a Traditional document. `--zh-dict` adds a correction dictionary, and a built-in list of about 200 corrections applies to Simplified → Traditional

### Fixes

- **Long books open in EPUB readers**: the regular EPUB put the whole document in one file, and a long novel (14 MB) would not open in Apple Books. Books are now split one file per chapter, with the chapters in the contents; oversized tables and code blocks are split too
- **A PDF's neighbouring .md was deleted** when opendataloader-pdf was installed: it wrote its output next to the PDF, and the parser then removed that file, taking a user's same-named `.md` with it. It now works in a temporary folder
- **Text files in GBK** are read as GBK instead of Big5; **EPUB text outside block elements** is no longer dropped
- **`--summary` on Windows** no longer crashes when the output is on another drive

## v1.7.1

### Fixes

- **Windows drag-and-drop** (#6, reported by @katiboy): dropping files onto the window silently did nothing on Windows — you had to use the browse button instead. pywebview's EdgeChromium backend only records dropped paths when the page posts a `FilesDropped` message, which the macOS backend does natively; our drop handler asked for the paths without ever posting it, so it always got an empty list. Affected every Windows build since 1.3.0

### Distribution

- **macOS builds are now signed with a Developer ID certificate and notarized by Apple.** Every dmg up to 1.7.0 was ad-hoc signed, so Gatekeeper refused to open it without a manual override. 1.7.1 opens directly after download, with no workaround

## v1.7.0

### New Features

- **EPUB output** (contributed by @stormchen in #5): choose Markdown, EPUB e-book, or both — `-f/--format {md,epub,both}` in the CLI and a format selector in the GUI (remembered across launches). Generated EPUBs are standards-conformant EPUB 3 files built with a zero-dependency renderer
- **Windows GUI improvements** (also from #5): Chinese UI now auto-detects Windows CJK locales, the language toggle is available on Windows, and links open via the native handler

### Table Extraction Overhaul (driven by real-statement testing)

- **PDF routing**: table-bearing PDFs now always use the built-in table path — a fast first-party scan decides, so ODL-equipped (Java) machines no longer route statements through ODL's table detection, which collapsed multi-column layouts into single `<br>`-joined cells; prose PDFs keep ODL's layout reconstruction, and `<br>` tags are stripped from remaining ODL output
- **Fragment stitching**: statements whose rows are detected as dozens of independent single-row tables (54 fragments in one credit-card statement) are stitched back into consolidated tables with their real headers
- **Collapsed-row rebuild**: tables with gridlines only around the header (securities holdings) regain their real columns — each collapsed row's words are re-bucketed into the header's measured column boundaries (15/15 stock rows restored to 12 columns)
- **Language preference**: the GUI's manual language toggle now persists across launches (auto-detection remains the default until first toggled)

### Bug Fixes (integration hardening)

- Format preference persists through the settings schema (was silently reset to md each launch)
- Preview is offered only for Markdown outputs; epub-only results no longer route a binary through the Markdown previewer
- JSONL conversion regression fixed (renamed variable left the JSONL write path broken) with an end-to-end regression test
- EPUB packer hardened: XML-invalid characters (NUL, lone surrogates, control chars) are stripped, all metadata interpolations escaped, structure pinned by tests

## v1.6.1

### Bug Fixes

- **PDF tables — merged cells**: text spanning multiple rows/columns now appears once (first cell of the span, remaining cells blank) instead of being repeated into every covered cell
- **PDF tables — cross-page data loss**: a table continuing across pages with repeated headers now merges into one continuous table with a single header; previously every continuation page was silently dropped (a 60-row table lost 23 rows)
- **PDF tables — robustness**: `|` and `\` inside cells are escaped so they can no longer corrupt the table structure; degenerate (zero-content) table detections no longer swallow the text under them or knock the whole page down to plain text
- **All table formats**: DOCX / PPTX / XLSX / Numbers now share one cell-escaping implementation — pipes, backslashes, and line breaks inside cells can no longer break table columns or split a row across lines (XLSX multi-line cells previously misaligned the whole sheet)
- **DOCX**: line breaks inside table cells are preserved as spaces (adjacent lines were concatenated without a boundary)
- **In-app preview**: table cells containing escaped pipes render as one cell instead of splitting

### Notes

- No new dependencies; no packaging changes. ODL-equipped environments (Java) are unaffected — these fixes target the built-in extraction path that packaged apps use by default.

## v1.6.0

### New Features

- **Custom output folder**: choose any folder for the converted `.md` files, in addition to "same folder" and "Desktop" (macOS GUI)
- **Remembered locations**: the chosen output folder and the last input directory persist across launches; the file picker reopens where you last were
- **Recursive folder drop**: drop a folder to convert every supported file inside it, subfolders included (1000-file cap with a notice)
- **In-app Markdown preview**: preview a converted `.md` rendered in-app (headings, pipe tables, lists, code) without leaving the app

### Security

- Preview renderer is the trust boundary: all source text is HTML-escaped, only a whitelisted tag set is emitted, links are limited to `http`/`https`/`mailto` and the `href` value is escaped — untrusted `.md` cannot inject markup into the webview
- Preview renderer guards against quadratic-backtracking input (no UI freeze on pathological Markdown) and strips NUL bytes
- Preferences loader is type-safe and never raises — a corrupt or malformed `settings.json` can never prevent the app from launching
- Recursive folder scan preserves the symlink-escape guard and does not follow symlinked subdirectories

### Improvements

- Skipped files (no extractable content) now show ⚠️ with an actionable hint, distinct from ❌ errors
- The DMG ReadMe is sourced from the single maintained `ReadMe.txt`; the packaging script reads the version from `pyproject.toml` (no hardcoded version)
- GitHub link uses a single source of truth in the bridge (no hardcoded URL in the front-end)

## v1.5.0

### New Features

- **EPUB support**: extract e-book chapters in reading (spine) order with title/author, via a self-parsed ZIP + OPF + XHTML pipeline — MIT-clean (deliberately avoids the AGPL EbookLib)
- **Apple iWork support**: `.numbers` (one section per table), `.pages`, and `.key` (Keynote — one section per slide, in reading order)
- Now **16 supported formats**

### Bug Fixes

- About panel showed version "unknown" in the packaged app — now reads the bundled `pyproject.toml`
- DMG `ReadMe.txt` packaging; clearer graceful-degradation hint for modern `.pages` files

### Docs

- Bilingual plain-text `ReadMe.txt` shipped in the DMG; positioning reframed to everyday document extraction (crediting underlying libraries)

## v1.4.0

### New Features

- **JSONL support**: convert Claude Code session transcripts (`.jsonl`) to Markdown — per-session sections with timestamps, collapsible tool-result and thinking blocks; AI structuring and PII redaction intentionally bypassed (the transcript is already structured)

### CI

- Windows MSI release upload uses the dynamic tag `${{ github.ref_name }}` instead of a hardcoded version, and ensures the release exists before upload

## v1.3.0

### New Features

- **Desktop GUI app**: macOS (universal Intel + Apple Silicon, ad-hoc signed) and Windows (MSI built via GitHub Actions) — drag-and-drop, no Python required
- Shared in-process conversion API (`core.py`); the CLI delegates to it
- Cross-platform layer (`parsers/_platform.py`): `textutil` / LibreOffice / Finder / Explorer
- PDF tables preserved as Markdown pipe tables (PyMuPDF `find_tables`); optional high-quality ODL extraction when a system Python provides it

### Security

- SSRF base-URL validation rebuilt on the `ipaddress` module (decimal/hex/partial-dotted/IPv4-mapped IPv6/ULA coverage)
- GUI symlink-escape guard, concurrency lock, and reveal-in-Finder path validation

### Bug Fixes

- DOCX merged-cell duplication (gridSpan) — use `row._tr.tc_lst`
- PDF `Col1/Col2` placeholder headers replaced with the first real data row; cross-page table de-duplication; `<br>` cleanup

## v1.2.0

### New Features

- **DXF support**: Extract text annotations, dimensions, layer names, block attributes from `.dxf` engineering drawings via `ezdxf`
- **PPTX support**: Extract slide text, tables (as Markdown pipe tables), and speaker notes from `.pptx` via `python-pptx`
- **PPT support**: Legacy `.ppt` extraction via macOS `textutil`
- **DOC support**: Legacy `.doc` extraction via macOS `textutil`

### Breaking Changes

- **YAML frontmatter**: `source_path` renamed to `sourcePath` (camelCase, consistent with `pubDate`)

### Security

- Fix YAML newline injection in `_escape_yaml_str` — `\n` and `\r` now properly escaped
- Add entity count limit (`MAX_ENTITIES=50000`) to DXF parser to prevent resource exhaustion
- Add ZIP decompressed size check (`500MB`) and slide limit (`500`) to PPTX parser
- Add `timeout=60s` to all `textutil` subprocess calls

### Improvements

- Extract shared `textutil` conversion logic into `parsers/_textutil.py` (deduplicates 3 copy-paste instances)
