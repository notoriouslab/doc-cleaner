<div align="center">

# doc-cleaner

[![GitHub release](https://img.shields.io/github/v/release/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner/releases)
[![Downloads](https://img.shields.io/github/downloads/notoriouslab/doc-cleaner/total)](https://github.com/notoriouslab/doc-cleaner/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![Supported Formats](https://img.shields.io/badge/Formats-16-orange.svg)](#supported-formats-reference)
[![Last Commit](https://img.shields.io/github/last-commit/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner)

**Everyday document-to-Markdown conversion — 16 formats spanning PDF, Office, Apple Keynote/Numbers, and EPUB e-books. CJK-friendly, table preservation, privacy-first, fully local.**

Part of the [notoriouslab](https://github.com/notoriouslab) open-source toolkit · Requires Python 3.9+

[中文 README](README.md) · [Landing page](https://notoriouslab.github.io/doc-cleaner/) (one-page overview and download, for non-GitHub users)

### Download Desktop App (no Python required)

| Platform | Download | Architecture |
|----------|----------|--------------|
| **macOS** | [Doc Cleaner-1.8.0.dmg](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.8.0/Doc.Cleaner-1.8.0.dmg) | Universal (Intel + Apple Silicon) |
| **Windows** | [Doc Cleaner-1.8.0.msi](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.8.0/Doc.Cleaner-1.8.0.msi) | x86_64 (runs on ARM Windows too) |

> **First launch on macOS:** the build is signed with an Apple Developer ID certificate and notarized by Apple, so it opens directly after download — no right-click trick, no security-settings override
>
> (Builds up to v1.7.0 were not notarized and did show a warning on first launch)

<img src="docs/screenshots/app-main.png" width="560" alt="Doc Cleaner main window: drop zone, output location and output format options">

<sub>Drop in files or a whole folder, pick the output location and format, hit Convert. Screenshot uses synthetic demo documents</sub>

</div>

---

## Core Positioning

doc-cleaner focuses on **everyday document extraction** — turning the files you meet daily into clean, readable Markdown: PDF, Word, Excel, PowerPoint, **Apple Keynote/Numbers**, and **EPUB e-books**, with CJK text intact, tables preserved, and everything processed locally.

Few free tools combine **CJK-friendly + table preservation** with coverage of **Apple Keynote/Numbers and EPUB** — that combination is doc-cleaner's strength.

**Typical use cases:**
- 🖥️ **Desktop App** — Drag-and-drop files or whole folders, pick any output location, preview the result in-app; zero config, double-click on macOS/Windows (non-technical users)
- 📊 **Financial statements** — Big5/CP950 auto-detected, transactions and numbers extracted intact
- 🎬 **Slides / e-books** — Keynote slides and EPUB chapters extracted to Markdown in reading order
- 📖 **Novel e-books** — turn a txt/epub novel into a vertical or horizontal EPUB: volumes and chapters detected, two-level contents, and a thousand-chapter book still opens smoothly; the vertical edition uses corner-bracket quotes and upright Latin and digits, made for e-paper readers; no AI, the text is never rewritten
- 🀄 **Simplified/Traditional Chinese** — any output format can be converted Simplified → Traditional (optionally with Taiwan wording) or Traditional → Simplified; text already in the target script is left alone
- 📄 **Batch multi-format** — Mix 16 formats as input, unified Markdown output (CLI)
- 🔒 **Privacy-first** — `--ai none` plain text or local Ollama; documents never leave your machine
- 🤖 **AI agent integration** — OpenClaw and similar frameworks can shell-call it with `SKILL.md` support

### Three Core Strengths

| Feature | Implementation |
|---------|-----------------|
| **Most complete everyday formats** | PDF, Office, Apple Keynote/Numbers, EPUB, DXF… 16 formats, one tool |
| **CJK + tables intact** | Big5/CP950/UTF-16 auto-detect; DOCX/XLSX/PDF tables → Markdown pipe tables, numbers preserved |
| **Privacy & no-AI mode** | `--ai none` for zero API keys and zero cloud; or local Ollama inference |

---

## Quick Start

### Option A: Desktop App (non-technical users)

Download the DMG (macOS) or MSI (Windows) from the table above — no Python required.

### Option B: CLI (3 steps)

```bash
# 1. Clone
git clone https://github.com/notoriouslab/doc-cleaner.git && cd doc-cleaner

# 2. Install
pip install -r requirements.txt

# 3. Run
python cleaner.py --input ./documents/ --ai none
```

**Output:** `.md` files in `./output/` for each input file

### Common Usage Paths

**Path 1: Plain text extraction (no API key required)**
```bash
# Simplest option, zero cost
python cleaner.py --input statement.pdf --ai none
```

**Path 2: Gemini for higher quality (cloud recommended)**
```bash
cp .env.example .env
# Edit .env, add your GEMINI_API_KEY
python cleaner.py --input statement.pdf --ai gemini
```

**Path 3: Local Ollama (privacy-first)**
```bash
# Requires Ollama installed and running (see Ollama recommendations below)
python cleaner.py --input statement.pdf --ai ollama
```

**Path 4: Preview before processing**
```bash
python cleaner.py --input ./documents/ --dry-run --verbose
```

**Path 5: Simplified Chinese novel → Traditional vertical e-book**
```bash
python cleaner.py --input novel.txt --format vertical --zh s2twp
```

### Optional Advanced Install

PDF prose layout reconstruction, decryption, PPTX/DXF/EPUB support, etc.
(table extraction is built in and needs no optional install):

```bash
# High-quality PDF prose layout reconstruction (tables do not need this)
pip install opendataloader-pdf            # Requires Java 11+

# PDF vision mode (scanned PDFs)
pip install pdf2image                     # Also requires: brew install poppler

# PDF decryption
pip install pikepdf

# Extra formats (PPTX / DXF)
pip install python-pptx ezdxf
```

Set API keys (if using cloud backend):
```bash
cp config.example.json config.json
cp .env.example .env
# Edit .env with GEMINI_API_KEY or GROQ_API_KEY
```
```

---

## Core Concepts

### Smart PDF Triage

Not all PDFs are equal. doc-cleaner scans for tables first, then classifies:

| Decision | Characteristics | Strategy |
|----------|-----------------|----------|
| **Has tables** | built-in `find_tables()` finds tables | PyMuPDF table extraction → pipe tables (**bypasses ODL**) |
| **Native text** (no tables) | char density ≥8, garbage <5%, short lines ≤70% | ODL layout reconstruction, or direct extraction |
| **Layout-broken** (no tables) | >70% short lines | ODL layout reconstruction / AI vision + text |
| **Scanned images** | char density <8 | PDF-to-image + AI vision |

> Why tables bypass opendataloader-pdf: measured against real statements, ODL
> collapses multi-column layouts into a single cell (fixed in v1.7.0). Table-bearing
> PDFs therefore always take the built-in table path; ODL handles prose layout only.

**Cost-effective workflow:**
```bash
# Step 1: Extract all in no-AI mode (fast, free, private)
python cleaner.py --input ./documents/ --ai none --output-dir ./output/raw

# Step 2: Re-process only scanned files with AI
python cleaner.py --input scanned.pdf --ai gemini
```

### Ad Cleaning

Taiwan bank statement PDFs often have investment notices, legal disclaimers, or promotions. Two mechanisms:

| Mechanism | Behavior | Scenario |
|-----------|----------|----------|
| **Tail truncation** | Remove everything after first match | End-of-document disclaimers |
| **Inline removal** | Remove individual matched paragraphs | Promotional blocks in the middle |

In `config.json`:
```json
{
  "ad_truncation_patterns": ["謹慎理財.{0,20}信用至上"],
  "ad_strip_patterns": ["※運動賺回饋"]
}
```

Safety: if truncation would remove >70% of content, it's skipped with a warning. All regex validated at startup.

### Table Preservation

Tables are first-class citizens:

- **DOCX**: `python-docx` extracts directly → Markdown pipe tables
- **XLSX/CSV**: `pandas.to_markdown()` — all sheets preserved
- **PDF**: built-in PyMuPDF `find_tables()` produces pipe tables (no AI, no Java);
  tables continuing across pages are merged, merged cells are not duplicated,
  and header-only-gridline tables get their columns rebuilt
- **AI prompt**: explicitly instructs to keep existing tables unchanged

<img src="docs/screenshots/app-preview.png" width="520" alt="Post-conversion preview: a PDF statement table stays a real table in Markdown">

Post-conversion preview (desktop app): the transaction table from a PDF statement
is still a table after conversion. The statement above is synthetic; merchant names
and amounts are fictional.

### Privacy and Security

| Option | Effect |
|--------|--------|
| `--ai none` | Zero API keys, zero cloud — local extraction only |
| `--ai ollama` | Local Ollama inference, documents stay on your machine |
| `--ai gemini` / `--ai groq` | Cloud inference, higher quality |

Other safeguards:
- **Atomic writes** — temp file + `os.replace()`, no partial output
- **Secret isolation** — API keys in `.env` only, startup validation
- **OOM protection** — PDF vision defaults to 15 pages max
- **JSON fallback** — if AI returns invalid JSON, degrades to raw text

---

## Advanced Reference

### CLI Options

```
python cleaner.py [options]

  --input, -i       File or directory to process (required, non-recursive)
  --output-dir, -o  Output directory (default: ./output)
  --config          Config file path (default: <script-dir>/config.json)
  --ai              gemini | groq | ollama | none (default: config or gemini)
  --password        PDF decryption password (overrides .env and config)
  --summary         Output JSON summary to stdout (for scripts/agents)
  --format, -f      Output format: md (default) | epub (one file per chapter, with contents)
                    | both (both Markdown and EPUB)
                    | vertical (vertical Chinese novel EPUB, written as <name>_直排.epub, no AI)
  --zh MODE         Chinese conversion for any format (needs opencc): s2t Simplified to Traditional (glyphs only)
                    | s2twp also Taiwan wording (软件 → 軟體) | t2s Traditional to Simplified
  --zh-dict FILE    With --zh: correction dictionary, one "source<Tab>target" pair per line (or comma); # starts a comment
  --dry-run         Preview without writing
  --verbose         Debug logging
  --version         Version info
```

**Chinese conversion:** text already in the target script (Simplified → Traditional chosen for a Traditional document, say) is left alone, so Taiwan wording never rewrites its words (文件 → 檔案).

**Correction dictionary:** OpenCC sometimes gets a proper noun wrong (无面人 → 無麵人). Put the right form in a plain-text file and pass it with `--zh-dict`. The dictionary joins OpenCC's segmentation and conversion, so an entry applies only where the text segments into it (never inside a longer word that contains it), ahead of the built-in list and OpenCC's own dictionaries; the left column may also be the wrong Traditional result (`無麵人<Tab>無面人`). A built-in list, `output/s2t_fixes.txt` (about 200 entries from OpenCC fixes made after 1.4.1, OpenCC issues and reader reports, each checked against two full-length novels), applies to every Simplified-to-Traditional conversion.

```
# Lord of the Mysteries
无面人	無面人
黑面草	黑面草
```

**Exit codes:** `0` = success · `1` = partial failure · `2` = config error

### Configuration (config.json)

```jsonc
{
  "ai": {
    "backend": "gemini",                      // default backend
    "prompt_template": "prompts/default.txt", // prompt path
    "gemini": { "model": "gemini-2.5-pro" },
    "groq": {
      "model": "meta-llama/llama-4-scout-17b-16e-instruct",
      "timeout": 120
    },
    "ollama": {
      "model": "qwen3.5:9b",
      "host": "http://localhost:11434"
    }
  },
  "pdf": {
    "dpi": 200,
    "max_pages": 15
  },
  "output": { "frontmatter": true },
  "ad_truncation_patterns": ["謹慎理財.{0,20}信用至上"],
  "ad_strip_patterns": ["※運動賺回饋"]
}
```

**Secret management:** API keys belong in `.env`, **never** in `config.json`. Validated at startup.

```bash
# .env example
GEMINI_API_KEY=...
GROQ_API_KEY=...
PDF_PASSWORD=...
```

### Custom AI Prompt Templates

doc-cleaner includes 2 templates:

| File | Purpose |
|------|---------|
| `prompts/default.txt` | General document cleaning |
| `prompts/finance.txt` | Bank statements, financial reports |

**Create your own:** in `prompts/`, AI must output JSON:

```json
{
  "title": "Short title",
  "summary": "1-2 sentence summary",
  "refined_markdown": "Full cleaned Markdown",
  "tags": ["tag1", "tag2"]
}
```

### Ollama Model Recommendations

Table reconstruction is demanding; small models struggle. If your machine has resources, qwen3.5 series natively supports vision:

| Model | Size | Vision | Tables | CJK | Notes |
|-------|------|--------|--------|-----|-------|
| `qwen3.5:27b` | 17 GB | ✓ | Good | Excellent | Best results |
| `qwen3.5:9b` | 6.6 GB | ✓ | Fair | Good | **Default**, balanced |
| `qwen3.5:4b` | 3.4 GB | ✓ | Poor | Fair | Lightweight |
| `qwen3:30b` | 19 GB | — | Good | Excellent | MoE, fast, no vision |

**Recommendation:** `qwen3.5:9b` handles scanned PDFs; `qwen3:30b` for fast inference on native-text-only. 8GB RAM users should use `--ai gemini` or `--ai none`.

### Supported Formats Reference

| Format | Parser | Tables | Notes |
|--------|--------|--------|-------|
| **PDF (native)** | PyMuPDF find_tables() / opendataloader-pdf | pipe tables | find_tables needs no extra install; ODL needs Java |
| **PDF (scanned)** | pdf2image → AI vision | AI rebuild | Needs poppler (optional) |
| **PDF (encrypted)** | pikepdf | pipe tables | Optional |
| **DOCX** | python-docx | pipe tables | Cross-platform |
| **XLSX / XLS** | pandas + xlrd | pipe tables | All sheets |
| **CSV** | pandas | pipe tables | Auto-encoding detection |
| **PPTX** | python-pptx | pipe tables | Slides + speaker notes |
| **PPT** | macOS textutil / LibreOffice | — | macOS built-in; Windows needs LibreOffice |
| **DOC** | macOS textutil / LibreOffice | — | macOS built-in; Windows needs LibreOffice |
| **DXF** | ezdxf | — | Engineering: annotations, dimensions |
| **TXT / MD** | stdlib | — | Big5/CP950/UTF-16 |
| **JSONL** | built-in | — | Claude Code session transcript → Markdown |
| **NUMBERS** | numbers-parser | pipe tables | Apple spreadsheet, one section per table |
| **KEY** | keynote-parser | — | Apple Keynote, one section per slide (IWA) |
| **PAGES** | QuickLook PDF | — | Apple Pages; modern files need Export → PDF first |
| **EPUB** | built-in (lxml) | — | E-book, one section per chapter, with title/author |

---

## Integration & Ecosystem

### AI Agent Frameworks

doc-cleaner is a standard CLI — any AI agent framework can shell-call it. Ships with `SKILL.md` for [OpenClaw](https://openclaw.ai/).

```bash
# Agent example: process + JSON summary
python cleaner.py --input document.pdf --ai none --summary
```

`--summary` output:
```json
{"version":"1.8.0","total":1,"success":1,"failed":0,"files":[{"file":"document.pdf","output":"./output/document.md","status":"ok"}]}
```

### notoriouslab Pipeline

```
gmail-statement-fetcher  →  Auto-fetch PDFs from Gmail
          ↓
    doc-cleaner          →  PDF/DOCX/XLSX → structured Markdown
          ↓
   personal-cfo          →  Monthly audit + retirement planning (in development)
```

Each tool stands alone; together they form a complete personal finance pipeline.

---

## Contributing

The easiest contributions:

1. **Add ad regex patterns** for your bank — add rules to `config.example.json`
2. **Add prompt templates** — create a `.txt` file in `prompts/`
3. **Report encoding issues** — include anonymized samples and logs

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=notoriouslab/doc-cleaner&type=Date)](https://star-history.dera.page/#notoriouslab/doc-cleaner&type=Date)

---

## License

This project's code is licensed under **MIT**.

### Bundled open-source libraries

doc-cleaner stands on these libraries; listed honestly with their licenses:

| Library | Role | License |
|---------|------|---------|
| PyMuPDF | PDF parsing & table detection | **AGPL-3.0 / commercial dual license** |
| python-docx | DOCX | MIT |
| pandas · openpyxl · xlrd | XLSX / XLS / CSV | BSD / MIT |
| python-pptx | PPTX | MIT |
| ezdxf | DXF | MIT |
| numbers-parser | Apple Numbers | MIT |
| keynote-parser | Apple Keynote | MIT |
| lxml | EPUB / XML parsing | BSD |
| Pillow | image handling | HPND |
| pywebview | desktop GUI | BSD |
| tabulate | Markdown table output | MIT |
| opencc | Simplified/Traditional Chinese conversion | Apache-2.0 |

> PyMuPDF is dual-licensed under AGPL-3.0 / commercial; this project's source is public on GitHub, satisfying AGPL's source-availability requirement for distribution.
