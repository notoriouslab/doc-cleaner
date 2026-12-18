<div align="center">

# doc-cleaner

[![GitHub release](https://img.shields.io/github/v/release/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner/releases)
[![Downloads](https://img.shields.io/github/downloads/notoriouslab/doc-cleaner/total)](https://github.com/notoriouslab/doc-cleaner/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![Supported Formats](https://img.shields.io/badge/Formats-16-orange.svg)](#supported-formats)
[![Last Commit](https://img.shields.io/github/last-commit/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner)

**Turn everyday documents into clean Markdown or e-books. 16 formats including PDF, Office, Apple Keynote/Numbers and EPUB, with Chinese text intact and tables preserved, all on your own computer.**

[中文 README](README.md) · [Landing page](https://notoriouslab.github.io/doc-cleaner/) (a one-page overview for people who don't use GitHub)

### Download the desktop app (no Python needed)

| Platform | Download | Architecture |
|----------|----------|--------------|
| **macOS** | [Doc Cleaner-1.9.0.dmg](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.9.0/Doc.Cleaner-1.9.0.dmg) | Universal (Intel + Apple Silicon) |
| **Windows** | [Doc Cleaner-1.9.0.msi](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.9.0/Doc.Cleaner-1.9.0.msi) | x86_64 (runs on ARM Windows too) |

<sub>The macOS build is notarized by Apple and opens with a double-click.</sub>

<img src="docs/screenshots/app-main.png" width="720" alt="Doc Cleaner main window: the file list on the left; format, Chinese conversion, output location and EPUB picture settings on the right">

<sub>Files on the left, settings on the right, then Convert. Screenshot uses synthetic demo documents</sub>

</div>

---

## What it does

- 📄 **Documents to Markdown**: Word, Excel, PowerPoint, PDF, Apple Keynote/Numbers, EPUB and more, as plain text you can read, search or hand to an AI
- 📊 **Tables preserved**: tables in Word, Excel and PDF become Markdown tables with every number intact, statements and reports included
- 📖 **Novel e-books**: a txt/epub novel becomes a vertical or horizontal EPUB, with volumes and chapters detected and a contents page; books of a thousand chapters open fine. The vertical edition uses corner-bracket quotes and short runs of Latin letters and digits upright, suited to e-paper readers
- 🀄 **Simplified/Traditional Chinese**: any output can go Simplified → Traditional (optionally with Taiwan wording) or Traditional → Simplified; a document already in the target script is left alone
- 🈶 **No garbled Chinese**: Big5, GBK, UTF-16 and other encodings are detected automatically
- 🔒 **Private**: plain extraction by default, with no API key and no network; when you want AI cleanup, a local Ollama model works too

<img src="docs/screenshots/epub-books.png" height="320" alt="A converted EPUB in Apple Books, with the source book's cover as its cover"> <img src="docs/screenshots/epub-vertical.png" height="320" alt="A page of a vertical EPUB in Apple Books: text set top to bottom, right to left, with an illustration kept and short runs of Latin letters and digits upright">

<sub>Converted EPUBs in Apple Books: the source book's cover becomes the cover (left); the vertical edition keeps the illustrations and sets short runs of Latin letters and digits upright (right). The book is the author's own report</sub>

<img src="docs/screenshots/x4-cover.png" width="240" alt="The same vertical EPUB's cover on an Xteink X4 e-paper reader"> <img src="docs/screenshots/x4-figure.png" width="240" alt="An illustration page of the same vertical EPUB on an Xteink X4">

<sub>The same book on an Xteink X4 e-paper reader (480 x 800), captured on the device: the cover and an illustration page</sub>

## How to use

1. Open the app and drop files or a whole folder onto the list on the left (or click Choose Files)
2. On the right, pick the format (Markdown, EPUB, both, or vertical novel), Chinese conversion and where the output goes (next to the source, the Desktop, or a folder of your choice). EPUB covers and illustrations are kept unless you switch them off
3. Click Convert: each file's result shows in the list, and finished ones can be previewed right in the app

Your choices are remembered for next time.

## Supported formats

| Format | Notes |
|--------|-------|
| PDF | Text-based PDFs, tables become Markdown tables; scanned PDFs need AI (see [Command line](#command-line)) |
| Word (DOCX / DOC) | Tables included |
| Excel (XLSX / XLS), CSV | One section per sheet |
| PowerPoint (PPTX / PPT) | One section per slide, with speaker notes |
| Apple Keynote / Numbers / Pages | Recent Pages files must be exported to PDF from Pages first |
| EPUB | One section per chapter, with title and author; cover and illustrations kept (Markdown gets a `<name>_images/` folder) |
| TXT / Markdown | Encoding detected automatically |
| DXF | Text annotations and dimensions from AutoCAD drawings |
| JSONL | Claude Code session transcripts |

DOC and PPT use tools built into macOS; on Windows they need LibreOffice. DRM-protected e-books can't be converted.

---

What follows is for command-line users and developers.

## Command line

### Install

```bash
git clone https://github.com/notoriouslab/doc-cleaner.git && cd doc-cleaner
pip install -r requirements.txt
```

### Common examples

```bash
# A whole folder to Markdown (plain extraction, no API key), written to ./output/
python cleaner.py --input ./documents/ --ai none

# A Simplified Chinese novel as a Traditional vertical e-book
python cleaner.py --input novel.txt --format vertical --zh s2twp

# Markdown and EPUB together
python cleaner.py --input report.docx --ai none --format both

# See what would be processed, without writing anything
python cleaner.py --input ./documents/ --dry-run --verbose

# AI cleanup in the cloud (Gemini; put GEMINI_API_KEY in .env first)
python cleaner.py --input statement.pdf --ai gemini

# AI cleanup with local Ollama (the document never leaves your machine)
python cleaner.py --input statement.pdf --ai ollama
```

### Options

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
  --no-images       Drop the cover and illustrations of an EPUB (kept by default)
  --dry-run         Preview without writing
  --verbose         Debug logging
  --version         Version info
```

**Exit codes:** `0` success · `1` partial failure · `2` config error

### Correction dictionary for Chinese conversion

OpenCC sometimes gets a proper noun wrong (无面人 → 無麵人). Put the right form in a plain-text file and pass it with `--zh-dict`:

```
# Lord of the Mysteries
无面人	無面人
黑面草	黑面草
```

An entry applies only where the text segments into it, never inside a longer word that contains it, and wins over the built-in list and OpenCC's own dictionaries; the left column may also be the wrong Traditional result (`無麵人<Tab>無面人`). Simplified → Traditional also applies a built-in list, `output/s2t_fixes.txt` (about 200 entries from upstream OpenCC fixes, issues and reader reports, each checked against two full-length novels).

### Optional components

Table extraction is built in and needs nothing extra. These are only for specific cases:

```bash
pip install opendataloader-pdf   # layout reconstruction for long-form PDFs (needs Java 11+)
pip install pdf2image            # scanned PDFs sent to AI as images (also needs poppler: brew install poppler)
pip install pikepdf              # encrypted PDFs
pip install python-pptx ezdxf    # PPTX, DXF
```

## AI cleanup (optional)

The default `--ai none` only extracts text. When you want AI to rework the layout or read a scanned file, pick a cloud or a local model:

| Option | Effect |
|--------|--------|
| `--ai none` | No API key, no network, local extraction only |
| `--ai ollama` | Local Ollama inference; the document stays offline |
| `--ai gemini` / `--ai groq` | Cloud inference, higher quality |

**The cheap way:** convert everything with `--ai none`, check the log for scanned files, and run AI on those alone.

### Configuration

```bash
cp config.example.json config.json
cp .env.example .env     # put GEMINI_API_KEY, GROQ_API_KEY, PDF_PASSWORD in .env
```

API keys belong in `.env` only, never in `config.json`; this is checked at startup.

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

### Prompts

Built in: `prompts/default.txt` (general) and `prompts/finance.txt` (statements and financial reports). To add your own, put a `.txt` in `prompts/` that asks the AI for this JSON:

```json
{
  "title": "Short title",
  "summary": "1-2 sentence summary",
  "refined_markdown": "Full cleaned Markdown",
  "tags": ["tag1", "tag2"]
}
```

### Choosing an Ollama model

Rebuilding tables is hard for small models. If you have the resources, the qwen3.5 family reads images natively:

| Model | Size | Vision | Table rebuild | Chinese | Recommendation |
|-------|------|--------|---------------|---------|----------------|
| `qwen3.5:27b` | 17 GB | ✓ | Good | Excellent | Best results |
| `qwen3.5:9b` | 6.6 GB | ✓ | Fair | Good | **Default**, best balance |
| `qwen3.5:4b` | 3.4 GB | ✓ | Poor | Fair | Light, tables struggle |
| `qwen3:30b` | 19 GB | — | Good | Excellent | Fast MoE, no vision |

On an 8 GB machine, use `--ai gemini` or `--ai none`.

### Boilerplate removal

Statements often carry fixed risk disclosures and legal notices. Remove them with regular expressions in `config.json`:

| Setting | Behavior | For |
|---------|----------|-----|
| `ad_truncation_patterns` | Cut everything after the first match | Legal notices at the end |
| `ad_strip_patterns` | Remove only the matching paragraph | Marketing text in the middle |

A truncation that would remove more than 70% of the content is skipped with a warning; every pattern is validated at startup.

## How it works

### PDF routing

doc-cleaner first checks whether a PDF has tables, then picks a method by content:

| Case | Signal | Handling |
|------|--------|----------|
| **Has tables** | `find_tables()` finds a table | Built-in table extraction, Markdown tables out |
| **Text-based** (no tables) | char density ≥8, garbled <5%, short lines ≤70% | opendataloader-pdf layout reconstruction, or direct extraction |
| **Fragmented** (no tables) | short lines >70% | opendataloader-pdf reconstruction, or AI vision plus text |
| **Scanned** | char density <8 | Rendered to images for AI |

PDFs with tables never go to opendataloader-pdf: in testing it collapsed the multi-column layout of statements into a single cell. The built-in extraction merges a table that runs across pages, doesn't repeat merged-cell values, and rebuilds the columns of tables ruled only around the header.

### Safety

- **Atomic writes**: a temporary file then `os.replace()`, so no half-written output
- **No overwrites**: an existing output of the same name gets `_1`, `_2` instead
- **Secrets kept apart**: API keys live only in `.env`, checked at startup
- **Memory guard**: PDF vision mode reads at most 15 pages by default (adjustable)
- **AI fallback**: a malformed AI response falls back to the raw text

See [SECURITY.md](SECURITY.md) for the security policy.

## Integration

### AI agents

doc-cleaner is a standard CLI any agent framework can call through the shell; `SKILL.md` is included for [OpenClaw](https://openclaw.ai/). `--summary` prints a JSON summary:

```bash
python cleaner.py --input document.pdf --ai none --summary
```

```json
{"version":"1.9.0","total":1,"success":1,"failed":0,"files":[{"file":"document.pdf","output":"./output/document.md","status":"ok"}]}
```

### Other notoriouslab tools

```
gmail-statement-fetcher  →  downloads PDF statements from Gmail
          ↓
    doc-cleaner          →  PDF/DOCX/XLSX → structured Markdown
          ↓
   personal-cfo          →  monthly audit + retirement glide path (in development)
```

Each tool works on its own; chained together they automate personal finance end to end.

---

## Contributing

The easiest ways to help:

1. **Add boilerplate patterns**: your bank's truncation/removal rules in `config.example.json`
2. **Add a prompt template**: a new `.txt` in `prompts/`
3. **Report encoding problems**: attach an anonymized sample and the log

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=notoriouslab/doc-cleaner&type=Date)](https://star-history.com/#notoriouslab/doc-cleaner&Date)

## License

This project's code is licensed under **MIT**.

### Open-source libraries used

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
