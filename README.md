<div align="center">

# doc-cleaner

[![GitHub release](https://img.shields.io/github/v/release/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner/releases)
[![Downloads](https://img.shields.io/github/downloads/notoriouslab/doc-cleaner/total)](https://github.com/notoriouslab/doc-cleaner/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![Supported Formats](https://img.shields.io/badge/Formats-16-orange.svg)](#支援格式)
[![Last Commit](https://img.shields.io/github/last-commit/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner)

**把日常文件轉成乾淨的 Markdown 或電子書。PDF、Office、Apple Keynote／Numbers、EPUB 等 16 種格式，中文不亂碼、表格保留，全程在你的電腦上完成。**

[English README](README.en.md) · [下載頁](https://notoriouslab.github.io/doc-cleaner/)（一頁式說明，給不熟 GitHub 的使用者）

### 下載桌面 App（不需要 Python）

| 平台 | 下載 | 架構 |
|------|------|------|
| **macOS** | [Doc Cleaner-1.9.0.dmg](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.9.0/Doc.Cleaner-1.9.0.dmg) | Universal（Intel + Apple Silicon） |
| **Windows** | [Doc Cleaner-1.9.0.msi](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.9.0/Doc.Cleaner-1.9.0.msi) | x86_64（含 ARM Windows） |

<sub>macOS 版已通過 Apple 公證，下載後直接雙擊即可開啟。</sub>

<img src="docs/screenshots/app-main.png" width="720" alt="Doc Cleaner 主畫面：左邊是檔案清單，右邊是輸出格式、中文轉換、輸出位置與 EPUB 圖片設定">

<sub>左邊放檔案，右邊選設定，按「轉換」。截圖使用合成的示範文件</sub>

</div>

---

## 能做什麼

- 📄 **文件轉 Markdown**：Word、Excel、PowerPoint、PDF、Apple Keynote／Numbers、EPUB 等，轉成可以直接閱讀、搜尋、交給 AI 的純文字
- 📊 **表格保留**：Word、Excel、PDF 裡的表格轉成 Markdown 表格，數字不跑掉；對帳單、報表也適用
- 📖 **小說電子書**：txt／epub 小說轉成直排或橫排 EPUB，自動分卷分章、附目錄，上千章的長篇也能順利打開；直排版引號改「」、短英數字直立，適合電子紙閱讀器
- 🀄 **簡繁轉換**：任何輸出都能簡轉繁（可選台灣用語）或繁轉簡；文件本來就是目標字體時自動跳過，不會誤改用語
- 🈶 **中文不亂碼**：Big5、GBK、UTF-16 等編碼自動辨識
- 🔒 **隱私**：預設純文字抽取，不需要 API key、不連網；需要 AI 整理時也可以用本機的 Ollama

<img src="docs/screenshots/epub-books.png" height="320" alt="轉出的 EPUB 放進 Apple 圖書，原書的封面成為書封"> <img src="docs/screenshots/epub-vertical.png" height="320" alt="直排 EPUB 在 Apple 圖書中的一頁：文字由右至左直排，內文插圖保留，短英數字直立">

<sub>轉出的 EPUB 放進 Apple 圖書：原書封面就是書封（左）；直排版保留內文插圖，短英數字直立（右）。書為作者自己的報告</sub>

<img src="docs/screenshots/x4-cover.png" width="240" alt="同一本直排 EPUB 在 Xteink X4 電子紙閱讀器上的封面"> <img src="docs/screenshots/x4-figure.png" width="240" alt="同一本直排 EPUB 在 Xteink X4 上的內文插圖頁">

<sub>同一本書在 Xteink X4 電子紙閱讀器（480×800）上的實機截圖：封面與內文插圖</sub>

## 怎麼用

1. 開啟 App，把檔案或整個資料夾拖進左邊的清單（或按「選擇檔案」）
2. 在右邊選輸出格式（Markdown、EPUB、兩者，或直排小說）、中文轉換、輸出位置（原檔旁邊、桌面，或自選資料夾）；EPUB 的封面與插圖預設保留，不要的話關掉開關
3. 按「轉換」，每個檔案的結果直接顯示在清單上，完成的可以在 App 裡預覽

設定會記住，下次開啟沿用。

## 支援格式

| 格式 | 說明 |
|------|------|
| PDF | 文字型 PDF，表格轉成 Markdown 表格；掃描版需搭配 AI（見[命令列](#命令列)） |
| Word（DOCX／DOC） | 含表格 |
| Excel（XLSX／XLS）、CSV | 每個工作表分節 |
| PowerPoint（PPTX／PPT） | 每張投影片分節，含備忘錄 |
| Apple Keynote／Numbers／Pages | Pages 新版檔案需先在 Pages 匯出 PDF |
| EPUB | 依章節分節，含書名與作者；封面與插圖一併保留（Markdown 另存 `<檔名>_images/` 資料夾） |
| TXT／Markdown | 自動辨識編碼 |
| DXF | AutoCAD 工程圖的文字標註與尺寸 |
| JSONL | Claude Code 對話記錄 |

DOC、PPT 在 macOS 用系統內建工具轉換；Windows 需要安裝 LibreOffice。受 DRM 保護的電子書無法轉換。

---

以下是給命令列與開發者的說明。

## 命令列

### 安裝

```bash
git clone https://github.com/notoriouslab/doc-cleaner.git && cd doc-cleaner
pip install -r requirements.txt
```

### 常用範例

```bash
# 整個資料夾轉 Markdown（純文字抽取，不用 API key），輸出到 ./output/
python cleaner.py --input ./documents/ --ai none

# 簡體小說轉繁體直排電子書
python cleaner.py --input 小說.txt --format vertical --zh s2twp

# 同時輸出 Markdown 與 EPUB
python cleaner.py --input report.docx --ai none --format both

# 先看會處理哪些檔案，不寫入
python cleaner.py --input ./documents/ --dry-run --verbose

# 用 AI 整理（雲端 Gemini，需先在 .env 填 GEMINI_API_KEY）
python cleaner.py --input statement.pdf --ai gemini

# 用本機 Ollama 整理（文件不離開電腦）
python cleaner.py --input statement.pdf --ai ollama
```

### 選項

```
python cleaner.py [選項]

  --input, -i       要處理的檔案或目錄（必填，不遞迴）
  --output-dir, -o  輸出目錄（預設：./output）
  --config          設定檔路徑（預設：<程式目錄>/config.json）
  --ai              gemini | groq | ollama | none（預設：config 或 gemini）
  --password        PDF 解密密碼（優先於 .env 和 config）
  --summary         輸出 JSON 摘要到 stdout（供腳本/Agent 解析）
  --format, -f      輸出格式：md (預設) | epub (依章節分檔、附目錄) | both (同時產出 Markdown 與 EPUB)
                    | vertical (直排小說 EPUB，輸出 <檔名>_直排.epub，不經 AI)
  --zh MODE         中文轉換（需 opencc），所有格式皆可用：s2t 簡體轉繁體（只換字形）
                    | s2twp 簡體轉繁體並改用台灣用語（软件→軟體）| t2s 繁體轉簡體
  --zh-dict FILE    搭配 --zh：自訂校正詞典，每行「原詞<Tab>正確寫法」（或逗號分隔），# 開頭為註解
  --no-images       EPUB 不保留封面與插圖（預設保留）
  --dry-run         預覽不寫入
  --verbose         除錯日誌
  --version         版本資訊
```

**Exit code：** `0` 全部成功 · `1` 部分失敗 · `2` 設定錯誤

### 簡繁轉換的校正詞典

opencc 偶爾會把專有名詞轉錯（例如「无面人」→「無麵人」）。把正確寫法寫進純文字檔，用 `--zh-dict` 指定：

```
# 诡秘之主
无面人	無面人
黑面草	黑面草
```

詞條只在斷詞斷到它的地方生效，不會誤傷包含它的較長詞，並優先於內建校正表與 opencc 詞庫；左欄也可以直接寫錯誤的繁體結果（`無麵人<Tab>無面人`）。簡轉繁另會自動套用內建校正表 `output/s2t_fixes.txt`（約 200 條，取自 OpenCC 上游修正、issue 與網友回報，皆以兩部長篇小說驗證過）。

### 選裝元件

表格抽取是內建的，不需要選裝。以下只在特定情況需要：

```bash
pip install opendataloader-pdf   # 長文 PDF 的排版重建（需要 Java 11+）
pip install pdf2image            # 掃描版 PDF 交給 AI 看圖（另需 poppler：brew install poppler）
pip install pikepdf              # 加密 PDF
pip install python-pptx ezdxf    # PPTX、DXF
```

## AI 整理（選用）

預設的 `--ai none` 只做文字抽取。需要 AI 重寫排版、修掃描檔時，可以選雲端或本機模型：

| 選項 | 效果 |
|------|------|
| `--ai none` | 不用 API key、不連網，本機純抽取 |
| `--ai ollama` | 本機 Ollama 推理，文件不上網 |
| `--ai gemini` / `--ai groq` | 雲端推理，品質較高 |

**省錢的做法：** 先全部用 `--ai none` 轉，看 log 裡哪些是掃描檔，只對那些跑 AI。

### 設定

```bash
cp config.example.json config.json
cp .env.example .env     # 在 .env 填 GEMINI_API_KEY、GROQ_API_KEY、PDF_PASSWORD
```

API key 只能放 `.env`，不可以放 `config.json`，啟動時會檢查。

```jsonc
{
  "ai": {
    "backend": "gemini",                      // 預設後端
    "prompt_template": "prompts/default.txt", // 提示詞路徑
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

### 提示詞

內建 `prompts/default.txt`（通用）與 `prompts/finance.txt`（對帳單、財務報表）。要自訂，在 `prompts/` 新增 `.txt`，並要求 AI 輸出這個 JSON：

```json
{
  "title": "簡短標題",
  "summary": "1-2 句摘要",
  "refined_markdown": "完整清洗後 Markdown",
  "tags": ["標籤1", "標籤2"]
}
```

### Ollama 模型選擇

表格重建對小模型很吃力。資源夠可以用 qwen3.5 系列（原生支援看圖）：

| 模型 | 大小 | 看圖 | 表格重建 | 中文 | 建議 |
|------|------|------|---------|------|------|
| `qwen3.5:27b` | 17 GB | ✓ | 好 | 優 | 效果最佳 |
| `qwen3.5:9b` | 6.6 GB | ✓ | 可 | 好 | **預設**，最平衡 |
| `qwen3.5:4b` | 3.4 GB | ✓ | 差 | 可 | 輕量，表格勉強 |
| `qwen3:30b` | 19 GB | — | 好 | 優 | MoE 速度快，不能看圖 |

8GB 記憶體的電腦建議用 `--ai gemini` 或 `--ai none`。

### 廣告清洗

對帳單常夾著投資風險告知、法律聲明等固定內容，可在 `config.json` 用正則清掉：

| 設定 | 行為 | 適用 |
|------|------|------|
| `ad_truncation_patterns` | 第一次匹配之後全部截掉 | 文件尾端的法律聲明 |
| `ad_strip_patterns` | 只移除匹配的段落 | 夾在中間的行銷文字 |

截斷會移除超過 70% 內容時自動跳過並警告；所有正則在啟動時驗證。

## 運作方式

### PDF 分流

doc-cleaner 先掃 PDF 有沒有表格，再依內容決定做法：

| 判斷 | 特徵 | 處理 |
|------|------|------|
| **含表格** | `find_tables()` 掃到表格 | 內建表格抽取，輸出 Markdown 表格 |
| **文字型**（無表格） | 字元密度 ≥8、亂碼 <5%、短行 ≤70% | opendataloader-pdf 排版重建，或直接抽取 |
| **格式破碎**（無表格） | 短行 >70% | opendataloader-pdf 排版重建，或 AI 看圖加文字 |
| **掃描圖片** | 字元密度 <8 | 轉成圖片交給 AI |

有表格的 PDF 不交給 opendataloader-pdf：實測它會把對帳單的多欄版面壓成同一格。內建表格抽取會合併跨頁的同一張表、合併儲存格不重複填值，只有表頭有框線的表格也會重建欄位。

### 安全機制

- **原子寫入**：先寫暫存檔再 `os.replace()`，不會留下寫一半的輸出
- **不覆蓋**：同名輸出已存在時自動加 `_1`、`_2`
- **機密隔離**：API key 只在 `.env`，啟動時檢查
- **記憶體保護**：PDF 看圖模式預設最多 15 頁（可調）
- **AI 失敗降級**：AI 回傳格式錯誤時改輸出原始文字

安全政策詳見 [SECURITY.md](SECURITY.md)。

## 整合

### AI Agent

doc-cleaner 是標準命令列工具，任何 Agent 框架都能用 shell 呼叫；附 `SKILL.md` 供 [OpenClaw](https://openclaw.ai/) 使用。`--summary` 會輸出 JSON 摘要：

```bash
python cleaner.py --input document.pdf --ai none --summary
```

```json
{"version":"1.9.0","total":1,"success":1,"failed":0,"files":[{"file":"document.pdf","output":"./output/document.md","status":"ok"}]}
```

### notoriouslab 其他工具

```
gmail-statement-fetcher  →  從 Gmail 自動下載 PDF 對帳單
          ↓
    doc-cleaner          →  PDF/DOCX/XLSX → 結構化 Markdown
          ↓
   personal-cfo          →  月度審計 + 退休滑翔路徑（開發中）
```

各工具可以單獨使用，串起來就是個人財務的自動化流程。

---

## 貢獻

最簡單的貢獻方式：

1. **新增廣告正則**：把你銀行的截斷／移除規則加進 `config.example.json`
2. **新增提示詞範本**：在 `prompts/` 建立新的 `.txt`
3. **回報編碼問題**：附上去識別化的樣本和 log

詳見 [CONTRIBUTING.md](CONTRIBUTING.md)。

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=notoriouslab/doc-cleaner&type=Date)](https://star-history.com/#notoriouslab/doc-cleaner&Date)

## 授權

本專案程式碼採 **MIT** 授權。

### 使用的開源套件

| 套件 | 用途 | 授權 |
|------|------|------|
| PyMuPDF | PDF 解析、表格偵測 | **AGPL-3.0／商業雙授權** |
| python-docx | DOCX | MIT |
| pandas · openpyxl · xlrd | XLSX／XLS／CSV | BSD／MIT |
| python-pptx | PPTX | MIT |
| ezdxf | DXF | MIT |
| numbers-parser | Apple Numbers | MIT |
| keynote-parser | Apple Keynote | MIT |
| lxml | EPUB／XML 解析 | BSD |
| Pillow | 影像處理 | HPND |
| pywebview | 桌面 GUI | BSD |
| tabulate | Markdown 表格輸出 | MIT |
| opencc | 簡繁轉換 | Apache-2.0 |

> PyMuPDF 採 AGPL-3.0／商業雙授權；本專案原始碼公開於 GitHub，分發時符合 AGPL 的原始碼公開要求。
