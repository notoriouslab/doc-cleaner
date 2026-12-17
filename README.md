<div align="center">

# doc-cleaner

[![GitHub release](https://img.shields.io/github/v/release/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner/releases)
[![Downloads](https://img.shields.io/github/downloads/notoriouslab/doc-cleaner/total)](https://github.com/notoriouslab/doc-cleaner/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![Supported Formats](https://img.shields.io/badge/Formats-16-orange.svg)](#支援格式完整表)
[![Last Commit](https://img.shields.io/github/last-commit/notoriouslab/doc-cleaner)](https://github.com/notoriouslab/doc-cleaner)

**日常文件轉 Markdown —— 涵蓋 PDF、Office、Apple Keynote／Numbers、EPUB 電子書等 16 種格式。中文友好、表格保留、隱私優先、全程本地。**

屬於 [notoriouslab](https://github.com/notoriouslab) 開源工具組的一員 · 需要 Python 3.9+

[English README](README.en.md) · [下載頁](https://notoriouslab.github.io/doc-cleaner/)（一頁式說明與下載，給不熟 GitHub 的使用者）

### 下載桌面 App（無需 Python）

| 平台 | 下載 | 架構 |
|------|------|------|
| **macOS** | [Doc Cleaner-1.8.0.dmg](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.8.0/Doc.Cleaner-1.8.0.dmg) | Universal（Intel + Apple Silicon） |
| **Windows** | [Doc Cleaner-1.8.0.msi](https://github.com/notoriouslab/doc-cleaner/releases/download/v1.8.0/Doc.Cleaner-1.8.0.msi) | x86_64（含 ARM Windows） |

> macOS 版已使用 Apple Developer ID 憑證簽章並通過 Apple 公證，下載後直接雙擊開啟即可，不需要右鍵開啟或調整安全性設定
>
> （v1.7.0 及更早的版本未經公證，首次開啟會顯示安全性警告）

<img src="docs/screenshots/app-main.png" width="560" alt="Doc Cleaner 主畫面：拖放區、輸出位置與輸出格式選項">

<sub>拖進檔案或整個資料夾，選輸出位置與格式，按「轉換」。截圖使用合成的示範文件</sub>

</div>

---

## 核心定位

doc-cleaner 專注**日常文件抽取**——把你每天遇到的文件轉成乾淨、可讀的 Markdown：PDF、Word、Excel、PowerPoint、**Apple Keynote／Numbers**、**EPUB 電子書**，中文無損、表格完整、全程本地不上雲。

能同時做到**中文友好 + 表格保留**，又涵蓋 **Apple Keynote／Numbers 與 EPUB** 的免費工具並不多——這個組合正是 doc-cleaner 的強項。

**典型使用：**
- 🖥️ **桌面 App** — 拖放文件或整個資料夾、自選輸出位置、轉後可即時預覽；零設定，macOS/Windows 雙擊即用（非技術用戶首選）
- 📊 **金融對帳單** — Big5/CP950 自動偵測，交易清單與數字完整無損
- 🎬 **簡報／電子書** — Keynote 投影片、EPUB 章節，依閱讀順序抽成 Markdown
- 📖 **小說電子書** — txt／epub 小說轉成直排或橫排 EPUB：自動分卷分章、兩層目錄，上千章的長篇也能順利打開；直排版引號改「」、英數字直立，適合電子紙閱讀器；不經 AI，原文不改寫
- 🀄 **簡繁轉換** — 任何輸出格式都能簡轉繁（可選台灣用語）或繁轉簡；文件本來就是目標字體時自動跳過，不會誤改用語
- 📄 **多格式批處理** — 16 種格式混合輸入，統一輸出 Markdown（CLI）
- 🔒 **隱私優先** — `--ai none` 純文字或 Ollama 本地推理，文件不上雲端
- 🤖 **AI Agent 整合** — OpenClaw 等框架可直接 shell 呼叫，附帶 `SKILL.md` 支援

### 三大特色

| 特色 | 做法 |
|------|------|
| **日常格式最完整** | PDF、Office、Apple Keynote／Numbers、EPUB、DXF… 16 種格式，一個工具搞定 |
| **中文 + 表格無損** | Big5/CP950/UTF-16 自動偵測；DOCX/XLSX/PDF 表格 → Markdown pipe table，數字完整 |
| **隱私 & 無 AI 模式** | `--ai none` 純文字提取（零 API key、零雲端）；或用 Ollama 本地推理 |

---

## 快速開始

### 選項 A：桌面 App（非技術用戶）

下載 DMG（macOS）或 MSI（Windows），安裝後拖放文件即用，不需要 Python。
詳見上方「下載桌面 App」表格。

### 選項 B：CLI（技術用戶，三步）

```bash
# 1. Clone
git clone https://github.com/notoriouslab/doc-cleaner.git && cd doc-cleaner

# 2. 安裝
pip install -r requirements.txt

# 3. 執行
python cleaner.py --input ./documents/ --ai none
```

**輸出：** `./output/` 下每個檔案對應的 `.md` 檔案

### 常見使用場景

**場景 1：純文字提取（無 API key）**
```bash
# 最簡單的方式，零成本
python cleaner.py --input statement.pdf --ai none
```

**場景 2：用 Gemini 提高品質（雲端推薦）**
```bash
cp .env.example .env
# 編輯 .env，填入 GEMINI_API_KEY
python cleaner.py --input statement.pdf --ai gemini
```

**場景 3：本地 Ollama（隱私優先）**
```bash
# 需先安裝並啟動 Ollama（見下方 Ollama 選型）
python cleaner.py --input statement.pdf --ai ollama
```

**場景 4：預覽不寫入**
```bash
python cleaner.py --input ./documents/ --dry-run --verbose
```

**場景 5：簡體小說 → 繁體直排電子書**
```bash
python cleaner.py --input 小說.txt --format vertical --zh s2twp
```

### 進階安裝（選裝）

PDF 長文排版重建、PDF 解密、PPTX/DXF 支援等（表格提取為內建，不需選裝）：

```bash
# 高品質 PDF 排版重建（長文、報告；表格不需要它）
pip install opendataloader-pdf            # 需要 Java 11+

# PDF 視覺模式（掃描 PDF）
pip install pdf2image                     # 另需 poppler：brew install poppler

# PDF 解密
pip install pikepdf

# 額外格式（PPTX / DXF）
pip install python-pptx ezdxf
```

設定 API key（若使用雲端）：
```bash
cp config.example.json config.json
cp .env.example .env
# 編輯 .env 填入 GEMINI_API_KEY 或 GROQ_API_KEY
```

---

## 核心概念

### PDF 智慧分流

不是所有 PDF 都一樣。doc-cleaner 先掃有沒有表格，再依內容分類決定策略：

| 判斷 | 特徵 | 處理方式 |
|------|------|---------|
| **含表格** | 內建 `find_tables()` 掃到表格 | PyMuPDF 表格提取 → pipe table（**不走 ODL**） |
| **原生文字**（無表格） | 字元密度 ≥8，亂碼 <5%，短行 ≤70% | ODL 排版重建，或直接提取 |
| **格式破碎**（無表格） | 短行 >70% | ODL 排版重建 / AI 視覺 + 文字 |
| **掃描圖片** | 字元密度 <8 | PDF 轉圖 + AI 視覺處理 |

> 為什麼表格不交給 opendataloader-pdf：實測它會把對帳單的多欄版面壓成單一
> 儲存格（v1.7.0 修正）。所以有表格的 PDF 一律走內建表格路徑，ODL 只負責
> 長文的排版重建。

**推薦做法（最省錢）：**
```bash
# 步驟 1：全部用 --ai none 提取（快速、免費、隱私）
python cleaner.py --input ./documents/ --ai none --output-dir ./output/raw

# 步驟 2：檢查 log，只對「掃描圖片」的檔案跑 AI
python cleaner.py --input scanned.pdf --ai gemini
```

### 廣告清洗

台灣金融業對帳單常見投資風險告知、法律聲明等固定內容。兩種清洗機制：

| 機制 | 行為 | 場景 |
|------|------|------|
| **尾部截斷** | 第一次匹配後全部截掉 | 文件尾部的法律聲明 |
| **中間移除** | 單獨移除該段落 | 夾在中間的行銷廣告 |

在 `config.json` 設定：
```json
{
  "ad_truncation_patterns": ["謹慎理財.{0,20}信用至上"],
  "ad_strip_patterns": ["※運動賺回饋"]
}
```

安全機制：若截斷會移除 >70% 內容，程式自動跳過並警告。所有正則在啟動時驗證。

### 表格保留

表格在 doc-cleaner 是一等公民：

- **DOCX**：`python-docx` 直接提取 → Markdown pipe table
- **XLSX/CSV**：`pandas.to_markdown()` — 所有工作表
- **PDF**：內建 PyMuPDF `find_tables()` 輸出 pipe table（無需 AI、無需 Java）；
  跨頁同表自動合併、合併儲存格不重複填值、只有表頭有框線的表格會重建欄位
- **AI 提示詞**：明確指示保留現有表格原樣

<img src="docs/screenshots/app-preview.png" width="520" alt="轉後預覽：PDF 帳單的表格轉成 Markdown 後仍是完整表格">

轉後預覽（桌面 App）：PDF 帳單裡的消費明細表，轉成 Markdown 之後照樣是表格。
上圖為合成的示範帳單，商店名稱與金額皆為虛構。

### 隱私和安全

| 選項 | 效果 |
|------|------|
| `--ai none` | 零 API key、零雲端，本機純提取 |
| `--ai ollama` | 本地 Ollama 推理，文件不上網 |
| `--ai gemini` / `--ai groq` | 雲端推理，更高品質 |

其他安全機制：
- **原子寫入** — 臨時檔 + `os.replace()`，無半殘輸出
- **機密隔離** — API key 只在 `.env`，啟動時自動檢查
- **OOM 防護** — PDF 視覺模式預設最多 15 頁（可調整）
- **JSON 降級** — AI 回傳失效時自動降級為 raw text

---

## 進階參考

### 命令列選項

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
  --dry-run         預覽不寫入
  --verbose         除錯日誌
  --version         版本資訊
```

**中文轉換：** 內容已經是目標字體時（例如選了簡轉繁但文件本來就是繁體）會跳過不轉，避免「台灣用語」把原文的「文件」改成「檔案」。

**校正詞典：** opencc 偶爾會把專有名詞轉錯（例如「无面人」→「無麵人」）。把正確寫法寫進一個純文字檔，用 `--zh-dict` 指定即可。詞典會加進 opencc 的斷詞與轉換，詞條只在斷詞斷到它的地方生效（不會誤傷包含它的較長詞），並優先於內建校正表與 opencc 詞庫；左欄也可以直接寫錯誤的繁體結果（`無麵人<Tab>無面人`）。另有內建校正表 `output/s2t_fixes.txt`（約 200 條，取自 OpenCC 上游 1.4.1 之後的修正、OpenCC issue 與網友回報，皆以兩部長篇小說驗證過不會改錯），簡轉繁時自動套用。

```
# 诡秘之主
无面人	無面人
黑面草	黑面草
```

**Exit code：** `0` = 全部成功 · `1` = 部分失敗 · `2` = 設定錯誤

### 設定檔 (config.json)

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

**機密管理：** API key 只在 `.env`，**不可**放 `config.json`。啟動時自動驗證。

```bash
# .env 範例
GEMINI_API_KEY=...
GROQ_API_KEY=...
PDF_PASSWORD=...
```

### 自訂 AI 提示詞

doc-cleaner 內建 2 個提示詞範本：

| 檔案 | 用途 |
|------|------|
| `prompts/default.txt` | 通用文件清洗 |
| `prompts/finance.txt` | 銀行對帳單、財務報表 |

**自訂：** 在 `prompts/` 新增 `.txt` 檔，AI 輸出必須是 JSON：

```json
{
  "title": "簡短標題",
  "summary": "1-2 句摘要",
  "refined_markdown": "完整清洗後 Markdown",
  "tags": ["標籤1", "標籤2"]
}
```

### Ollama 選型

表格重建是高難度，小模型力不從心。資源夠可試試 qwen3.5 系列（原生視覺）：

| 模型 | 大小 | 視覺 | 表格重建 | 中文 | 建議 |
|------|------|------|---------|------|------|
| `qwen3.5:27b` | 17 GB | ✓ | 好 | 優 | 效果最佳 |
| `qwen3.5:9b` | 6.6 GB | ✓ | 可 | 好 | **預設**，平衡最佳 |
| `qwen3.5:4b` | 3.4 GB | ✓ | 差 | 可 | 輕量但表格勉強 |
| `qwen3:30b` | 19 GB | — | 好 | 優 | MoE 快速，無視覺 |

**建議：** `qwen3.5:9b` 可跑掃描 PDF；`qwen3:30b` 只用原生文字 PDF。8GB RAM 用戶建議用 `--ai gemini` 或 `--ai none`。

### 支援格式完整表

| 格式 | Parser | 表格 | 備註 |
|------|--------|------|------|
| **PDF（原生）** | PyMuPDF find_tables() / opendataloader-pdf | pipe table | find_tables 無需額外安裝；ODL 需 Java |
| **PDF（掃描）** | pdf2image → AI 視覺 | AI 重建 | 需 poppler（選裝） |
| **PDF（加密）** | pikepdf | pipe table | 選裝 |
| **DOCX** | python-docx | pipe table | 跨平台 |
| **XLSX / XLS** | pandas + xlrd | pipe table | 全工作表 |
| **CSV** | pandas | pipe table | 自動偵測編碼 |
| **PPTX** | python-pptx | pipe table | 投影片+備忘錄 |
| **PPT** | macOS textutil / LibreOffice | — | macOS 內建；Windows 需 LibreOffice |
| **DOC** | macOS textutil / LibreOffice | — | macOS 內建；Windows 需 LibreOffice |
| **DXF** | ezdxf | — | 工程圖文字、尺寸 |
| **TXT / MD** | stdlib | — | Big5/CP950/UTF-16 |
| **JSONL** | 內建 | — | Claude Code session transcript → Markdown |
| **NUMBERS** | numbers-parser | pipe table | Apple 試算表，每表格分節 |
| **KEY** | keynote-parser | — | Apple Keynote，每投影片分節（IWA 解析） |
| **PAGES** | QuickLook PDF | — | Apple Pages；新版需在 Pages 匯出 PDF 後再轉 |
| **EPUB** | 內建（lxml） | — | 電子書，依章節分節，含書名／作者 |

---

## 整合與生態

### AI Agent 框架

doc-cleaner 是標準 CLI，任何 AI agent 框架可透過 shell 呼叫。附帶 `SKILL.md` 供 [OpenClaw](https://openclaw.ai/) 使用。

```bash
# Agent 範例：處理 + JSON 摘要
python cleaner.py --input document.pdf --ai none --summary
```

`--summary` 輸出：
```json
{"version":"1.8.0","total":1,"success":1,"failed":0,"files":[{"file":"document.pdf","output":"./output/document.md","status":"ok"}]}
```

### notoriouslab 組合拳

```
gmail-statement-fetcher  →  Gmail 自動下載 PDF 對帳單
          ↓
    doc-cleaner          →  PDF/DOCX/XLSX → 結構化 Markdown
          ↓
   personal-cfo          →  月度審計 + 退休滑翔路徑（開發中）
```

各工具獨立可用，合併使用構成完整個人財務自動化流水線。

---

## 安全政策詳見 [SECURITY.md](SECURITY.md)

---

## 貢獻

最簡單的貢獻方式：

1. **新增廣告正則** — 加入你銀行的截斷/移除規則到 `config.example.json`
2. **新增提示詞範本** — 在 `prompts/` 建立新的 `.txt` 檔
3. **回報編碼問題** — 附上匿名化樣本和 log

詳見 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=notoriouslab/doc-cleaner&type=Date)](https://star-history.dera.page/#notoriouslab/doc-cleaner&type=Date)

---

## 授權

本專案程式碼採 **MIT** 授權。

### 引用的開源套件

doc-cleaner 建立在這些套件之上，誠實列出與其授權：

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
