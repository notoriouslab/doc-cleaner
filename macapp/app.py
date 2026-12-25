"""
doc-cleaner macOS GUI — pywebview desktop app.

Entry point: main()
Bridge:      Api class (exposed as pywebview.api in JS)
"""
import base64
import json
import locale
import logging
import os
import stat
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import webview

import cleaner
import core as _core
from macapp import mdpreview, settings, updates
from output import images as _images

logger = logging.getLogger(__name__)

GITHUB_URL = "https://github.com/notoriouslab/doc-cleaner"
RELEASES_URL = GITHUB_URL + "/releases/latest"

SUPPORTED_TYPES = (
    "支援格式 (*.pdf;*.docx;*.xlsx;*.xls;*.csv;*.txt;*.md;*.pptx;*.dxf;*.doc;*.ppt;*.jsonl;*.numbers;*.pages;*.key;*.epub)",
    "All files (*.*)",
)

_URL_WHITELIST = {GITHUB_URL, RELEASES_URL}

# Static, safe HTML shown in the preview overlay when a file can't be rendered.
_PREVIEW_ERROR_HTML = '<p class="meta">⚠️ 無法預覽此檔案 / Cannot preview this file</p>'


def _read_version():
    """Read version from pyproject.toml; return 'unknown' on any failure."""
    try:
        toml_path = Path(__file__).parent.parent / "pyproject.toml"
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        return data.get("tool", {}).get("briefcase", {}).get("version", "unknown")
    except Exception:
        return "unknown"


def _detect_lang():
    """Detect system locale; return 'zh' for zh-* or Chinese locales, else 'en'."""
    try:
        loc, _ = locale.getlocale()
        if loc:
            loc_lower = loc.lower()
            if loc_lower.startswith("zh") or "chinese" in loc_lower:
                return "zh"
    except Exception:
        pass
    return "en"


_HTML = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Doc Cleaner</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; overflow: hidden; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Helvetica Neue", sans-serif;
      background: #f5f5f7; color: #1d1d1f; font-size: 14px;
    }
    button {
      border: none; border-radius: 8px; cursor: pointer; font-size: 13px;
      padding: 7px 14px; font-family: inherit; transition: opacity .15s;
    }
    button:active { opacity: .7; }
    button:disabled { opacity: .4; cursor: default; }
    .btn-primary { background: #007aff; color: white; }
    .btn-secondary { background: #e5e5ea; color: #1d1d1f; }
    .btn-header {
      background: #e8e8ed; color: #007aff; font-size: 12px;
      padding: 5px 10px; border-radius: 6px;
    }
    .btn-header:hover { background: #dcdce1; }

    /* Two panes (D1): file list on the left, settings sidebar on the right */
    .app { display: flex; height: 100vh; }
    .pane {
      flex: 1; min-width: 0; display: flex; flex-direction: column;
      gap: 10px; padding: 18px;
    }
    .header-row { display: flex; align-items: center; justify-content: space-between; }
    h1 { font-size: 18px; font-weight: 600; }
    .header-actions { display: flex; gap: 6px; align-items: center; }
    .status-row {
      display: flex; gap: 12px; align-items: baseline; min-height: 18px;
      font-size: 12px; color: #636366;
    }
    .status-row span:empty { display: none; }
    #progress-label { font-weight: 500; }
    #notice { color: #b8860b; }
    .list-card {
      flex: 1; min-height: 0; display: flex; flex-direction: column;
      background: white; border-radius: 10px; padding: 6px 14px 12px;
      box-shadow: 0 1px 2px rgba(0,0,0,.08); border: 2px solid transparent;
      transition: border-color .2s, background .2s;
    }
    .pane.hover .list-card { border-color: #007aff; background: #f0f6ff; }
    .empty {
      flex: 1; display: flex; flex-direction: column; align-items: center;
      justify-content: center; gap: 8px; color: #8e8e93; text-align: center;
      border: 2px dashed #d1d1d6; border-radius: 8px; margin: 8px 0;
    }
    .empty .big { font-size: 17px; color: #636366; }
    .empty .hint { font-size: 12px; }
    #file-list { list-style: none; flex: 1; min-height: 0; overflow-y: auto; }
    #file-list li {
      display: flex; align-items: center; gap: 10px;
      padding: 8px 2px; border-bottom: 1px solid #f0f0f2; font-size: 13px;
    }
    #file-list li:last-child { border-bottom: none; }
    .ext {
      font-size: 10px; font-weight: 700; color: white; border-radius: 4px;
      padding: 2px 4px; min-width: 42px; text-align: center; flex-shrink: 0;
    }
    .ext-pdf { background: #e5534b; } .ext-doc { background: #2b6cd4; }
    .ext-epub { background: #3a9a5b; } .ext-sheet { background: #1f7a4d; }
    .ext-slide { background: #d9822b; } .ext-other { background: #8e8e93; }
    .file-info { flex: 1; min-width: 0; }
    .file-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .file-err { font-size: 11px; color: #ff3b30; margin-top: 2px; word-break: break-word; }
    .st { font-size: 12px; color: #8e8e93; flex-shrink: 0; }
    .st-ok { color: #2e9a4b; } .st-skipped { color: #b8860b; } .st-error { color: #ff3b30; }
    .btn-reveal {
      background: #eef3ff; color: #007aff; font-size: 11px;
      padding: 4px 8px; border-radius: 6px; flex-shrink: 0;
    }
    .btn-remove {
      background: none; color: #aeaeb2; font-size: 16px; line-height: 1;
      padding: 2px 6px; flex-shrink: 0;
    }
    .btn-remove:hover { color: #ff3b30; }
    .input-strip {
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
      padding-top: 10px; border-top: 1px solid #f0f0f2; font-size: 12px; color: #8e8e93;
    }

    .sidebar {
      width: 290px; flex-shrink: 0; background: white; border-left: 1px solid #e0e0e5;
      padding: 18px; display: flex; flex-direction: column; gap: 16px; overflow-y: auto;
    }
    .group { display: flex; flex-direction: column; gap: 6px; }
    .grp-title { font-size: 11px; font-weight: 700; color: #8e8e93; letter-spacing: .04em; }
    .seg {
      display: grid; grid-template-columns: 1fr 1fr; gap: 2px;
      background: #e8e8ed; border-radius: 8px; padding: 2px;
    }
    .seg label { position: relative; cursor: pointer; }
    .seg input { position: absolute; opacity: 0; pointer-events: none; }
    .seg span {
      display: block; text-align: center; font-size: 12px; padding: 6px 4px;
      border-radius: 6px; color: #333;
    }
    .seg input:checked + span { background: white; box-shadow: 0 1px 2px rgba(0,0,0,.15); font-weight: 600; }
    .seg input:focus-visible + span { outline: 2px solid #007aff; }
    .seg input:disabled + span { opacity: .5; cursor: default; }
    select {
      width: 100%; font-size: 13px; font-family: inherit; padding: 5px 6px;
      border: 1px solid #d1d1d6; border-radius: 6px; background: white;
    }
    #custom-dir-row { font-size: 11px; color: #636366; word-break: break-all; }
    .btn-link {
      background: none; color: #007aff; font-size: 11px; padding: 0;
      border-radius: 0; text-decoration: underline;
    }
    .toggle { display: flex; align-items: center; gap: 8px; font-size: 13px; cursor: pointer; }
    .toggle input { position: absolute; opacity: 0; pointer-events: none; }
    .sw {
      width: 32px; height: 20px; border-radius: 10px; background: #d1d1d6;
      position: relative; flex-shrink: 0; transition: background .15s;
    }
    .sw::after {
      content: ""; position: absolute; left: 2px; top: 2px; width: 16px; height: 16px;
      border-radius: 50%; background: white; transition: left .15s;
      box-shadow: 0 1px 2px rgba(0,0,0,.2);
    }
    .toggle input:checked + .sw { background: #34c759; }
    .toggle input:checked + .sw::after { left: 14px; }
    .toggle input:focus-visible + .sw { outline: 2px solid #007aff; }
    .toggle input:disabled + .sw { opacity: .5; }
    #keep-images-row.dim { opacity: .55; }
    #keep-images-row.dim .toggle { cursor: default; }
    #keep-images-row.dim { user-select: none; -webkit-user-select: none; pointer-events: none; }
    #keep-images-hint { font-size: 11px; color: #8e8e93; display: none; }
    #keep-images-row.dim #keep-images-hint { display: block; }
    .update-line { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .update-line .btn-link { flex-shrink: 0; }
    #update-status { font-size: 11px; color: #636366; }
    #btn-get-update { align-self: flex-start; font-weight: 600; }
    #update-bar {
      display: flex; align-items: center; gap: 8px; padding: 8px 12px;
      background: #eef3ff; border-radius: 10px; font-size: 12px;
    }
    #update-bar-text { flex: 1; min-width: 0; }
    #update-bar button { flex-shrink: 0; font-size: 12px; padding: 5px 12px; }
    .spacer { flex: 1; }
    .btn-convert {
      background: #34c759; color: white; font-size: 15px; font-weight: 600;
      padding: 11px; border-radius: 9px; width: 100%;
    }
    /* About overlay */
    #about-overlay {
      display: none; position: fixed; inset: 0;
      background: rgba(0,0,0,.45); z-index: 100;
      align-items: center; justify-content: center;
    }
    #about-overlay.visible { display: flex; }
    .about-panel {
      background: white; border-radius: 16px; padding: 28px 32px;
      min-width: 300px; box-shadow: 0 8px 32px rgba(0,0,0,.22);
    }
    .about-app-name { font-size: 20px; font-weight: 700; margin-bottom: 16px; }
    .about-row {
      display: flex; justify-content: space-between; gap: 16px;
      font-size: 14px; padding: 6px 0; border-bottom: 1px solid #f2f2f7;
    }
    .about-row:last-of-type { border: none; }
    .about-row-label { color: #636366; }
    .about-row-value { color: #1d1d1f; text-align: right; }
    .btn-about-link {
      background: none; color: #007aff; font-size: 13px; padding: 0;
      border-radius: 0; text-decoration: underline; cursor: pointer;
    }
    .about-close-row { margin-top: 20px; text-align: center; }
    /* Markdown preview overlay */
    #preview-overlay {
      display: none; position: fixed; inset: 0;
      background: rgba(0,0,0,.45); z-index: 110;
      align-items: center; justify-content: center;
    }
    #preview-overlay.visible { display: flex; }
    .preview-panel {
      background: white; border-radius: 14px; padding: 0;
      width: 88%; max-width: 760px; max-height: 82vh;
      display: flex; flex-direction: column;
      box-shadow: 0 8px 32px rgba(0,0,0,.22);
    }
    .preview-head {
      display: flex; justify-content: flex-end; padding: 10px 12px;
      border-bottom: 1px solid #f2f2f7; flex-shrink: 0;
    }
    .preview-body { padding: 18px 24px; overflow: auto; }
    .preview-body .meta { color: #636366; font-size: 13px; margin: 0 0 12px; }
    .preview-body h1, .preview-body h2, .preview-body h3,
    .preview-body h4, .preview-body h5, .preview-body h6 { margin: 14px 0 8px; line-height: 1.3; }
    .preview-body p, .preview-body li, .preview-body blockquote { font-size: 14px; line-height: 1.6; }
    .preview-body blockquote { border-left: 3px solid #d1d1d6; margin: 8px 0; padding: 2px 12px; color: #636366; }
    .preview-body code { background: #f2f2f7; border-radius: 4px; padding: 1px 5px; font-size: 13px; }
    .preview-body pre { background: #f2f2f7; border-radius: 8px; padding: 12px; overflow: auto; }
    .preview-body pre code { background: none; padding: 0; }
    .preview-body table { border-collapse: collapse; margin: 10px 0; font-size: 13px; }
    .preview-body th, .preview-body td { border: 1px solid #d1d1d6; padding: 5px 10px; text-align: left; }
    .preview-body th { background: #f2f2f7; }
    .preview-body img {
      max-width: 100%; max-height: 50vh; width: auto; height: auto;
      display: block; margin: 10px auto; border-radius: 4px;
    }
  </style>
</head>
<body>
  <div class="app">
    <main class="pane" id="drop-zone">
      <div class="header-row">
        <h1 data-i18n="title">文件清洗工具</h1>
        <div class="header-actions">
          <button class="btn-header" id="btn-github" data-i18n="github">GitHub</button>
          <button class="btn-header" id="btn-about">?</button>
          <button class="btn-header" id="btn-lang" style="display:none">EN</button>
        </div>
      </div>
      <div class="status-row">
        <span id="progress-label"></span>
        <span id="file-count"></span>
        <span id="notice" style="display:none"></span>
      </div>
      <!-- asks about automatic update checks, or announces a new version -->
      <div id="update-bar" style="display:none">
        <span id="update-bar-text" role="status"></span>
        <button class="btn-primary" id="btn-update-yes"></button>
        <button class="btn-secondary" id="btn-update-no"></button>
      </div>
      <div class="list-card">
        <div class="empty" id="empty-state">
          <p class="big" data-i18n="dropZoneText">📂 將文件拖放至此</p>
          <p class="hint" data-i18n="dropZoneHint">或按下方按鈕選擇檔案，也可以拖放整個資料夾</p>
        </div>
        <ul id="file-list"></ul>
        <div class="input-strip">
          <span id="drop-more" data-i18n="dropMore">拖放檔案或資料夾到這裡，或</span>
          <button class="btn-primary" id="btn-pick" data-i18n="pickFiles">選擇檔案</button>
          <button class="btn-secondary" id="btn-clear" style="display:none" data-i18n="clearFiles">清除選擇</button>
        </div>
      </div>
    </main>

    <aside class="sidebar">
      <div class="group">
        <span class="grp-title" data-i18n="formatLabel">輸出格式</span>
        <div class="seg">
          <label><input type="radio" name="format" value="md" checked><span data-i18n="formatMd">Markdown</span></label>
          <label><input type="radio" name="format" value="epub"><span data-i18n="formatEpub">EPUB</span></label>
          <label><input type="radio" name="format" value="both"><span data-i18n="formatBoth">兩者</span></label>
          <label><input type="radio" name="format" value="vertical"><span data-i18n="formatVertical">直排小說</span></label>
        </div>
      </div>
      <div class="group">
        <label class="grp-title" for="sel-zh" data-i18n="zhLabel">中文轉換</label>
        <select id="sel-zh">
          <option value="none" data-i18n="zhNone">不轉換</option>
          <option value="s2t" data-i18n="zhS2t">簡體轉繁體</option>
          <option value="s2twp" data-i18n="zhS2twp">簡體轉繁體（台灣用語）</option>
          <option value="t2s" data-i18n="zhT2s">繁體轉簡體</option>
        </select>
      </div>
      <div class="group">
        <label class="grp-title" for="sel-output" data-i18n="outputLabel">輸出位置</label>
        <select id="sel-output">
          <option value="sibling" data-i18n="outputSibling">同資料夾</option>
          <option value="desktop" data-i18n="outputDesktop">桌面</option>
          <option value="custom" data-i18n="outputCustom">選擇資料夾…</option>
        </select>
        <div id="custom-dir-row" style="display:none">
          <span id="custom-dir-path"></span>
          <button type="button" class="btn-link" id="btn-change-folder" data-i18n="changeFolder">變更…</button>
        </div>
      </div>
      <div class="group" id="keep-images-row">
        <span class="grp-title">EPUB</span>
        <label class="toggle">
          <input type="checkbox" id="opt-keep-images" checked><span class="sw"></span>
          <span data-i18n="keepImages">保留 EPUB 封面與插圖</span>
        </label>
        <span id="keep-images-hint" data-i18n="keepImagesHint">只影響 EPUB 檔</span>
      </div>
      <div class="group" id="update-row">
        <div class="update-line">
          <label class="toggle">
            <input type="checkbox" id="opt-auto-update"><span class="sw"></span>
            <span data-i18n="updAuto">自動檢查新版</span>
          </label>
          <button type="button" class="btn-link" id="btn-check-update" data-i18n="updCheckNow">立即檢查</button>
        </div>
        <span id="update-status" role="status" style="display:none"></span>
        <button type="button" class="btn-link" id="btn-get-update" style="display:none"></button>
      </div>
      <div class="spacer"></div>
      <button class="btn-convert" id="btn-convert" disabled>轉換</button>
    </aside>
  </div>

  <!-- About overlay (D4: in-page, no extra window) -->
  <div id="about-overlay">
    <div class="about-panel" id="about-panel">
      <div class="about-app-name">Doc Cleaner</div>
      <div class="about-desc" data-i18n="aboutDesc" style="color:#636366;font-size:13px;margin:-8px 0 16px;line-height:1.5">日常文件轉 Markdown · 中文友好 · 表格保留 · 16 種格式</div>
      <div class="about-row">
        <span class="about-row-label" data-i18n="aboutVersion">版本</span>
        <span class="about-row-value" id="about-ver">—</span>
      </div>
      <div class="about-row">
        <span class="about-row-label" data-i18n="aboutLicense">授權</span>
        <span class="about-row-value">MIT</span>
      </div>
      <div class="about-row">
        <span class="about-row-label" data-i18n="aboutAuthor">作者</span>
        <span class="about-row-value">notoriouslab</span>
      </div>
      <div class="about-row">
        <span class="about-row-label">GitHub</span>
        <button class="btn-about-link about-row-value" id="btn-about-github">github.com/notoriouslab/doc-cleaner</button>
      </div>
      <div class="about-close-row">
        <button class="btn-secondary" id="btn-about-close" data-i18n="aboutClose" style="padding:8px 24px">關閉</button>
      </div>
    </div>
  </div>

  <!-- Markdown preview overlay -->
  <div id="preview-overlay">
    <div class="preview-panel">
      <div class="preview-head">
        <button class="btn-secondary" id="btn-preview-close" data-i18n="aboutClose" style="padding:6px 18px">關閉</button>
      </div>
      <div class="preview-body" id="preview-body"></div>
    </div>
  </div>

  <script>
    // ── i18n string table (D2) ─────────────────────────────────────────────
    var STRINGS = {
      zh: {
        title:        '文件清洗工具',
        github:       'GitHub',
        dropZoneText: '📂 將文件拖放至此',
        dropZoneHint: '或按下方按鈕選擇檔案，也可以拖放整個資料夾',
        dropMore:     '拖放檔案或資料夾到這裡，或',
        pickFiles:    '選擇檔案',
        clearFiles:   '清除選擇',
        removeFile:   '移除',
        outputLabel:  '輸出位置',
        outputSibling:'同資料夾',
        outputDesktop:'桌面',
        outputCustom: '選擇資料夾…',
        changeFolder: '變更…',
        formatLabel:  '輸出格式',
        formatMd:     'Markdown',
        formatEpub:   'EPUB',
        formatBoth:   '兩者',
        formatVertical:'直排小說',
        zhLabel:      '中文轉換',
        zhNone:       '不轉換',
        zhS2t:        '簡體轉繁體',
        zhS2twp:      '簡體轉繁體（台灣用語）',
        zhT2s:        '繁體轉簡體',
        keepImages:   '保留 EPUB 封面與插圖',
        keepImagesHint:'只影響 EPUB 檔',
        updAuto:      '自動檢查新版',
        updCheckNow:  '立即檢查',
        updAsk:       '要自動檢查新版嗎？約每週一次，只向 GitHub 讀取版號，不會送出你的檔案。',
        updYes:       '好',
        updNo:        '不用',
        updDownload:  '前往下載',
        updLater:     '稍後',
        updNewer:     '有新版 {v}',
        updChecking:  '檢查中…',
        updFailed:    '查不到，請稍後再試',
        updPending:   '新版準備中，請稍後再試',
        updCurrent:   '已是最新版',
        convert:      '轉換',
        convertN:     '轉換 {n} 個檔案',
        revealInFinder:'在 Finder 顯示',
        preview:      '預覽',
        preparing:    '準備中…',
        done:         '完成',
        stQueued:     '等待中',
        stRunning:    '轉換中…',
        stOk:         '完成',
        stSkipped:    '略過',
        stError:      '失敗',
        stNotRun:     '未處理',
        aboutDesc:    '日常文件轉 Markdown · 中文友好 · 表格保留 · 16 種格式',
        aboutVersion: '版本',
        aboutLicense: '授權',
        aboutAuthor:  '作者',
        aboutClose:   '關閉'
      },
      en: {
        title:        'Doc Cleaner',
        github:       'GitHub',
        dropZoneText: '📂 Drop files here',
        dropZoneHint: 'or use the button below; folders work too',
        dropMore:     'Drop files or folders here, or',
        pickFiles:    'Choose Files',
        clearFiles:   'Clear',
        removeFile:   'Remove',
        outputLabel:  'Output',
        outputSibling:'Same folder',
        outputDesktop:'Desktop',
        outputCustom: 'Choose folder…',
        changeFolder: 'Change…',
        formatLabel:  'Format',
        formatMd:     'Markdown',
        formatEpub:   'EPUB',
        formatBoth:   'Both',
        formatVertical:'Vertical novel',
        zhLabel:      'Chinese',
        zhNone:       'No conversion',
        zhS2t:        'Simplified → Traditional',
        zhS2twp:      'Simplified → Traditional (Taiwan)',
        zhT2s:        'Traditional → Simplified',
        keepImages:   'Keep EPUB cover and illustrations',
        keepImagesHint:'Applies to EPUB files only',
        updAuto:      'Auto-check for updates',
        updCheckNow:  'Check now',
        updAsk:       'Check for new versions automatically? About once a week; it only reads the version number from GitHub and never sends your files.',
        updYes:       'Yes',
        updNo:        'No thanks',
        updDownload:  'Download',
        updLater:     'Later',
        updNewer:     'Version {v} available',
        updChecking:  'Checking…',
        updFailed:    "Couldn't check; try again later",
        updPending:   'A new version is being prepared',
        updCurrent:   "You're up to date",
        convert:      'Convert',
        convertN:     'Convert {n} file(s)',
        revealInFinder:'Show in Finder',
        preview:      'Preview',
        preparing:    'Preparing…',
        done:         'Done',
        stQueued:     'Waiting',
        stRunning:    'Converting…',
        stOk:         'Done',
        stSkipped:    'Skipped',
        stError:      'Failed',
        stNotRun:     'Not processed',
        aboutDesc:    'Everyday documents → Markdown · CJK-friendly · tables preserved · 16 formats',
        aboutVersion: 'Version',
        aboutLicense: 'License',
        aboutAuthor:  'Author',
        aboutClose:   'Close'
      }
    };

    var _lang = 'zh';
    var selectedPaths = [];
    var customDir = null;   // remembered custom output folder (D2)
    // Per-row state, parallel to selectedPaths (D2):
    // idle | queued | running | ok | skipped | error (+ result, or notRun)
    var rows = [];
    var batch = null;       // copy of selectedPaths sent to the converter
    var cursor = 0;         // index in batch of the result expected next
    var busy = false;
    var updateBar = null;   // null | 'ask' (automatic checks?) | 'new' (new version)
    // newer: known newer version; manual: state of the last "check now"
    // (null | checking | checked | failed | pending)
    var updateState = { newer: null, manual: null };

    // ── render / setLang (D2) ──────────────────────────────────────────────
    function setLang(code) {
      _lang = (STRINGS[code] ? code : 'en');
      document.querySelectorAll('[data-i18n]').forEach(function(el) {
        var key = el.getAttribute('data-i18n');
        var val = STRINGS[_lang][key];
        if (val !== undefined) el.textContent = val;
      });
      // Toggle button shows the OTHER language
      var toggle = document.getElementById('btn-lang');
      if (toggle) toggle.textContent = (_lang === 'zh' ? 'EN' : 'ZH');
      renderUpdate();
    }

    // ── update check ───────────────────────────────────────────────────────
    function renderUpdate() {
      var S = STRINGS[_lang];
      var newerText = updateState.newer ? S.updNewer.replace('{v}', updateState.newer) : '';
      var ask = updateBar === 'ask';
      document.getElementById('update-bar').style.display = updateBar ? '' : 'none';
      document.getElementById('update-bar-text').textContent = ask ? S.updAsk : newerText;
      document.getElementById('btn-update-yes').textContent = ask ? S.updYes : S.updDownload;
      document.getElementById('btn-update-no').textContent = ask ? S.updNo : S.updLater;

      var checking = updateState.manual === 'checking';
      var status = {
        checking: S.updChecking, failed: S.updFailed, pending: S.updPending, checked: S.updCurrent
      }[updateState.manual] || '';
      var showNewer = !checking && !!newerText;
      var st = document.getElementById('update-status');
      st.textContent = showNewer ? '' : status;
      st.style.display = st.textContent ? '' : 'none';
      var get = document.getElementById('btn-get-update');
      get.textContent = newerText;
      get.style.display = showNewer ? '' : 'none';
      document.getElementById('btn-check-update').disabled = checking;
    }

    // Python decides whether an automatic check may use the network. Only a
    // manual check touches updateState.manual, so the two can overlap.
    function runUpdateCheck(manual) {
      if (manual) { updateState.manual = 'checking'; renderUpdate(); }
      pywebview.api.check_update(manual).then(function(r) {
        updateState.newer = r.newer;
        if (manual) updateState.manual = r.status;
        if (r.notify) updateBar = 'new';
        renderUpdate();
      }).catch(function() {
        if (manual) { updateState.manual = 'failed'; renderUpdate(); }
      });
    }

    function setAutoUpdate(on) {
      document.getElementById('opt-auto-update').checked = on;
      if (updateBar === 'ask') updateBar = null;
      renderUpdate();
      pywebview.api.set_auto_update_check(on).then(function() {
        if (on) runUpdateCheck(false);
      });
    }

    // ── init — called from Python after page loads ──────────────────────────
    function init(langCode, showLangToggle) {
      setLang(langCode);
      renderFiles();
      if (showLangToggle) {
        document.getElementById('btn-lang').style.display = '';
      }
      // Pre-fetch app info for About overlay
      pywebview.api.get_app_info().then(function(info) {
        document.getElementById('about-ver').textContent = info.version;
      });
      // Restore saved preferences (D1/D2)
      pywebview.api.get_prefs().then(function(prefs) {
        if (!prefs) return;
        customDir = prefs.custom_output_dir || null;
        var mode = prefs.output_mode || 'sibling';
        document.getElementById('sel-output').value = mode;
        showCustomDir();

        var fmt = prefs.output_format || 'md';
        var fmtRadio = document.querySelector('input[name=format][value=' + fmt + ']');
        if (fmtRadio) fmtRadio.checked = true;
        var zhChoice = (prefs.zh_convert === 's2t' && prefs.tw_phrases === true) ? 's2twp' : (prefs.zh_convert || 'none');
        document.getElementById('sel-zh').value = zhChoice;
        document.getElementById('opt-keep-images').checked = prefs.keep_images !== false;
        document.getElementById('opt-auto-update').checked = prefs.auto_update_check === true;
        if (prefs.auto_update_check === null) updateBar = 'ask';
        renderUpdate();
        runUpdateCheck(false);
      });
    }

    // ── custom output folder (D2) ───────────────────────────────────────────
    function showCustomDir() {
      var el = document.getElementById('custom-dir-path');
      if (el) el.textContent = customDir || '';
      document.getElementById('custom-dir-row').style.display =
        (document.getElementById('sel-output').value === 'custom' && customDir) ? '' : 'none';
    }

    function chooseOutputFolder() {
      pywebview.api.pick_output_folder().then(function(dir) {
        if (dir) {
          customDir = dir;
          document.getElementById('sel-output').value = 'custom';
        } else if (!customDir) {
          // Cancelled with no prior folder → revert to sibling
          document.getElementById('sel-output').value = 'sibling';
          pywebview.api.set_output_mode('sibling');
        }
        showCustomDir();
      });
    }

    // notice area (cap notice + stale-folder fallback), localized by kind
    function onNotice(kind, n) {
      var msg = '';
      if (kind === 'cap') {
        msg = (_lang === 'zh') ? ('只載入前 ' + n + ' 個檔案') : ('Loaded first ' + n + ' files');
      } else if (kind === 'fallbackSibling') {
        msg = (_lang === 'zh')
          ? '輸出資料夾不存在，已改存到原始檔案所在資料夾'
          : 'Output folder missing; saved beside source files instead';
      }
      var el = document.getElementById('notice');
      el.textContent = msg;
      el.style.display = msg ? '' : 'none';
    }

    // ── file list (D2): one row per file, its result shown in place ────────
    var EXT_KIND = {
      pdf: 'pdf', docx: 'doc', doc: 'doc', pages: 'doc', txt: 'other', md: 'other',
      epub: 'epub', xlsx: 'sheet', xls: 'sheet', csv: 'sheet', numbers: 'sheet',
      pptx: 'slide', ppt: 'slide', key: 'slide'
    };

    function baseName(p) { return p.split(/[\\\\/]/).pop(); }

    function hasEpub() {
      return selectedPaths.some(function(p) { return /\\.epub$/i.test(p); });
    }

    // Any change to the list drops the previous batch's outcome.
    function resetRows() {
      rows = selectedPaths.map(function() { return { st: 'idle' }; });
      document.getElementById('progress-label').textContent = '';
    }

    function addPaths(paths) {
      paths.forEach(function(p) {
        if (selectedPaths.indexOf(p) === -1) selectedPaths.push(p);
      });
      resetRows();
      renderFiles();
    }

    function statusText(row) {
      var S = STRINGS[_lang];
      if (row.st === 'queued') return S.stQueued;
      if (row.st === 'running') return S.stRunning;
      if (row.st === 'ok') return '✓ ' + S.stOk;
      if (row.st === 'skipped') return '⚠ ' + S.stSkipped;
      if (row.st === 'error') return '✗ ' + (row.notRun ? S.stNotRun : S.stError);
      return '';
    }

    // Preview / reveal buttons for a finished row.
    function addResultActions(li, result) {
      var ok = result.status === 'ok';
      if (ok && result.preview) {
        // Only Markdown outputs are previewable — epub-only results carry
        // preview=null and get no preview button.
        var pv = document.createElement('button');
        pv.className = 'btn-reveal';
        pv.textContent = STRINGS[_lang].preview;
        pv.dataset.path = result.preview;
        pv.addEventListener('click', function() {
          openPreview(this.dataset.path);
        });
        li.appendChild(pv);
      }
      if (ok && result.output) {
        var btn = document.createElement('button');
        btn.className = 'btn-reveal';
        btn.textContent = STRINGS[_lang].revealInFinder;
        btn.dataset.path = result.output;
        btn.addEventListener('click', function() {
          pywebview.api.reveal_in_finder(this.dataset.path);
        });
        li.appendChild(btn);
      }
    }

    function renderFiles() {
      var list = document.getElementById('file-list');
      var n = selectedPaths.length;
      list.innerHTML = '';
      selectedPaths.forEach(function(p, i) {
        var row = rows[i] || { st: 'idle' };
        var li = document.createElement('li');
        var name = baseName(p);
        var ext = (name.indexOf('.') > 0) ? name.split('.').pop().toLowerCase() : '';
        var tag = document.createElement('span');
        tag.className = 'ext ext-' + (EXT_KIND[ext] || 'other');
        tag.textContent = (ext || '?').toUpperCase();
        li.appendChild(tag);

        var info = document.createElement('div');
        info.className = 'file-info';
        var fn = document.createElement('div');
        fn.className = 'file-name';
        fn.textContent = name;
        fn.title = p;
        info.appendChild(fn);
        if ((row.st === 'error' || row.st === 'skipped') && row.result && row.result.error) {
          var err = document.createElement('div');
          err.className = 'file-err';
          err.textContent = row.result.error;
          info.appendChild(err);
        }
        li.appendChild(info);

        if (row.st === 'idle') {
          var rm = document.createElement('button');
          rm.className = 'btn-remove';
          rm.textContent = '×';
          rm.title = STRINGS[_lang].removeFile;
          rm.disabled = busy;
          rm.addEventListener('click', function() {
            if (busy) return;
            selectedPaths.splice(i, 1);
            resetRows();
            renderFiles();
          });
          li.appendChild(rm);
        } else {
          var st = document.createElement('span');
          st.className = 'st st-' + row.st;
          st.textContent = statusText(row);
          li.appendChild(st);
          if (row.st === 'ok' && row.result) addResultActions(li, row.result);
        }
        list.appendChild(li);
      });

      document.getElementById('empty-state').style.display = n ? 'none' : '';
      list.style.display = n ? '' : 'none';
      document.getElementById('drop-more').style.display = n ? '' : 'none';
      document.getElementById('btn-clear').style.display = n ? '' : 'none';
      document.getElementById('file-count').textContent = n > 0
        ? (_lang === 'zh' ? '已選 ' + n + ' 個檔案' : n + ' file(s) selected')
        : '';
      var conv = document.getElementById('btn-convert');
      conv.textContent = n ? STRINGS[_lang].convertN.replace('{n}', n) : STRINGS[_lang].convert;
      conv.disabled = busy || n === 0;
      // D5: with no EPUB listed the picture switch is greyed out and locked
      document.getElementById('keep-images-row').classList.toggle('dim', !hasEpub());
      document.getElementById('opt-keep-images').disabled = busy || !hasEpub();
    }

    // While a batch runs, the list and every setting are locked (D2).
    function setBusy(b) {
      busy = b;
      document.getElementById('btn-pick').disabled = b;
      document.getElementById('btn-clear').disabled = b;
      document.getElementById('btn-change-folder').disabled = b;
      document.querySelectorAll('.sidebar input, .sidebar select').forEach(function(el) {
        el.disabled = b;
      });
      renderFiles();
    }

    document.getElementById('btn-pick').addEventListener('click', function() {
      pywebview.api.pick_files().then(function(paths) {
        if (paths && paths.length && !busy) addPaths(paths);
      });
    });

    document.getElementById('btn-clear').addEventListener('click', function() {
      if (busy) return;
      selectedPaths = [];
      resetRows();
      onNotice('');
      renderFiles();
    });

    // ── drag-and-drop ──────────────────────────────────────────────────────
    var dz = document.getElementById('drop-zone');
    dz.addEventListener('dragover',  function(e) { e.preventDefault(); dz.classList.add('hover'); });
    dz.addEventListener('dragleave', function()  { dz.classList.remove('hover'); });
    dz.addEventListener('drop', function(e) {
      e.preventDefault();
      dz.classList.remove('hover');
      document.getElementById('file-count').textContent = _lang === 'zh' ? '讀取中…' : 'Loading…';
      // Windows/WebView2 only: pywebview fills its drop-path store natively on
      // macOS (cocoa performDragOperation), but on EdgeChromium the paths are
      // captured only when JS posts 'FilesDropped' with the dropped File
      // objects (see pywebview js/api.js + edgechromium.on_script_notify).
      // Post it here so get_dropped_paths() below sees the paths (issue #6).
      // Same WebMessage channel as the api call → processed first, no race.
      if (window.chrome && window.chrome.webview &&
          typeof window.chrome.webview.postMessageWithAdditionalObjects === 'function' &&
          e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        try {
          window.chrome.webview.postMessageWithAdditionalObjects('FilesDropped', e.dataTransfer.files);
        } catch (err) { /* old WebView2 runtime — degrade to no-op, browse still works */ }
      }
      pywebview.api.get_dropped_paths().then(function(paths) {
        if (paths && paths.length) {
          onDropPaths(paths);
        } else {
          document.getElementById('file-count').textContent = '';
          renderFiles();
        }
      });
    });

    // ── settings (D3–D5) ─────────────────────────────────────────────────
    document.getElementById('sel-output').addEventListener('change', function() {
      var mode = this.value;
      showCustomDir();
      if (mode === 'custom' && !customDir) {
        chooseOutputFolder();
      } else {
        pywebview.api.set_output_mode(mode);
      }
    });

    document.querySelectorAll('input[name=format]').forEach(function(r) {
      r.addEventListener('change', function() {
        pywebview.api.set_output_format(this.value);
      });
    });

    document.getElementById('sel-zh').addEventListener('change', function() {
      pywebview.api.set_zh_choice(this.value);
    });

    document.getElementById('opt-keep-images').addEventListener('change', function() {
      pywebview.api.set_keep_images(this.checked);
    });

    document.getElementById('opt-auto-update').addEventListener('change', function() {
      setAutoUpdate(this.checked);
    });
    document.getElementById('btn-check-update').addEventListener('click', function() {
      runUpdateCheck(true);
    });
    document.getElementById('btn-get-update').addEventListener('click', function() {
      pywebview.api.open_releases();
    });
    document.getElementById('btn-update-yes').addEventListener('click', function() {
      if (updateBar === 'ask') { setAutoUpdate(true); return; }
      pywebview.api.open_releases();
      updateBar = null;
      renderUpdate();
    });
    document.getElementById('btn-update-no').addEventListener('click', function() {
      if (updateBar === 'ask') { setAutoUpdate(false); return; }
      updateBar = null;
      renderUpdate();
    });

    // "變更…" — re-open the folder picker to change an already-chosen folder.
    document.getElementById('btn-change-folder').addEventListener('click', function() {
      chooseOutputFolder();
    });

    // ── convert ────────────────────────────────────────────────────────────
    document.getElementById('btn-convert').addEventListener('click', function() {
      if (busy || !selectedPaths.length) return;
      var mode = document.getElementById('sel-output').value;
      var format = document.querySelector('input[name=format]:checked').value;
      batch = selectedPaths.slice();
      cursor = 0;
      rows = batch.map(function() { return { st: 'queued' }; });
      document.getElementById('progress-label').textContent = STRINGS[_lang].preparing;
      setBusy(true);
      pywebview.api.convert(batch, mode, (mode === 'custom') ? customDir : null, format);
    });

    // ── GitHub header button (D5) ──────────────────────────────────────────
    document.getElementById('btn-github').addEventListener('click', function() {
      pywebview.api.open_github();
    });

    // ── lang toggle (Manual language toggle) ──────────────────────────────
    document.getElementById('btn-lang').addEventListener('click', function() {
      var newLang = (_lang === 'zh' ? 'en' : 'zh');
      setLang(newLang);
      pywebview.api.set_lang(newLang);   // persist the manual choice
      renderFiles(); // refresh row and count text
    });

    // ── About overlay (D4) ────────────────────────────────────────────────
    document.getElementById('btn-about').addEventListener('click', function() {
      document.getElementById('about-overlay').classList.add('visible');
    });
    document.getElementById('btn-about-close').addEventListener('click', function() {
      document.getElementById('about-overlay').classList.remove('visible');
    });
    document.getElementById('about-overlay').addEventListener('click', function(e) {
      // Close when clicking the scrim (not the panel itself)
      if (e.target === this) this.classList.remove('visible');
    });
    document.getElementById('btn-about-github').addEventListener('click', function() {
      pywebview.api.open_github();
    });

    // ── Python-called callbacks ────────────────────────────────────────────
    // Results arrive in batch order, so they are matched to rows by position,
    // never by path (the converter reports resolved paths).
    function onProgress(current, total) {
      document.getElementById('progress-label').textContent = _lang === 'zh'
        ? '第 ' + current + '／共 ' + total + ' 個'
        : current + ' / ' + total;
      if (batch && current - 1 < batch.length) {
        cursor = current - 1;
        rows[cursor].st = 'running';
        renderFiles();
      }
    }

    function onResult(result) {
      if (!batch || cursor >= batch.length) return;  // stray result: never write a wrong row
      var st = result.status === 'ok' ? 'ok' : (result.status === 'skipped' ? 'skipped' : 'error');
      rows[cursor] = { st: st, result: result };
      cursor += 1;
      renderFiles();
    }

    // ── Markdown preview overlay ───────────────────────────────────────────
    function openPreview(path) {
      pywebview.api.preview_markdown(path).then(function(html) {
        // Trust boundary: `html` is the Python renderer's escaped, whitelisted
        // output (macapp/mdpreview.py). Intentionally NOT run through escHtml —
        // re-escaping would show the tags as text. Do not "fix" by wrapping.
        document.getElementById('preview-body').innerHTML = html;
        document.getElementById('preview-body').scrollTop = 0;
        document.getElementById('preview-overlay').classList.add('visible');
      });
    }
    document.getElementById('btn-preview-close').addEventListener('click', function() {
      document.getElementById('preview-overlay').classList.remove('visible');
    });
    document.getElementById('preview-overlay').addEventListener('click', function(e) {
      if (e.target === this) this.classList.remove('visible');  // scrim click closes
    });

    function onComplete() {
      document.getElementById('progress-label').textContent = STRINGS[_lang].done;
      // A batch that stopped early leaves rows it never reached.
      rows.forEach(function(row) {
        if (row.st === 'queued' || row.st === 'running') { row.st = 'error'; row.notRun = true; }
      });
      batch = null;
      setBusy(false);
    }

    function onDropPaths(paths) {
      if (busy) { renderFiles(); return; }  // no list changes mid-batch
      addPaths(paths);
    }

    function escHtml(s) {
      return String(s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;')
        .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }
  </script>
</body>
</html>"""


# Preview pictures: one picture at most this big, and all pictures of one
# preview together at most this much, before base64.
_PREVIEW_PICTURE_MAX = 10_000_000
_PREVIEW_PICTURES_TOTAL = 40_000_000


def _picture_loader(md_dir):
    """Return a loader for mdpreview.render: path -> data URI or None.

    Shows only a regular raster picture file (JPEG/PNG/GIF/WebP by its bytes)
    that sits inside the .md file's own folder, within the size caps. A web
    address or file: URL never resolves inside the folder, so it fails the
    same checks. Every error means "no picture", never a broken preview."""
    base = os.path.realpath(md_dir)
    loaded = [0]

    def load(path):
        try:
            if os.path.isabs(path):
                return None
            real = os.path.realpath(os.path.join(base, path))
            if os.path.commonpath([base, real]) != base:
                return None
            st = os.stat(real)
            if not stat.S_ISREG(st.st_mode) or st.st_size > _PREVIEW_PICTURE_MAX:
                return None
            if loaded[0] + st.st_size > _PREVIEW_PICTURES_TOTAL:
                return None
            with open(real, "rb") as fh:
                data = fh.read(_PREVIEW_PICTURE_MAX + 1)
            ext = _images.sniff_ext(data)
            if ext is None or len(data) > _PREVIEW_PICTURE_MAX:
                return None
            loaded[0] += len(data)
            return f"data:{_images.MEDIA_TYPES[ext]};base64,{base64.b64encode(data).decode('ascii')}"
        except (OSError, ValueError):
            return None

    return load


# The sidebar's four Chinese conversion choices, stored as (zh_convert, tw_phrases)
# so preferences written by earlier versions keep working.
_ZH_CHOICES = {
    "none": ("none", False),
    "s2t": ("s2t", False),
    "s2twp": ("s2t", True),
    "t2s": ("t2s", False),
}


def _zh_mode(choice, tw_phrases):
    """The process_file Chinese conversion mode for the app's two settings."""
    if choice == "s2t":
        return "s2twp" if tw_phrases is True else "s2t"
    if choice == "t2s":
        return "t2s"
    return None


class Api:
    """Python–JS bridge. Methods called from JS via pywebview.api.*"""

    _window = None  # assigned by main() after create_window()

    def __init__(self, app_info=None):
        self._batch_lock = threading.Lock()
        self._app_info = app_info or {"version": "unknown", "author": "notoriouslab", "license": "MIT", "url": GITHUB_URL}
        self._settings = settings.load()  # D1: never raises; defaults on missing/corrupt

    def get_app_info(self):
        """Return app metadata dict for the About overlay (D3)."""
        return self._app_info

    # ── preferences (D1/D2) ──────────────────────────────────────────────
    def get_prefs(self):
        """Return the persisted preferences for the front-end to restore on launch."""
        return {
            "output_mode": self._settings.get("output_mode", "sibling"),
            "custom_output_dir": self._settings.get("custom_output_dir"),
            "last_input_dir": self._settings.get("last_input_dir"),
            "output_format": self._settings.get("output_format", "md"),
            "zh_convert": self._settings.get("zh_convert", "none"),
            "tw_phrases": self._settings.get("tw_phrases", False),
            "keep_images": self._settings.get("keep_images", True),
            "auto_update_check": self._settings.get("auto_update_check"),
        }

    def set_output_mode(self, mode):
        """Persist the chosen output mode (sibling/desktop/custom)."""
        self._settings["output_mode"] = mode
        settings.save(self._settings)

    def set_output_format(self, format_val):
        """Persist the chosen output format (md/epub/both)."""
        self._settings["output_format"] = format_val
        settings.save(self._settings)

    def set_zh_choice(self, choice):
        """Persist the Chinese conversion choice: 'none', 's2t', 's2twp'
        (Simplified → Traditional with Taiwan wording) or 't2s'. Stored as the
        zh_convert + tw_phrases pair, in one save. Other values are ignored
        (bridge inputs are untrusted)."""
        if not isinstance(choice, str) or choice not in _ZH_CHOICES:
            return
        self._settings["zh_convert"], self._settings["tw_phrases"] = _ZH_CHOICES[choice]
        settings.save(self._settings)

    def set_keep_images(self, enabled):
        """Persist "keep the cover and illustrations of an EPUB".
        Non-bool values are ignored (bridge inputs are untrusted)."""
        if not isinstance(enabled, bool):
            return
        self._settings["keep_images"] = enabled
        settings.save(self._settings)

    def set_auto_update_check(self, enabled):
        """Persist whether the app may look for new versions by itself.
        Non-bool values are ignored (bridge inputs are untrusted)."""
        if not isinstance(enabled, bool):
            return
        self._settings["auto_update_check"] = enabled
        settings.save(self._settings)

    def check_update(self, manual=False):
        """Look for a new release, if allowed; pywebview runs this off the UI thread.

        The network is used only when the user asked for this check (manual is
        True), or turned automatic checks on and one is due. Returns
        {"status", "newer", "notify"}:
          status  skipped (no request), failed, pending (newer, but its
                  installer is not uploaded yet) or checked
          newer   the known version newer than this app, or None
          notify  True when the user should be told: once per version, and
                  not after a manual check, which shows its own answer"""
        manual = manual is True
        prefs = self._settings
        current = self._app_info["version"]
        notify = False

        if not manual and not (prefs.get("auto_update_check") is True
                               and updates.is_due(prefs.get("last_update_check"), time.time())):
            status = "skipped"
        else:
            found = updates.fetch_latest() if updates.parse_version(current) else None
            if found is None:
                status = "failed"
            elif updates.is_newer(found[0], current) and not found[1]:
                status = "pending"
            else:
                status = "checked"
                prefs["latest_version"] = found[0]
                prefs["last_update_check"] = int(time.time())
                if updates.is_newer(found[0], current):
                    notify = not manual and found[0] != prefs.get("notified_version")
                    prefs["notified_version"] = found[0]
                settings.save(prefs)

        latest = prefs.get("latest_version")
        newer = latest if updates.is_newer(latest, current) else None
        return {"status": status, "newer": newer, "notify": notify}

    def set_lang(self, code):
        """Persist the manual language choice. Invalid codes are ignored
        (bridge inputs are untrusted); None/auto-detect is not settable here —
        the toggle always picks an explicit language."""
        if code not in ("zh", "en"):
            return
        self._settings["lang"] = code
        settings.save(self._settings)

    def pick_output_folder(self):
        """Open a native folder dialog (seeded at the last custom folder).

        Returns the chosen absolute path (or "" if cancelled). On success,
        persists output_mode="custom" and the chosen folder."""
        seed = self._settings.get("custom_output_dir") or ""
        result = self._window.create_file_dialog(
            webview.FileDialog.FOLDER,
            directory=seed,
        )
        chosen = (list(result)[0] if result else "")
        if chosen:
            self._settings["output_mode"] = "custom"
            self._settings["custom_output_dir"] = chosen
            settings.save(self._settings)
        return chosen

    def _remember_input_dir(self, path):
        """Persist the directory of a picked/dropped source (D2). A dropped
        folder is itself the source directory; a file's directory is its parent."""
        try:
            directory = str(Path(path) if os.path.isdir(path) else Path(path).parent)
        except (TypeError, ValueError):
            return
        if directory and directory != self._settings.get("last_input_dir"):
            self._settings["last_input_dir"] = directory
            settings.save(self._settings)

    def open_url(self, url):
        """Open URL in system browser (D5). Silently rejects unlisted URLs."""
        if url not in _URL_WHITELIST:
            return
        if sys.platform == "darwin":
            subprocess.run(["/usr/bin/open", url], check=False)
        elif sys.platform == "win32":
            os.startfile(url)
        else:
            subprocess.run(["xdg-open", url], check=False)

    def open_github(self):
        """Open the project's GitHub page. Single source of truth for the URL
        (the front-end no longer hardcodes it), so it can't drift from the
        open_url allowlist."""
        self.open_url(GITHUB_URL)

    def open_releases(self):
        """Open the download page: always this fixed address, never one taken
        from the update check's response."""
        self.open_url(RELEASES_URL)

    def pick_files(self):
        """Open native file dialog (seeded at the last input dir, D2).
        Returns list of absolute path strings; remembers the source folder."""
        result = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=self._settings.get("last_input_dir") or "",
            allow_multiple=True,
            file_types=SUPPORTED_TYPES,
        )
        paths = list(result) if result else []
        if paths:
            self._remember_input_dir(paths[0])
        return paths

    def convert(self, paths, output_mode, custom_dir=None, output_format="md"):
        """Start batch conversion on a daemon background thread (non-blocking).
        If a batch is already running the call is silently ignored."""
        if not self._batch_lock.acquire(blocking=False):
            return
        threading.Thread(
            target=self._run_batch_guarded,
            args=(paths, output_mode, custom_dir, output_format),
            daemon=True,
        ).start()

    def _run_batch_guarded(self, paths, output_mode, custom_dir=None, output_format="md"):
        try:
            self._run_batch(paths, output_mode, custom_dir, output_format)
        finally:
            self._batch_lock.release()

    def _run_batch(self, paths, output_mode, custom_dir=None, output_format="md"):
        """
        Build config+backend once, loop per file pushing progress to JS.
        Resolves symlinks before processing (mirrors CLI's security policy).
        """
        total = len(paths)
        try:
            config, ai_backend, prompt = _core._build_env(ai="none")
            # Chinese conversion and the EPUB picture switch reach process_file
            # through config; its signature stays as it is.
            out_cfg = config.setdefault("output", {})
            out_cfg["zh_convert"] = _zh_mode(
                self._settings.get("zh_convert"), self._settings.get("tw_phrases"))
            out_cfg["keep_images"] = self._settings.get("keep_images", True) is True
            desktop = str(Path.home() / "Desktop")

            # D2: custom output dir; if it's gone, fall back to sibling + notify once.
            if output_mode == "custom" and not (custom_dir and os.path.isdir(custom_dir)):
                output_mode = "sibling"
                if self._window:
                    self._window.evaluate_js("onNotice('fallbackSibling')")

            def _resolver(path):
                if output_mode == "desktop":
                    return desktop
                if output_mode == "custom" and custom_dir:  # custom_dir validated above
                    return custom_dir
                return str(Path(path).parent)  # sibling, and defensive fallback

            for i, path in enumerate(paths):
                self._window.evaluate_js(f"onProgress({i + 1}, {total})")
                try:
                    path = str(Path(path).resolve())
                    result = _core._run_one(path, ai_backend, prompt, config, _resolver(path),
                                            output_format=output_format)
                except Exception as e:  # one broken file must not stop the batch
                    logger.exception("conversion failed: %s", path)
                    result = {"file": Path(path).name, "input": path, "output": None,
                              "preview": None, "status": "error", "error": str(e)}
                self._window.evaluate_js(
                    f"onResult({json.dumps(result, ensure_ascii=False)})"
                )
        finally:
            # The front-end locks its controls during a batch; always unlock.
            if self._window:
                try:
                    self._window.evaluate_js("onComplete()")
                except Exception:
                    pass

    def get_dropped_paths(self):
        """Return supported file paths from a drop event (D3).

        Directories are expanded recursively into their supported files; loose
        files are kept if supported. Remembers the source folder and notifies
        the front-end when a folder expansion hits the recursion cap."""
        from webview.dom import _dnd_state
        raw = [p for _name, p in _dnd_state["paths"]]
        _dnd_state["paths"].clear()

        expanded = []
        capped = False
        for p in raw:
            if os.path.isdir(p):
                # Use the recursive collector's accurate capped flag (not a
                # len()>=cap heuristic, which false-positives at exactly the cap).
                collected, was_capped = cleaner._collect_dir_recursive(p, os.path.realpath(p))
                if was_capped:
                    capped = True
                expanded.extend(collected)
            elif os.path.isfile(p):
                if os.path.splitext(p)[1].lower() in cleaner.SUPPORTED_EXTENSIONS:
                    expanded.append(os.path.realpath(p))

        # De-duplicate, preserving order.
        seen = set()
        result = []
        for p in expanded:
            if p not in seen:
                seen.add(p)
                result.append(p)

        if raw:
            self._remember_input_dir(raw[0])
        if capped and self._window:
            self._window.evaluate_js(f"onNotice('cap', {cleaner.MAX_RECURSIVE_FILES})")
        return result

    def reveal_in_finder(self, path):
        """Reveal file in platform file manager."""
        from parsers._platform import reveal_in_file_manager
        reveal_in_file_manager(path)

    def preview_markdown(self, path):
        """Read a produced .md and return safe rendered HTML for the preview
        overlay (D5). Path-checked (absolute, existing regular file) and
        size-capped before reading; never raises — returns an escaped error
        message string on any failure."""
        try:
            if not path or not os.path.isabs(path):
                return _PREVIEW_ERROR_HTML
            real = os.path.realpath(path)
            if not os.path.isfile(real):
                return _PREVIEW_ERROR_HTML
            if os.path.getsize(real) > mdpreview.MAX_PREVIEW_BYTES:
                return _PREVIEW_ERROR_HTML
            with open(real, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            return mdpreview.render(text, image_loader=_picture_loader(os.path.dirname(real)))
        except Exception:
            return _PREVIEW_ERROR_HTML


def _quiet_mupdf_at_exit():
    """Stop MuPDF from calling back into Python when the app quits.

    PyMuPDF hands MuPDF's warnings to Python through callbacks. Warnings still
    pending at exit are flushed from a C++ destructor; PyMuPDF clears them in a
    Python atexit hook first, but Cmd+Q ends the app through AppKit's C exit(),
    which never runs Python's atexit, so the flush calls into a torn-down Python
    and crashes. Without the callbacks MuPDF prints its warnings itself, from C.
    Nothing here reads PyMuPDF's collected warnings."""
    try:
        import pymupdf
        pymupdf.mupdf.fz_flush_warnings()
        pymupdf.mupdf.fz_set_warning_callback(None)
        pymupdf.mupdf.fz_set_error_callback(None)
    except Exception as e:  # no PyMuPDF, or a build without these calls
        logger.debug(f"could not unhook MuPDF callbacks: {e}")


def main():
    from webview.dom import _dnd_state
    _dnd_state["num_listeners"] = 1

    # Detect locale and build app info once (D1, D3)
    # Stored manual choice wins; None falls through to locale auto-detection.
    _stored_lang = settings.load().get("lang")
    if _stored_lang in ("zh", "en"):
        lang = _stored_lang
    else:
        lang = _detect_lang() if sys.platform in ("darwin", "win32") else "en"
    # Language toggle is shown on macOS and Windows (PR #5 extended it to win32)
    show_lang_toggle = sys.platform in ("darwin", "win32")
    app_info = {
        "version": _read_version(),
        "author": "notoriouslab",
        "license": "MIT",
        "url": GITHUB_URL,
    }

    api = Api(app_info)
    window = webview.create_window(
        "Doc Cleaner",
        html=_HTML,
        js_api=api,
        width=880,
        height=600,
        min_size=(760, 540),
    )
    api._window = window

    # Inject initial language after page loads (D1, D2)
    show_lang_toggle_js = "true" if show_lang_toggle else "false"
    window.events.loaded += lambda: window.evaluate_js(
        f"init('{lang}', {show_lang_toggle_js})"
    )

    if sys.platform == "darwin":  # the crash is in AppKit's quit path
        _quiet_mupdf_at_exit()
    webview.start(debug=False)
