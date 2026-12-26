Doc Cleaner v1.10.0
==================

文件清洗工具——將各種文件轉換為 Markdown 格式。
純文字提取，無需 AI，無需設定，轉檔不連網。
檢查新版時才會連到 GitHub 讀取版號，你同意後才會自動檢查。


【使用方法】

1. 開啟 App
2. 點「選擇檔案」按鈕，或將文件拖放到視窗左邊
   （也可直接拖放整個資料夾，會自動轉換裡面所有支援的檔案，含子資料夾）
3. 在右邊選擇輸出位置：
   • 同資料夾 — 輸出檔放在原始檔案旁邊
   • 桌面 — 所有輸出集中放在桌面
   • 選擇資料夾… — 自選任一資料夾（會記住，下次沿用）
4. 選擇輸出格式（會記住）：
   • Markdown (.md) — 預設
   • EPUB 電子書 (.epub) — 可直接在電子書閱讀器開啟
   • 雙格式 — 同時輸出 .md 與 .epub
   • 直排小說 EPUB — txt／epub 小說排成直排電子書，自動分卷分章
   中文（會記住）：不轉換、簡體轉繁體、簡體轉繁體（台灣用語）、繁體轉簡體
   EPUB 封面與插圖（會記住）：預設保留；清單裡有 EPUB 時才能切換
5. 按「轉換 N 個檔案」，每個檔案的結果直接顯示在左邊清單上
6. 完成後可點「預覽」直接在 App 內檢視轉好的 Markdown（含圖片；
   僅 Markdown 輸出可預覽），或點「在 Finder 顯示」查看輸出檔案


【支援格式】

• PDF      — 僅原生文字 PDF（掃描版圖片 PDF 無法提取）
• DOCX     — Word 文件，表格結構完整保留
• DOC      — 舊版 Word（透過 macOS 系統內建工具轉換，無需安裝）
• XLSX     — Excel 試算表，每個工作表分節輸出，表格格式保留
• XLS      — 舊版 Excel
• CSV      — 逗號分隔值
• PPTX     — PowerPoint，含備忘錄
• PPT      — 舊版 PowerPoint（透過 macOS 系統內建工具轉換，無需安裝）
• DXF      — AutoCAD 工程圖，提取文字標註與尺寸
• NUMBERS  — Apple Numbers 試算表，每個表格分節輸出
• KEY      — Apple Keynote 簡報，每張投影片分節（依閱讀順序）
• PAGES    — Apple Pages 文件（見下方注意事項）
• EPUB     — 電子書，依章節分節，含書名與作者；封面與插圖一併保留
• JSONL    — Claude Code 對話記錄
• TXT / MD — 純文字直接輸出


【首次開啟 App】

本版已使用 Apple Developer ID 憑證簽章並通過 Apple 公證，
下載後直接雙擊即可開啟，不需要右鍵開啟，也不需要調整安全性設定。

（v1.7.0 及更早的版本未經公證，首次開啟會顯示安全性警告；
　手上若是舊版，建議改用最新版。）


【注意事項】

• 掃描版 PDF（整頁為圖片）無法提取文字，會顯示 ❌
• DOC / PPT 使用 macOS 系統內建工具轉換，通常在 60 秒內完成，無需安裝任何軟體
• Pages：新版 Pages（2020 後）的內容無法直接提取，請在 Pages 中
  「檔案 → 輸出 → PDF」後再轉換該 PDF；舊版含內嵌預覽的檔案則可直接轉換
• 受 DRM 保護的 EPUB 無法提取
• 若同名輸出檔已存在，自動加 _1、_2 後綴避免覆蓋


====================================================================


Doc Cleaner v1.10.0
==================

A document-cleaning tool — converts various documents to Markdown.
Plain-text extraction. No AI, no configuration; converting uses no network.
Only the check for a new version contacts GitHub, to read the version number;
it runs automatically only if you agree.


[How to use]

1. Open the app
2. Click "Choose Files", or drag documents onto the left of the window
   (you can also drop a whole folder — every supported file inside it,
   including subfolders, is converted)
3. On the right, pick an output location:
   • Same folder — the output sits next to the source file
   • Desktop — all output collected on the Desktop
   • Choose folder… — pick any folder (remembered for next time)
4. Pick an output format (remembered):
   • Markdown (.md) — default
   • EPUB e-book (.epub) — opens directly in e-book readers
   • Both — writes .md and .epub together
   • Vertical Chinese novel EPUB — a txt/epub novel set vertically, with
     volumes and chapters detected
   Chinese (remembered): no conversion, Simplified → Traditional,
   Simplified → Traditional (Taiwan wording), or Traditional → Simplified
   EPUB cover and illustrations (remembered): kept by default; the switch
   can be changed when an EPUB is in the list
5. Click "Convert N files"; each file's result shows in the list on the left
6. When done, click "Preview" to view the converted Markdown in-app, with
   its pictures (Markdown output only), or "Show in Finder" to view the
   output file


[Supported formats]

• PDF      — text-native PDFs only (scanned image-only PDFs can't be extracted)
• DOCX     — Word documents, table structure preserved
• DOC      — legacy Word (converted via a built-in macOS tool, no install needed)
• XLSX     — Excel spreadsheets, one section per sheet, tables preserved
• XLS      — legacy Excel
• CSV      — comma-separated values
• PPTX     — PowerPoint, including speaker notes
• PPT      — legacy PowerPoint (converted via a built-in macOS tool)
• DXF      — AutoCAD drawings, extracts text labels and dimensions
• NUMBERS  — Apple Numbers spreadsheets, one section per table
• KEY      — Apple Keynote, one section per slide (in reading order)
• PAGES    — Apple Pages documents (see Notes below)
• EPUB     — e-books, one section per chapter, with title and author; the
             cover and illustrations are kept
• JSONL    — Claude Code conversation transcripts
• TXT / MD — plain text, passed through


[First launch]

This build is signed with an Apple Developer ID certificate and notarized by
Apple, so it opens directly after you download it. No right-click trick, no
security-settings override.

(Builds up to v1.7.0 were not notarized and did show a security warning on
first launch. If you have an older build, download the latest one instead.)


[Notes]

• Scanned PDFs (whole pages as images) can't yield text and show ❌
• DOC / PPT use a built-in macOS tool, usually finishing within 60 seconds,
  with nothing to install
• Pages: modern Pages files (post-2020) can't be extracted directly — in Pages,
  use File → Export → PDF, then convert that PDF; older files with an embedded
  preview convert directly
• DRM-protected EPUB files can't be extracted
• If an output file of the same name exists, _1 / _2 suffixes are added


notoriouslab © 2026
https://github.com/notoriouslab/doc-cleaner
