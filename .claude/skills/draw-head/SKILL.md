---
description: 由客戶需求 Excel 或 JSON 參數包產生 Driver 球頭視圖 PNG 與檢查報告
argument-hint: [xlsx 或 params.json 路徑] [輸出名稱] [quick|full]
allowed-tools: Bash(uv run golfhead *) PowerShell(uv run golfhead *) Read
---

用 golfhead 工具出圖。參數：$ARGUMENTS

1. 判斷輸入：`.xlsx` 用 `--excel`；`.json` 用 `--pack`。沒給輸入就用 `examples/spec_original.xlsx`。
2. 輸出資料夾為 `out/<輸出名稱>`（沒給就用輸入檔名）。
3. 模式 `quick`（預設）加上 `--grid 0.5 --px-per-mm 8 --ss 1`；`full` 不加。
4. 執行：`uv run golfhead <--excel|--pack> <輸入> --out out/<名稱> --views toe [quick 參數]`
5. 讀 `out/<名稱>/check_report.md`，用表格摘要：A 幾何項目的 DEV、CG 尺寸差異、輸入一致性 WARN、未驗證項目。
6. 告訴使用者 PNG 路徑。若報錯，讀錯誤訊息並修正程式後重跑快速模式。
