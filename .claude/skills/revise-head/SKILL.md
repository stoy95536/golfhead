---
description: 依工程師回饋修改參數並重新出圖（產生 override JSON、重跑、比較前後差異）
argument-hint: [上一版 params.json] [修改說明，例如 "loft 9 度, bulge 300"]
allowed-tools: Bash(uv run golfhead *) PowerShell(uv run golfhead *) Read Write
---

修版請求：$ARGUMENTS

1. 讀上一版 params.json，把修改說明對應到 JSON 欄位（geometry/*、shape/*、cg_target/*）。不確定對應哪個欄位時先問。
2. 在同資料夾寫 `rev_<n>.json`，只包含要改的欄位。
3. 執行 `uv run golfhead --pack <上一版 params.json> --override <rev_n.json> --out <上一版資料夾>_rev<n> --views toe --grid 0.5 --px-per-mm 8 --ss 1`。
4. 比較前後兩份 check_report.md，列出改變的尺寸與新出現的 DEV/WARN。
5. 使用者確認後，再以正式品質（拿掉 quick 參數）重跑。
