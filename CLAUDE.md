# golfhead_tool — 高爾夫 Driver 球頭參數化繪圖工具

客戶需求 Excel → JSON 參數包 → 參數化 3D SDF 外型 → 正投影渲染 + 程式標註 → PNG + 檢查報告。
全部本機執行，不得呼叫外部生成式 AI API，不得裁切/覆蓋/拉伸範例圖。

## 環境（uv）
- 建環境：`uv sync`（Python 3.12，套件見 pyproject.toml）
- 執行一律用 `uv run golfhead ...`，不要用系統 python / pip install。

## 常用指令
- 快速預覽（約 1–2 分鐘）：
  `uv run golfhead --excel examples/spec_original.xlsx --out out/quick --views toe --grid 0.5 --px-per-mm 8 --ss 1`
- 正式品質（約 5–6 分鐘、~4 GB RAM）：
  `uv run golfhead --excel <xlsx> --out out/<name> --views toe`
- 修版：`uv run golfhead --pack out/<name>/params.json --override <rev.json> --out out/<name>_revN --views toe`
- 視角：`toe,crown,face,hosel,sole,back`（`top` 為 `crown` 別名）；另有 `sheet`（六視圖整合圖，會自動補齊六視角）與 `render3d`（3D 彩現圖）。`--views all` = 六視角 + sheet + render3d。
- 標註配置以 `examples/(2)2D Multi View_Define_Dimension.jpg` 為準（僅供對照，不得裁切/覆蓋/拉伸）。
- 每次輸出：`view_<view>.png`、`sheet_6view.png`、`render_3d*.png`（有指定時：hero/crown/toe/face 四鏡位 + `render_3d_set.png`）、`params.json`、`check_report.md/.json`。
- 3D 彩現在 `studio.py`：材質全為程序化（不下載貼圖）；材質組由 `materials.render_preset` 選 `stealth` / `titanium`。跑完要讀 `check_report.md` 並回報 DEV/WARN 項目。
- AI 彩現：`--views ai3d`（可 `all,ai3d`）輸出 (4) 五鏡位 `render_ai_*.png`。獨立環境 `ai/`（`uv sync --project ai`、`ai/download_models.py`），SDXL + ControlNet Union + `ai/lora`，下載後全程離線。外型由模型的深度/法線約束並以輪廓遮罩合成，報告列輪廓吻合度（< 0.95 為 WARN）。
- 訓練資料（`ai/extract_dataset.py`、`labels.py`、`build_dataset.py`、`train_lora.py`）只用 (3) 的頂部/擊球面/背部圖；底部與趾側有大型品牌字，不納入訓練。AI 彩現不得生成品牌標誌，僅為外觀示意，不作工程依據。

## 程式結構（golfhead/）
- `excel_spec.py` 依表頭讀「目標值」欄；「範例」欄只當參考範圍，絕不當目標值。
- `params.py` JSON 參數包：`geometry`(A 直接控制幾何) / `cg_target` / `shape`(可調外型參數) / `performance`(C 需驗證) / `design_rules`(B KM) / `materials`(示意預設)。
- `shape_ref.py` 由範例圖描出的基準外型表（無因次，會縮放到客戶尺寸）。
- `geometry.py` SDF 模型 + 校正（使 HeT/FB/FP/SC/HoT/體積 等於目標）+ 量測 + CG 尺寸推導。
- `render.py` sphere tracing 渲染、材質分類、AO、輪廓線。
- `annotate.py` 尺寸線/箭頭/旋轉文字/碰撞避讓；字型需同時支援 Windows 與 Linux。
- `views.py` 視角定義與各視角標註配置（尺寸端點必須取自幾何基準點）。
- `report.py` 目標 vs 幾何結果、未驗證項目。

## 規則
- 尺寸數字只能由程式從幾何量測/推導後繪製，不可手填文字改圖。
- 改 Loft/Lie/外框尺寸時必須改到幾何，不能只改標註。
- 重量、MOI、實際重心、CT/COR、聲學、彈道 → 只能列為「未驗證」，不得宣稱已達成。
- CG 以 CG-D(A)、CG-H(C)、CG-L(A) 放置，其餘 CG 尺寸由幾何推導並與目標比對。
- 修改程式後，先跑快速預覽確認不報錯再跑正式品質。
