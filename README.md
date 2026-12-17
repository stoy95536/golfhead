# Driver 球頭參數化繪圖工具（六視圖 + 3D 彩現）

Excel 客戶需求 → JSON 參數包 → 參數化 3D SDF 外型 → 正投影渲染 + 程式標註 → PNG + 檢查報告。
全部在本機執行（Python + numpy/scipy/Pillow/openpyxl），不呼叫任何外部 API、不使用原圖像素。

## 安裝
```
pip install numpy scipy pillow openpyxl scikit-image
```
需要字型：Liberation Serif / DejaVu（數字）、Noto Sans CJK（中文標題）；Windows 會自動退回 `times.ttf`、`msjhbd.ttc`。

## 執行
```
python -m golfhead.cli --excel examples/spec_original.xlsx --out out/original --views toe
python -m golfhead.cli --pack out/original/params.json --override '{"geometry":{"loft_deg":9.0}}' --out out/loft9
```
參數：`--views`（`toe,crown,face,hosel,sole,back`、`sheet`、`render3d`，或 `all`）、`--grid` SDF 網格 (mm，預設 0.30；越小越細但越慢)、`--px-per-mm`（預設 16）、`--ss` 超取樣（預設 2）。
輸出：`view_<view>.png`、`sheet_6view.png`（六視圖整合，依範例圖排列並正投影對齊）、`render_3d.png`（透視彩現）、`params.json`（本次參數包）、`check_report.md/.json`。

## 架構
| 模組 | 內容 |
|---|---|
| `excel_spec.py` | 依表頭名稱讀取「目標值」欄（範例欄只當參考範圍），解析單位、公差 |
| `params.py` | JSON 參數包（A 幾何 / B KM 規則 / C 性能目標 分區）、預設值、輸入檢查 |
| `shape_ref.py` | 由範例圖描出的基準外型表（無因次，會縮放到客戶尺寸） |
| `geometry.py` | SDF 3D 模型：截面本體、Loft/FA/Bulge/Roll 桿面、桿頸、配重孔、底部圖紋；校正使量測尺寸＝目標；量測與 CG 推導 |
| `render.py` | Sphere tracing 正投影/透視渲染、材質分類、AO、輪廓/摺線 |
| `annotate.py` | 尺寸線、箭頭、延伸線、旋轉文字、碰撞避讓 |
| `views.py` | 六個視角定義與各視角標註配置（對照範例圖）、六視圖整合、3D 彩現相機 |
| `report.py` | 目標 vs 幾何結果、未驗證項目、KM 檢查 |

## 尺寸定義（由範例圖推得，請工程確認）
- 座標：原點＝桿軸與地面交點，+x 跟部、+y 後方、+z 上。
- CG 點以 CG-D(A)、CG-H(C)、CG-L(A) 放置；其餘全部由幾何推導：
  - CG-D(C)＝CG 至桿軸水平深度（＝CG-D(A)−FP，範例 22.83 ✓）
  - CG-D(B)＝CG 沿桿面法線到桿面距離；CG-H(B)＝該投影點（甜蜜點）高度（範例 28.56+36.69·sin10.5°＝35.25 ✓）
  - CG-H(A)／CG-H(D)＝沿桿面由下緣到甜蜜點／甜蜜點到上緣
  - CG-L(B)＝Crown view 中 CG 到「CG 對桿軸垂足」之距離；CG-Angle＝該線與 FA 線夾角（範例 43.22 / 31.9° ✓）
- HeT：趾端到跟部 SHe(22.23 mm＝0.875 in) 高度處；SC 不含桿頸。
