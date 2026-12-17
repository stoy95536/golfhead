"""Check report: customer target vs geometry result, with A/B/C classification."""
from __future__ import annotations

import math

from .params import validate_inputs

GEOM_ROWS = [
    # key, label, target path, measured key, tol(default)
    ("het", "HeT 跟部-頭部距離 (mm)", ("geometry", "het_mm"), "HeT", 0.10),
    ("hot", "HoT 桿部-頭部距離 (mm)", ("geometry", "hot_mm"), "HoT", 0.15),
    ("fb", "FB 擊球面-背部距離 (mm)", ("geometry", "fb_mm"), "FB", 0.15),
    ("fp", "FP 面進 (mm)", ("geometry", "face_progression_mm"), "FP", 0.10),
    ("sc", "SC 上下高度 (mm)", ("geometry", "sc_mm"), "SC", 0.10),
    ("loft", "Loft 傾角 (°)", ("geometry", "loft_deg"), "loft_deg", 0.05),
    ("lie", "Lie 仰角 (°)", ("geometry", "lie_deg"), "lie_deg", 0.05),
    ("fa", "FA 面角 (°)", ("geometry", "face_angle_deg"), "face_angle_deg", 0.05),
    ("volume", "Volume 體積 (cc，幾何外殼體積)", ("performance", "volume_cc"), "volume_cc", 5.0),
    ("face_area", "Face Area 桿面面積 (mm²，平坦打擊面區)", ("performance", "face_area_mm2"), "face_area_full_mm2", 200.0),
]

CG_ROWS = [
    ("cg_d_a", "CG-D(A) 前緣→CG 水平深度", "放置用 (input)"),
    ("cg_h_c", "CG-H(C) 地面→CG 高度", "放置用 (input)"),
    ("cg_l_a", "CG-L(A) 桿軸→CG 距離 (Face view)", "放置用 (input)"),
    ("cg_d_c", "CG-D(C) 桿軸→CG 水平深度", "= CG-D(A) − FP"),
    ("cg_d_b", "CG-D(B) CG→桿面 (沿桿面法線)", "依桿面幾何推導"),
    ("cg_h_b", "CG-H(B) 甜蜜點高度 (CG 沿法線投影至桿面)", "依桿面幾何推導"),
    ("cg_h_a", "CG-H(A) 沿桿面：桿面下緣→甜蜜點", "依桿面輪廓推導 (定義待確認)"),
    ("cg_h_d", "CG-H(D) 沿桿面：甜蜜點→桿面上緣", "依桿面輪廓推導 (定義待確認)"),
    ("cg_l_b", "CG-L(B) Crown view：桿軸垂足→CG", "依桿軸推導"),
    ("cg_angle_deg", "CG-Angle 重心角 (°)", "依桿軸推導"),
]

UNVERIFIED = [
    ("head_weight_g", "總重量 Head Weight", "需材料/肉厚/配重模型；圖面未計算"),
    ("moi_izz_gcm2", "MOI Izz (左右)", "需質量分布 + 計算/量測；圖面未計算"),
    ("moi_ixx_gcm2", "MOI Ixx (上下)", "需質量分布 + 計算/量測；圖面未計算"),
    (None, "實際重心位置", "圖面 CG 為客戶目標點，非計算結果"),
    (None, "CT/COR、球速", "需 VFT 桿面厚度設計 + CT 量測 / FEA"),
    (None, "擊球音 (3000–5000 Hz 第一模態)", "需模態分析 (CAE) 與實測；Ribs 未建模"),
    (None, "彈道/後旋/起飛角", "需 CG/MOI/Bulge-Roll 綜合模擬或打擊試驗"),
]


def build_report(model, pack):
    m, cg = model.meas, model.cgd
    rows = []
    for key, label, (sec, k), mk, tol in GEOM_ROWS:
        t = pack[sec].get(k)
        v = m.get(mk)
        st = "—"
        if t is not None and v is not None:
            st = "OK" if abs(v - t) <= tol else "DEV"
        rows.append({"item": label, "class": "A" if sec == "geometry" or key in ("volume", "face_area") else "C",
                     "target": t, "geometry": None if v is None else round(float(v), 3),
                     "delta": None if (t is None or v is None) else round(float(v - t), 3),
                     "tol": tol, "status": st})
    cgrows = []
    for key, label, how in CG_ROWS:
        t = pack["cg_target"].get(key)
        v = cg.get(key)
        tol = 0.3 if "angle" in key else 0.1
        cgrows.append({"item": label, "target": t, "geometry": round(float(v), 3),
                       "delta": round(float(v - t), 3) if t is not None else None, "how": how,
                       "status": "OK" if t is not None and abs(v - t) <= tol else "DEV"})
    unver = []
    for k, label, why in UNVERIFIED:
        t = pack["performance"].get(k) if k else None
        unver.append({"item": label, "target": t, "status": "未驗證 (C)", "why": why})
    rules = pack["design_rules"]
    km = [
        {"rule": "USGA HeT ≤ 127 mm", "result": f"{m['HeT']:.2f}", "ok": m["HeT"] <= rules["usga_het_max_mm"]},
        {"rule": "USGA SC ≤ 71.12 mm", "result": f"{m['SC']:.2f}", "ok": m["SC"] <= rules["usga_sc_max_mm"]},
        {"rule": "USGA HeT > FB", "result": f"{m['HeT']:.2f} > {m['FB']:.2f}", "ok": m["HeT"] > m["FB"]},
        {"rule": "USGA 體積 ≤ 460+10 cc (幾何外殼)", "result": f"{m['volume_cc']:.1f}", "ok": m["volume_cc"] <= rules["usga_volume_max_cc"]},
        {"rule": "KM：碳纖頂冠 + 鈦框，頂冠搭接寬度 4–6 mm", "result": f"頂冠板內縮 {pack['shape']['crown_panel']['side_inset_mm']} mm（外觀示意，搭接面未建模）", "ok": None},
        {"rule": "KM：低/深重心、後方配重孔 (Game Improvement 方向)", "result": "後方配重孔 + 鎢螺絲已建模；質量效果未計算", "ok": None},
        {"rule": "KM：Bulge/Roll 曲率", "result": f"Bulge R{pack['shape']['bulge_radius_mm']:.0f} / Roll R{pack['shape']['roll_radius_mm']:.0f} mm（預設，可調）", "ok": None},
    ]
    return {"input_checks": validate_inputs(pack), "geometry": rows, "cg": cgrows,
            "unverified": unver, "km_rules": km, "assumptions": pack.get("assumptions", [])}


def report_markdown(rep, title="檢查結果"):
    L = [f"# {title}", "", "## A. 幾何尺寸（由模型實際量測）", "",
         "| 項目 | 目標 | 幾何結果 | 差 | 判定 |", "|---|---:|---:|---:|---|"]
    for r in rep["geometry"]:
        L.append(f"| {r['item']} | {r['target']} | {r['geometry']} | {r['delta']} | {r['status']} |")
    L += ["", "## CG 相關尺寸（CG 以 3 個目標值放置，其餘由幾何推導）", "",
          "| 項目 | 目標 | 圖面推導 | 差 | 來源 | 判定 |", "|---|---:|---:|---:|---|---|"]
    for r in rep["cg"]:
        L.append(f"| {r['item']} | {r['target']} | {r['geometry']} | {r['delta']} | {r['how']} | {r['status']} |")
    L += ["", "## C. 未驗證的性能目標（不宣稱已達成）", ""]
    for r in rep["unverified"]:
        L.append(f"- {r['item']}：目標 {r['target']} — {r['why']}")
    L += ["", "## B. KM / 法規檢查", ""]
    for r in rep["km_rules"]:
        ok = "—" if r["ok"] is None else ("OK" if r["ok"] else "NG")
        L.append(f"- [{ok}] {r['rule']}：{r['result']}")
    L += ["", "## 輸入一致性檢查", ""]
    for r in rep["input_checks"]:
        L.append(f"- [{r['level']}] {r['item']}：{r['msg']}")
    if rep.get("ai_render"):
        L += ["", "## AI 彩現輪廓吻合度（與參數化模型比對，< 0.95 判 WARN）", "",
              "| 鏡位 | 吻合度 | 判定 |", "|---|---:|---|"]
        for shot, v in rep["ai_render"].items():
            L.append(f"| {shot} | {v} | {'OK' if v >= 0.95 else 'WARN'} |")
        L += ["", "AI 彩現圖為外觀示意：輪廓來自模型，細節與質感為生成結果，不可作為工程依據。"]
    L += ["", "## 假設", ""] + [f"- {a}" for a in rep["assumptions"]]
    return "\n".join(L)
