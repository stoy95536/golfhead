"""JSON parameter pack: schema, defaults, Excel → pack, validation.

The pack separates three kinds of information (see README):
  A. geometry      – values that directly drive the 3D model (dims & angles)
  B. design_rules  – KM-derived directions/limits (recorded, used for checks/notes)
  C. performance   – targets that need mass model / CAE / testing (NOT claimed achieved)
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .excel_spec import CustomerSpec, read_customer_excel

SCHEMA_VERSION = "0.1"

DEFAULT_PACK = {
    "schema_version": SCHEMA_VERSION,
    "meta": {"project": "driver_head", "revision": "R0", "source_excel": None,
             "handedness": "RH",
             "units": {"length": "mm", "angle": "deg"}},
    # ---- A. geometry-driving values ---------------------------------------
    "geometry": {
        "loft_deg": 10.5, "lie_deg": 59.0, "face_angle_deg": 0.0,
        "face_progression_mm": 17.49, "fb_mm": 118.14, "het_mm": 123.68,
        "hot_mm": 140.83, "sc_mm": 64.71, "she_mm": 22.23,
    },
    # CG point used for the CG marker & CG dimensions.  CG is a TARGET (needs
    # mass model); the drawing places it from three targets and derives the
    # rest geometrically so the consistency can be checked.
    "cg_target": {
        "cg_d_a": 40.32, "cg_d_b": 36.69, "cg_d_c": 22.82,
        "cg_h_a": 29.99, "cg_h_b": 35.24, "cg_h_c": 28.56, "cg_h_d": 22.82,
        "cg_l_a": 42.86, "cg_l_b": 43.25, "cg_angle_deg": 31.8,
        "placement_from": ["cg_d_a", "cg_h_c", "cg_l_a"],
    },
    # ---- free-form shape controls (not in Excel; adjustable, defaults traced
    #      from the reference figure) -------------------------------------------
    "shape": {
        "bulge_radius_mm": 305.0, "roll_radius_mm": 280.0,
        "face_center_z_mm": 33.0, "face_center_u": 0.50,
        "face_top_round_mm": 3.1, "face_bottom_round_mm": 4.5, "field_smooth_vox": 0.6,
        "crown_fullness": 1.0, "sole_fullness": 1.0,
        "toe_equator_rise_mm": 8.0, "equator_mid_mm": 28.0, "back_tip_height_mm": 16.5,
        "back_tip_round_mm": 4.0,
        "hosel_outer_d_mm": 13.5, "hosel_bore_d_mm": 8.8, "hosel_top_drop_mm": 2.5,
        "hosel_bore_depth_mm": 28.0, "neck_blend_mm": 10.0,
        "sole_port_d_mm": 8.4, "sole_port_len_mm": 15.0, "sole_port_depth_mm": 4.0,
        "match_volume": True,
        "weight_port": {"enabled": True, "v": 0.855, "width_mm": 19.0, "depth_mm": 4.0,
                         "screw_d_mm": 9.0},
        "crown_panel": {"enabled": True, "side_inset_mm": 8.0, "front_setback_mm": 21.0,
                         "corner_round_mm": 9.0},
        "face_insert_inset_mm": 5.5,
        "sole_graphics": {"enabled": True, "recess_mm": 0.7, "style": "chevron_ref"},
        # recess-only appearance details: never outside the hull, so outer dimensions are unaffected
        "sole_panels": {"enabled": True, "facet_recess_mm": 0.5, "rib_depth_mm": 0.35, "rib_pitch_mm": 2.0,
                        "slot_w_mm": 4.5, "slot_len_mm": 50.0, "slot_bow_mm": 6.0, "slot_depth_mm": 1.6,
                        "skirt_recess_mm": 0.6},
    },
    # ---- C. performance targets (verification needed) ------------------------
    "performance": {
        "volume_cc": 460.0, "face_area_mm2": 4500.0, "head_weight_g": 195.0,
        "moi_izz_gcm2": 5100.0, "moi_ixx_gcm2": 4500.0, "claims": [],
    },
    # ---- B. KM design rules (recorded; some used as automatic checks) --------
    "design_rules": {
        "usga_het_max_mm": 127.0, "usga_sc_max_mm": 71.12, "usga_volume_max_cc": 470.0,
        "usga_moi_izz_max_gcm2": 5900.0, "usga_ct_max_us": 257.0,
        "het_gt_fb": True, "bonding_width_mm": [4.0, 6.0], "ti_min_wall_mm": [0.6, 0.8],
        "acoustic_first_mode_hz": [3000, 5000],
        "positioning": "Game Improvement / Max Distance (inferred from claims)",
    },
    "materials": {
        "_note": "示意預設（客戶未指定）",
        "render_preset": "stealth",          # 3D 彩現材質：stealth（亮黑 PVD + 碳纖）/ titanium（亮面鈦 + 碳纖）
        "body": {"name": "Ti-6Al-4V cast (assumed)", "color": [0.80, 0.81, 0.83], "rough": 0.30},
        "crown_panel": {"name": "CFRP crown (assumed, per KM low-CG direction)", "color": [0.16, 0.17, 0.19], "rough": 0.15},
        "face": {"name": "forged Ti face, VFT (assumed)", "color": [0.62, 0.63, 0.65], "rough": 0.45},
        "sole_graphic": {"name": "painted recess (assumed)", "color": [0.55, 0.56, 0.58], "rough": 0.5},
        "weight": {"name": "tungsten screw weight (assumed)", "color": [0.35, 0.36, 0.38], "rough": 0.35},
    },
    "render": {"px_per_mm": 16.0, "grid_mm": 0.30, "line_px": 2.0},
    "assumptions": [],
}


def deep_update(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


GEOM_MAP = {"loft": "loft_deg", "lie": "lie_deg", "face_angle": "face_angle_deg",
            "face_progression": "face_progression_mm", "fb": "fb_mm", "het": "het_mm",
            "hot": "hot_mm", "sc": "sc_mm", "she": "she_mm"}
CG_MAP = {"cg_d_a": "cg_d_a", "cg_d_b": "cg_d_b", "cg_d_c": "cg_d_c", "cg_h_a": "cg_h_a",
          "cg_h_b": "cg_h_b", "cg_h_c": "cg_h_c", "cg_h_d": "cg_h_d", "cg_l_a": "cg_l_a",
          "cg_l_b": "cg_l_b", "cg_angle": "cg_angle_deg"}
PERF_MAP = {"volume": "volume_cc", "face_area": "face_area_mm2", "head_weight": "head_weight_g",
            "moi_izz": "moi_izz_gcm2", "moi_ixx": "moi_ixx_gcm2"}


def pack_from_spec(spec: CustomerSpec, overrides: dict | None = None) -> dict:
    pack = copy.deepcopy(DEFAULT_PACK)
    pack["meta"]["source_excel"] = spec.source
    missing = []
    for src, dst in GEOM_MAP.items():
        v = spec.value(src)
        if v is None:
            missing.append(src)
        else:
            pack["geometry"][dst] = v
    for src, dst in CG_MAP.items():
        v = spec.value(src)
        if v is not None:
            pack["cg_target"][dst] = v
    for src, dst in PERF_MAP.items():
        v = spec.value(src)
        if v is not None:
            pack["performance"][dst] = v
    pack["performance"]["claims"] = [c["name_zh"] for c in spec.performance_claims]
    pack["spec_items"] = {k: {"target": it.target, "unit": it.unit, "tolerance": it.tolerance,
                              "example_range": it.example_range, "note": it.note, "row": it.row}
                          for k, it in spec.items.items()}
    if missing:
        pack["assumptions"].append(f"Excel 缺少欄位 {missing}，使用預設值")
    pack["assumptions"] += [
        "外型曲面（頂冠/底部截面指數、赤道高度、Bulge/Roll 半徑、桿頸過渡）由範例圖描繪後參數化，非客戶指定。",
        "重心 CG 為客戶目標點，非由質量分布計算；圖面僅依 CG-D(A)/CG-H(C)/CG-L(A) 放置標記，其他 CG 尺寸由幾何推導以檢查一致性。",
        "CG-H(A)/CG-H(D)/CG-D(B)/CG-H(B) 之量測定義由範例圖推斷（見 README），待工程確認。",
        "材質與配色為示意預設。",
    ]
    if overrides:
        deep_update(pack, overrides)
    return pack


def pack_from_excel(path, overrides=None):
    return pack_from_spec(read_customer_excel(path), overrides)


def load_pack(path):
    pack = copy.deepcopy(DEFAULT_PACK)
    return deep_update(pack, json.loads(Path(path).read_text(encoding="utf-8")))


def save_pack(pack, path):
    Path(path).write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
def validate_inputs(pack) -> list[dict]:
    """Pre-geometry checks on the requested numbers (USGA / KM / internal consistency)."""
    g, cg, perf, rules = pack["geometry"], pack["cg_target"], pack["performance"], pack["design_rules"]
    out = []

    def add(level, item, msg):
        out.append({"level": level, "item": item, "msg": msg})

    if g["het_mm"] > rules["usga_het_max_mm"]:
        add("ERROR", "HeT", f"HeT {g['het_mm']} > USGA 127 mm")
    if g["sc_mm"] > rules["usga_sc_max_mm"]:
        add("ERROR", "SC", f"SC {g['sc_mm']} > USGA 71.12 mm")
    if rules.get("het_gt_fb") and not g["het_mm"] > g["fb_mm"]:
        add("ERROR", "HeT/FB", "USGA: HeT 必須大於 FB")
    if perf["volume_cc"] > rules["usga_volume_max_cc"]:
        add("ERROR", "Volume", "體積超過 460+10 cc")
    if perf["moi_izz_gcm2"] > rules["usga_moi_izz_max_gcm2"]:
        add("ERROR", "MOI", "MOI Izz 超過 USGA 5900 g·cm²")
    if g["hot_mm"] <= g["het_mm"]:
        add("ERROR", "HoT", "HoT 應大於 HeT（桿頸位於跟部外側）")
    for key, it in (pack.get("spec_items") or {}).items():
        rng = it.get("example_range")
        if rng and it.get("target") is not None:
            lo, hi = rng
            t = it["target"]
            if (lo is not None and t < lo) or (hi is not None and t > hi):
                add("WARN", key, f"目標 {t} 不在範例/常見範圍 {rng}")
    # internal CG consistency
    d = cg["cg_d_a"] - g["face_progression_mm"]
    if abs(d - cg["cg_d_c"]) > 0.1:
        add("WARN", "CG-D(C)", f"CG-D(A)-FP = {d:.2f} 與 CG-D(C) {cg['cg_d_c']} 不一致")
    else:
        add("OK", "CG-D(C)", f"CG-D(A)-FP = {d:.2f} ≈ CG-D(C) {cg['cg_d_c']}")
    sweet = cg["cg_h_c"] + cg["cg_d_b"] * math.sin(math.radians(g["loft_deg"]))
    lvl = "OK" if abs(sweet - cg["cg_h_b"]) < 0.15 else "WARN"
    add(lvl, "CG-H(B)", f"CG-H(C)+CG-D(B)·sin(Loft) = {sweet:.2f} vs CG-H(B) {cg['cg_h_b']}")
    return out
