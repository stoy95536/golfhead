"""Command line / Agent entry point.

  python -m golfhead.cli --excel spec.xlsx --out out_dir [--views toe] [--override '{"geometry":{"loft_deg":9}}']
  python -m golfhead.cli --pack pack.json --out out_dir
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from .params import pack_from_excel, load_pack, save_pack, deep_update
from .geometry import HeadModel
from .views import (toe_view, crown_view, face_view, hosel_view, sole_view, back_view, render_3d,
                    render_set, render_ai_maps, six_view_sheet, SIX)
from .report import build_report, report_markdown

VIEW_FUNCS = {"toe": toe_view, "crown": crown_view, "face": face_view, "hosel": hosel_view,
              "sole": sole_view, "back": back_view}
ALIASES = {"top": "crown"}
# six-view sheet (needs all six views) / 3-D colour render / conditioning maps for ai/render_ai.py
EXTRAS = ("sheet", "render3d", "aimaps", "ai3d")
ROOT = Path(__file__).resolve().parents[1]


def run(pack, out, views=("toe",), px_per_mm=None, ss=2, grid=None):
    views = [ALIASES.get(v, v) for v in views]
    if "all" in views:
        views = list(SIX) + ["sheet", "render3d"] + [v for v in views if v == "ai3d"]
    if "sheet" in views:
        views = list(dict.fromkeys([k for k in SIX] + views))      # the sheet needs every view
    bad = [v for v in views if v not in VIEW_FUNCS and v not in EXTRAS]
    if bad:
        raise SystemExit(f"unknown view(s): {', '.join(bad)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = HeadModel(pack, grid_mm=grid).build()
    model.measure()
    model.cg_dims()
    ppm = px_per_mm or pack["render"]["px_per_mm"]
    outputs = {}
    rendered = {}
    for v in views:
        if v in EXTRAS:
            continue
        img, recs, cam = VIEW_FUNCS[v](model, px_per_mm=ppm, ss=ss)
        p = out / f"view_{v}.png"
        img.save(p)
        outputs[v] = {"png": str(p), "dims": recs}
        rendered[v] = (img, cam)
    if "sheet" in views:
        p = out / "sheet_6view.png"
        six_view_sheet(model, rendered).save(p)
        outputs["sheet"] = {"png": str(p)}
    if "aimaps" in views or "ai3d" in views:
        render_ai_maps(model, out / "ai_maps", preset=pack.get("materials", {}).get("render_preset", "stealth"))
    silhouette = None
    if "ai3d" in views:
        # separate environment (ai/): the base tool stays free of torch and works without it
        if not (ROOT / "ai" / "models" / "sdxl").exists():
            raise SystemExit("ai3d needs the local models: uv sync --project ai, then ai/download_models.py")
        cmd = ["uv", "run", "--project", str(ROOT / "ai"), "python", str(ROOT / "ai" / "render_ai.py"),
               str(out.resolve() / "ai_maps"), "--out", str(out.resolve()), "--tag", "ai"]
        if (ROOT / "ai" / "lora").exists():
            cmd += ["--lora", str(ROOT / "ai" / "lora")]
        subprocess.run(cmd, check=True, cwd=ROOT)
        silhouette = json.loads((out / "render_ai_silhouette.json").read_text(encoding="utf-8"))
    if "render3d" in views:
        preset = pack.get("materials", {}).get("render_preset", "stealth")
        shots = []
        for shot in ("hero", "crown", "toe", "face"):
            img, _, _ = render_3d(model, width_px=int(150 * ppm), ss=ss, shot=shot, preset=preset)
            p = out / ("render_3d.png" if shot == "hero" else f"render_3d_{shot}.png")
            img.save(p)
            shots.append(img)
            outputs[f"render3d_{shot}"] = {"png": str(p)}
        p = out / "render_3d_set.png"
        render_set(shots).save(p)
        outputs["render3d_set"] = {"png": str(p)}
    rep = build_report(model, pack)
    rep["drawing_dims"] = outputs
    rep["ai_render"] = silhouette
    save_pack(pack, out / "params.json")
    (out / "check_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=float),
                                           encoding="utf-8")
    (out / "check_report.md").write_text(report_markdown(rep), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return model, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--excel")
    ap.add_argument("--pack")
    ap.add_argument("--override", default=None, help="JSON string or file merged into the pack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="toe")
    ap.add_argument("--px-per-mm", type=float, default=None)
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--grid", type=float, default=None)
    a = ap.parse_args()
    if a.pack:
        pack = load_pack(a.pack)
    elif a.excel:
        pack = pack_from_excel(a.excel)
    else:
        raise SystemExit("need --excel or --pack")
    if a.override:
        ov = Path(a.override)
        deep_update(pack, json.loads(ov.read_text(encoding="utf-8") if ov.exists() else a.override))
    run(pack, a.out, views=a.views.split(","), px_per_mm=a.px_per_mm, ss=a.ss, grid=a.grid)


if __name__ == "__main__":
    main()
