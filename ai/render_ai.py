"""Local AI render of the reference (4) shots: SDXL + ControlNet Union, conditioned on the
depth / normal maps of the parametric model (so the outline follows the customer spec), starting
from the studio render, optionally with the trained LoRA.  Runs offline.

  uv run --project ai python ai/render_ai.py <out_dir>/ai_maps --out <out_dir> [--lora ai/lora] [--tag base]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKL, ControlNetUnionModel, StableDiffusionXLControlNetUnionImg2ImgPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parent
M = ROOT / "models"
SHOTS = {
    "sole_face": "angled sole view of a golf driver head, black metal sole with satin grey inlays and polished steel screws",
    "sole_back": "angled sole view of a golf driver head, black metal sole with satin grey inlays and polished steel screws",
    "toe": "side toe view of a golf driver head, glossy black carbon crown and black metal skirt",
    "crown": "top crown view of a golf driver head, glossy black carbon fiber crown with fine weave",
    "face": "front view of a golf driver club face, dark milled titanium face with white score lines, glossy black rim",
}
STYLE = "golfdriverproduct, professional studio product photo, white background, soft reflections, sharp focus, highly detailed"
# repaint strength per shot: high where only material is needed, low where the model's own
# details (score lines, screws, inlays) must survive and free repainting invents lettering
STRENGTH = {"sole_face": 0.38, "sole_back": 0.38, "toe": 0.42, "crown": 0.60, "face": 0.34}
GUARD = ("sole_face", "sole_back", "toe", "face")  # crown is repainted freely for its carbon weave
NEG = ("text, letters, logo, brand name, trademark, watermark, signature, numbers, blurry, lowres, deformed, "
       "extra parts, cartoon, drawing, noise")


def union_dir():
    """The repo ships the promax weights under other names; expose them as a normal model folder."""
    d = M / "controlnet-union" / "promax"
    if not (d / "config.json").exists():
        d.mkdir(exist_ok=True)
        shutil.copy(M / "controlnet-union" / "config_promax.json", d / "config.json")
        os.link(M / "controlnet-union" / "diffusion_pytorch_model_promax.safetensors",
                d / "diffusion_pytorch_model.safetensors")
    return d


def load(lora=None, lora_scale=0.8):
    dt = torch.float16
    cn = ControlNetUnionModel.from_pretrained(union_dir(), torch_dtype=dt, local_files_only=True)
    vae = AutoencoderKL.from_pretrained(M / "vae-fix", torch_dtype=dt, local_files_only=True)
    pipe = StableDiffusionXLControlNetUnionImg2ImgPipeline.from_pretrained(
        M / "sdxl", controlnet=cn, vae=vae, torch_dtype=dt, variant="fp16", local_files_only=True)
    if lora:
        pipe.load_lora_weights(str(lora))
        pipe.fuse_lora(lora_scale=lora_scale)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def silhouette_score(gen, init, mask):
    """Agreement with the model's outline: 1 - (changed background + washed-out head) / head area.
    Compared with the studio render, so the floor shadow does not count as foreground."""
    g, i = np.asarray(gen.convert("RGB"), float), np.asarray(init.convert("RGB"), float)
    m = np.asarray(mask, float) > 127
    leak = (np.abs(g - i).mean(2) > 40) & ~m
    hole = (g.mean(2) > 235) & m
    return float(1 - (leak.sum() + hole.sum()) / max(m.sum(), 1))


def restore_marks(gen, init, thresh=35, grow=9):
    """Put the studio pixels back wherever the generated image strays sharply from them: the negative
    prompt alone does not stop glyphs appearing on screw heads and along the rim."""
    g, i = np.asarray(gen.convert("L"), float), np.asarray(init.convert("L"), float)
    bad = (np.abs(g - i) > thresh).astype(np.uint8)
    bad = cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    m = cv2.GaussianBlur(bad.astype(float), (0, 0), 2)[..., None]
    return Image.fromarray((np.asarray(gen, float) * (1 - m) + np.asarray(init, float) * m).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lora", type=Path)
    ap.add_argument("--lora-scale", type=float, default=0.8)
    ap.add_argument("--tag", default="ai")
    ap.add_argument("--cond", type=float, default=0.75)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    pipe = load(a.lora, a.lora_scale)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for shot, text in SHOTS.items():
        init = Image.open(a.maps / f"{shot}_render.png").convert("RGB")
        depth = Image.open(a.maps / f"{shot}_depth.png").convert("RGB")
        normal = Image.open(a.maps / f"{shot}_normal.png").convert("RGB")
        mask = Image.open(a.maps / f"{shot}_mask.png").convert("L")
        im = pipe(prompt=f"{STYLE}, {text}", negative_prompt=NEG, image=init,
                  control_image=[depth, normal], control_mode=[1, 4],
                  controlnet_conditioning_scale=a.cond, strength=STRENGTH[shot], num_inference_steps=a.steps,
                  guidance_scale=6.0, width=init.width, height=init.height,
                  generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
        report[shot] = round(silhouette_score(im, init, mask), 4)
        if shot in GUARD:
            im = restore_marks(im, init)
        # keep the model's exact outline: generated pixels inside, the clean studio background outside
        m = np.asarray(mask, float)[..., None] / 255
        final = np.asarray(im, float) * m + np.asarray(init, float) * (1 - m)
        Image.fromarray(final.astype(np.uint8)).save(a.out / f"render_{a.tag}_{shot}.png")
        print(shot, "silhouette score", report[shot], flush=True)
    (a.out / f"render_{a.tag}_silhouette.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    ims = [Image.open(a.out / f"render_{a.tag}_{s}.png") for s in SHOTS]
    w, h = ims[0].size
    sheet = Image.new("RGB", (3 * w, 2 * h), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 3) * w, (i // 3) * h))
    sheet.save(a.out / f"render_{a.tag}_set.png")


if __name__ == "__main__":
    main()
