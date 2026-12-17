"""One-time download of the local model weights (everything after this runs offline).

  uv run --project ai python ai/download_models.py
"""
from pathlib import Path

from huggingface_hub import model_info, snapshot_download

M = Path(__file__).resolve().parent / "models"
REPOS = [
    ("stabilityai/stable-diffusion-xl-base-1.0",
     ["model_index.json", "scheduler/*", "tokenizer*/*", "text_encoder*/config.json", "text_encoder*/*fp16.safetensors",
      "unet/config.json", "unet/*fp16.safetensors"], "sdxl"),
    ("xinsir/controlnet-union-sdxl-1.0", ["config_promax.json", "diffusion_pytorch_model_promax.safetensors"], "controlnet-union"),
    ("madebyollin/sdxl-vae-fp16-fix", ["config.json", "sdxl.vae.safetensors", "diffusion_pytorch_model.safetensors"], "vae-fix"),
]
for repo, pats, name in REPOS:
    info = model_info(repo)
    print(repo, "license:", (info.card_data or {}).get("license"), flush=True)
    print(" ->", snapshot_download(repo, allow_patterns=pats, local_dir=M / name), flush=True)
