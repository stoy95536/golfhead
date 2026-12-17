"""Train a small SDXL UNet LoRA on ai/data/train (materials and lighting of product photos).
Runs offline on the local GPU; latents and text embeddings are cached first to save VRAM.

  uv run --project ai python ai/train_lora.py --steps 2000
"""
import argparse
import math
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

ROOT = Path(__file__).resolve().parent
M = ROOT / "models"
DATA = ROOT / "data" / "train"
DEV = "cuda"


@torch.no_grad()
def cache():
    """Latents + prompt embeddings, then the VAE and text encoders leave the GPU."""
    dt = torch.float16
    vae = AutoencoderKL.from_pretrained(M / "vae-fix", torch_dtype=dt).to(DEV)
    tok1 = AutoTokenizer.from_pretrained(M / "sdxl" / "tokenizer")
    tok2 = AutoTokenizer.from_pretrained(M / "sdxl" / "tokenizer_2")
    te1 = CLIPTextModel.from_pretrained(M / "sdxl" / "text_encoder", variant="fp16", torch_dtype=dt).to(DEV)
    te2 = CLIPTextModelWithProjection.from_pretrained(M / "sdxl" / "text_encoder_2", variant="fp16", torch_dtype=dt).to(DEV)
    items = []
    for p in sorted(DATA.glob("*.jpg")):
        a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 127.5 - 1
        x = torch.from_numpy(a).permute(2, 0, 1)[None].to(DEV, dt)
        lat = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
        text = p.with_suffix(".txt").read_text(encoding="utf-8")
        i1 = tok1(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(DEV)
        i2 = tok2(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(DEV)
        o1 = te1(i1, output_hidden_states=True).hidden_states[-2]
        o2 = te2(i2, output_hidden_states=True)
        items.append(dict(lat=lat[0].cpu(), emb=torch.cat([o1, o2.hidden_states[-2]], -1)[0].cpu(),
                          pool=o2.text_embeds[0].cpu()))
    del vae, te1, te2
    torch.cuda.empty_cache()
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", type=Path, default=ROOT / "lora")
    a = ap.parse_args()
    torch.manual_seed(7)
    random.seed(7)
    items = cache()
    print("cached", len(items), "images", flush=True)
    unet = UNet2DConditionModel.from_pretrained(M / "sdxl" / "unet", variant="fp16", torch_dtype=torch.float16)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    unet.to(DEV)
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    unet.train()
    print("trainable MB", round(sum(p.numel() for p in params) * 4 / 1e6, 1), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    sch = DDPMScheduler.from_pretrained(M / "sdxl" / "scheduler")
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    run = 0.0
    time_ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], dtype=torch.float16, device=DEV)
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        b = random.sample(items, a.batch)
        lat = torch.stack([x["lat"] for x in b]).to(DEV, torch.float16)
        emb = torch.stack([x["emb"] for x in b]).to(DEV, torch.float16)
        pool = torch.stack([x["pool"] for x in b]).to(DEV, torch.float16)
        noise = torch.randn_like(lat) + 0.03 * torch.randn(lat.shape[0], lat.shape[1], 1, 1, device=DEV, dtype=lat.dtype)
        t = torch.randint(0, sch.config.num_train_timesteps, (lat.shape[0],), device=DEV).long()
        noisy = sch.add_noise(lat, noise, t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, emb, added_cond_kwargs=dict(text_embeds=pool, time_ids=time_ids.repeat(lat.shape[0], 1))).sample
            loss = F.mse_loss(pred.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        run += float(loss)
        if step % 100 == 0:
            dt = time.time() - t0
            print(f"step {step}/{a.steps} loss {run / 100:.4f} {step / dt:.2f} it/s eta {(a.steps - step) * dt / step / 60:.0f} min"
                  f" vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            run = 0.0
    a.out.mkdir(exist_ok=True)
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionXLPipeline.save_lora_weights(a.out, unet_lora_layers={k: v.float() for k, v in sd.items()})
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
