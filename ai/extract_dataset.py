"""Step 1 of the training set: pull product images out of the (3) PDFs (read-only on the source)
into ai/data/raw and make numbered contact sheets for labelling.

  uv run --project ai python ai/extract_dataset.py
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "examples" / "(3)Commercial Golf Equipment_Driver_Image_Selling Point"
OUT = ROOT / "ai" / "data"
RAW = OUT / "raw"
SHEETS = OUT / "sheets"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for k, p in enumerate(sorted(SRC.glob("*.pdf"))):
        d = pymupdf.open(p)
        done = set()
        for pg in d:
            for im in pg.get_images(full=True):
                if im[0] in done or min(im[2], im[3]) < 400:
                    continue
                done.add(im[0])
                b = d.extract_image(im[0])["image"]
                h = hashlib.md5(b).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                pil = Image.open(io.BytesIO(b)).convert("RGB")
                a = np.asarray(pil.resize((128, 128)), float) / 255
                edge = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3),
                                       a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
                white = float((edge.min(1) > 0.92).mean())
                fg = float((a.min(2) < 0.85).mean())
                if white < 0.80 or not 0.05 < fg < 0.8 or pil.height > 1.7 * pil.width:
                    continue
                name = f"{k:02d}_{h[:8]}.jpg"
                pil.save(RAW / name, quality=92)
                rows.append(dict(id=len(rows), file=name, pdf=p.stem, w=pil.width, h=pil.height))
    (OUT / "raw_index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print("candidates", len(rows))
    cols, cell, per = 7, 260, 42
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        S = Image.new("RGB", (cols * cell, ((len(chunk) + cols - 1) // cols) * cell), "white")
        dr = ImageDraw.Draw(S)
        for i, r in enumerate(chunk):
            im = Image.open(RAW / r["file"])
            im.thumbnail((cell - 8, cell - 8))
            x, y = (i % cols) * cell + 4, (i // cols) * cell + 4
            S.paste(im, (x, y))
            dr.rectangle([x, y, x + 46, y + 20], fill=(200, 0, 0))
            dr.text((x + 4, y + 4), str(r["id"]), fill="white")
        S.save(SHEETS / f"sheet_{s // per}.jpg", quality=85)
    print("sheets", (len(rows) + per - 1) // per)


if __name__ == "__main__":
    main()
