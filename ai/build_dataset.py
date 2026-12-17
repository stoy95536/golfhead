"""Step 2 of the training set: labelled 1024 px images + captions in ai/data/train.

Brand marks must not be learned.  Crown, face and back carry almost no lettering.  Automatic
masking proved unreliable on sole and toe, so only the images with hand-placed masks in
logo_masks.py are used for those views, the masked areas being painted out.

  uv run --project ai python ai/build_dataset.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from labels import view_of
from logo_masks import MASKS

D = Path(__file__).resolve().parent / "data"
RAW, OUT = D / "raw", D / "train"
CAP = {
    "crown": "top crown view of a golf driver head",
    "face": "front view of a golf driver club face with score lines",
    "toe": "side toe view of a golf driver head",
    "back": "rear view of a golf driver head",
    "sole": "angled sole view of a golf driver head",
}
STYLE = "golfdriverproduct, studio product photo, white background"
USE = ("crown", "face", "back")


def paint_out(canvas, capsules):
    """Inpaint the capsules (0..10 grid units on the square canvas)."""
    m = np.zeros(canvas.size[::-1], np.uint8)
    u = canvas.width / 10
    for x1, y1, x2, y2, w in capsules:
        cv2.line(m, (round(x1 * u), round(y1 * u)), (round(x2 * u), round(y2 * u)), 255, round(w * u))
    return Image.fromarray(cv2.inpaint(np.asarray(canvas), m, 9, cv2.INPAINT_TELEA))


def main():
    OUT.mkdir(exist_ok=True)
    rows = json.loads((D / "raw_index.json").read_text(encoding="utf-8"))
    counts, meta = {}, []
    for r in rows:
        v = view_of(r["id"])
        if v not in USE and r["id"] not in MASKS:
            continue
        im = Image.open(RAW / r["file"]).convert("RGB")
        s = 1024 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        c = Image.new("RGB", (1024, 1024), (255, 255, 255))
        c.paste(im, ((1024 - im.width) // 2, (1024 - im.height) // 2))
        c = paint_out(c, MASKS.get(r["id"], []))
        name = f"{v}_{r['id']:03d}"
        c.save(OUT / f"{name}.jpg", quality=95)
        (OUT / f"{name}.txt").write_text(f"{STYLE}, {CAP[v]}", encoding="utf-8")
        counts[v] = counts.get(v, 0) + 1
        meta.append(dict(name=name, view=v, pdf=r["pdf"]))
    (D / "train_index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=0), encoding="utf-8")
    print("train images", sum(counts.values()), counts, "from pdfs", len({m["pdf"] for m in meta}))


if __name__ == "__main__":
    main()
