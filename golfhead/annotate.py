"""Programmatic dimensioning (lines, arrows, extension lines, rotated text).

Everything is drawn from 3-D datum points projected with the same camera that
rendered the view, so dimensions follow the geometry.  Drawing is done on a 2x
supersampled premultiplied overlay and downsampled for anti-aliasing.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_WIN = os.environ.get("WINDIR", "C:/Windows")
FONT_DIRS = [
    "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/opentype/noto", "/usr/share/fonts/truetype/noto",
    os.path.join(_WIN, "Fonts"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
]


def find_font(names):
    """First existing font file among `names` (case-insensitive on every OS)."""
    for d in FONT_DIRS:
        if not d or not os.path.isdir(d):
            continue
        try:
            files = {f.lower(): f for f in os.listdir(d)}
        except OSError:
            continue
        for n in names:
            f = files.get(n.lower())
            if f:
                return os.path.join(d, f)
    return None


def load_font(names, size, index=0):
    """Load the first available font; never fails (falls back to Pillow's default)."""
    p = find_font(names)
    if p:
        try:
            return ImageFont.truetype(p, int(size), index=index if p.lower().endswith(".ttc") else 0)
        except (OSError, ValueError):
            try:
                return ImageFont.truetype(p, int(size))
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


SERIF_NAMES = ["LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "times.ttf", "Times New Roman.ttf"]
SANS_NAMES = ["LiberationSans-Regular.ttf", "DejaVuSans.ttf", "calibri.ttf", "arial.ttf", "Arial.ttf"]
SANS_BI_NAMES =["LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf", "arialbi.ttf",
                 "Arial Bold Italic.ttf", "arial.ttf"]
# (file, ttc index) – Noto CJK index 3 = Traditional Chinese; Windows msjhbd.ttc index 0
CJK_CANDIDATES = [("NotoSansCJK-Bold.ttc", 3), ("NotoSansCJKtc-Bold.otf", 0), ("msjhbd.ttc", 0),
                  ("msjh.ttc", 0), ("mingliu.ttc", 0), ("PingFang.ttc", 0), ("simhei.ttf", 0)]


def load_cjk(size):
    for name, idx in CJK_CANDIDATES:
        if find_font([name]):
            return load_font([name], size, idx)
    return load_font(SANS_BI_NAMES, size)


INK = (20, 20, 20)
TEXT = (46, 72, 58)          # dark green-grey, as in the reference sheet
TITLE = (220, 0, 0)
WARN = (200, 90, 0)


class Annotator:
    def __init__(self, base, cam, px_per_mm, ss=2, text_mm=4.4, line_px=2.0, occupied_mask=None):
        """base: HxWx3 float image (0..1); cam: Camera used for the render (1x)."""
        self.base = base
        self.cam = cam
        self.ppm = px_per_mm
        self.ss = ss
        H, W = base.shape[:2]
        self.col = Image.new("RGB", (W * ss, H * ss), (0, 0, 0))
        self.alp = Image.new("L", (W * ss, H * ss), 0)
        self.dc = ImageDraw.Draw(self.col)
        self.da = ImageDraw.Draw(self.alp)
        self.text_px = text_mm * px_per_mm * ss
        self.lw = max(1, int(round(line_px * ss)))
        self.font = load_font(SERIF_NAMES, self.text_px)
        self.font_lbl = load_font(SERIF_NAMES, self.text_px * 0.92)
        self.font_sans = load_font(SANS_NAMES, self.text_px * 0.92)     # "HeT:"-style inline labels
        self.boxes = []                       # occupied text rectangles (ss px)
        self.occ = occupied_mask              # bool HxW (1x) – the part silhouette
        self.records = []                     # dims drawn (for the report)
        self.pending = []
        self._ink = None

    # --------------------------------------------------------------- basics
    def P(self, X):
        """world -> supersampled pixel."""
        return self.cam.project(np.asarray(X, float))[0] * self.ss

    def _line(self, a, b, color=INK, w=None):
        w = w or self.lw
        a, b = tuple(map(float, a)), tuple(map(float, b))
        self.dc.line([a, b], fill=color, width=w)
        self.da.line([a, b], fill=255, width=w)

    def polyline_world(self, pts, color=INK, w=None, dash=None):
        q = [self.P(p) for p in pts]
        for a, b in zip(q[:-1], q[1:]):
            if dash:
                self._dashed(a, b, dash, color, w)
            else:
                self._line(a, b, color, w)

    def _dashed(self, a, b, dash, color, w):
        a, b = np.asarray(a), np.asarray(b)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            return
        d = (b - a) / L
        on, off = dash[0] * self.ppm * self.ss, dash[1] * self.ppm * self.ss
        t = 0.0
        while t < L:
            t2 = min(t + on, L)
            self._line(a + d * t, a + d * t2, color, w)
            t = t2 + off

    def _arrow(self, tip, direction, color=INK):
        d = np.asarray(direction, float)
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        L = 2.4 * self.ppm * self.ss
        Wd = 0.55 * self.ppm * self.ss
        tip = np.asarray(tip, float)
        pts = [tuple(tip), tuple(tip - d * L + n * Wd), tuple(tip - d * L - n * Wd)]
        self.dc.polygon(pts, fill=color)
        self.da.polygon(pts, fill=255)

    def _text_img(self, s, font, angle):
        bb = font.getbbox(s)
        w, h = bb[2] - bb[0] + 4, bb[3] - bb[1] + 4
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), s, font=font, fill=255)
        if angle:
            im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
        return im

    def _overlaps(self, box, mask=None, on_part=False):
        x0, y0, x1, y1 = box
        for b in self.boxes:
            if not (x1 < b[0] or x0 > b[2] or y1 < b[1] or y0 > b[3]):
                return True
        if self.occ is not None and not on_part:
            s = self.ss
            H, W = self.occ.shape
            a0, a1 = int(max(0, y0 / s)), int(min(H, y1 / s + 1))
            b0, b1 = int(max(0, x0 / s)), int(min(W, x1 / s + 1))
            if a1 > a0 and b1 > b0 and self.occ[a0:a1, b0:b1].any():
                return True
        H2, W2 = self.alp.size[1], self.alp.size[0]
        if x0 < 0 or y0 < 0 or x1 > W2 or y1 > H2:
            return True
        if self._ink is not None:
            xi, yi = int(round(x0)), int(round(y0))
            if mask is not None:
                h, w = mask.shape
                sub = self._ink[yi:yi + h, xi:xi + w]
                if sub.shape == mask.shape and (sub & mask).any():
                    return True
            else:
                sub = self._ink[yi + 3:int(y1) - 3, xi + 3:int(x1) - 3]
                if sub.size and sub.any():
                    return True
        return False

    def _halo(self, im, xy, pad_mm=0.5):
        """White halo following the glyphs, behind text that sits on the part."""
        from scipy.ndimage import binary_dilation
        p = max(1, int(pad_mm * self.ppm * self.ss))
        m = binary_dilation(np.pad(np.asarray(im) > 30, p), iterations=p)
        mk = Image.fromarray((m * 255).astype(np.uint8))
        at = (xy[0] - p, xy[1] - p)
        self.col.paste(Image.new("RGB", mk.size, (255, 255, 255)), at, mk)
        self.alp.paste(Image.new("L", mk.size, 255), at, mk)

    def place_text(self, s, center, angle, font=None, color=TEXT, slide_dir=None, max_slide_mm=40, force=False,
                   on_part=False):
        font = font or self.font
        im = self._text_img(s, font, angle)
        c = np.asarray(center, float)
        cands = [c]
        if slide_dir is not None:
            sd = np.asarray(slide_dir, float)
            sd /= np.linalg.norm(sd)
            step = 1.5 * self.ppm * self.ss
            for k in range(1, int(max_slide_mm / 1.5)):
                cands += [c + sd * step * k, c - sd * step * k]
        chosen = None
        for cc in cands:
            box = (cc[0] - im.width / 2, cc[1] - im.height / 2, cc[0] + im.width / 2, cc[1] + im.height / 2)
            if force or not self._overlaps(box, on_part=on_part):
                chosen = (cc, box)
                break
        if chosen is None:
            cc = c
            box = (cc[0] - im.width / 2, cc[1] - im.height / 2, cc[0] + im.width / 2, cc[1] + im.height / 2)
            chosen = (cc, box)
            self.records.append({"warning": f"text '{s}' could not avoid overlap"})
        cc, box = chosen
        xy = (int(round(box[0])), int(round(box[1])))
        if on_part:
            self._halo(im, xy)
        solid = Image.new("RGB", im.size, color)
        self.col.paste(solid, xy, im)
        self.alp.paste(Image.new("L", im.size, 255), xy, im)
        self.boxes.append(box)
        return box

    def place_group(self, items, center, angle, slide_dir=None, max_slide_mm=45, allow_fail=False, on_part=False):
        """Place several text items (text, font, offset) as one unit, sliding along slide_dir."""
        ims = [(self._text_img(t, f, angle), np.asarray(o, float), t) for t, f, o in items]
        from scipy.ndimage import binary_dilation
        masks = [binary_dilation(np.asarray(im) > 30, iterations=int(0.5 * self.ppm * self.ss)) for im, _, _ in ims]
        c = np.asarray(center, float)
        cands = [c]
        if slide_dir is not None:
            sd = np.asarray(slide_dir, float) / np.linalg.norm(slide_dir)
            step = 1.0 * self.ppm * self.ss
            for k in range(1, int(max_slide_mm)):
                cands += [c + sd * step * k, c - sd * step * k]

        def boxes_at(cc):
            out = []
            for im, o, _ in ims:
                p = cc + o
                out.append((p[0] - im.width / 2, p[1] - im.height / 2, p[0] + im.width / 2, p[1] + im.height / 2))
            return out
        chosen = None
        for cc in cands:
            bx = boxes_at(cc)
            if not any(self._overlaps(b, mk, on_part) for b, mk in zip(bx, masks)):
                chosen = bx
                break
        if chosen is None:
            if allow_fail:
                return None
            chosen = boxes_at(c)
            self.records.append({"warning": f"text '{items[0][0]}' overlaps"})
        if on_part:     # all halos first, so one item's halo never covers another's glyphs
            for (im, _, _), b in zip(ims, chosen):
                self._halo(im, (int(round(b[0])), int(round(b[1]))))
        for (im, _, _), b in zip(ims, chosen):
            xy = (int(round(b[0])), int(round(b[1])))
            self.col.paste(Image.new("RGB", im.size, TEXT), xy, im)
            self.alp.paste(Image.new("L", im.size, 255), xy, im)
            self.boxes.append(b)
        return chosen

    # ----------------------------------------------------------- dimensions
    def dim(self, P1, P2, d, o, s, value, label, gap_mm=1.2, over_mm=2.0, text_side=1,
            fmt="{:.2f}", slide=True, ext2_s=None, on_part=False, stack=False, inline=False):
        """Aligned dimension between world points P1,P2 measured along unit d.

        o : unit offset direction (world, in the view plane, perpendicular to d)
        s : offset (mm) of the dimension line from P1 along o
        on_part : text may sit on the part (white halo) instead of avoiding it
        stack : value and label both on one side of the line (label outermost)
        inline : one line "label: value" on one side of the line
        """
        P1, P2, d, o = (np.asarray(v, float) for v in (P1, P2, d, o))
        d = d / np.linalg.norm(d)
        o = o - d * (o @ d)
        o /= np.linalg.norm(o)
        s1 = s
        s2 = s + (P1 - P2) @ o
        Q1 = P1 + o * s1
        Q2 = P2 + o * s2
        meas = abs((P2 - P1) @ d)
        # extension lines
        for P, sv in ((P1, s1), (P2, s2)):
            sg = 1 if sv >= 0 else -1
            a = P + o * sg * gap_mm
            b = P + o * (sv + sg * over_mm)
            if abs(sv) > gap_mm:
                self.polyline_world([a, b], w=max(1, self.lw - 1))
        q1, q2 = self.P(Q1), self.P(Q2)
        self._line(q1, q2)
        u = q2 - q1
        if np.linalg.norm(u) > 1e-3:
            self._arrow(q2, u)
            self._arrow(q1, -u)
        # text
        ang = math.degrees(math.atan2(-(u[1]), u[0]))
        if ang > 90:
            ang -= 180
        if ang <= -90:
            ang += 180
        th = math.radians(ang)
        tdir = np.array([math.cos(th), -math.sin(th)])
        tnorm = np.array([-math.sin(th), -math.cos(th)])  # "up" of the text in image coords
        mid = 0.5 * (q1 + q2)
        off = self.text_px * 0.62
        self.pending.append((fmt, value, label, tnorm, off, mid, ang, tdir, slide, text_side, on_part, stack, inline))
        self.records.append({"label": label, "value": round(float(value), 3),
                             "measured_on_drawing": round(float(meas), 3)})
        return meas

    def flush_texts(self):
        self._ink = np.asarray(self.alp, np.uint8) > 40
        for fmt, value, label, tnorm, off, mid, ang, tdir, slide, text_side, on_part, stack, inline in self.pending:
          for side in (text_side, -text_side):
            sv = fmt.format(value)
            if inline:
                lab = label + ":"
                wl, wv = self.font_sans.getbbox(lab)[2], self.font.getbbox(sv)[2]
                W = wl + 0.25 * self.text_px + wv
                items = [(lab, self.font_sans, tnorm * off * side - tdir * (W - wl) / 2),
                         (sv, self.font, tnorm * off * side + tdir * (W - wv) / 2)]
            else:
                items = [(sv, self.font, tnorm * off * side),
                         (label, self.font_lbl, tnorm * off * (2.95 if stack else -1.05) * side)]
            ok = self.place_group(items,
                                  mid + tnorm * off * 0.9 * (side - text_side),
                                  ang, slide_dir=tdir if slide else None, allow_fail=(side == text_side),
                                  on_part=on_part)
            if ok is not None:
                break
        self.pending = []
        self._ink = None

    def angle_dim(self, C, d1, d2, r_mm, value, label, fmt="{:.1f}°", on_part=False, inline=False):
        """inline: one line "<label><value>" (e.g. Lie59°) instead of value over label."""
        """Arc dimension at centre C between world directions d1,d2 (in view plane)."""
        c = self.P(C)
        p1 = self.P(np.asarray(C) + np.asarray(d1) * r_mm) - c
        p2 = self.P(np.asarray(C) + np.asarray(d2) * r_mm) - c
        a1, a2 = math.atan2(p1[1], p1[0]), math.atan2(p2[1], p2[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        R = np.linalg.norm(p1)
        ts = np.linspace(0, 1, 60)
        pts = [c + R * np.array([math.cos(a1 + da * t), math.sin(a1 + da * t)]) for t in ts]
        for a, b in zip(pts[:-1], pts[1:]):
            self._line(a, b)
        self._arrow(pts[-1], pts[-1] - pts[-2])
        self._arrow(pts[0], pts[0] - pts[1])
        am = a1 + da / 2
        # push the two-line text block out along the bisector until it clears the arc
        s = label + fmt.format(value) if inline else fmt.format(value)
        hw = 0.5 * (self.font.getbbox(s)[2] if inline else
                    max(self.font.getbbox(s)[2], self.font_lbl.getbbox(label)[2]))
        hh = (0.55 if inline else 1.15) * self.text_px
        u = np.array([math.cos(am), math.sin(am)])
        gc = c + (R + abs(u[0]) * hw + abs(u[1]) * hh + 0.8 * self.ppm * self.ss) * u
        if inline:
            self.place_text(s, gc, 0, slide_dir=u, on_part=on_part)
        else:
            tc = gc - np.array([0, 0.55 * self.text_px])
            b = self.place_text(s, tc, 0, slide_dir=u, on_part=on_part)
            self.place_text(label, ((b[0] + b[2]) / 2, b[3] + self.text_px * 0.6), 0, font=self.font_lbl,
                            force=True, on_part=on_part)
        self.records.append({"label": label, "value": round(float(value), 3)})

    def cg_symbol(self, C, r_mm=2.2):
        c = self.P(C)
        r = r_mm * self.ppm * self.ss
        bb = [c[0] - r, c[1] - r, c[0] + r, c[1] + r]
        self.dc.ellipse(bb, outline=INK, width=self.lw, fill=(255, 255, 255))
        self.da.ellipse(bb, outline=255, width=self.lw, fill=255)
        for st in (0, 180):
            self.dc.pieslice(bb, st, st + 90, fill=INK)
        self._line((c[0] - r * 1.6, c[1]), (c[0] + r * 1.6, c[1]), w=max(1, self.lw - 1))
        self._line((c[0], c[1] - r * 1.6), (c[0], c[1] + r * 1.6), w=max(1, self.lw - 1))
        self.boxes.append((bb[0], bb[1], bb[2], bb[3]))

    def title(self, en, zh, pos_px, size_mm=6.0):
        size = int(size_mm * self.ppm * self.ss)
        f_en = load_font(SANS_BI_NAMES, size)
        f_zh = load_cjk(size)
        parts = [(en + "(", f_en, False), (zh, f_zh, True), (")", f_en, False)]
        x, y = pos_px[0] * self.ss, pos_px[1] * self.ss
        x0 = x
        for s, f, shear in parts:
            bb = f.getbbox(s)
            w, h = bb[2] + 8, int(size * 1.4)
            im = Image.new("L", (w + int(size * 0.3), h), 0)
            ImageDraw.Draw(im).text((0, int(size * 0.05)), s, font=f, fill=255)
            if shear:   # synthetic italic for CJK
                k = 0.22
                im = im.transform(im.size, Image.AFFINE, (1, k, -k * h * 0.6, 0, 1, 0), resample=Image.BICUBIC)
            self.col.paste(Image.new("RGB", im.size, TITLE), (int(x), int(y)), im)
            self.alp.paste(Image.new("L", im.size, 255), (int(x), int(y)), im)
            x += bb[2] + (2 if not shear else size * 0.08)
        uy = y + size * 1.32
        self.dc.line([(x0, uy), (x, uy)], fill=TITLE, width=max(2, int(size * 0.06)))
        self.da.line([(x0, uy), (x, uy)], fill=255, width=max(2, int(size * 0.06)))
        self.boxes.append((x0, y, x, uy))

    # ------------------------------------------------------------ finalize
    def finalize(self):
        if self.pending:
            self.flush_texts()
        H, W = self.base.shape[:2]
        col = np.asarray(self.col.resize((W, H), Image.LANCZOS), float) / 255.0
        a = np.asarray(self.alp.resize((W, H), Image.LANCZOS), float)[..., None] / 255.0
        a = np.clip(a, 0, 1)
        col = np.clip(col, 0, 1)
        out = self.base * (1 - a) + col
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
