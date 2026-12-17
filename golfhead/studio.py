"""Studio (product-photo) colour render of the head: same SDF as the engineering views.

Everything is procedural and local (no texture files, no external services):
  * materials : gloss black PVD body, clear-coated carbon-twill crown, gunmetal face with
                painted score lines and fine milling, polished screws, graphite shaft + ferrule
  * lighting  : a dark studio (black flags) with a white floor sweep, a large overhead soft-box,
                two tall strip lights and a front fill card -- the reflections of these on the
                glossy black surfaces are what reveal the shape, as in catalogue photos
  * shading   : metal / dielectric / clear-coat with Schlick Fresnel, roughness-blurred
                reflections of the analytic studio, ambient occlusion, ACES tone mapping
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .render import (trace, classify, ambient_occlusion, _norm, M_BODY, M_CROWN, M_FACE, M_INSERT,
                     M_GRAPHIC, M_PORT, M_SCREW, M_BORE, M_PANEL, M_RIB)
M_SHAFT, M_FERRULE = 11, 12

# base colour (linear), metal 0/1, roughness, clear coat, texture
PRESETS = {
    "stealth": {      # gloss black PVD + carbon crown, as on current tour drivers
        M_BODY: dict(base=(0.045, 0.046, 0.05), metal=1, rough=0.12),
        M_CROWN: dict(base=(0.02, 0.021, 0.024), metal=0, rough=0.35, coat=1, tex="carbon"),
        M_FACE: dict(base=(0.30, 0.31, 0.33), metal=1, rough=0.30, tex="face"),
        M_INSERT: dict(base=(0.25, 0.26, 0.28), metal=1, rough=0.34, tex="face"),
        M_GRAPHIC: dict(base=(0.30, 0.31, 0.34), metal=1, rough=0.32),
        M_PANEL: dict(base=(0.12, 0.122, 0.13), metal=1, rough=0.42),
        M_RIB: dict(base=(0.07, 0.072, 0.08), metal=1, rough=0.38),
        M_PORT: dict(base=(0.02, 0.02, 0.02), metal=0, rough=0.6),
        M_SCREW: dict(base=(0.70, 0.71, 0.73), metal=1, rough=0.16),
        M_BORE: dict(base=(0.01, 0.01, 0.01), metal=0, rough=0.8),
        M_SHAFT: dict(base=(0.015, 0.015, 0.017), metal=0, rough=0.25, coat=1),
        M_FERRULE: dict(base=(0.01, 0.01, 0.01), metal=0, rough=0.3, coat=1),
    },
    "titanium": {     # polished titanium body, carbon crown, satin silver face
        M_BODY: dict(base=(0.56, 0.57, 0.59), metal=1, rough=0.14),
        M_CROWN: dict(base=(0.02, 0.021, 0.024), metal=0, rough=0.35, coat=1, tex="carbon"),
        M_FACE: dict(base=(0.52, 0.53, 0.55), metal=1, rough=0.30, tex="face"),
        M_INSERT: dict(base=(0.46, 0.47, 0.49), metal=1, rough=0.34, tex="face"),
        M_GRAPHIC: dict(base=(0.05, 0.06, 0.08), metal=1, rough=0.25),
        M_PANEL: dict(base=(0.30, 0.31, 0.33), metal=1, rough=0.40),
        M_RIB: dict(base=(0.08, 0.085, 0.10), metal=1, rough=0.35),
        M_PORT: dict(base=(0.02, 0.02, 0.02), metal=0, rough=0.6),
        M_SCREW: dict(base=(0.70, 0.71, 0.73), metal=1, rough=0.16),
        M_BORE: dict(base=(0.01, 0.01, 0.01), metal=0, rough=0.8),
        M_SHAFT: dict(base=(0.015, 0.015, 0.017), metal=0, rough=0.25, coat=1),
        M_FERRULE: dict(base=(0.01, 0.01, 0.01), metal=0, rough=0.3, coat=1),
    },
}

# camera presets: direction from the head toward the eye, up hint, image aspect (H / W)
SHOTS = {
    "hero": dict(d=(-0.62, -0.78, 0.42), up=(0, 0, 1), aspect=0.72, fill=0.85),
    "crown": dict(d=(0.22, 0.30, 0.93), up=(-0.55, 1.0, 0.0), aspect=0.72, fill=1.0),
    "toe": dict(d=(-0.97, -0.12, 0.22), up=(0, 0, 1), aspect=0.72, fill=0.85),
    "face": dict(d=(0.10, -0.97, 0.22), up=(0, 0, 1), aspect=0.72, fill=0.85),
}

# the shots of reference (4), used as ControlNet conditioning for the AI render
AI_SHOTS = {
    "sole_face": dict(d=(0.30, -0.18, -0.94), up=(-1.0, 0.0, 0.0), aspect=0.72368, fill=0.95),
    "sole_back": dict(d=(0.10, 0.32, -0.94), up=(0.25, -1.0, 0.0), aspect=0.72368, fill=0.95),
    "toe": dict(d=(-0.995, 0.0, 0.08), up=(0, 0, 1), aspect=0.72368, fill=0.90),
    "crown": dict(d=(0.42, 0.0, 0.91), up=(-1.0, 0.0, 0.0), aspect=0.72368, fill=0.95),
    "face": dict(d=(0.0, -0.99, 0.12), up=(0, 0, 1), aspect=0.72368, fill=0.90),
}


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ studio
class Studio:
    """Analytic studio environment, placed relative to the camera so every shot gets the
    same catalogue lighting."""

    def __init__(self, cam):
        self.up = np.array([0, 0, 1.0])
        toward = -cam.f.copy()
        toward[2] = 0
        if np.linalg.norm(toward) < 1e-3:              # looking straight down: use the image up
            toward = -cam.u.copy()
            toward[2] = 0
        self.cf = _norm(toward)                        # horizontal direction toward the camera
        self.cr = np.cross(self.up, self.cf)
        self.box = _norm(0.35 * self.cf + self.up)     # overhead soft-box, leaning to the camera
        self.fill = _norm(self.cf + 0.35 * self.up)    # front fill card
        self.key = _norm(0.6 * self.cf + 0.5 * self.cr + 0.8 * self.up)

    def radiance(self, R, rough):
        """Studio radiance along unit directions R (n,3), blurred for roughness (n,)."""
        r = np.asarray(rough, float)
        z = R @ self.up
        az = np.arctan2(R @ self.cr, R @ self.cf)      # 0 = toward the camera
        L = 0.018 + 0.62 * _smoothstep(-0.02 - 0.3 * r, -0.22 - 0.3 * r, z)        # white floor sweep
        w = 0.03 + 0.35 * r
        L = L + 1.9 * _smoothstep(0.91 - w, 0.91 + w, R @ self.box) * (0.12 / (0.12 + r))   # soft-box
        for phi, inten, half in ((math.radians(78), 2.2, 0.07), (math.radians(-118), 1.6, 0.05)):
            d = np.angle(np.exp(1j * (az - phi)))
            ws = half + 0.45 * r
            L = L + inten * (half / ws) * _smoothstep(ws, ws * 0.45, np.abs(d)) \
                * _smoothstep(-0.12, 0.02, z) * _smoothstep(0.92, 0.78, z)           # tall strips
        L = L + 0.30 * np.exp(-(1 - R @ self.fill) / (0.06 + 0.4 * r))              # fill card
        return L

    def irradiance(self, N):
        """Diffuse light on normals N (n,3)."""
        return (0.10 + 0.85 * _smoothstep(-0.3, 1.0, N @ self.up) + 0.45 * np.clip(N @ self.key, 0, 1)
                + 0.25 * np.clip(N @ self.fill, 0, 1) + 0.25 * _smoothstep(0.0, -0.8, N @ self.up))


# ------------------------------------------------------------------ shaft
def _shaft(model, O, D):
    """Analytic ferrule + shaft on the hosel axis: (t, normal, material) per ray (inf = miss)."""
    a, c = model.axis, model.P_top
    t_best = np.full(len(O), np.inf)
    N_best = np.zeros_like(O)
    m_best = np.zeros(len(O), np.int8)
    for s0, s1, r, mat in ((0.0, 24.0, 0.5 * model.sh["hosel_outer_d_mm"] - 0.35, M_FERRULE),
                           (24.0, 1500.0, 4.5, M_SHAFT)):
        w = O - c
        dp = D - np.outer(D @ a, a)
        wp = w - np.outer(w @ a, a)
        A = (dp * dp).sum(1)
        B = 2 * (wp * dp).sum(1)
        C = (wp * wp).sum(1) - r * r
        disc = B * B - 4 * A * C
        ok = (disc > 0) & (A > 1e-12)
        t = np.where(ok, (-B - np.sqrt(np.where(ok, disc, 0))) / (2 * np.where(ok, A, 1)), np.inf)
        P = O + D * np.where(np.isfinite(t), t, 0)[:, None]
        s = (P - c) @ a
        ok &= (t > 0) & (s >= s0) & (s <= s1) & (t < t_best)
        t_best = np.where(ok, t, t_best)
        Nn = P - c - np.outer(s, a)
        N_best[ok] = Nn[ok] / np.linalg.norm(Nn[ok], axis=1, keepdims=True)
        m_best[ok] = mat
    return t_best, N_best, m_best


# ------------------------------------------------------------------ textures
def _carbon(P, R, tow=2.1):
    """2x2 twill carbon weave (45 deg) seen under clear coat: albedo per point.  The tows
    light up when the reflection runs across their fibres, which gives the checker shimmer."""
    s2 = math.sqrt(0.5)
    u = (P[:, 0] + P[:, 1]) * s2 / tow
    v = (P[:, 1] - P[:, 0]) * s2 / tow
    i, j = np.floor(u), np.floor(v)
    warp = np.mod(i - j, 4) < 2
    across = np.where(warp, v - j, u - i)
    prof = np.sin(np.pi * across) ** 0.7                       # tow cross-section (dark gaps)
    along = np.where(warp[:, None], np.array([s2, s2]), np.array([-s2, s2]))
    rp = R[:, :2] / np.maximum(np.linalg.norm(R[:, :2], axis=1, keepdims=True), 1e-6)
    sheen = 1 - np.abs((rp * along).sum(1)) ** 2               # reflection across the fibres
    jitter = 0.85 + 0.3 * np.mod(np.sin(i * 12.9898 + j * 78.233) * 43758.5453, 1.0)   # per-tow variation
    return 0.012 + 0.042 * prof * sheen ** 2 * jitter


def _face_detail(model, P):
    """Painted score lines (mask 0..1) and concentric milling (brightness factor) on the face."""
    x, z = P[:, 0], P[:, 2]
    inside = model.lookup2d(model.face_xz, model.face_axes, x, z)        # < 0 inside the face outline
    dz = z - model.z_fc
    pitch = 3.6
    k = np.round(dz / pitch)
    dist = np.abs(dz - k * pitch)
    half_w = 31.0 - 2.4 * np.abs(k)
    lines = (_smoothstep(0.34, 0.20, dist) * (np.abs(k) <= 5)
             * _smoothstep(half_w, half_w - 1.5, np.abs(x - model.x_fc))
             * _smoothstep(-model.sh["face_insert_inset_mm"] - 2.0, -model.sh["face_insert_inset_mm"] - 4.0, inside))
    rr = np.hypot(x - model.x_fc, dz)
    mill = 1.0 + 0.02 * np.sin(rr * (2 * np.pi / 0.45))
    return lines, mill


# ------------------------------------------------------------------ shading
def _aces(x):
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def render_studio(model, cam, ss=2, preset="stealth", exposure=1.0, maps=False):
    """Perspective studio render.  Returns HxWx3 float (display-referred, 0..1), or with
    maps=True also a dict of ControlNet conditioning images (depth, normal, mask)."""
    mats = PRESETS[preset]
    buf = trace(model, cam, ss=ss)
    H, W, sub = buf["H"], buf["W"], buf["cam"]
    hit = buf["hit"].copy()
    depth = np.where(hit, buf["depth"], np.inf)
    P = buf["P"].copy()
    N = buf["N"].copy()
    D = buf["D"].copy()
    mat = np.zeros((H, W), np.int8)
    # shaft (analytic), merged by depth, in row chunks
    for y0 in range(0, H, 256):
        yy, xx = np.mgrid[y0:min(H, y0 + 256), 0:W]
        O, Dr = sub.rays(yy.ravel().astype(float), xx.ravel().astype(float))
        t, Ns, ms = _shaft(model, O, Dr)
        dch = depth[y0:y0 + 256].ravel()
        win = np.isfinite(t) & (t < dch)
        if win.any():
            idx = np.nonzero(win)[0]
            ry, rx = yy.ravel()[idx], xx.ravel()[idx]
            hit[ry, rx] = True
            depth[ry, rx] = t[idx]
            P[ry, rx] = O[idx] + Dr[idx] * t[idx, None]
            N[ry, rx] = Ns[idx]
            D[ry, rx] = Dr[idx]
            mat[ry, rx] = ms[idx]
    head = buf["hit"] & (mat == 0)
    # smoother normals on the head for clean reflections
    if head.any():
        N[head] = model.normal(P[head], eps=model.h_cur * 1.0)
        mat[head] = classify(model, P[head], N[head])
    # background (1x): white sweep + soft contact shadow of the head's true plan footprint
    # (the SDF projected onto z = 0, hosel included), padded wide enough for the soft tail
    hm = model.h_cur
    pad = int(90 / hm)
    foot = np.pad((model.F < 0).any(2), pad)
    dplan = ndi.distance_transform_edt(~foot) * hm
    gx = model.xs[0] - pad * hm + hm * np.arange(foot.shape[0])
    gy = model.ys[0] - pad * hm + hm * np.arange(foot.shape[1])
    shadow_map = 0.55 * np.exp(-dplan / 2.5) + 0.18 * np.exp(-dplan / 14.0)
    yb, xb = np.mgrid[0:cam.H, 0:cam.W]
    Ob, Db = cam.rays(yb.ravel().astype(float), xb.ravel().astype(float))
    down = Db[:, 2] < -1e-6
    tg = np.where(down, -Ob[:, 2] / np.where(down, Db[:, 2], -1.0), 0.0)
    G = Ob + Db * tg[:, None]
    shadow = ndi.map_coordinates(np.clip(shadow_map, 0, 0.62), [(G[:, 0] - gx[0]) / hm, (G[:, 1] - gy[0]) / hm],
                                 order=1, mode="constant", cval=0.0) * down
    del Ob, Db, G
    bg = (0.985 - 0.06 * (yb / cam.H) ** 1.5) * (1 - shadow.reshape(cam.H, cam.W))
    img = np.repeat(np.repeat(bg, ss, 0), ss, 1)
    img = np.repeat(img[..., None], 3, -1)
    # surface shading
    sel = hit
    Ph, Nh, Dh, mh = P[sel], N[sel], D[sel], mat[sel]
    st = Studio(sub)
    V = -Dh
    cosv = np.clip((Nh * V).sum(1), 0, 1)
    R = Dh - 2 * (Dh * Nh).sum(1, keepdims=True) * Nh
    ao = np.ones(len(Ph))
    hh = mh < M_SHAFT
    ao[hh] = ambient_occlusion(model, Ph[hh], Nh[hh])
    aor = (0.45 + 0.55 * ao)[:, None]
    base = np.array([mats[k]["base"] for k in mh], float)
    metal = np.array([mats[k]["metal"] for k in mh], float)[:, None]
    rough = np.array([mats[k]["rough"] for k in mh], float)
    coat = np.array([mats[k].get("coat", 0) for k in mh], float)[:, None]
    # textures
    crown = mh == M_CROWN
    if crown.any():
        base[crown] = _carbon(Ph[crown], R[crown])[:, None] * np.array([1.0, 1.02, 1.12])
    face = (mh == M_FACE) | (mh == M_INSERT)
    paint = np.zeros(len(Ph))
    if face.any():
        lines, mill = _face_detail(model, Ph[face])
        base[face] *= mill[:, None]
        paint[face] = lines
    env = st.radiance(R, rough)[:, None]
    E = st.irradiance(Nh)[:, None]
    F0 = np.where(metal > 0.5, base, 0.04)
    F = F0 + (1 - F0) * ((1 - cosv) ** 5)[:, None]
    col = np.where(metal > 0.5, F * env * aor, base * E * ao[:, None] + F * env * aor)
    # clear coat over the base layer (carbon crown, shaft): sharp reflections on top
    Fc = (0.04 + 0.96 * (1 - cosv) ** 5)[:, None]
    env_c = st.radiance(R, np.full(len(R), 0.03))[:, None]
    col = np.where(coat > 0, col * (1 - Fc) + Fc * env_c * aor, col)
    # painted score lines (white dielectric) on the face
    p = paint[:, None]
    col = col * (1 - p) + p * (0.45 * E * ao[:, None] + 0.04 * env * aor)
    col = _aces(col * 1.35 * exposure) ** (1 / 2.2)
    img[sel] = col
    out_maps = None
    if maps:
        d = depth[sel]
        dn = np.zeros((H, W))
        dn[sel] = (d.max() - d) / max(d.max() - d.min(), 1e-6) * 0.9 + 0.1      # near = bright
        nc = np.tile(np.array([0.5, 0.5, 1.0]), (H, W, 1))
        nc[sel] = np.stack([Nh @ sub.r, Nh @ sub.u, -(Nh @ sub.f)], 1) * 0.5 + 0.5
        # conditioning holds the head only, not the analytic shaft: mask = head silhouette for IoU
        out_maps = dict(depth=dn, normal=nc, mask=hit.astype(float))
    if ss > 1:
        img = img.reshape(cam.H, ss, cam.W, ss, 3).mean((1, 3))
        if maps:
            for k, v in out_maps.items():
                s = v.shape[2:]
                out_maps[k] = v.reshape((cam.H, ss, cam.W, ss) + s).mean((1, 3))
    return (np.clip(img, 0, 1), out_maps) if maps else np.clip(img, 0, 1)
