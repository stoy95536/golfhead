"""Software renderer: sphere tracing of the sampled SDF + shading + feature lines.

Pure numpy/scipy, runs fully offline.  Orthographic cameras for the engineering
views (measurable), perspective camera for the presentation render.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage as ndi

# material ids
M_BG, M_BODY, M_CROWN, M_FACE, M_INSERT, M_GRAPHIC, M_PORT, M_SCREW, M_BORE, M_PANEL, M_RIB = range(11)


def _norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Camera:
    def __init__(self, forward, up, center, px_mm, W, H, ortho=True, fov_deg=30.0, eye=None):
        self.f = _norm(forward)
        up = _norm(up)
        self.r = _norm(np.cross(self.f, up))
        self.u = np.cross(self.r, self.f)
        self.center = np.asarray(center, float)
        self.px = px_mm          # mm per pixel (ortho)
        self.W, self.H = int(W), int(H)
        self.ortho = ortho
        self.fov = math.radians(fov_deg)
        self.eye = None if eye is None else np.asarray(eye, float)

    def project(self, P):
        """world -> pixel (x right, y down)."""
        P = np.atleast_2d(np.asarray(P, float))
        if self.ortho:
            d = P - self.center
            x = d @ self.r / self.px + self.W / 2
            y = -(d @ self.u) / self.px + self.H / 2
            return np.stack([x, y], -1)
        d = P - self.eye
        z = d @ self.f
        s = (self.H / 2) / math.tan(self.fov / 2)
        return np.stack([(d @ self.r) / z * s + self.W / 2, -(d @ self.u) / z * s + self.H / 2], -1)

    def rays(self, ys, xs):
        """ray origins/dirs for pixel centres (arrays of pixel coords)."""
        if self.ortho:
            O = (self.center + np.outer(xs + 0.5 - self.W / 2, self.r) * self.px
                 - np.outer(ys + 0.5 - self.H / 2, self.u) * self.px - self.f * 400.0)
            D = np.broadcast_to(self.f, O.shape).copy()
            return O, D
        s = (self.H / 2) / math.tan(self.fov / 2)
        D = (np.outer((xs + 0.5 - self.W / 2) / s, self.r) - np.outer((ys + 0.5 - self.H / 2) / s, self.u)
             + self.f)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        O = np.broadcast_to(self.eye, D.shape).copy()
        return O, D


def _box_hit(O, D, lo, hi):
    inv = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
    t0 = (lo - O) * inv
    t1 = (hi - O) * inv
    tmin = np.minimum(t0, t1).max(1)
    tmax = np.maximum(t0, t1).min(1)
    return np.maximum(tmin, 0), tmax


def trace(model, cam, ss=1, verbose=True):
    """Return per-pixel buffers at supersampled resolution."""
    t0 = time.time()
    W, H = cam.W * ss, cam.H * ss
    sub = Camera(cam.f, cam.u, cam.center, cam.px / ss, W, H, cam.ortho, math.degrees(cam.fov), cam.eye)
    lo = model.origin + model.h
    hi = model.origin + model.h * (np.array(model.F.shape) - 2)
    # restrict to the projected bounding box of the grid
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pc = sub.project(corners)
    x0, y0 = np.clip(np.floor(pc.min(0)).astype(int) - 2, 0, [W, H])
    x1, y1 = np.clip(np.ceil(pc.max(0)).astype(int) + 2, 0, [W, H])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    yy, xx = yy.ravel(), xx.ravel()
    O, D = sub.rays(yy.astype(float), xx.astype(float))
    tn, tf = _box_hit(O, D, lo, hi)
    valid = tn < tf
    n = O.shape[0]
    t = tn.copy()
    dmin = np.full(n, 99.0)
    hit = np.zeros(n, bool)
    act = np.nonzero(valid)[0]
    it = 0
    while act.size and it < 400:
        P = O[act] + D[act] * t[act, None]
        d = model.sample(P, order=1)
        dmin[act] = np.minimum(dmin[act], d)
        h = d < 0.01
        hit[act[h]] = True
        t[act] += np.where(h, 0.0, np.clip(d * 0.85, 0.012, 4.0))
        keep = (~h) & (t[act] < tf[act])
        act = act[keep]
        it += 1
    # refine on cubic field (a few secant-free sphere steps, can move backward)
    hi_ = np.nonzero(hit)[0]
    for _ in range(4):
        P = O[hi_] + D[hi_] * t[hi_, None]
        d = model.sample(P, order=3)
        t[hi_] += d * 0.9
    P = O[hi_] + D[hi_] * t[hi_, None]
    N = model.normal(P)
    if verbose:
        print(f"[trace] {W}x{H} rays={valid.sum()} hits={hi_.size} iters={it} {time.time() - t0:.1f}s", flush=True)
    buf = {
        "W": W, "H": H, "cam": sub,
        "hit": np.zeros((H, W), bool), "depth": np.full((H, W), np.inf),
        "P": np.zeros((H, W, 3)), "N": np.zeros((H, W, 3)), "dmin": np.full((H, W), 99.0),
        "D": np.zeros((H, W, 3)),
    }
    ys_, xs_ = yy[hi_], xx[hi_]
    buf["hit"][ys_, xs_] = True
    buf["depth"][ys_, xs_] = t[hi_]
    buf["P"][ys_, xs_] = P
    buf["N"][ys_, xs_] = N
    buf["D"][yy, xx] = D
    buf["dmin"][yy, xx] = dmin
    return buf


def ambient_occlusion(model, P, N):
    ao = np.zeros(len(P))
    w = 1.0
    for dist in (0.4, 0.8, 1.3, 2.5, 5.0):
        d = model.sample(P + N * dist, order=3)
        ao += w * np.clip(dist - d, 0, None) / dist
        w *= 0.6
    return np.clip(1.0 - 0.55 * ao, 0.0, 1.0)


def classify(model, P, N):
    """Material id per hit point (pure geometry rules)."""
    sh = model.sh
    mat = np.full(len(P), M_BODY, np.int8)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    # face
    fs = model.face_sdf(x, y, z)
    fxz = model.lookup2d(model.face_mat, model.face_axes, x, z)
    on_face = (np.abs(fs) < 0.8) & (fxz < 0)
    mat[on_face] = M_FACE
    mat[on_face & (fxz < -sh["face_insert_inset_mm"])] = M_INSERT
    # crown panel
    if sh["crown_panel"].get("enabled", True):
        cp = model.lookup2d(model.crown_panel_xy, model.plan_axes, x, y)
        crown = (cp < 0) & (N[:, 2] > 0.05) & (z > 0.45 * model.g["sc_mm"]) & ~on_face
        mat[crown] = M_CROWN
    # sole graphics
    zl = sh["equator_mid_mm"] - 2
    pn = getattr(model, "panels", None)
    below = (z < zl) & (N[:, 2] < 0.2) & ~on_face
    if pn:
        mat[(model.panel_sdf(x, y, "facet") < 0.02) & below] = M_PANEL
        toe = (N[:, 0] < -0.45) & (x < pn["xmid"]) & ~on_face
        mat[(model.skirt_sdf(y, z, "panel") < 0.02) & toe] = M_PANEL
    if sh["sole_graphics"].get("enabled", True):
        gx = model.graphics_sdf(x, y)
        mat[(gx < 0.02) & below] = M_GRAPHIC
    if pn:
        mat[(model.panel_sdf(x, y, "rib") < 0.02) & below] = M_RIB
        mat[(model.panel_sdf(x, y, "slot") < 0.02) & below] = M_RIB
        mat[(model.skirt_sdf(y, z, "rib") < 0.02) & toe] = M_RIB
    # weight port & screw
    if getattr(model, "port", None):
        from .sdf import polygon_sdf
        cx, cy = model.port["center"]
        r = np.hypot(x - cx, y - cy)
        dh = polygon_sdf(x, y, model.port["hex"])
        zb = model.port["zb"]
        mat[(dh < 0.05) & (z > zb + 0.15) & (z < model.port["z_floor"] + 1)] = M_PORT
        mat[(r < sh["weight_port"]["screw_d_mm"] / 2 + 0.05) & (z > zb + 1.0) & (z < model.port["z_floor"])] = M_SCREW
    # hosel bore & sole port interior
    a = model.axis
    rel = P - model.P_top
    along = rel @ a
    rad = np.linalg.norm(rel - np.outer(along, a), axis=1)
    mat[(rad < model.Ri + 0.15) & (along < -0.3)] = M_BORE
    hp = getattr(model, "hosel_port", None)
    if hp:
        from .sdf import polyline_dist
        zl = model.lookup2d(model.zsole, (model.xs, model.ys), x, y)
        cap = polyline_dist(x, y, list(hp["seg"])) - hp["r"]
        in_port = (cap < 0.08) & (z < zl + hp["depth"] + 0.3)
        mat[in_port] = M_PORT
        rs = np.hypot(x - hp["center"][0], y - hp["center"][1])
        mat[in_port & (rs < hp["rs"] + 0.08) & (z > zl + hp["recess"] - 0.6)] = M_SCREW
    return mat


# ----------------------------------------------------------------------------
ENG_ALBEDO = {M_BODY: 0.97, M_CROWN: 0.50, M_FACE: 0.88, M_INSERT: 0.93, M_GRAPHIC: 0.66,
              M_PORT: 0.50, M_SCREW: 0.62, M_BORE: 0.35, M_PANEL: 0.84, M_RIB: 0.72}
ENG_SPEC = {M_BODY: 0.45, M_CROWN: 0.55, M_FACE: 0.18, M_INSERT: 0.15, M_GRAPHIC: 0.15,
            M_PORT: 0.25, M_SCREW: 0.5, M_BORE: 0.1, M_PANEL: 0.2, M_RIB: 0.2}


def shade_engineering(model, buf):
    """Grey, CAD-style shading tuned to resemble the reference figure."""
    H, W = buf["H"], buf["W"]
    cam = buf["cam"]
    hit = buf["hit"]
    P = buf["P"][hit]
    N = buf["N"][hit]
    D = buf["D"][hit]
    mat = classify(model, P, N)
    ao = ambient_occlusion(model, P, N)
    V = -D
    upw = np.array([0, 0, 1.0])
    L1 = _norm(-0.35 * cam.r + 0.75 * cam.u + 0.55 * (-cam.f))
    L2 = _norm(0.6 * cam.r - 0.2 * cam.u + 0.6 * (-cam.f))
    ndl1 = np.clip(N @ L1, 0, 1)
    ndl2 = np.clip(N @ L2, 0, 1)
    hemi = 0.5 + 0.5 * (N @ upw)
    ndv = np.clip((N * V).sum(1), 0, 1)
    alb = np.vectorize(ENG_ALBEDO.get)(mat)
    ks = np.vectorize(ENG_SPEC.get)(mat)
    Rf = D - 2 * (D * N).sum(1, keepdims=True) * N
    # studio environment: bright soft-box above/behind the camera, darker horizon
    e_up = Rf @ cam.u
    env = 0.25 + 0.75 * np.clip(0.5 + 0.9 * e_up, 0, 1) ** 1.6
    spec = (np.clip(Rf @ L1, 0, 1) ** 40) * 0.9 + (np.clip(Rf @ L2, 0, 1) ** 18) * 0.25
    rim = (1 - ndv) ** 2
    diff = alb * (0.30 + 0.55 * ndl1 + 0.20 * ndl2 + 0.15 * hemi) * (0.6 + 0.4 * ao)
    col = diff * (1 - ks * 0.6) + ks * (0.55 * env + spec) * (0.6 + 0.4 * ao)
    col *= (1 - 0.18 * rim)
    col = (1 - np.exp(-2.1 * col)) / (1 - np.exp(-2.1))   # exposure / tone curve
    img = np.ones((H, W))
    img[hit] = np.clip(col, 0, 1)
    matimg = np.zeros((H, W), np.int8)
    matimg[hit] = mat
    buf["mat"] = matimg
    return img


def feature_lines(model, buf, line_px=1.6):
    """Silhouette + crease + material boundary lines (screen space)."""
    hit = buf["hit"]
    N = buf["N"]
    depth = np.where(hit, buf["depth"], 1e4)
    mat = buf["mat"]
    px = buf["cam"].px
    e = np.zeros(hit.shape, float)

    def nb(a, dy, dx):
        return np.roll(np.roll(a, dy, 0), dx, 1)

    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        h2 = nb(hit, dy, dx)
        sil = hit != h2
        dd = np.abs(depth - nb(depth, dy, dx))
        jump = hit & h2 & (dd > 6 * px + 0.25)
        cosang = (N * nb(N, dy, dx)).sum(-1)
        crease = hit & h2 & (cosang < 0.80)
        mb = hit & h2 & (mat != nb(mat, dy, dx))
        e = np.maximum(e, sil * 1.0)
        e = np.maximum(e, jump * 1.0)
        e = np.maximum(e, crease * 0.75)
        e = np.maximum(e, mb * 0.8)
    # thicken + antialias
    r = max(line_px / 2 - 0.5, 0)
    if r > 0:
        e = ndi.grey_dilation(e, footprint=_disk(r))
    e = ndi.gaussian_filter(e, 0.55)
    return np.clip(e, 0, 1)


def _disk(r):
    k = int(math.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return (xx * xx + yy * yy) <= r * r + 0.25


def coverage(buf):
    px = buf["cam"].px
    a = np.clip(0.5 - buf["dmin"] / px, 0, 1)
    a[buf["hit"]] = 1.0
    return a


def render_engineering(model, cam, ss=2, line_px=2.0, line_gray=0.18):
    buf = trace(model, cam, ss=ss)
    img = shade_engineering(model, buf)
    lines = feature_lines(model, buf, line_px=line_px * ss)
    img = img * (1 - lines) + line_gray * lines
    if ss > 1:
        H, W = cam.H, cam.W
        img = img.reshape(H, ss, W, ss).mean((1, 3))
    return np.clip(img, 0, 1), buf
