"""View definitions (orthographic, as in the reference sheet) and per-view annotation layouts."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .render import Camera, render_engineering, coverage
from .studio import render_studio, SHOTS, AI_SHOTS
from .annotate import Annotator

# forward (camera looks along), up  -- image orientation matches the reference sheet
VIEWS = {
    "crown": dict(f=(0, 0, -1), u=(0, 1, 0), en="Crown View", zh="頂部視角"),
    "toe":   dict(f=(1, 0, 0), u=(0, 0, 1), en="Toe View", zh="頭部視角"),
    "face":  dict(f=(0, 1, 0), u=(0, 0, 1), en="Face View", zh="擊球面視角"),
    "hosel": dict(f=(-1, 0, 0), u=(0, 0, 1), en="Hosel View", zh="桿部視角"),
    "sole":  dict(f=(0, 0, 1), u=(0, -1, 0), en="Sole View", zh="底部視角"),
    "back":  dict(f=(0, -1, 0), u=(0, 0, 1), en="Back View", zh="背部視角"),
}


def make_camera(view, model, extent, px_per_mm):
    """extent = (h0, h1, v0, v1) in view-plane mm (h along image-right, v along image-up)."""
    v = VIEWS[view]
    f, u = np.array(v["f"], float), np.array(v["u"], float)
    r = np.cross(f, u)
    h0, h1, v0, v1 = extent
    c = r * (h0 + h1) / 2 + u * (v0 + v1) / 2
    c = c + f * float((model.origin + model.h_cur * np.array(model.F.shape) / 2) @ f)
    W = int(round((h1 - h0) * px_per_mm))
    H = int(round((v1 - v0) * px_per_mm))
    return Camera(f, u, c, 1.0 / px_per_mm, W, H)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def toe_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Toe view with CG-D(A/B/C) and CG-H(A/B/C/D) laid out as in the reference."""
    m = model.meas
    cg = model.cgd
    C, S = cg["CG"], cg["SS"]
    FBp, FTp = cg["face_bottom"], cg["face_top"]
    y_le, y_back, sc = m["y_le"], m["y_back"], m["SC"]
    LE = np.array(m["le_point"])
    # view plane: image-right = -y, up = z ; h = -y
    off = dict(hC=16.0, hA=36.0, hB=58.0, hD=66.0, dA=36.0, dC=15.0, dB=14.0)
    ext = (-y_back - 14, -y_le + off["hD"] + 30, -off["dA"] - 16, sc + off["dB"] + 26)
    cam = make_camera("toe", model, ext, px_per_mm)
    img, buf = render_engineering(model, cam, ss=ss, line_px=line_px)
    cov = coverage(buf)
    if ss > 1:
        cov = cov.reshape(cam.H, ss, cam.W, ss).mean((1, 3))
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm,
                  line_px=line_px * 0.9, occupied_mask=cov > 0.02)
    ydir, zdir = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    x0 = C[0]
    # datum lines: ground line and shaft axis (projects to y = 0)
    A.polyline_world([(x0, y_back + 4, 0), (x0, y_le - off["hD"] - 6, 0)], w=1)
    A.polyline_world([(x0, 0, -off["dC"] - 4), (x0, 0, sc + 4)], w=1, dash=(6, 1.2))
    # face normal / tangent at the sweet spot (in the view plane)
    n = cg["n_SS"].copy(); n[0] = 0; n = _unit(n)
    t_up = _unit(FTp - S); t_up[0] = 0; t_up = _unit(t_up)
    # CG-D(A): CG -> leading edge, horizontal, below ground
    A.dim(C, (x0, y_le, LE[2]), -ydir, -zdir, C[2] + off["dA"], cg["cg_d_a"], "CG-D(A)")
    # CG-D(C): CG -> shaft axis, horizontal, just below ground
    A.dim(C, (x0, 0.0, 0.0), -ydir, -zdir, C[2] + off["dC"], cg["cg_d_c"], "CG-D(C)")
    # CG-H(C): ground -> CG, vertical, in front of the face
    A.dim(C, (x0, C[1], 0.0), zdir, -ydir, (C[1] - y_le) + off["hC"], cg["cg_h_c"], "CG-H(C)")
    # CG-H(B): ground -> sweet spot (CG projected on the face along the face normal)
    A.dim(S, (x0, S[1], 0.0), zdir, -ydir, (S[1] - y_le) + off["hB"], cg["cg_h_b"], "CG-H(B)")
    # CG-H(A): along the face, face bottom edge -> sweet spot
    A.dim(FBp, S, _unit(S - FBp), n, off["hA"], cg["cg_h_a"], "CG-H(A)")
    # CG-H(D): along the face, sweet spot -> face top edge
    A.dim(S, FTp, _unit(FTp - S), n, off["hD"], cg["cg_h_d"], "CG-H(D)")
    # CG-D(B): CG -> sweet spot along the face normal, dimension above the crown
    sB = (sc + off["dB"] - C[2]) / t_up[2]
    A.dim(C, S, -n, t_up, sB, cg["cg_d_b"], "CG-D(B)")
    A.cg_symbol(C)
    A.title(VIEWS["toe"]["en"], VIEWS["toe"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


def crown_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Crown (top) view with CG-L(B), CG-Angle and the FA leader, laid out as in the reference."""
    m = model.meas
    cg = model.cgd
    C = cg["CG"]
    LE = np.array(m["le_point"])
    y_le, y_back = m["y_le"], m["y_back"]
    x_toe, x_hext = m["x_toe"], m["x_hosel_ext"]
    zc = C[2]
    xdir = np.array([1.0, 0, 0])
    foot = np.array([cg["axis_foot"][0], 0.0, zc])     # CG's foot on the shaft axis (plan)
    dcg = _unit(C - foot)
    o_lb = np.array([-dcg[1], dcg[0], 0.0])            # perpendicular, toward the back / heel
    if o_lb[1] < 0:
        o_lb = -o_lb
    # CG-L(B) dimension line just clear of the planform on the back-heel side
    plan = np.array(model.planform)
    s_lb = float(((plan - foot[:2]) @ o_lb[:2]).max()) + 8.0
    # CG-Angle arc centred on the foot, landing outside the toe
    r_ang = (foot[0] - x_toe) + 38.0
    Q2 = C + o_lb * s_lb
    # view plane: image-right = +x (heel/hosel), up = +y (back); face at the bottom
    ext = (foot[0] - r_ang - 34, max(x_hext, foot[0] + o_lb[0] * s_lb) + 22,
           y_le - 42, max(y_back, Q2[1], r_ang * dcg[1]) + 22)
    cam = make_camera("crown", model, ext, px_per_mm)
    img, buf = render_engineering(model, cam, ss=ss, line_px=line_px)
    cov = coverage(buf)
    if ss > 1:
        cov = cov.reshape(cam.H, ss, cam.W, ss).mean((1, 3))
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm,
                  line_px=line_px * 0.9, occupied_mask=cov > 0.02)
    # shaft axis in plan (y = 0) from the hosel centre out to the angle arc; foot -> CG line out to the arc
    A.polyline_world([(model.P_top[0], 0, zc), (foot[0] - r_ang - 2, 0, zc)], w=1)
    A.polyline_world([foot, foot + dcg * (r_ang + 2)], w=1)
    # CG-L(B): aligned with foot -> CG, offset to the back-heel side, text toward the head
    A.dim(foot, C, dcg, o_lb, s_lb, cg["cg_l_b"], "CG-L(B)", text_side=-1, stack=True)
    # CG-Angle: shaft-axis line (toward the toe) -> CG line
    A.angle_dim(foot, -xdir, dcg, r_ang, cg["cg_angle_deg"], "CG-Angle")
    # FA leader from the leading edge
    fa = round(m["face_angle_deg"], 1)
    knee = LE + np.array([-14.0, -26.0, 0])
    end = knee + np.array([-8.0, 0, 0])
    A.polyline_world([LE, knee, end], w=1)
    s_fa = f"FA ={fa:g}"
    e = A.P(end)
    A.place_text(s_fa, (e[0] - A.font.getbbox(s_fa)[2] / 2 - 0.8 * A.ppm * A.ss, e[1]), 0, force=True)
    A.records.append({"label": "FA", "value": fa})
    A.cg_symbol(C)
    A.title(VIEWS["crown"]["en"], VIEWS["crown"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


def face_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Face view with HeT, SHe, CG-L(A) and Lie, laid out as in the reference."""
    m = model.meas
    g = model.g
    cg = model.cgd
    C = cg["CG"]
    a = model.axis                                     # shaft axis, rises toward +x at the lie angle
    she = g["she_mm"]
    TOE = np.array(m["toe_point"])
    HEEL = np.array([m["x_heel_she"], 0.0, she])       # heel point at SHe height (HeT datum)
    O = np.zeros(3)                                    # shaft axis meets the ground
    foot = cg["axis_foot"]                             # CG's foot on the shaft axis
    x_toe, x_hext, sc = m["x_toe"], m["x_hosel_ext"], m["SC"]
    off = dict(het=16.0, she=12.0)
    r_lie = x_hext + 8.0
    # CG-L(A) dimension line pushed up the axis until it clears the hosel top
    s_la = float((model.P_top - C) @ a) + 7.0
    top = max(sc, (C + a * s_la)[2], (foot + a * s_la)[2])
    # view plane: image-right = +x (heel/hosel), up = z
    ext = (x_toe - 16, max(x_hext, r_lie, HEEL[0] + off["she"]) + 30, -off["het"] - 14, top + 22)
    cam = make_camera("face", model, ext, px_per_mm)
    img, buf = render_engineering(model, cam, ss=ss, line_px=line_px)
    cov = coverage(buf)
    if ss > 1:
        cov = cov.reshape(cam.H, ss, cam.W, ss).mean((1, 3))
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm,
                  line_px=line_px * 0.9, occupied_mask=cov > 0.02)
    xdir, zdir = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    # datum lines: ground near the heel (Lie base) and the shaft axis
    A.polyline_world([(HEEL[0] - 10, 0, 0), (r_lie + 4, 0, 0)], w=1)
    A.polyline_world([O, model.P_top + a * 4], w=1)
    # HeT: toe extreme -> heel point at SHe height, below the ground
    A.dim(TOE, HEEL, xdir, -zdir, TOE[2] + off["het"], m["HeT"], "HeT", inline=True)
    # SHe: ground -> SHe height at the heel point, to the right of the heel
    A.dim(np.array([HEEL[0], 0, 0]), HEEL, zdir, xdir, off["she"], she, "SHe", inline=True)
    # CG-L(A): CG -> shaft axis (perpendicular), offset up the axis past the hosel top
    A.dim(C, foot, _unit(foot - C), a, s_la, cg["cg_l_a"], "CG-L(A)", text_side=-1, stack=True)
    # Lie: ground (toward the heel) -> shaft axis
    A.angle_dim(O, xdir, a, r_lie, round(m["lie_deg"], 1), "Lie", fmt="{:g}°", inline=True)
    A.cg_symbol(C)
    A.title(VIEWS["face"]["en"], VIEWS["face"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


def hosel_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Hosel view with SC, Loft, FP and FB, laid out as in the reference."""
    m = model.meas
    LE, BK, CR = (np.array(m[k]) for k in ("le_point", "back_point", "crown_point"))
    y_le, y_back, sc = m["y_le"], m["y_back"], m["SC"]
    loft = math.radians(m["loft_deg"])
    # loft line: face tangent at the face centre (toe-view section), extended to the ground
    xf, zf = model.x_fc, model.z_fc
    V = np.array([xf, model.face_y(xf, zf) - zf * math.tan(loft), 0.0])
    dL = np.array([0.0, math.sin(loft), math.cos(loft)])
    r_loft = sc + 22.0
    off = dict(sc=12.0, fp=10.0, fb=22.0)
    # view plane: image-right = +y (back), up = z; face on the left
    ext = (y_le - off["sc"] - 22, y_back + 16, -off["fb"] - 14, V[2] + r_loft + 30)   # +30: Loft text clears the title
    cam = make_camera("hosel", model, ext, px_per_mm)
    img, buf = render_engineering(model, cam, ss=ss, line_px=line_px)
    cov = coverage(buf)
    if ss > 1:
        cov = cov.reshape(cam.H, ss, cam.W, ss).mean((1, 3))
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm,
                  line_px=line_px * 0.9, occupied_mask=cov > 0.02)
    ydir, zdir = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    xa = model.P_top[0]
    # datum lines: shaft axis (projects to y = 0), vertical and loft lines from the loft vertex
    A.polyline_world([(xa, 0, -off["fp"] - 2), model.P_top + zdir * 6], w=1)
    A.polyline_world([V, V + zdir * (r_loft + 4)], w=1)
    A.polyline_world([V, V + dL * (r_loft + 4)], w=1)
    # SC: ground -> crown top, in front of the face
    A.dim(np.array([CR[0], CR[1], 0.0]), CR, zdir, -ydir, (CR[1] - y_le) + off["sc"], sc, "SC", inline=True)
    # Loft: vertical -> face line
    A.angle_dim(V, zdir, dL, r_loft, round(m["loft_deg"], 1), "Loft", fmt="{:g}°", inline=True)
    # FP: leading edge -> shaft axis, below the ground
    A.dim(LE, np.array([xa, 0.0, 0.0]), ydir, -zdir, LE[2] + off["fp"], m["FP"], "FP", inline=True)
    # FB: leading edge -> back, further below
    A.dim(LE, BK, ydir, -zdir, LE[2] + off["fb"], m["FB"], "FB", inline=True)
    A.title(VIEWS["hosel"]["en"], VIEWS["hosel"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


def sole_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Sole view with HoT and FB, laid out as in the reference."""
    m = model.meas
    TOE, LE, BK = (np.array(m[k]) for k in ("toe_point", "le_point", "back_point"))
    HOS = np.array([m["x_hosel_ext"], 0.0, model.P_top[2]])     # hosel extreme (HoT datum)
    y_le, y_back = m["y_le"], m["y_back"]
    x_toe, x_hext = m["x_toe"], m["x_hosel_ext"]
    off = dict(hot=12.0, fb=12.0)
    # view plane: image-right = +x (heel/hosel), up = -y (face at the top)
    ext = (x_toe - 16, x_hext + off["fb"] + 26, -y_back - 16, -y_le + off["hot"] + 34)
    cam = make_camera("sole", model, ext, px_per_mm)
    img, buf = render_engineering(model, cam, ss=ss, line_px=line_px)
    cov = coverage(buf)
    if ss > 1:
        cov = cov.reshape(cam.H, ss, cam.W, ss).mean((1, 3))
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm,
                  line_px=line_px * 0.9, occupied_mask=cov > 0.02)
    xdir, ydir = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    # HoT: toe extreme -> hosel extreme, in front of the face
    A.dim(TOE, HOS, xdir, -ydir, (TOE[1] - y_le) + off["hot"], m["HoT"], "HoT", inline=True)
    # FB: leading edge -> back, beside the hosel
    A.dim(LE, BK, ydir, xdir, (x_hext - LE[0]) + off["fb"], m["FB"], "FB", inline=True)
    A.title(VIEWS["sole"]["en"], VIEWS["sole"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


def back_view(model, px_per_mm=16.0, ss=2, text_mm=4.4, line_px=2.0):
    """Back view (no dimensions in the reference)."""
    m = model.meas
    top = max(m["SC"], model.P_top[2] + model.Ro)
    # view plane: image-right = -x (toe), up = z; hosel on the left
    ext = (-m["x_hosel_ext"] - 12, -m["x_toe"] + 12, -8, top + 24)
    cam = make_camera("back", model, ext, px_per_mm)
    img, _ = render_engineering(model, cam, ss=ss, line_px=line_px)
    A = Annotator(np.repeat(img[..., None], 3, -1), cam, px_per_mm, ss=2, text_mm=text_mm, line_px=line_px * 0.9)
    A.title(VIEWS["back"]["en"], VIEWS["back"]["zh"], (0.03 * cam.W, 0.03 * cam.H), size_mm=6.0)
    return A.finalize(), A.records, cam


SHOT_TITLES = {"hero": "", "crown": " · Crown", "toe": " · Toe", "face": " · Face"}


def render_3d(model, width_px=2400, ss=2, shot="hero", preset="stealth", fov_deg=24.0):
    """Perspective studio render (same SDF as the views) for one camera preset in studio.SHOTS."""
    m = model.meas
    sp = SHOTS[shot]
    c = np.array([0.5 * (m["x_toe"] + m["x_hosel_ext"]), 0.5 * (m["y_le"] + m["y_back"]), 0.42 * m["SC"]])
    radius = 0.5 * math.hypot(m["HoT"], m["FB"], m["SC"])
    d = _unit(sp["d"])
    dist = radius / math.tan(math.radians(fov_deg) / 2) * sp["fill"]
    W, H = int(width_px), int(round(width_px * sp["aspect"]))
    cam = Camera(-d, sp["up"], c, 1.0, W, H, ortho=False, fov_deg=fov_deg, eye=c + d * dist)
    img = render_studio(model, cam, ss=ss, preset=preset)
    A = Annotator(img, cam, W / 300.0, ss=2)          # px_per_mm only scales the title here
    A.title("3D Render" + SHOT_TITLES[shot], "3D 彩現圖", (0.03 * W, 0.03 * H), size_mm=6.0)
    return A.finalize(), [], cam


def render_ai_maps(model, out, width_px=1216, preset="stealth"):
    """Studio render + depth / normal / mask per reference (4) shot, for ai/render_ai.py."""
    m = model.meas
    c = np.array([0.5 * (m["x_toe"] + m["x_hosel_ext"]), 0.5 * (m["y_le"] + m["y_back"]), 0.42 * m["SC"]])
    radius = 0.5 * math.hypot(m["HoT"], m["FB"], m["SC"])
    fov = 24.0
    out.mkdir(parents=True, exist_ok=True)
    for shot, sp in AI_SHOTS.items():
        d = _unit(sp["d"])
        dist = radius / math.tan(math.radians(fov) / 2) * sp["fill"]
        W, H = int(width_px), int(round(width_px * sp["aspect"]))
        cam = Camera(-d, sp["up"], c, 1.0, W, H, ortho=False, fov_deg=fov, eye=c + d * dist)
        img, maps = render_studio(model, cam, ss=2, preset=preset, maps=True)
        Image.fromarray((img * 255).astype(np.uint8)).save(out / f"{shot}_render.png")
        Image.fromarray((maps["depth"] * 255).astype(np.uint8)).save(out / f"{shot}_depth.png")
        Image.fromarray((np.clip(maps["normal"], 0, 1) * 255).astype(np.uint8)).save(out / f"{shot}_normal.png")
        Image.fromarray((maps["mask"] * 255).astype(np.uint8)).save(out / f"{shot}_mask.png")


def render_set(images, gap_px=0):
    """2 x 2 sheet of the hero / crown / toe / face renders (each scaled to the same width)."""
    w = min(im.width for im in images)
    ims = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS) for im in images]
    h1, h2 = max(ims[0].height, ims[1].height), max(ims[2].height, ims[3].height)
    out = Image.new("RGB", (2 * w + gap_px, h1 + h2 + gap_px), (255, 255, 255))
    for k, im in enumerate(ims):
        out.paste(im, ((k % 2) * (w + gap_px), (0 if k < 2 else h1 + gap_px)))
    return out


SIX = ("crown", "toe", "face", "hosel", "sole", "back")


def six_view_sheet(model, views, max_w=8000):
    """Lay the six views out as in the reference sheet.

    views: {name: (PIL image, camera)}.  The crown / face / sole column shares x,
    the toe / face / hosel row shares the ground line (true orthographic alignment);
    each band sits clear of the next, white margins merge (darker pixel wins).
    """
    m = model.meas
    im = {k: np.asarray(v[0], np.uint8) for k, v in views.items()}
    cam = {k: v[1] for k, v in views.items()}
    xc = 0.5 * (m["x_toe"] + m["x_hosel_ext"])

    def px(k, P):
        return cam[k].project(np.asarray(P, float))[0]

    pos = {"face": np.array([0.0, 0.0])}
    # middle row: toe | face | hosel, aligned on the ground line (z = 0)
    gy = px("face", (xc, 0, 0))[1]
    pos["toe"] = np.array([-im["toe"].shape[1], gy - px("toe", (0, 0, 0))[1]])
    pos["hosel"] = np.array([im["face"].shape[1], gy - px("hosel", (0, 0, 0))[1]])
    row = ("toe", "face", "hosel")
    row_top = min(pos[k][1] for k in row)
    row_bot = max(pos[k][1] + im[k].shape[0] for k in row)
    # centre column: crown above, sole and back below, aligned on x
    fx = px("face", (xc, 0, 0))[0]
    pos["crown"] = np.array([fx - px("crown", (xc, 0, 0))[0], row_top - im["crown"].shape[0]])
    pos["sole"] = np.array([fx - px("sole", (xc, 0, 0))[0], row_bot])
    pos["back"] = np.array([fx - px("back", (xc, 0, 0))[0], row_bot + im["sole"].shape[0]])
    pos = {k: np.round(v).astype(int) for k, v in pos.items()}
    x0 = min(p[0] for p in pos.values())
    y0 = min(p[1] for p in pos.values())
    W = max(pos[k][0] + im[k].shape[1] for k in SIX) - x0
    H = max(pos[k][1] + im[k].shape[0] for k in SIX) - y0
    sheet = np.full((H, W, 3), 255, np.uint8)
    for k in SIX:
        x, y = pos[k][0] - x0, pos[k][1] - y0
        h, w = im[k].shape[:2]
        np.minimum(sheet[y:y + h, x:x + w], im[k][..., :3], out=sheet[y:y + h, x:x + w])
    out = Image.fromarray(sheet)
    if W > max_w:
        out = out.resize((max_w, int(round(H * max_w / W))), Image.LANCZOS)
    return out
