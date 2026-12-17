"""Parametric 3D driver-head model as a sampled signed-distance field (SDF).

World frame (mm), right-handed:
  origin = point where the shaft (hosel) axis meets the ground plane
  +x     = toward heel / hosel,  +y = toward back,  +z = up (ground z = 0)
The shaft axis lies in the plane y = 0 and rises toward +x at the lie angle.

Construction (all driven by the JSON pack):
  body   : y-slices with super-elliptic cross sections; planform, crown/sole
           centre-line profiles and equator height come from shape_ref (scaled
           to HeT/FB/SC and calibrated so the *measured* dimensions match).
  face   : lofted surface y = f(x, z) with loft, face angle, bulge & roll.
  hosel  : tube on the shaft axis, smooth-blended neck, bore with chamfer.
  sole   : hosel-screw port on the axis exit, rear weight port + screw,
           tray recess, chevron graphics recess.
Everything visible in every view comes from this one field, so the six views
and the 3-D render are consistent by construction.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage as ndi

from . import shape_ref as R
from .sdf import smin, smax, polygon_sdf, polyline_dist, capped_cylinder


def _interp(table, x):
    return np.interp(x, table[:, 0], table[:, 1])


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class HeadModel:
    def __init__(self, pack, grid_mm=None, verbose=True):
        self.pack = pack
        self.g = pack["geometry"]
        self.sh = pack["shape"]
        self.h = float(grid_mm or pack["render"].get("grid_mm", 0.3))
        self.verbose = verbose
        g, sh = self.g, self.sh
        self.loft = math.radians(g["loft_deg"])
        self.lie = math.radians(g["lie_deg"])
        self.fa = math.radians(g["face_angle_deg"])
        self.axis = np.array([math.cos(self.lie), 0.0, math.sin(self.lie)])
        # hosel
        self.Ro = sh["hosel_outer_d_mm"] / 2
        self.Ri = sh["hosel_bore_d_mm"] / 2
        self.z_ht = g["sc_mm"] - sh["hosel_top_drop_mm"]
        self.P_top = self.axis * (self.z_ht / self.axis[2])
        rr = 0.6   # rim round
        self.x_hext = self.P_top[0] - rr * math.cos(self.lie) + (self.Ro - rr) * math.sin(self.lie) + rr
        self.x_toe = self.x_hext - g["hot_mm"]
        # body mapping (calibrated)
        self.sx = g["het_mm"] / R.REF_HET
        self.sy = g["fb_mm"] / R.REF_FB
        self.sz = g["sc_mm"] / R.REF_SC
        self.Y0 = -g["face_progression_mm"]
        self.log = []
        self.vol_k = 1.0
        self.dx = 0.0          # calibrated x shift of the body so its toe extreme sits on x_toe (HoT)
        self._dense_tables()

    def _dense_tables(self):
        """Smooth, dense planform / profile tables (C2-ish, no slope kinks)."""
        yd = R._YD
        s_t = R.smooth_table(R.TOE_S, 3.5)[:, 1]     # 3.5 mm: traced-outline wiggles otherwise
        s_h = R.smooth_table(R.HEEL_S, 3.5)[:, 1]    # show as waves on the steep side walls
        s_t = s_t - s_t.min()                         # smoothing lifts the toe extreme: re-anchor it (HoT)
        c = (s_t + s_h) / 2
        hw = (s_h - s_t) / 2
        yend = R.REF_FB
        # C1 closure of the back tip: hw^2 linear to zero (round tip in plan), joined
        # where the table's hw^2 tangent hits zero exactly at the back point.
        hw2 = hw * hw
        dh2 = np.gradient(hw2, yd)
        reach = yd - hw2 / np.minimum(dh2, -1e-9)       # where the tangent reaches 0
        cand = np.nonzero((yd > 95) & (reach >= yend))[0]
        j = cand[0] if cand.size else np.searchsorted(yd, 112.0)
        yj = yd[j]
        L = yend - yj
        # blend into the closure over +-4 mm: a hard switch at yj is only C1 and shows as a
        # seam in the shading / reflections
        w = smoothstep(yj - 4.0, yj + 4.0, yd)
        hw2 = hw2 * (1 - w) + hw2[j] * np.clip((yend - yd) / L, 0, None) * w
        hw2 = np.where(yd >= yend, 0.0, hw2)
        t = np.clip((yd - yj) / L, 0, None)
        dc = np.gradient(c, yd)[j]
        c = c * (1 - w) + (c[j] + dc * L * t + (R.TIP_S - c[j] - dc * L) * t * t) * w   # C1 at yj
        self.D_hw = np.sqrt(np.maximum(hw2, 0))
        self.D_c = c
        self.D_zt = R.smooth_table(R.CROWN_Z, 2.5)[:, 1]
        self.D_zb = R.smooth_table(R.SOLE_Z, 2.5)[:, 1]

    # ------------------------------------------------------------------ utils
    def _t(self, msg):
        if self.verbose:
            print(f"[geom {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def to_world_xy(self, u, v):
        """normalised reference (u = s/REF_HET, v = yr/REF_FB) -> world x, y."""
        return (self.x_toe + self.dx + np.asarray(u) * R.REF_HET * self.sx,
                self.Y0 + np.asarray(v) * R.REF_FB * self.sy)

    # ---------------------------------------------------------------- slices
    def slice_params(self, y):
        """Per-y cross-section parameters (y: world 1-D array)."""
        sh = self.sh
        yr = (y - self.Y0) / self.sy
        c = np.interp(yr, R._YD, self.D_c)
        hw = np.interp(yr, R._YD, self.D_hw)
        hw = np.where((yr >= R.REF_FB) | (yr < -8), 0.0, hw)
        xc = self.x_toe + self.dx + c * self.sx
        hw = hw * self.sx
        v = np.clip(yr / R.REF_FB, 0, 1)
        zt = np.interp(yr, R._YD, self.D_zt) * self.sz
        zb = np.interp(yr, R._YD, self.D_zb)
        mid, tip_h = sh["equator_mid_mm"], sh["back_tip_height_mm"]
        A = tip_h + (mid - tip_h) * (1 - smoothstep(0.35, 1.0, v))
        B = sh["toe_equator_rise_mm"] * (1 - smoothstep(0.45, 1.0, v))
        # close crown and sole onto the equator at the back like the plan closes onto the
        # centre line, so the back is a round nose instead of a small vertical flat
        t = np.clip((R.REF_FB - yr) / sh.get("back_tip_round_mm", 4.0), 0, 1)
        f = np.sqrt(t * (2 - t))                         # quarter circle: zero slope where it starts
        zt = A + (zt - A) * f
        zb = A - (A - zb) * f
        return xc, hw, zt, zb, A, B

    def body_raw(self, X, Y, Z):
        """Un-normalised implicit body (negative inside). X,Y,Z broadcastable, Y varies on axis 1."""
        sh = self.sh
        # flat back wall as a true plane SDF: evaluate the last section behind it and cut
        # with the plane, so the back stays sub-voxel continuous (a hard hw=0 cut snaps FB to the grid)
        y_end = self.Y0 + R.REF_FB * self.sy
        yv = np.minimum(Y.reshape(-1), y_end - 1e-3 * self.sy)
        xc, hw, zt, zb, A, B = [a.reshape(1, -1, 1).astype(np.float32) for a in self.slice_params(yv)]
        valid = hw > 1e-3
        hws = np.where(valid, hw, 1.0)
        u = (X - xc) / hws
        uc = np.clip(u, -1, 1)
        ze = A - B * uc
        zt_ = np.maximum(zt, ze + 0.6)
        zb_ = np.minimum(zb, ze - 0.6)
        wt = (Z - ze) / (zt_ - ze)
        wb = (ze - Z) / (ze - zb_)
        top = Z >= ze
        w = np.where(top, wt, wb)
        cf, sf = sh["crown_fullness"] * self.vol_k, sh["sole_fullness"] * self.vol_k
        p_top, p_bot = 2.15 * cf, 2.7 * sf
        q_top, q_bot = 2.0 * cf, 2.35 * sf
        bl = smoothstep(-0.25, 0.25, np.where(top, wt, -wb))
        p = p_bot + (p_top - p_bot) * bl
        q = q_bot + (q_top - q_bot) * bl          # blended like p: no curvature jump at the equator
        au = np.minimum(np.abs(u), 30.0)
        G = au ** p + np.abs(w) ** q
        F = np.sqrt(G) - 1.0
        F = np.where(valid, F, 30.0)
        F = np.maximum(F, (Y - y_end) / 5.0)     # /5: roughly match the body field's per-mm slope
        return F.astype(np.float32)

    # ------------------------------------------------------------------ face
    def face_setup(self):
        sh, g = self.sh, self.g
        self.Rb, self.Rr = sh["bulge_radius_mm"], sh["roll_radius_mm"]
        self.x_fc = self.x_toe + sh["face_center_u"] * g["het_mm"]
        self.z_fc = sh["face_center_z_mm"]
        zl = 4.0
        self.y_fc = self.Y0 - ((zl - self.z_fc) * math.tan(self.loft) + (zl - self.z_fc) ** 2 / (2 * self.Rr))

    def face_y(self, x, z):
        dx, dz = x - self.x_fc, z - self.z_fc
        return (self.y_fc + dz * math.tan(self.loft) + dx * dx / (2 * self.Rb)
                + dz * dz / (2 * self.Rr) + dx * math.tan(self.fa))

    def face_grad(self, x, z):
        dx, dz = x - self.x_fc, z - self.z_fc
        return dx / self.Rb + math.tan(self.fa), math.tan(self.loft) + dz / self.Rr

    def face_sdf(self, X, Y, Z):
        fx, fz = self.face_grad(X, Z)
        return ((self.face_y(X, Z) - Y) / np.sqrt(1 + fx * fx + fz * fz)).astype(np.float32)

    def face_normal(self, x, z):
        fx, fz = self.face_grad(x, z)
        n = np.array([fx, -1.0, fz])
        return n / np.linalg.norm(n)

    # ------------------------------------------------------------------ grid
    def make_axes(self, h):
        g = self.g
        x0, x1 = self.x_toe - 3, self.x_hext + 3
        y0, y1 = -g["face_progression_mm"] - 4, -g["face_progression_mm"] + g["fb_mm"] + 4
        z0, z1 = -2.5, max(g["sc_mm"], self.z_ht) + 3
        xs = np.arange(x0, x1 + h, h, dtype=np.float32)
        ys = np.arange(y0, y1 + h, h, dtype=np.float32)
        zs = np.arange(z0, z1 + h, h, dtype=np.float32)
        return xs, ys, zs

    def _normalize(self, F, h):
        gx, gy, gz = np.gradient(F, h)
        n = np.sqrt(gx * gx + gy * gy + gz * gz)
        del gx, gy, gz
        n = ndi.gaussian_filter(n, 1.2)      # smooth scale -> no grid-periodic ripple
        out = F / np.maximum(n, 0.05)
        return np.clip(out, -20, 20).astype(np.float32)

    def body_grid(self, xs, ys, zs, chunk=48):
        F = np.empty((xs.size, ys.size, zs.size), np.float32)
        Y = ys.reshape(1, -1, 1)
        Z = zs.reshape(1, 1, -1)
        for i in range(0, xs.size, chunk):
            X = xs[i:i + chunk].reshape(-1, 1, 1)
            F[i:i + chunk] = self.body_raw(X, Y, Z)
        return F

    def apply_face(self, F, xs, ys, zs, k):
        Y = ys.reshape(1, -1, 1)
        Z = zs.reshape(1, 1, -1)
        for i in range(0, xs.size, 48):
            X = xs[i:i + 48].reshape(-1, 1, 1)
            F[i:i + 48] = smax(F[i:i + 48], self.face_sdf(X, Y, Z), k)
        return F

    # ------------------------------------------------------------ measuring
    @staticmethod
    def _extreme(F, coords, axis, mode):
        """Sub-voxel extreme coordinate of the inside region along an axis."""
        inside = F < 0
        if not inside.any():
            return float("nan")
        Fm = np.moveaxis(F, axis, 0)
        Im = np.moveaxis(inside, axis, 0)
        if mode == "max":
            Fm, Im, c = Fm[::-1], Im[::-1], coords[::-1]
        else:
            c = coords
        any_ = Im.any(0)
        idx = np.argmax(Im, axis=0)
        idx = np.where(any_, idx, 0)
        i1 = np.maximum(idx, 1)
        f0 = np.take_along_axis(Fm, (i1 - 1)[None], 0)[0]
        f1 = np.take_along_axis(Fm, i1[None], 0)[0]
        t = np.clip(f0 / np.where(f0 - f1 == 0, 1e-9, f0 - f1), 0, 1)
        pos = c[i1 - 1] + t * (c[i1] - c[i1 - 1])
        pos = np.where(any_, pos, np.nan)
        return float(np.nanmin(pos) if mode == "min" else np.nanmax(pos))

    def _slab(self, F, zs, z):
        k = np.clip(np.searchsorted(zs, z) - 1, 0, zs.size - 2)
        t = (z - zs[k]) / (zs[k + 1] - zs[k])
        return F[:, :, k] * (1 - t) + F[:, :, k + 1] * t

    def measure_body(self, F, xs, ys, zs):
        m = {}
        m["x_min"] = self._extreme(F, xs, 0, "min")
        m["y_min"] = self._extreme(F, ys, 1, "min")
        m["y_max"] = self._extreme(F, ys, 1, "max")
        m["z_max"] = self._extreme(F, zs, 2, "max")
        S = self._slab(F, zs, self.g["she_mm"])[:, :, None]
        m["x_heel_she"] = self._extreme(S, xs, 0, "max")
        return m

    # ------------------------------------------------------------ assemble
    def assemble(self, h, details=True):
        """Build the full SDF grid at spacing h. details=False skips ports/graphics."""
        sh = self.sh
        self.face_setup()
        self.h_cur = h
        xs, ys, zs = self.make_axes(h)
        F = self._normalize(self.body_grid(xs, ys, zs), h)
        X = xs.reshape(-1, 1, 1)
        Y = ys.reshape(1, -1, 1)
        Z = zs.reshape(1, 1, -1)
        a = self.axis
        P_bot = a * (12.0 / a[2])
        rr = 0.6
        # face-perimeter blend: separate sizes for the crown/face and sole/face (leading edge) blends
        zz = zs.reshape(1, 1, -1)
        kb, kt = sh.get("face_bottom_round_mm", 6.0), sh.get("face_top_round_mm", 4.0)
        kf = (kb + (kt - kb) * smoothstep(8.0, self.g["sc_mm"] - 12.0, zz)).astype(np.float32)
        for i in range(0, xs.size, 32):
            sl = slice(i, i + 32)
            P = np.stack(np.broadcast_arrays(X[sl], Y, Z), -1).astype(np.float32)
            tube = (capped_cylinder(P, P_bot, self.P_top - a * rr, self.Ro - rr) - rr).astype(np.float32)
            f = smin(F[sl], tube, sh["neck_blend_mm"])    # hosel + neck blend
            hf = self.face_sdf(X[sl], Y, Z)
            # one single face cut over body + neck (never through the hosel tube itself), so the
            # perimeter rounding runs continuously around the neck with no second crease
            # (rounding fades to zero on the tube, which must keep its exact diameter -> HoT)
            F[sl] = smax(f, np.minimum(hf, tube - 0.8), kf * smoothstep(0.5, 3.0, tube).astype(np.float32))
            if details:
                bore = capped_cylinder(P, self.P_top - a * sh["hosel_bore_depth_mm"], self.P_top + a * 3, self.Ri)
                F[sl] = smax(F[sl], -bore.astype(np.float32), 0.5)
        if details:
            XX, YY = np.meshgrid(xs, ys, indexing="ij")
            self.zsole = self._sole_height(F, zs)          # local sole surface: ports sit relative to it
            self._hosel_port(F, xs, ys, zs, XX, YY)
            self._sole_features(F, xs, ys, zs, XX, YY)
        F = self._redistance(F, h)
        if details and sh.get("field_smooth_vox", 0.6) > 0:
            # light low-pass to remove interpolation ripples in the shading
            sig = sh.get("field_smooth_vox", 0.6) * self.h / h   # same physical blur at any grid
            F = ndi.gaussian_filter(F, sig).astype(np.float32)
        return F, xs, ys, zs

    @staticmethod
    def _redistance(F, h, band=1.5):
        """Keep the accurate near-surface values, replace the far field by an exact
        Euclidean distance (prevents cubic-spline ringing / phantom surfaces)."""
        inside = F < 0
        dout = ndi.distance_transform_edt(~inside).astype(np.float32) * h
        din = ndi.distance_transform_edt(inside).astype(np.float32) * h
        Fe = np.where(inside, -(din - 0.5 * h), dout - 0.5 * h)
        del dout, din
        Fe = ndi.gaussian_filter(Fe, 1.0)
        near = np.abs(Fe) < band
        near = ndi.binary_dilation(near, iterations=2)
        return np.where(near, np.clip(F, -band - h, band + h), Fe).astype(np.float32)

    def calibrate(self, h=0.6, iters=7):
        g = self.g
        for it in range(iters):
            F, xs, ys, zs = self.assemble(h, details=(it >= iters - 2))
            self.C = None
            self.F, self.xs, self.ys, self.zs, self.h_cur = F, xs, ys, zs, h
            self.origin = np.array([xs[0], ys[0], zs[0]], np.float64)
            m = self.probe_extents(order=1)
            het = m["x_heel_she"] - m["x_toe"]
            fb = m["y_back"] - m["y_le"]
            self._t(f"calib {it}: HeT={het:.3f} FB={fb:.3f} LE={m['y_le']:.3f} SC={m['z_crown']:.3f}")
            self.Y0 += (-g["face_progression_mm"] - m["y_le"])
            self.sy += (g["fb_mm"] - fb) / R.REF_FB
            self.dx -= m["x_toe"] - self.x_toe            # toe extreme onto the design toe (HoT)
            self.sx *= g["het_mm"] / het
            self.sz *= g["sc_mm"] / m["z_crown"]
            vt = self.pack["performance"].get("volume_cc")
            if self.sh.get("match_volume", True) and vt:
                vol = float(np.clip(0.5 - F / h, 0, 1).sum() * h ** 3 / 1000.0)
                self._t(f"         volume={vol:.1f} cc (k={self.vol_k:.3f})")
                # empirical sensitivity: d(vol)/d(k) ~ 150 cc around k=1
                self.vol_k = float(np.clip(self.vol_k + (vt - vol) / 235.0, 0.6, 1.6))
        self.face_setup()

    # ------------------------------------------------------- precise probing
    def _probe(self, axis, mode, fixed=None, span=None, order=3, step=0.05):
        """Extreme coordinate along `axis` of the inside region, by bisection on a
        fine 2-D probe patch (other axes); `fixed` pins one other axis (e.g. z=SHe)."""
        lo = self.origin
        hi = self.origin + self.h_cur * (np.array(self.F.shape) - 1)
        others = [k for k in range(3) if k != axis]
        # coarse estimate from the grid
        inside = self.F < 0
        proj = inside.any(axis=tuple(others))
        idx = np.nonzero(proj)[0]
        c0 = lo[axis] + self.h_cur * (idx[0] if mode == "min" else idx[-1])
        # patch around the location of the extreme on the grid
        sl = [slice(None)] * 3
        sl[axis] = idx[0] if mode == "min" else idx[-1]
        pts = np.argwhere(inside[tuple(sl)])
        cen = pts.mean(0) * self.h_cur + lo[others]
        ext = span if span is not None else 6.0
        g1 = np.arange(cen[0] - ext, cen[0] + ext, step)
        g2 = np.arange(cen[1] - ext, cen[1] + ext, step)
        if fixed is not None:
            k, v = fixed
            if others[0] == k:
                g1 = np.array([v])
            else:
                g2 = np.array([v])
        A, B = np.meshgrid(g1, g2, indexing="ij")

        def any_inside(c):
            P = np.zeros((A.size, 3))
            P[:, axis] = c
            P[:, others[0]] = A.ravel()
            P[:, others[1]] = B.ravel()
            return self.sample(P, order=order).min() < 0
        sgn = -1 if mode == "min" else 1
        a_in = c0 - sgn * self.h_cur      # surely inside-reaching
        b_out = c0 + sgn * 2 * self.h_cur
        for _ in range(30):
            m = 0.5 * (a_in + b_out)
            if any_inside(m):
                a_in = m
            else:
                b_out = m
        return 0.5 * (a_in + b_out)

    def probe_extents(self, order=3):
        g = self.g
        m = {}
        m["x_toe"] = self._probe(0, "min", order=order)
        m["y_le"] = self._probe(1, "min", order=order)
        m["y_back"] = self._probe(1, "max", order=order, span=4)
        # crown height: restrict to body (exclude hosel tube) by masking x
        Fsave = self.F
        Fm = self.F.copy()
        xs = self.origin[0] + self.h_cur * np.arange(self.F.shape[0])
        Fm[xs > self.x_toe + g["het_mm"] - 1.0] = 5.0
        self.F = Fm
        m["z_crown"] = self._probe(2, "max", order=1)
        self.F = Fsave
        # heel point at SHe height (USGA 0.875 in): bisection on a y-line at z = SHe
        m["x_heel_she"] = self._heel_at(g["she_mm"], order)
        m["x_hosel_ext"] = self._probe(0, "max", order=order, span=8)
        return m

    def _heel_at(self, z, order):
        ys = np.arange(self.origin[1], self.origin[1] + self.h_cur * self.F.shape[1], 0.05)

        def any_inside(x):
            P = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
            return self.sample(P, order=order).min() < 0
        a_in, b_out = self.x_toe + 60, self.x_hext + 1
        for _ in range(32):
            m = 0.5 * (a_in + b_out)
            if any_inside(m):
                a_in = m
            else:
                b_out = m
        return 0.5 * (a_in + b_out)

    # ---------------------------------------------------------------- build
    def build(self):
        t0 = time.time()
        self.C = None
        self.calibrate()
        h = self.h
        g = self.g
        tol = self.sh.get("dim_tolerance_mm", 0.08)
        for final_pass in range(3):
            F, xs, ys, zs = self.assemble(h, details=True)
            self.xs, self.ys, self.zs, self.h_cur = xs, ys, zs, h
            self.origin = np.array([xs[0], ys[0], zs[0]], np.float64)
            self.F = F
            self._t(f"grid {xs.size}x{ys.size}x{zs.size} @ {h} mm (pass {final_pass})")
            self.C = ndi.spline_filter(F, order=3, output=np.float32, mode="nearest")
            m = self.probe_extents(order=3)
            e_fb = g["fb_mm"] - (m["y_back"] - m["y_le"])
            e_le = -g["face_progression_mm"] - m["y_le"]
            e_het = g["het_mm"] - (m["x_heel_she"] - m["x_toe"])
            e_toe = self.x_toe - m["x_toe"]
            self._t(f"   fine check: dFB={e_fb:+.3f} dLE={e_le:+.3f} dHeT={e_het:+.3f} dToe={e_toe:+.3f}")
            if max(abs(e_fb), abs(e_le), abs(e_het), abs(e_toe)) < tol or final_pass == 2:
                break
            self.Y0 += e_le
            self.sy += e_fb / R.REF_FB
            self.sx *= 1 + e_het / g["het_mm"]
            self.dx += e_toe
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        self.origin = np.array([xs[0], ys[0], zs[0]], np.float64)
        self._rasters(XX, YY)
        self._t(f"build done in {time.time() - t0:.1f}s")
        return self

    @staticmethod
    def _sole_height(F, zs):
        """z of the lowest surface point of every (x, y) column (sub-voxel); +99 for empty columns."""
        inside = F < 0
        any_ = inside.any(2)
        k1 = np.maximum(np.argmax(inside, axis=2), 1)
        f0 = np.take_along_axis(F, (k1 - 1)[..., None], 2)[..., 0]
        f1 = np.take_along_axis(F, k1[..., None], 2)[..., 0]
        t = np.clip(f0 / np.where(f0 - f1 == 0, 1e-9, f0 - f1), 0, 1)
        z = zs[k1 - 1] + t * (zs[k1] - zs[k1 - 1])
        return np.where(any_, z, 99.0).astype(np.float32)

    def _hosel_port(self, F, xs, ys, zs, XX, YY):
        """Adapter-screw slot where the shaft axis leaves the sole.  Built as an offset of the
        *local* sole surface, so the pocket opens only downward and the screw head always sits
        recessed inside the sole (never below it, never cutting the heel side wall)."""
        sh = self.sh
        L, rp, dep = sh.get("sole_port_len_mm", 15.0), sh["sole_port_d_mm"] / 2, sh["sole_port_depth_mm"]
        # axis exit: point (z / tan(lie), 0, z) lying on the local sole
        z = 3.0
        for _ in range(30):
            z = float(self.lookup2d(self.zsole, (xs, ys), z / math.tan(self.lie), 0.0))
        ex = z / math.tan(self.lie)
        cap = (polyline_dist(XX, YY, [(ex - 0.75 * L, 0.0), (ex + 0.25 * L, 0.0)]) - rp).astype(np.float32)
        # fade the pocket out where the sole turns into the side wall (steep columns), so it
        # can never open sideways
        gx, gy = np.gradient(self.zsole, xs, ys)
        wd = smoothstep(1.0, 0.55, np.hypot(gx, gy)).astype(np.float32)
        del gx, gy
        rs = rp - 1.8                                     # screw head radius
        r2 = np.hypot(XX - ex, YY).astype(np.float32)
        hexsock = self._hex_sdf(XX - ex, YY, 1.4).astype(np.float32)
        recess = 1.2
        self.hosel_port = dict(center=(ex, 0.0), seg=((ex - 0.75 * L, 0.0), (ex + 0.25 * L, 0.0)), r=rp,
                               rs=rs, depth=dep, recess=recess)
        Z = zs.reshape(1, 1, -1)
        for j in range(0, xs.size, 64):
            sl = slice(j, j + 64)
            zl = self.zsole[sl, :, None]
            hull = F[sl].copy()
            pocket = np.maximum(cap[sl, :, None], Z - (zl + dep * wd[sl, :, None]))
            f = smax(F[sl], -pocket, 0.6)
            head = np.maximum(r2[sl, :, None] - rs, np.maximum((zl + recess) - Z, Z - (zl + dep + 0.5)))
            head = np.maximum(head, ((r2[sl, :, None] - rs) + ((zl + recess) - Z) + 0.5) * 0.7071)  # chamfer
            head = np.maximum(head, -np.maximum(hexsock[sl, :, None], Z - (zl + recess + 1.6)))
            head = np.maximum(head, hull + 0.3)           # never outside the original hull
            F[sl] = np.minimum(f, head.astype(np.float32))

    def _sole_features(self, F, xs, ys, zs, XX, YY):
        sh = self.sh
        # bottom-facing weight (0..1): sole details are projected only onto surfaces whose
        # outward normal points down, and fade out smoothly toward the side walls instead of
        # stopping at a voxel staircase
        Z = zs.reshape(1, 1, -1)
        wb = np.gradient(F, axis=2)
        wb /= -self.h_cur                                 # ~ -n_z (F is ~ a distance near the surface)
        wb = (smoothstep(0.12, 0.40, wb) * smoothstep(sh["equator_mid_mm"], sh["equator_mid_mm"] - 4.0, Z)
              ).astype(np.float32)
        wp = sh["weight_port"]
        self.port2d = None
        if wp.get("enabled", True):
            cu, cv = R.PORT_CENTER
            cv = wp.get("v", cv)
            cx, cy = self.to_world_xy(cu, cv)
            # scale traced hex to requested width
            hx = [self.to_world_xy(u, v - R.PORT_CENTER[1] + cv) for u, v in R.PORT_HEX]
            w0 = max(p[0] for p in hx) - min(p[0] for p in hx)
            k = wp["width_mm"] / w0
            hx = [(cx + (px - cx) * k, cy + (py - cy) * k) for px, py in hx]
            tray = [self.to_world_xy(u, v - R.PORT_CENTER[1] + cv) for u, v in R.PORT_TRAY]
            tray = [(cx + (px - cx) * k, cy + (py - cy) * k) for px, py in tray]
            d_hex = (polygon_sdf(XX, YY, hx) - 0.0).astype(np.float32)
            d_tray = (polygon_sdf(XX, YY, tray) + 1.2).astype(np.float32)  # rounded corners
            zb_c = float(self.lookup2d(self.zsole, (xs, ys), cx, cy))     # actual sole under the port
            z_floor = zb_c + wp["depth_mm"]
            self.port = dict(center=(cx, cy), hex=hx, tray=tray, z_floor=z_floor, zb=zb_c)
            R_s = wp["screw_d_mm"] / 2
            r2 = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2).astype(np.float32)
            hexsock = self._hex_sdf(XX - cx, YY - cy, 2.0).astype(np.float32)
            zlim = sh["equator_mid_mm"] - 4
            for j in range(0, xs.size, 64):
                sl = slice(j, j + 64)
                f = F[sl]
                f = np.maximum(f, np.minimum(f + 0.7 * wb[sl], -d_tray[sl, :, None]))
                pocket = np.maximum(d_hex[sl, :, None] - 0.0, Z - z_floor)
                f = smax(f, -pocket, 0.45)
                # screw head: visible (downward) face at zb_c+1.3, anchored in the pocket floor
                head = np.maximum(r2[sl, :, None] - R_s, np.maximum((zb_c + 1.3) - Z, Z - (z_floor + 1)))
                head = np.maximum(head, -np.maximum(hexsock[sl, :, None], Z - (zb_c + 2.6)))
                # 45° chamfer on the visible edge
                head = np.maximum(head, ((r2[sl, :, None] - R_s) + ((zb_c + 1.3) - Z) + 0.6) * 0.7071)
                F[sl] = np.minimum(f, head.astype(np.float32))
        self._sole_panels(F, xs, ys, zs, XX, YY, wb)
        # chevron graphics (follow-surface recess, projected from below)
        sg = sh["sole_graphics"]
        if sg.get("enabled", True):
            d = self.graphics_sdf(XX, YY).astype(np.float32)
            self.graphics_xy = d
            dep = sg["recess_mm"]
            zlim = sh["equator_mid_mm"] - 2
            for j in range(0, xs.size, 64):
                sl = slice(j, j + 64)
                f = F[sl]
                F[sl] = np.maximum(f, np.minimum(f + dep * wb[sl], -d[sl, :, None]))

    def _sole_panels(self, F, xs, ys, zs, XX, YY, wb):
        """Sculpted sole and toe skirt: facets, ribbed strips and a front slot.  All are offsets
        into the hull, stacking under the chevrons, so the outer dimensions stay untouched."""
        sp = self.sh.get("sole_panels")
        self.panels = None
        if not sp or not sp.get("enabled", True):
            return
        hp = getattr(self, "hosel_port", None)
        x0 = hp["seg"][0][0] - hp["r"] - sp["slot_w_mm"] / 2 - 2.5 if hp else self.to_world_xy(0.62, 0.0)[0]
        t = np.linspace(0, 1, 24)
        self.panels = dict(xmid=self.x_toe + self.dx + 0.5 * self.g["het_mm"],
                           slot=[(float(x0 - sp["slot_len_mm"] * a), float(sp["slot_bow_mm"] * a * a)) for a in t])
        rib = self.rib_ridge(XX, YY, sp)
        slot_rib = self.rib_ridge(XX, 0 * YY, sp)
        zones = ((self.panel_sdf(XX, YY, "facet"), sp["facet_recess_mm"]),
                 (self.panel_sdf(XX, YY, "rib"), 0.1 + sp["rib_depth_mm"] * rib),
                 (self.panel_sdf(XX, YY, "slot"), sp["slot_depth_mm"] - 0.6 * slot_rib))
        for d, dep in zones:
            d = np.float32(d)
            dep = np.broadcast_to(np.float32(dep), d.shape)
            for j in range(0, xs.size, 64):
                sl = slice(j, j + 64)
                F[sl] = np.maximum(F[sl], np.minimum(F[sl] + dep[sl, :, None] * wb[sl], -d[sl, :, None]))
        # toe skirt: same recess, projected along x onto the toe-facing wall
        ws = smoothstep(0.55, 0.80, np.gradient(F, axis=0) / -self.h_cur).astype(np.float32)
        ws[xs >= self.panels["xmid"]] = 0
        YZ = np.meshgrid(ys, zs, indexing="ij")
        ridge = self.rib_ridge(YZ[0], YZ[1], sp)
        for d, dep in ((self.skirt_sdf(*YZ, "panel"), sp["skirt_recess_mm"]),
                       (self.skirt_sdf(*YZ, "rib"), sp["rib_depth_mm"] * ridge)):
            d = np.float32(d)[None]
            dep = np.float32(dep)
            for j in range(0, xs.size, 64):
                sl = slice(j, j + 64)
                F[sl] = np.maximum(F[sl], np.minimum(F[sl] + dep * ws[sl], -d))

    @staticmethod
    def rib_ridge(a, b, sp):
        """Ribs at 45 deg, 0..1."""
        return 0.5 + 0.5 * np.sin((a + b) * 0.7071 * 2 * np.pi / sp["rib_pitch_mm"])

    def panel_sdf(self, X, Y, kind):
        """Plan-view distance to the sole zones ('facet', 'rib', 'slot'); < 0 inside."""
        if kind == "slot":
            return polyline_dist(X, Y, self.panels["slot"]) - self.sh["sole_panels"]["slot_w_mm"] / 2
        d = np.full(np.shape(X), 1e3)
        for pts in R.SOLE_FACETS_L if kind == "facet" else R.SOLE_RIBS_L:
            for pp in (pts, R.mirrored(pts)):
                w = [tuple(map(float, self.to_world_xy(u, v))) for u, v in pp]
                d = np.minimum(d, polygon_sdf(X, Y, w))
        return d

    def skirt_sdf(self, Y, Z, kind):
        """Side-view distance to the toe skirt zones ('panel', 'rib'); < 0 inside."""
        pts = [(float(self.to_world_xy(0, v)[1]), float(z))
               for v, z in (R.SKIRT_PANEL if kind == "panel" else R.SKIRT_RIB)]
        return polygon_sdf(Y, Z, pts)

    @staticmethod
    def _hex_sdf(x, y, r):
        k = np.array([-0.8660254, 0.5, 0.57735])
        px, py = np.abs(x), np.abs(y)
        dot = np.minimum(k[0] * px + k[1] * py, 0)
        px = px - 2 * dot * k[0]
        py = py - 2 * dot * k[1]
        px = px - np.clip(px, -k[2] * r, k[2] * r)
        py = py - r
        return np.sqrt(px * px + py * py) * np.sign(py)

    def graphics_shapes(self):
        """World-space chevron polygons / stripes (both sides)."""
        shapes = []
        for side in (0, 1):
            for pts, w in R.SOLE_STRIPES_L:
                pp = R.mirrored(pts) if side else pts
                shapes.append(("stripe", [tuple(map(float, self.to_world_xy(u, v))) for u, v in pp], w))
            for pts in R.SOLE_POLYS_L:
                pp = R.mirrored(pts) if side else pts
                shapes.append(("poly", [tuple(map(float, self.to_world_xy(u, v))) for u, v in pp], 0))
        return shapes

    def graphics_sdf(self, X, Y):
        d = np.full(np.shape(X), 1e3)
        for kind, pts, w in self.graphics_shapes():
            if kind == "stripe":
                d = np.minimum(d, polyline_dist(X, Y, pts) - w / 2)
            else:
                d = np.minimum(d, polygon_sdf(X, Y, pts) - 0.15)
        return d

    def sole_height_at(self, y):
        _, _, _, zb, _, _ = self.slice_params(np.asarray(y, float))
        return zb

    # --------------------------------------------------- 2-D lookup rasters
    def _rasters(self, XX, YY):
        """Plan-view outline (for crown panel) and face-region raster (for face insert)."""
        sh, g = self.sh, self.g
        # planform polygon from slice extremes
        yy = np.linspace(self.Y0 - 8 * self.sy, self.Y0 + R.REF_FB * self.sy, 600)
        xc, hw, *_ = self.slice_params(yy)
        ok = hw > 0
        left = list(zip(xc[ok] - hw[ok], yy[ok]))
        right = list(zip(xc[ok] + hw[ok], yy[ok]))[::-1]
        self.planform = left + right
        hr = 0.2
        px = np.arange(self.xs[0], self.xs[-1], hr)
        py = np.arange(self.ys[0], self.ys[-1], hr)
        PX, PY = np.meshgrid(px, py, indexing="ij")
        # crown-panel edge from a heavily smoothed outline: on the steep side walls tiny outline
        # wiggles would show up as a wavy panel edge
        from scipy.ndimage import gaussian_filter1d
        sm = lambda v: gaussian_filter1d(np.asarray(v, float), 28, mode="nearest")   # ~6 mm
        yo = yy[ok]
        smooth_plan = list(zip(sm(xc[ok] - hw[ok]), yo)) + list(zip(sm(xc[ok] + hw[ok]), yo))[::-1]
        dplan = polygon_sdf(PX, PY, smooth_plan)
        cp = sh["crown_panel"]
        y_front = -g["face_progression_mm"] + cp["front_setback_mm"]
        self.crown_panel_xy = smax(dplan + cp["side_inset_mm"], y_front - PY, cp["corner_round_mm"]).astype(np.float32)
        self.plan_axes = (px, py)
        # face region raster in (x, z): signed distance inside the face outline
        pz = np.arange(self.zs[0], self.zs[-1], hr)
        FX, FZ = np.meshgrid(px, pz, indexing="ij")
        FY = self.face_y(FX, FZ)
        fx, fz = self.face_grad(FX, FZ)
        nrm = np.stack([fx, -np.ones_like(fx), fz], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        # sample slightly *behind* the face along -n: inside material => face region
        Pb = np.stack([FX, FY, FZ], -1) - nrm * 0.05
        dbody = self.sample(Pb.reshape(-1, 3), order=3).reshape(FX.shape)
        # distance-like value inside the face outline (2-D EDT, sub-pixel refined)
        inside = dbody < 0
        din = ndi.distance_transform_edt(inside) * hr
        dout = ndi.distance_transform_edt(~inside) * hr
        self.face_xz = ndi.gaussian_filter((dout - din).astype(np.float32), 1.0)
        self.face_axes = (px, pz)
        # outline for the *material* boundary only (measurements keep face_xz): probed deeper,
        # where the rounding is not tangent, and smoothed so the edge is a clean curve
        ins = self.sample((Pb - nrm * 0.3).reshape(-1, 3), order=3).reshape(FX.shape) < 0
        self.face_mat = ndi.gaussian_filter((ndi.distance_transform_edt(~ins)
                                             - ndi.distance_transform_edt(ins)).astype(np.float32) * hr, 5.0)
        dA = np.sqrt(1 + fx * fx + fz * fz) * hr * hr
        self.face_area_full = float((inside * dA).sum())
        self.face_area_insert = float(((self.face_xz < -sh["face_insert_inset_mm"]) * dA).sum())

    def lookup2d(self, grid, axes, a, b):
        ax, bx = axes
        ia = (np.asarray(a) - ax[0]) / (ax[1] - ax[0])
        ib = (np.asarray(b) - bx[0]) / (bx[1] - bx[0])
        return ndi.map_coordinates(grid, [ia.ravel(), ib.ravel()], order=1, mode="nearest").reshape(np.shape(a))

    # ---------------------------------------------------------------- sample
    def to_index(self, P):
        return ((P - self.origin) / self.h_cur).T

    def sample(self, P, order=1):
        P = np.asarray(P, np.float64).reshape(-1, 3)
        idx = self.to_index(P)
        if order == 1:
            return ndi.map_coordinates(self.F, idx, order=1, mode="constant", cval=5.0)
        return ndi.map_coordinates(self.C, idx, order=3, mode="nearest", prefilter=False)

    def normal(self, P, eps=None):
        eps = eps or self.h * 0.6
        P = np.asarray(P, np.float64).reshape(-1, 3)
        n = np.empty_like(P)
        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            n[:, k] = self.sample(P + d, 3) - self.sample(P - d, 3)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return n

    # ---------------------------------------------------------- datums/dims
    def measure(self):
        F, xs, ys, zs = self.F, self.xs, self.ys, self.zs
        g = self.g
        m = {}
        m.update(self.probe_extents(order=3))
        m["HeT"] = m["x_heel_she"] - m["x_toe"]
        m["HoT"] = m["x_hosel_ext"] - m["x_toe"]
        m["FB"] = m["y_back"] - m["y_le"]
        m["FP"] = -m["y_le"]
        m["SC"] = m["z_crown"]
        vol = np.clip(0.5 - F / self.h, 0, 1).sum() * self.h ** 3 / 1000.0
        m["volume_cc"] = float(vol)
        m["face_area_full_mm2"] = self.face_area_full
        m["face_area_insert_mm2"] = self.face_area_insert
        m["loft_deg"] = math.degrees(math.atan(self.face_grad(self.x_fc, self.z_fc)[1]))
        m["lie_deg"] = math.degrees(self.lie)
        m["face_angle_deg"] = math.degrees(math.atan(self.face_grad(self.x_fc, self.z_fc)[0]))
        # leading-edge point (lowest-y point): find on grid
        inside = F < 0
        iy = int(np.argmax(inside.any(axis=(0, 2))))
        sl = inside[:, iy, :]
        ii = np.argwhere(sl)
        c = ii.mean(0)
        m["le_point"] = [float(xs[int(round(c[0]))]), float(m["y_le"]), float(zs[int(round(c[1]))])]
        # back point (highest-y point), same construction
        iy = int(np.nonzero(inside.any(axis=(0, 2)))[0][-1])
        c = np.argwhere(inside[:, iy, :]).mean(0)
        m["back_point"] = [float(xs[int(round(c[0]))]), float(m["y_back"]), float(zs[int(round(c[1]))])]
        # toe point (lowest-x point), same construction
        ix = int(np.argmax(inside.any(axis=(1, 2))))
        c = np.argwhere(inside[ix]).mean(0)
        m["toe_point"] = [float(m["x_toe"]), float(ys[int(round(c[0]))]), float(zs[int(round(c[1]))])]
        # crown top point (highest-z point of the body, hosel excluded as for SC)
        body = inside.copy()
        body[xs > self.x_toe + g["het_mm"] - 1.0] = False
        iz = int(np.nonzero(body.any(axis=(0, 1)))[0][-1])
        c = np.argwhere(body[:, :, iz]).mean(0)
        m["crown_point"] = [float(xs[int(round(c[0]))]), float(ys[int(round(c[1]))]), float(m["SC"])]
        self.meas = m
        return m

    def cg_point(self):
        cg = self.pack["cg_target"]
        z = cg["cg_h_c"]
        y = self.meas["y_le"] + cg["cg_d_a"]
        x = (z * math.cos(self.lie) - cg["cg_l_a"]) / math.sin(self.lie)
        return np.array([x, y, z])

    def face_point(self, x, z):
        return np.array([x, float(self.face_y(x, z)), z])

    def face_edge_z(self, x, top=True):
        """z of the face outline (top or bottom) at a given x."""
        px, pz = self.face_axes
        col = self.lookup2d(self.face_xz, self.face_axes, np.full(pz.shape, x), pz)
        ins = np.nonzero(col < 0)[0]
        if ins.size == 0:
            return float("nan")
        i = ins[-1] if top else ins[0]
        j = i + 1 if top else i - 1
        if j < 0 or j >= col.size:
            return float(pz[i])
        f0, f1 = col[i], col[j]
        t = f0 / (f0 - f1)
        return float(pz[i] + t * (pz[j] - pz[i]))

    def cg_dims(self):
        """Derive every CG dimension from geometry + the placed CG point."""
        C = self.cg_point()
        # sweet spot: point on face whose normal passes through CG
        x, z = C[0], C[2]
        for _ in range(40):
            n = self.face_normal(x, z)
            P = self.face_point(x, z)
            t = np.dot(C - P, n)
            Q = C - t * n
            x, z = Q[0], Q[2]
        S = self.face_point(x, z)
        nS = self.face_normal(x, z)
        d = {}
        d["CG"] = C
        d["SS"] = S
        d["n_SS"] = nS
        d["cg_d_b"] = float(np.linalg.norm(C - S))
        d["cg_h_b"] = float(S[2])
        d["cg_h_c"] = float(C[2])
        d["cg_d_a"] = float(C[1] - self.meas["y_le"])
        d["cg_d_c"] = float(C[1])
        d["cg_l_a"] = float(C[2] * math.cos(self.lie) - C[0] * math.sin(self.lie))
        foot = self.axis * np.dot(C, self.axis)
        d["axis_foot"] = foot
        d["cg_l_b"] = float(np.hypot(foot[0] - C[0], C[1]))
        d["cg_angle_deg"] = float(math.degrees(math.atan2(C[1], foot[0] - C[0])))
        # along-face distances in the toe-view section through the sweet spot
        zb = self.face_edge_z(S[0], top=False)
        zt = self.face_edge_z(S[0], top=True)

        def arc(z0, z1):
            zz = np.linspace(z0, z1, 400)
            yy = self.face_y(S[0], zz)
            return float(np.sum(np.hypot(np.diff(yy), np.diff(zz))))
        d["face_bottom"] = self.face_point(S[0], zb)
        d["face_top"] = self.face_point(S[0], zt)
        d["cg_h_a"] = arc(zb, S[2])
        d["cg_h_d"] = arc(S[2], zt)
        self.cgd = d
        return d
