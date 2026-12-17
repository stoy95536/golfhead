"""Small signed-distance helpers (numpy, vectorised, chunked)."""
import numpy as np


def smin(a, b, k):
    """Polynomial smooth union (k = blend radius, mm)."""
    if np.isscalar(k) and k <= 0:
        return np.minimum(a, b)
    k = np.maximum(k, 1e-6)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def _seg_dist2(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    t = ((px - ax) * abx + (py - ay) * aby) / max(abx * abx + aby * aby, 1e-12)
    t = np.clip(t, 0.0, 1.0)
    dx, dy = px - ax - t * abx, py - ay - t * aby
    return dx * dx + dy * dy


def polyline_dist(px, py, pts, chunk=2_000_000):
    """Unsigned distance to an open polyline."""
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    out = np.empty(px.shape, np.float64)
    fx, fy, fo = px.ravel(), py.ravel(), out.ravel()
    for s in range(0, fx.size, chunk):
        x, y = fx[s:s + chunk], fy[s:s + chunk]
        d2 = np.full(x.shape, np.inf)
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            np.minimum(d2, _seg_dist2(x, y, ax, ay, bx, by), out=d2)
        fo[s:s + chunk] = np.sqrt(d2)
    return out


def polygon_sdf(px, py, pts, chunk=2_000_000):
    """Signed distance to a closed polygon (negative inside)."""
    pts = list(pts)
    closed = pts + [pts[0]]
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    out = np.empty(px.shape, np.float64)
    fx, fy, fo = px.ravel(), py.ravel(), out.ravel()
    for s in range(0, fx.size, chunk):
        x, y = fx[s:s + chunk], fy[s:s + chunk]
        d2 = np.full(x.shape, np.inf)
        inside = np.zeros(x.shape, bool)
        for (ax, ay), (bx, by) in zip(closed[:-1], closed[1:]):
            np.minimum(d2, _seg_dist2(x, y, ax, ay, bx, by), out=d2)
            cond = ((ay > y) != (by > y))
            xint = ax + (y - ay) * (bx - ax) / np.where(by - ay == 0, 1e-12, by - ay)
            inside ^= cond & (x < xint)
        fo[s:s + chunk] = np.where(inside, -1.0, 1.0) * np.sqrt(d2)
    return out


def rounded(sdf, r):
    return sdf - r


def capped_cylinder(p, a, b, r):
    """Exact SDF of a capped cylinder from a to b with radius r. p: (...,3)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ba = b - a
    L = float(np.sqrt(ba @ ba))
    e = ba / L
    pa = p - a
    t = pa @ e
    perp = np.sqrt(np.maximum((pa * pa).sum(-1) - t * t, 0.0))
    dx = perp - r
    dy = np.abs(t - L / 2) - L / 2
    return np.minimum(np.maximum(dx, dy), 0.0) + np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
