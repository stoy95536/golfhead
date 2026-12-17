"""Baseline shape tables traced from the reference figure (Crown / Toe / Hosel / Sole views).

All tables are in the *reference* frame (mm of the reference head):
  s  : distance from the toe extreme toward the heel (0 .. ~124.8)
  yr : distance behind the leading edge (0 .. 118.14)
They are rescaled to the customer HeT / FB / SC by geometry.py, so they only
carry the *character* of the outline, not the target sizes.  Every value is an
adjustable baseline, not customer data.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

_YD = np.arange(-8.0, 118.14 + 1e-9, 0.05)


def smooth_table(tab, sigma_mm=2.5):
    """PCHIP + Gaussian smoothing -> dense table (removes slope kinks that show as banding)."""
    f = PchipInterpolator(tab[:, 0], tab[:, 1], extrapolate=True)
    v = gaussian_filter1d(f(_YD), sigma_mm / 0.05, mode="nearest")
    return np.stack([_YD, v], 1)

REF_HET = 123.68
REF_FB = 118.14
REF_SC = 64.71

# planform toe-side boundary s_toe(yr)  (crown-view silhouette, toe side)
TOE_S = np.array([
    (-8, 40.0), (0, 30.0), (4, 24.5), (8, 19.5), (12, 15.0), (16, 11.0), (20, 8.0), (24, 5.3), (28, 3.54), (32, 2.21),
    (36, 1.11), (40, 0.44), (44, 0.0), (52, 0.0), (56, 0.05), (60, 0.44), (64, 0.89), (68, 1.55),
    (72, 2.88), (76, 4.31), (80, 5.75), (84, 7.63), (88, 10.07), (92, 12.61), (96, 15.27),
    (100, 18.36), (104, 22.12), (108, 27.43), (112, 32.74), (116, 42.26)])
# planform heel-side boundary s_heel(yr) (front part smoothed: reference is hidden by the neck)
HEEL_S = np.array([
    (-8, 100.0), (0, 108.0), (4, 113.5), (8, 118.0), (14, 122.3), (20, 124.0), (40, 124.7), (52, 124.6), (56, 123.67), (60, 122.12),
    (64, 120.8), (68, 119.25), (72, 118.03), (76, 115.49), (80, 113.72), (84, 111.72),
    (88, 109.62), (92, 106.97), (96, 105.09), (100, 100.66), (104, 96.46), (108, 92.26),
    (112, 86.5), (116, 78.32)])
TIP_S = 61.3          # back tip centre (s)

# centre-line crown height zt(yr) (toe-view silhouette top)
CROWN_Z = np.array([
    (-8, 61.0), (0, 61.6), (9, 62.4), (18, 63.7), (28, 64.71), (36, 64.1), (46.7, 61.7),
    (57.7, 58.3), (68.7, 53.9), (79.7, 48.9), (90.7, 42.3), (101.8, 34.6), (108, 29.5),
    (112.8, 24.7), (116, 20.6), (118.14, 17.2)])
# centre-line sole height zb(yr)
SOLE_Z = np.array([
    (-8, 1.4), (0, 0.7), (8, 0.15), (14, 0.0), (25, 0.25), (35.7, 0.8), (46, 1.5), (57.7, 2.5),
    (68, 3.5), (79.7, 4.8), (90, 6.0), (101.8, 7.6), (110.6, 9.8), (115, 12.2), (118.14, 15.6)])


# ---- sole graphics, traced in the sole-view crop (zoom pixel coords) -----------
def _zoom_to_norm(zx, zy):
    s_mm = (zx / 2.0 - 30.0) / 4.545
    t_mm = ((zy + 300.0) / 2.0 - 75.0) / 4.45
    return s_mm / REF_HET, t_mm / REF_FB


def _conv(pts):
    return [_zoom_to_norm(*p) for p in pts]


PORT_CENTER = _zoom_to_norm(627, 760)          # weight port centre (u, v)
MIRROR_U = PORT_CENTER[0]

# left-hand chevron group; stripes are (polyline, width_mm), polys are filled
SOLE_STRIPES_L = [
    (_conv([(140, 528), (377, 110), (470, 192), (562, 578), (483, 668)]), 1.45),
    (_conv([(232, 505), (500, 822)]), 3.1),
    (_conv([(372, 165), (410, 252)]), 1.3),
    (_conv([(338, 528), (440, 412)]), 2.4),
    (_conv([(418, 262), (528, 598)]), 3.2),
]
SOLE_POLYS_L = [
    _conv([(160, 522), (328, 318), (368, 312), (374, 356), (332, 500), (232, 502)]),
]
# sculpted sole inside the chevron layout: recessed facet and ribbed strips (left hand, mirrored)
SOLE_FACETS_L = [
    _conv([(172, 512), (375, 135), (455, 200), (542, 575), (522, 600), (448, 405), (345, 520), (240, 500)]),
]
SOLE_RIBS_L = [
    _conv([(445, 300), (485, 300), (548, 570), (532, 585)]),
]
# toe-side skirt (fraction of FB from the face, height mm): recessed wedge + ribbed band
SKIRT_PANEL = [(0.17, 18.0), (0.20, 26.0), (0.52, 25.0), (0.84, 19.0), (0.50, 16.5)]
SKIRT_RIB = [(0.24, 19.2), (0.24, 22.0), (0.50, 21.8), (0.56, 18.4)]
PORT_HEX = _conv([(560, 672), (700, 672), (728, 718), (690, 825), (570, 825), (530, 718)])
PORT_TRAY = _conv([(430, 604), (828, 604), (712, 858), (548, 858)])


def mirrored(pts):
    return [(2 * MIRROR_U - u, v) for (u, v) in pts]
