"""02 · STRATA: the mark, die cut.

The logo is the plateau and the ground under it is surveyed in steps: the first contour
follows the block, and each one down lets go a little more, until the base is a coastline.
The goat is already at the top.
"""
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from skimage import measure

from lib import C, logo, logo_d, logo_shape, n, path, pixel_goat, rrect, smooth_path, sweep, text

W, H = 880, 480            # 88 × 48 mm artboard
LW = 600                   # the logo is 60 mm wide
LX, LY = 140, 128
K = LW / 559.0
LH = 163 * K
STEP = 1.5                 # survey grid, in units
LEVELS = [6, 13, 20, 28, 36, 45, 55, 66, 78]  # how far each terrace reaches from the block
H0, HK, HB = 12, 3.3, 13   # wall heights: the logo block, each terrace, the base slab
SEED = 6


def _field(plinth):
    xs = np.arange(-60, W + 60 + STEP, STEP)
    ys = np.arange(-60, H + 60 + STEP, STEP)
    X, Y = np.meshgrid(xs, ys)
    dist = shapely.distance(shapely.points(X.ravel(), Y.ravel()), plinth).reshape(X.shape)
    rng = np.random.default_rng(SEED)

    def noise(sig):
        v = gaussian_filter(rng.standard_normal(X.shape), sig / STEP, mode='wrap')
        return v / np.abs(v).max()

    lo, mid, hi = noise(150), noise(48), noise(17)
    ramp = np.clip(dist / 32, 0, 1) ** 1.3             # nothing moves at the block's edge
    south = np.clip((Y - (LY + LH * 0.5)) / (LH * 0.9), -0.5, 1.2)
    lean = 1 + 0.40 * lo + 0.26 * south                # more ground to the south, where the labels go
    F = dist / np.clip(lean, 0.62, 1.9) + ramp * (12.5 * mid + 4.2 * hi)
    return xs, ys, F


def _region(xs, ys, F, level):
    pad = np.pad(F, 1, constant_values=F.max() + 100)
    out = None
    for c in measure.find_contours(pad, level):
        pts = [(xs[0] + (q[1] - 1) * STEP, ys[0] + (q[0] - 1) * STEP) for q in c]
        if len(pts) < 8:
            continue
        p = Polygon(pts).buffer(0)
        if p.area < 80:
            continue
        out = p if out is None else out.symmetric_difference(p)
    return out


def build():
    top = logo_shape(LX, LY, LW)
    plinth = rrect(LX, LY, LW, LH, 10 * K)                               # the block with its slots filled
    xs, ys, F = _field(plinth)
    regions = []
    for lv in LEVELS:
        r = unary_union([_region(xs, ys, F, lv), plinth])
        r = max(getattr(r, 'geoms', [r]), key=lambda g: g.area)          # the landmass the logo stands on
        regions.append(Polygon(r.exterior))                              # no lakes
    NK = len(LEVELS)
    offs = [H0 + i * HK for i in range(NK)]                              # how far down each terrace sits
    tops = ['#3A3837', '#353332', '#302E2D', '#2C2A29', '#282625', '#242221', '#201F1E', '#1D1C1B', '#1A1918']
    art, solid = [], []

    for i in range(NK - 1, -1, -1):
        g = affinity.translate(regions[i], 0, offs[i])
        hh = HB if i == NK - 1 else HK
        wall = sweep(g, 0, hh)
        solid.append(wall)
        art.append(f'<path d="{smooth_path(wall, gap=5, sigma=1.0, tol=0.3)}" fill="{C["black"]}"/>')
        if i == NK - 1:                                                  # strata in the base slab
            for j in (1, 2):
                gj = affinity.translate(g, 0, hh * j / 3)
                art.append(f'<path d="{smooth_path(gj, gap=5, sigma=1.0, tol=0.3)}" fill="none" stroke="{C["mid"]}" '
                           f'stroke-opacity=".5" stroke-width="1.1"/>')
        index = i % 2 == 0
        art.append(f'<path d="{smooth_path(g, gap=5, sigma=1.0, tol=0.3)}" fill="{tops[i]}" stroke="{C["smoke"]}" '
                   f'stroke-opacity="{".46" if index else ".24"}" stroke-width="{"1.5" if index else "1.1"}"/>')

    # ── survey furniture on the south terraces ────────────────────────────────────────────
    by = LY + LH + offs[4] + 44
    art.append(f'<rect x="{n(LX + 2)}" y="{n(by - 12)}" width="11" height="11" fill="{C["blue"]}"/>')
    art.append(text('W27 · WATERLOO, ON', LX + 24, by - 1, 17.5, 'mono', 600, 0.07, fill=C['smoke']))
    art.append(text("43°28'N 80°32'W", LX + LW - 2, by - 1, 17.5, 'mono', 600, 0.07, 'end', fill=C['smoke']))

    # ── the plateau: the logo, exact ──────────────────────────────────────────────────────
    wall0 = sweep(top, 0, H0)
    solid.append(wall0)
    art.append(f'<path d="{path(wall0, 2)}" fill="{C["blue_d"]}"/>')
    for j in (1, 2):                                                     # strata on the logo's front wall
        art.append(f'<path d="{logo_d(LX, LY + H0 * j / 3, LW)}" fill="none" stroke="{C["navy"]}" stroke-opacity=".6" '
                   f'stroke-width="0.9" clip-path="url(#strata-wall)"/>')
    art.append(logo(LX, LY, LW, C['blue']))

    # ── the goat, on the ridge behind the first C ─────────────────────────────────────────
    land = unary_union(solid)
    cell = 3.7
    gx = LX + 46 * K
    ridge = []
    for c in (2, 4, 9, 11):                                              # where each hoof lands
        x = gx + (c + 0.5) * cell
        hit = land.intersection(LineString([(x, -100), (x, H + 100)]))
        ridge.append(hit.bounds[1])
    gy = max(ridge) + 0.6
    art.append(pixel_goat(gx, gy, cell, C['black']))
    goat = box(gx + cell, gy - 13 * cell, gx + 14 * cell, gy)

    body = unary_union([land, goat])
    cut = body.buffer(22, quad_segs=24).buffer(34, quad_segs=24).buffer(-34, quad_segs=24)
    defs = f'<clipPath id="strata-wall"><path d="{path(wall0.difference(top), 2)}"/></clipPath>'
    return dict(
        id='strata', anchor='strata', no='02', name='Strata', w=W, h=H,
        art=''.join(art), defs=defs, cut=smooth_path(cut, gap=9, sigma=1.8, tol=0.5), cut_shape=cut,
        kind='The mark', alt='Sticker 02: the CXC logo as a blue plateau on a dark terraced island, with a pixel goat on the ridge and the coordinates of Waterloo.',
        idea='The logo as the high ground. The first contour is the block’s own outline, and each one down lets go a little more, until the base is a coastline. The goat got to the ridge first.',
        spec=[('Cut', 'Die cut, 2.2 mm white border'), ('Stock', 'White vinyl'), ('Finish', 'Gloss laminate'), ('Inks', 'CMYK, rich black')],
        look=['Nine terraces, generated from the logo’s distance field. Seed 6: the home page says this is year six.',
              "The coordinates are STC’s: 43°28'N 80°32'W.",
              'The logo itself is untouched: exact paths, flat CXC blue.'],
        inks=[(C['blue'], 'CXC blue'), (C['blue_d'], 'Wall'), (C['dark'], 'Terrace'), (C['black'], 'Black'), (C['smoke'], 'Smoke')],
    )
