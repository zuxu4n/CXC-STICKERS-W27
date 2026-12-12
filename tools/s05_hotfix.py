"""05 · HOTFIX: the goat, through a thermal camera.

Friday, 16:59, and something is going out to production. The camera sees what the status page
does not: warm eyes, a cold nose, horns that cool toward their tips. The picture is a temperature
field cut into even bands, so it is a heat map and a contour drawing at once; nothing is outlined,
the animal is only where the warmth is.
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter
from shapely import contains_xy
from shapely.geometry import Polygon
from shapely.ops import unary_union
from skimage import measure

from lib import fit_path, n, rrect, rrect_d, text, text_shape

W, H = 560.0, 720.0
CX = W / 2
EY = 372.0                  # the goat's eye line
HS = 1.26                   # the size of the head: sticker units to one unit of the drawing below
RAD = 18.0                  # the corners of the print
BLEED = 20
STEP = 1.6                  # the field is sampled every 0.16 mm
M = 24.0                    # the field runs this far past the sticker, to cover the bleed
YAW = 9.0                   # the head is turned a little to one side: degrees
WHITE = '#FFFFFF'
CAP = 0.668                 # the cap height of the camera's type, in em

# the scale, coldest first, one colour per band: even steps of lightness from blue-black
# through plum, wine and vermilion to straw
HEAT = ['#060616', '#110C2E', '#1E1148', '#341659', '#4E1B66', '#6C1F6B', '#8E2368', '#B02C5B',
        '#D03E46', '#E75F2E', '#F6851D', '#F9AF37', '#F6D678', '#FAF5CF']
LEVELS = [0.08 + 0.072 * i for i in range(13)]
T_COLD, T_HOT = 21.0, 39.0  # what the ends of the scale read, in °C

# The goat, from the front, in its own units: x from the centre line, y down from the eye line.
# The face is an outline (right half, poll to chin); ears and neck are strokes with a varying radius.
FACE = [(0, -56), (13, -55.5), (25, -52.5), (35, -45.5), (41, -35), (45, -22), (48.5, -10), (52, 1), (51.5, 11),
        (47.5, 22), (43.5, 36), (40.5, 52), (38, 70), (35.5, 90), (33.5, 108), (33, 122), (31.5, 133), (27, 142),
        (17, 148.5), (0, 150.5)]
EAR = [(44, -24, 6.5), (62, -21, 11.5), (82, -19, 14.5), (104, -20, 12.5), (119, -23.5, 8), (129, -27, 3)]
NECK = [(0, 80, 38), (0, 125, 46), (0.5, 160, 44), (2, 195, 28), (4.5, 225, 10)]


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _turn():
    return math.sin(math.radians(YAW))


def _spine(ctrl, side=1, droop=0.0, back=None, gap=0.9):
    """Control points to samples along a smooth spine: positions, radii, and the distance run so far."""
    c = np.asarray(ctrl, float)
    a = math.radians(droop)                                 # hung a little lower, about its root
    off = (c[:, :2] - c[0, :2]) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    uv = (c[0, :2] + off) * [side, 1]
    t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(uv, axis=0).T))])
    tt = np.linspace(0, t[-1], max(2, int(t[-1] / gap)))
    uv = CubicSpline(t, uv, bc_type='natural')(tt)
    if back is not None:                                    # what lies behind the brow slides the other way
        uv[:, 0] -= _turn() * back(uv, tt)
    return uv, PchipInterpolator(t, c[:, 2])(tt), tt


def _horn(side):
    """A horn grows as a spiral: it leaves the skull almost upright, and turns outward faster the further it gets."""
    length, turn = (236.0, 165.0) if side > 0 else (231.0, 160.0)        # no two horns are quite alike
    s = np.arange(0.0, length, 0.9)
    way = np.radians(84.0 - turn * (s / length) ** 2.6)
    uv = np.column_stack([side * (19.0 + np.cumsum(np.cos(way)) * 0.9), -36.0 - np.cumsum(np.sin(way)) * 0.9])
    uv[:, 0] -= _turn() * (8 + 90 * (s / length) ** 0.8)                # horns sweep back, away from the camera
    knots = 1 + 0.10 * np.cos(2 * np.pi * s / 11.5) * np.clip((s - 14) / 30, 0, 1)       # a year's growth, a ridge
    return uv, (1.2 + 15.6 * (1 - s / length) ** 0.85) * knots, s


def _near(us, vs, pts, r, pad, chunk=48):
    """For the cells around some points: how far the nearest is (less its radius), and which it is."""
    reach = r.max() + pad
    iu = np.nonzero((us >= pts[:, 0].min() - reach) & (us <= pts[:, 0].max() + reach))[0]
    iv = np.nonzero((vs >= pts[:, 1].min() - reach) & (vs <= pts[:, 1].max() + reach))[0]
    su, sv = np.meshgrid(us[iu], vs[iv])
    best = np.full(su.shape, 1e9)
    bj = np.zeros(su.shape, int)
    for i in range(0, len(pts), chunk):
        dd = np.hypot(su[None] - pts[i:i + chunk, 0, None, None], sv[None] - pts[i:i + chunk, 1, None, None]) - r[i:i + chunk, None, None]
        k = dd.argmin(0)
        m = np.take_along_axis(dd, k[None], 0)[0]
        up = m < best
        best[up], bj[up] = m[up], k[up] + i
    return iu, iv, su, sv, best, bj


def _stroke(us, vs, uv, r, pad=30.0):
    """For every cell: its distance from a stroke (negative inside) and the sample it is nearest to."""
    d = np.full((len(vs), len(us)), 1e3)
    j = np.zeros(d.shape, int)
    iu, iv, _, _, best, bj = _near(us, vs, uv, r, pad)
    d[np.ix_(iv, iu)] = best
    j[np.ix_(iv, iu)] = bj
    return d, j


def _outline(us, vs, half, bend, pad=30.0):
    """The same for a closed outline given as its right half, top to bottom: mirrored, smoothed, signed."""
    c = np.asarray(half, float)
    loop = np.vstack([c, c[-2:0:-1] * [-1, 1], c[:1]])
    t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(loop, axis=0).T))])
    ring = CubicSpline(t, loop, bc_type='periodic')(np.linspace(0, t[-1], int(t[-1] / 0.5)))
    ring[:, 0] = bend(ring[:, 0], ring[:, 1])
    d = np.full((len(vs), len(us)), 1e3)
    iu, iv, su, sv, best, _ = _near(us, vs, ring, np.zeros(len(ring)), pad)
    d[np.ix_(iv, iu)] = np.where(contains_xy(Polygon(ring), su, sv), -best, best)
    return d


def _field():
    """The temperature everywhere, 0 (cold) to 1 (hot)."""
    xs = np.arange(-M, W + M + STEP, STEP)
    ys = np.arange(-M, H + M + STEP, STEP)
    us, vs = (xs - CX) / HS, (ys - EY) / HS             # the drawing's own coordinates
    U, V = np.meshgrid(us, vs)
    heat = np.zeros(U.shape)            # the goat's own heat, already weighted by how much goat there is
    cover = np.zeros(U.shape)           # how much goat there is
    cell = STEP / HS
    turn = _turn()

    # The head is turned a touch, so what is nearer the camera slides one way and what is further the other:
    # the muzzle is nearest, and the near half of the face shows a little wider than the far half.
    def forward(v):
        return 0.55 * np.clip(v, 0, None)

    def bend(u, v):
        return u * (1 - 0.8 * turn * np.sign(u)) + turn * forward(v)

    F = U - turn * forward(V)
    F = F / (1 - 0.8 * turn * np.sign(F))                   # where on the face each cell of the picture falls

    def spot(cu, cv, su, sv):
        return np.exp(-0.5 * (((F - cu) / su) ** 2 + ((V - cv) / sv) ** 2))

    def both(cu, cv, su, sv):
        return spot(cu, cv, su, sv) + spot(-cu, cv, su, sv)

    def lay(d, temp, edge=7.0, weight=1.0):
        m = _ease(0.5 - d / edge) * weight                 # soft at the edge: warmth has no outline
        heat[:] = heat * (1 - m) + temp * m
        cover[:] = 1 - (1 - cover) * (1 - m)

    def stroke(uv, r, s, pad=30.0):
        d, j = _stroke(us, vs, uv, r, pad)
        return d, np.clip(-d / r[j], 0, 1), s[j]            # distance, depth (0 at the rim, 1 on the spine), run

    # the body, behind: a long coat, so barely warmer than the room
    rho = np.hypot((U - 2.0) / 80.0, (V - 320.0) / 165.0)
    lay((rho - 1) * 80.0, 0.10 + 0.04 * (1 - np.clip(rho, 0, 1) ** 2), edge=18.0)
    # the neck, warmest under the jaw
    d, u, s = stroke(*_spine(NECK, back=lambda uv, s: 0.5 * (uv[:, 1] - 80) - 20), pad=60.0)
    lay(d, 0.33 - 0.15 * _ease((V - 90) / 100) - 0.12 * (1 - u) ** 2, edge=14.0)
    # ears: thin skin, warm down the middle and warmest near the head
    for side, droop in ((1, 0.0), (-1, 7.0)):
        d, u, s = stroke(*_spine(EAR, side, droop, back=lambda uv, s: 41 + 0.3 * s))
        lay(d, 0.40 + 0.30 * u ** 1.2 * (1 - 0.4 * s / s.max()), edge=5.0)
    # the face
    d = _outline(us, vs, FACE, bend)
    rim = _ease(-d / 17.0)                                  # 0 on the outline, 1 well inside it
    wide = np.interp(V, [-60, -8, 100, 150], [34, 42, 26, 24])
    t = 0.57 + 0.14 * np.exp(-0.5 * (F / wide) ** 2)       # brow and bridge face the camera
    t -= 0.27 * np.clip((V + 5) / 140, 0, 1) ** 1.1         # and the face cools all the way down to the nose
    t += 0.12 * both(35, 0, 11, 7.5)                        # round the eyes
    t += 0.36 * both(36.5, 0.5, 5.5, 3.2)                   # the eyes, hottest of all
    t += 0.10 * both(31.5, 0.5, 3.2, 2.6)                   # and hottest at their inner corners
    t -= 0.16 * spot(0, 136, 4.5, 13)                       # the nose, cold and wet, and the cleft under it
    t -= 0.04 * spot(0, -46, 12, 9)                         # the forelock
    lay(d, t - 0.15 * (1 - rim) ** 1.5 * (1 - 0.6 * _ease((V - 90) / 50)))
    # the horns: warm where they leave the skull, room-cold by the tip
    for side in (1, -1):
        d, u, s = stroke(*_horn(side))
        core = np.interp(s / s.max(), [0, 0.15, 0.4, 0.7, 1], [0.60, 0.54, 0.43, 0.28, 0.14])
        lay(d, core - 0.10 * (1 - u) ** 1.5, edge=5.0, weight=_ease(s / 18.0))

    # the room: cold, and a little warmer where the animal has been breathing into it
    room = 0.045 + 0.125 * gaussian_filter(cover, 30 / cell, mode='nearest') ** 0.8
    return xs, ys, gaussian_filter(heat + (1 - cover) * room, 2.2 / STEP)


def _above(xs, ys, f, level, least=28.0):
    """Everywhere the field is at or above a level, as a shape."""
    pad = np.pad(f, 1, constant_values=-1.0)
    rings = []
    for c in measure.find_contours(pad, level):
        if len(c) < 8:
            continue
        p = Polygon(np.column_stack([xs[0] + (c[:, 1] - 1) * STEP, ys[0] + (c[:, 0] - 1) * STEP]))
        if not p.is_valid:
            p = p.buffer(0)
        if p.area >= least:
            rings.append(p)
    rings.sort(key=lambda p: -p.area)
    out = None
    for p in rings:
        out = p if out is None else out.symmetric_difference(p)
    return out


def _solid(g, least=5.0):
    """Only the areas of a shape: what is left of it after a cut can include stray lines and specks."""
    parts = [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area >= least]
    return unary_union(parts) if parts else None


def _note(s, x, y, anchor='start', size=17.0, wght=600, ls=0.12):
    """A caption in the camera's type, placed by its ink: x is where the first letter starts (or the last one ends)."""
    x0, _, x1, _ = text_shape(s, x, y, size, 'mono', wght, ls, anchor).bounds
    return text(s, 2 * x - (x1 if anchor == 'end' else x0), y, size, 'mono', wght, ls, anchor, fill=WHITE)


def build():
    xs, ys, full = _field()
    cut = rrect(0, 0, W, H, RAD)
    sheet = cut.buffer(BLEED)                                   # everything that gets ink

    art = [f'<path d="{rrect_d(-BLEED, -BLEED, W + 2 * BLEED, H + 2 * BLEED, RAD + BLEED)}" fill="{HEAT[0]}"/>']
    for i, lv in enumerate(LEVELS):
        g = _above(xs, ys, full, lv)
        g = _solid(g.intersection(sheet)) if g is not None else None
        if g is not None:
            art.append(f'<path d="{fit_path(g, 0.3)}" fill="{HEAT[i + 1]}" fill-rule="evenodd"/>')

    # the camera's overlay: a spot on the brow and what it reads, the scale, four quiet captions
    edge = 34.0                                                 # the margin, measured to the ink
    cap = CAP * 17.0
    sx, sy, r, arm = CX, EY - 22 * HS, 8.0, 7.5
    art.append(f'<path d="M{n(sx - r - arm)} {n(sy)}H{n(sx - r)}M{n(sx + r)} {n(sy)}H{n(sx + r + arm)}M{n(sx)} {n(sy - r - arm)}V{n(sy - r)}M{n(sx)} {n(sy + r)}V{n(sy + r + arm)}'
               f'M{n(sx - r)} {n(sy)}a{n(r)} {n(r)} 0 1 0 {n(2 * r)} 0a{n(r)} {n(r)} 0 1 0 {n(-2 * r)} 0" fill="none" stroke="{WHITE}" stroke-width="2.5"/>')
    spot = float(full[int(round((sy - ys[0]) / STEP)), int(round((sx - xs[0]) / STEP))])
    band = sum(spot >= lv for lv in LEVELS)
    reading = T_COLD + (T_HOT - T_COLD) * (band + 0.5) / len(HEAT)
    art.append(_note(f'SPOT {reading:.1f}°C', edge, edge + cap))
    art.append(_note('FRI 16:59', W - edge, edge + cap, 'end'))
    art.append(_note('HOTFIX', edge, H - edge, size=19.0, wght=700, ls=0.28))
    art.append(_note('CXC W27', W - edge, H - edge, 'end'))
    # the scale, hot at the top, held in a bracket
    bw, cellh, rule = 8.0, 13.0, 2.5
    bh = cellh * len(HEAT)
    bx, by = W - edge - rule - bw, EY - bh / 2
    for i, c in enumerate(reversed(HEAT[1:])):
        art.append(f'<rect x="{n(bx)}" y="{n(by + i * cellh)}" width="{n(bw + 1)}" height="{n(cellh + 0.5)}" fill="{c}"/>')
    ty = by + bh * (T_HOT - reading) / (T_HOT - T_COLD)
    art.append(f'<path d="M{n(bx - 3)} {n(by - rule / 2)}H{n(W - edge - rule / 2)}V{n(by + bh + rule / 2)}H{n(bx - 3)}M{n(bx - 13)} {n(ty)}H{n(bx - 4)}" '
               f'fill="none" stroke="{WHITE}" stroke-width="{n(rule)}"/>')
    art.append(_note(f'{T_HOT:.1f}', W - edge, by - rule - 8, 'end'))
    art.append(_note(f'{T_COLD:.1f}', W - edge, by + bh + rule + 8 + cap, 'end'))

    return dict(
        id='hotfix', anchor='hotfix', no='05', name='Hotfix', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs='', cut=rrect_d(0, 0, W, H, RAD), cut_shape=cut,
        kind='Thermal print',
        alt='Sticker 05: a goat\'s head seen through a thermal camera, a quiet print in even bands from blue-black through plum and vermilion to pale straw at the eyes, '
            f'the long ridged horns cooling into the dark; small white captions read SPOT {reading:.1f}°C, FRI 16:59, HOTFIX and CXC W27.',
    )
