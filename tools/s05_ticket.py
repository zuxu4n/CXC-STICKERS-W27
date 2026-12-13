"""05 · ADMIT ONE: the ticket, on clear vinyl.

A souvenir boat ticket, after the clear acrylic ones sold in canal towns. A body you can see through, its surface
rippled like water, so that it flashes white where a ripple faces the light and goes dark where one turns away; the
name of the place in tall outlined capitals; a quay of white clapboard houses under dark metal roofs in fine line,
the way Ontario builds them, standing in turquoise water that pales to white as it comes towards us; and a gold
boat. Then a stub in pool blue, netted with the light on a pool floor, with a scalloped end, the mark, the word
TICKET and a postmark.

Here the place is Waterloo. Its houses stand on fieldstone, with shutters, window boxes, panelled doors under
transom lights, dormers, brick chimneys with clay pots, and gingerbread under the tall gables with a pointed window
in each; the detail thins out with distance, the way it does to the eye. The boat is a cedar canoe, its passenger is
the goat from 01, and two Canada geese swim ahead of it. The houses stand upside down in the water, broken into
bands by the ripples. The postmark has no date in it, and the barcode's bars are a histogram. The light on the stub
is worked out, not drawn: light is sent through a random water surface and the places where it piles up are kept.
The ripples on the body come from the slopes of another such surface, lit from above.

The vinyl is clear. The body is a pale tint of pool blue with no white under it, so whatever the ticket is stuck on
shows through it; its flecks of light are white ink and their shadows ink alone. The scene and the stub are printed
on white ink, so they stay as they are on any laptop. The canoe's hull is gold foil.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from skimage import measure

import goat_lines as G
from lib import C, logo, n, path, pixel_goat, poly, rrect, smooth_open, soft_path, text

W, H = 920, 350                  # 92 × 35 mm
TEAR = 606.0                     # where the stub tears off
BLEED = 20                       # 2 mm of the stub's tint past the cut
INSET = 13.0                     # the name is centred between this and the tear
SEED = 11

INK, WHITE, BLUE = C['black'], '#FFFFFF', C['blue']
SHADE = '#E9F0FB'                # a wall turned away from the light
STONE = '#93A7C6'                # the joints of the quay
POOL = '#22BCC8'                 # the water by the quay, turquoise, fading to white as it comes towards us
DEEP = '#0A6476'                 # deep water: under the quay, in the ripples, in the shadow of a ridge
GLASS = '#5FCFD8'                # the tint of the clear body, as a pool's water tints what lies under it
WOOD, WOOD_L = 'url(#tk-gold)', '#F1D58E'
WELL = '#9C6B22'                 # the inside of the canoe
SHALLOW = '#A6E6E6'              # the water halfway between the quay and us
STUB = ('#46C6CE', '#AEE8E6', '#F2FCFB')   # the stub's tint, from the tear to the scalloped end

# ── the cut: a ticket with a scalloped end and a notch at each end of the tear ─────────────
SCALLOPS, BITE_R, BITE_OUT, NOTCH_R = 9, 12.5, 3.0, 13.0


def _cut():
    chord = 2 * math.sqrt(BITE_R ** 2 - BITE_OUT ** 2)
    land = (H - SCALLOPS * chord) / (SCALLOPS + 1)
    bites = [Point(W + BITE_OUT, land + chord / 2 + i * (land + chord)).buffer(BITE_R, quad_segs=32) for i in range(SCALLOPS)]
    bites += [Point(TEAR, y).buffer(NOTCH_R, quad_segs=32) for y in (0, H)]
    g = rrect(0, 0, W, H, 18).difference(unary_union(bites))
    return g.buffer(-3.2, quad_segs=16).buffer(3.2, quad_segs=16)          # round the teeth and the lips of the notches


# ── light in water ────────────────────────────────────────────────────────────────────────
LM = 34                          # the field runs this far past the artboard


def _light(sig=11.0, fold=0.2, sub=2):
    """Brightness on the floor of a shallow pool, one sample a unit. Rays of light are bent by a smooth random
    surface and counted where they land: they pile up along folds, which is the bright net you see in a pool."""
    nx, ny = W + 2 * LM, H + 2 * LM
    rng = np.random.default_rng(SEED)
    big = (ny * sub, nx * sub)
    h = gaussian_filter(rng.standard_normal(big), sig * sub, mode='wrap')
    h += 0.16 * gaussian_filter(rng.standard_normal(big), sig * sub / 2.2, mode='wrap')
    h /= h.std()
    hy, hx = np.gradient(h)
    hyy, hyx = np.gradient(hy)
    hxy, hxx = np.gradient(hx)

    def folded(d):               # the share of the surface that focuses light before it reaches the floor
        return float(((1 + d * hxx) * (1 + d * hyy) - d * d * hxy * hyx < 0).mean())

    lo, hi = 0.0, 1.0
    while folded(hi) < fold:
        hi *= 2
    for _ in range(36):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if folded(mid) < fold else (lo, mid)
    Y, X = np.mgrid[0:big[0], 0:big[1]].astype(float)
    u, v = ((X + hi * hx) / sub) % nx, ((Y + hi * hy) / sub) % ny
    i0, j0 = np.floor(v).astype(int), np.floor(u).astype(int)
    fy, fx = v - i0, u - j0
    acc = np.zeros((ny, nx))
    for di, dj, wgt in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        np.add.at(acc, ((i0 + di) % ny, (j0 + dj) % nx), wgt)
    return acc / acc.mean()


def _xor(ps):
    while len(ps) > 1:
        ps = [ps[i].symmetric_difference(ps[i + 1]) if i + 1 < len(ps) else ps[i] for i in range(0, len(ps), 2)]
    return ps[0] if ps else Polygon()


def _above(a, level, min_area):
    """The part of a field above a level, as a shape."""
    pad = np.pad(a, 1, constant_values=a.min() - 1)
    ps = []
    for c in measure.find_contours(pad, level):
        if len(c) < 6:
            continue
        p = Polygon([(q[1] - 1 - LM, q[0] - 1 - LM) for q in c]).buffer(0)
        if p.area >= min_area:
            ps.append(p)
    return _xor(ps)


def _soft(g, fill, extra='', gap=3.2, sigma=0.9, res=2):
    """A shape as one soft-edged path. At res 1 it is written in whole units; finer shapes ask for 2 or 4."""
    if g is None or g.is_empty:
        return ''
    tf = '' if res == 1 else f' transform="scale({n(1 / res, 3)})"'
    return f'<path{tf} d="{soft_path(g, gap, sigma, 0.12, res)}" fill="{fill}"{extra}/>'


def _wobble(g, amp, wave, rng, gap=3.0):
    """A shape with its edge pushed in and out a little, the way a brush leaves it."""
    out = []
    for pg in (g.geoms if hasattr(g, 'geoms') else [g]):
        ring = pg.exterior
        pts = np.array([ring.interpolate(d).coords[0] for d in np.arange(0, ring.length, gap)])
        nz = gaussian_filter1d(rng.standard_normal(len(pts)), wave / gap, mode='wrap')
        nz /= np.abs(nz).max()
        d = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
        nrm = np.column_stack([d[:, 1], -d[:, 0]]) / np.hypot(d[:, 0], d[:, 1])[:, None]
        out.append(Polygon(pts + nrm * (amp * nz)[:, None]).buffer(0))
    return unary_union(out)


# ── the place: a quay seen from the water, in perspective ─────────────────────────────────
EX, EY, EZ = -16.2, -20.95, 3.0  # the eye, in metres: over the water, upstream of the first house, above the quay
YAW = math.radians(21)           # looking down the quay, turned a little towards it
FOC, PCX, HOR = 560.0, 484.0, 176.0      # how long the lens is, and where the middle of the view and the horizon fall
_CS, _SN = math.cos(YAW), math.sin(YAW)
QUAY = 0.9                       # the top of the quay above the water
PAVE = '#EEF3FB'                 # its paving
EAVE = '#CFDCF3'                 # the shadow a roof throws on its wall
TILE = '#6E7B92'                 # the standing seams of a roof


def _pt(x, y, z):
    dx, dy, dz = x - EX, y - EY, z - EZ
    f = dx * _CS + dy * _SN
    return PCX + FOC * (dx * _SN - dy * _CS) / f, HOR - FOC * dz / f


def _far(x, y):
    return (x - EX) * _CS + (y - EY) * _SN


def _lw(x, y, k=1.0):
    """A line's weight for how far away it is, never under 0.12 mm."""
    return n(max(1.2, min(1.7, 38 / _far(x, y)) * k), 2)


HAZE = '#41609F'                 # what black turns towards, a long way down the quay


def _ink(x, y):
    """The line colour for how far away something is: black close by, bluer with distance."""
    t = min(0.5, max(0.0, (_far(x, y) - 38) / 110))
    a, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (INK, HAZE))
    return '#' + ''.join(f'{round(u + (v - u) * t):02X}' for u, v in zip(a, b))


def _d(pts, close=True):
    return 'M' + 'L'.join(f'{n(a)} {n(b)}' for a, b in (_pt(*p) for p in pts)) + ('Z' if close else '')


def _face(pts, fill, lw, stroke=INK):
    return f'<path d="{_d(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{lw}" stroke-linejoin="round"/>'


def _flat(pts, fill):
    return f'<path d="{_d(pts)}" fill="{fill}"/>'


def _span(a, b):
    (ax, ay), (bx, by) = _pt(*a), _pt(*b)
    return math.hypot(bx - ax, by - ay)


def _hatch(a0, a1, b0, b1, lw):
    """The tile rows of a roof: lines from its ridge (a0 to a1) down to its eaves (b0 to b1)."""
    k = int(max(_span(a0, a1), _span(b0, b1)) / 6.6)
    if k < 2 or _span(a0, b0) < 7:
        return ''
    seg = []
    for i in range(1, k):
        t = i / k
        seg.append(_d([[a0[j] + (a1[j] - a0[j]) * t for j in range(3)], [b0[j] + (b1[j] - b0[j]) * t for j in range(3)]], close=False))
    return f'<path d="{"".join(seg)}" fill="none" stroke="{TILE}" stroke-width="{lw}"/>'


def _on(o, du):
    """A wall as a map: (u metres along it, v metres up it) → a point in space."""
    return lambda u, v: (o[0] + du[0] * u, o[1] + du[1] * u, o[2] + v)


SIDING = '#D6E0F0'               # the shadow line under each clapboard, on a wall in the light
SIDING_D = '#C9D5EA'             # and on a wall turned away from it
PLINTH = '#DCE4F0'               # the fieldstone the houses stand on
PL = 0.32                        # how high it comes up their walls
GLINT = '#4C5D80'                # the sky, caught in a pane
BRICK = '#C4CFE3'                # the courses of a chimney
PANEL = '#0D44B8'                # the shadow round the panels of a door
TERRA = '#C9734A'                # a chimney pot


def _quad(wall, u0, v0, u1, v1, fill, lw, ink):
    return _face([wall(u0, v0), wall(u1, v0), wall(u1, v1), wall(u0, v1)], fill, lw, ink)


def _lift(p, dz):
    return (p[0], p[1], p[2] + dz)


def _siding(wall, w, v0, ve, vp=None, colour=SIDING, gap=0.24):
    """Clapboards: a fine line under each board, from v0 up to the eaves (ve), or on a gable up to its peak (vp)
    over the middle of the wall. Left out where they would crowd."""
    if _span(wall(w / 2, v0), wall(w / 2, v0 + gap)) < 4.2:
        return ''
    seg, v = [], v0 + gap
    while v < (vp or ve) - 0.12:
        t = 0.0 if v <= ve else (v - ve) / (vp - ve)
        ua, ub = w / 2 * t, w - w / 2 * t
        if ub - ua > 0.25:
            seg.append(_d([wall(ua, v), wall(ub, v)], False))
        v += gap
    return f'<path d="{"".join(seg)}" fill="none" stroke="{colour}" stroke-width="1.2"/>'


def _plinth(wall, w, lw, ink):
    """The fieldstone a wall stands on, with its joints where it is big enough to show them."""
    o = [_quad(wall, 0, 0, w, PL, PLINTH, lw, ink)]
    if _span(wall(0, 0), wall(0, PL)) > 6:
        seg = [_d([wall(u, 0), wall(u, PL)], False) for u in np.arange(0.55, w - 0.2, 0.75)]
        o.append(f'<path d="{"".join(seg)}" fill="none" stroke="{STONE}" stroke-width="1.2"/>')
    return ''.join(o)


def _corners(wall, w, v0, v1, lw, ink):
    """The boards that close the corners of a clapboard wall."""
    if _span(wall(0, v0), wall(0.14, v0)) < 2.2:
        return ''
    return _quad(wall, 0, v0, 0.14, v1, WHITE, lw, ink) + _quad(wall, w - 0.14, v0, w, v1, WHITE, lw, ink)


def _flowers(wall, u, v, w, lw, ink):
    """A window box, spilling over with leaves and flowers."""
    rng = np.random.default_rng(int(u * 97 + v * 13) % 9973)
    k = _span(wall(u, v), wall(u, v + 1))                        # units to the metre, up the wall here
    o = [_quad(wall, u - 0.05, v - 0.46, u + w + 0.05, v - 0.16, WOOD_L, lw, ink)]
    leaf, lite, bloom = [], [], []
    for t in np.linspace(0.0, 1.0, 7):
        px, py = _pt(*wall(u - 0.02 + (w + 0.04) * t, v - 0.15))
        r = 0.11 * k * rng.uniform(0.85, 1.15)
        leaf.append(circle(px, py + 0.02 * k, r))
        lite.append(circle(px - 0.3 * r, py - 0.25 * r, r * 0.55))
        if rng.uniform() < 0.75:
            bloom.append((px + rng.uniform(-0.5, 0.5) * r, py - rng.uniform(0.1, 0.7) * r, rng.uniform() < 0.5))
    o.append(f'<path d="{"".join(leaf)}" fill="{LEAF_D}"/><path d="{"".join(lite)}" fill="{LEAF}"/>')
    for col in (WHITE, BLUE):
        dots = [circle(bx, by, max(0.7, 0.04 * k)) for bx, by, w_ in bloom if w_ == (col == WHITE)]
        if dots:
            o.append(f'<path d="{"".join(dots)}" fill="{col}"/>')
    return ''.join(o)


def circle(x, y, r):
    return f'M{n(x - r)} {n(y)}a{n(r)} {n(r)} 0 1 0 {n(2 * r)} 0a{n(r)} {n(r)} 0 1 0 {n(-2 * r)} 0Z'


def _window(wall, u, v, w, h, lw, ink=INK, shut=None, box=False):
    """A sash window. Small and far, a dark pane with a sill. Near, cased in white under a hood, two lights over
    two, with the sky caught in its upper panes, and, where the house has them, shutters and a box of flowers."""
    a, b, d = wall(u, v), wall(u + w, v), wall(u, v + h)
    wide, tall = _span(a, b), _span(a, d)
    rich = wide > 6.5
    o = []
    if shut and wide > 4:
        sw = w * 0.45
        for s0 in (u - 0.12 - sw, u + w + 0.12):
            o.append(_quad(wall, s0, v - 0.03, s0 + sw, v + h + 0.05, shut, lw, ink))
            if tall > 24:
                lv = [_d([wall(s0 + sw * 0.2, vv), wall(s0 + sw * 0.8, vv)], False) for vv in np.arange(v + 0.12, v + h - 0.04, 0.12)]
                o.append(f'<path d="{"".join(lv)}" fill="none" stroke="{ink}" stroke-width="1.2"/>')
    if rich:
        o.append(_quad(wall, u - 0.17, v + h + 0.09, u + w + 0.17, v + h + 0.22, WHITE, lw, ink))      # the hood
        o.append(_quad(wall, u - 0.09, v - 0.05, u + w + 0.09, v + h + 0.09, WHITE, lw, ink))      # the casing
    o.append(f'<path d="{_d([a, b, wall(u + w, v + h), d])}" fill="{ink}"/>')
    if wide > 7:
        o.append(f'<path d="{_d([wall(u + w * p, v + h * q) for p, q in ((0.06, 0.6), (0.06, 0.8), (0.3, 0.96), (0.52, 0.96))])}" fill="{GLINT}"/>')
    bars = []
    if wide > 11:
        bars.append(_d([wall(u + w / 2, v), wall(u + w / 2, v + h)], False))
    if tall > 13 and wide > 6.5:
        bars.append(_d([wall(u, v + h * 0.5), wall(u + w, v + h * 0.5)], False))
    if bars:
        o.append(f'<path d="{"".join(bars)}" fill="none" stroke="{WHITE}" stroke-width="{n(max(1.2, wide / 30), 2)}"/>')
    if rich:
        o.append(_quad(wall, u - 0.15, v - 0.15, u + w + 0.15, v - 0.05, WHITE, lw, ink))          # the sill
        if box:
            o.append(_flowers(wall, u, v, w, lw, ink))
    elif wide > 4.5:
        o.append(f'<path d="{_d([wall(u - 0.12, v - 0.04), wall(u + w + 0.12, v - 0.04)], False)}" stroke="{ink}" stroke-width="{lw}"/>')
    return ''.join(o)


def _arch(u0, v0, w0, h0, k=7):
    """The outline of a pointed window, as (u, v): its two arcs are struck from the opposite jambs."""
    vs = v0 + h0 - 0.866 * w0
    pts = [(u0, v0), (u0 + w0, v0)]
    pts += [(u0 + w0 * math.cos(t), vs + w0 * math.sin(t)) for t in np.linspace(0, math.pi / 3, k)]
    pts += [(u0 + w0 + w0 * math.cos(t), vs + w0 * math.sin(t)) for t in np.linspace(2 * math.pi / 3, math.pi, k)[1:]]
    return pts


def _lancet(wall, u, v, w, h, lw, ink=INK):
    """A pointed window under a gable, the way the Gothic cottages of Ontario have them."""
    if _span(wall(u, v), wall(u + w, v)) < 6:
        return _window(wall, u, v, w, h * 0.6, lw, ink)
    o = [_face([wall(*p) for p in _arch(u - 0.09, v - 0.05, w + 0.18, h + 0.16)], WHITE, lw, ink),
         f'<path d="{_d([wall(*p) for p in _arch(u, v, w, h)])}" fill="{ink}"/>',
         f'<path d="{_d([wall(u + w * p, v + h * q) for p, q in ((0.08, 0.45), (0.08, 0.62), (0.32, 0.8), (0.5, 0.8))])}" fill="{GLINT}"/>',
         f'<path d="{_d([wall(u + w / 2, v), wall(u + w / 2, v + h - 0.02)], False)}{_d([wall(u, v + h * 0.38), wall(u + w, v + h * 0.38)], False)}" '
         f'fill="none" stroke="{WHITE}" stroke-width="1.2"/>',
         _quad(wall, u - 0.15, v - 0.15, u + w + 0.15, v - 0.05, WHITE, lw, ink)]
    return ''.join(o)


def _door(wall, u, lw, ink=INK, out=(0.0, -1.0)):
    """A blue door. Near, it is panelled, under a transom light, in a white surround with a cornice, and stands on
    a stone step; out is the way the wall faces."""
    big = _span(wall(u - 0.5, 0), wall(u + 0.5, 0)) > 10
    if not big:
        return (_quad(wall, u - 0.5, 0, u + 0.5, 2.05, BLUE, lw, ink)
                + f'<path d="{_d([wall(u - 0.68, 0.02), wall(u + 0.68, 0.02)], False)}" stroke="{ink}" stroke-width="{lw}"/>')
    o = [_quad(wall, u - 0.66, 0.14, u + 0.66, 2.42, WHITE, lw, ink),
         _quad(wall, u - 0.8, 2.42, u + 0.8, 2.57, WHITE, lw, ink),
         _quad(wall, u - 0.48, 2.06, u + 0.48, 2.34, ink, lw, ink),
         f'<path d="{_d([wall(u - 0.16, 2.06), wall(u - 0.16, 2.34)], False)}{_d([wall(u + 0.16, 2.06), wall(u + 0.16, 2.34)], False)}" '
         f'fill="none" stroke="{WHITE}" stroke-width="1.2"/>',
         _quad(wall, u - 0.48, 0.14, u + 0.48, 2.0, BLUE, lw, ink)]
    o.append(f'<path d="{"".join(_d([wall(u + a, b), wall(u + c, b), wall(u + c, e), wall(u + a, e)]) for a, c in ((-0.37, -0.07), (0.07, 0.37)) for b, e in ((0.3, 0.95), (1.12, 1.86)))}" '
             f'fill="none" stroke="{PANEL}" stroke-width="1.2" stroke-linejoin="round"/>')
    kx, ky = _pt(*wall(u + 0.33, 1.02))
    k = _span(wall(u, 0), wall(u, 1))
    o.append(f'<path d="{circle(kx, ky, max(0.9, 0.05 * k))}" fill="{WOOD_L}"/>')
    # the step
    A, B = wall(u - 0.72, 0), wall(u + 0.72, 0)
    A2, B2 = (A[0] + out[0] * 0.4, A[1] + out[1] * 0.4, A[2]), (B[0] + out[0] * 0.4, B[1] + out[1] * 0.4, B[2])
    o += [_face([A, A2, _lift(A2, 0.14), _lift(A, 0.14)], SHADE, lw, ink),
          _face([A2, B2, _lift(B2, 0.14), _lift(A2, 0.14)], WHITE, lw, ink),
          _face([_lift(A, 0.14), _lift(B, 0.14), _lift(B2, 0.14), _lift(A2, 0.14)], PAVE, lw, ink)]
    return ''.join(o)


def _chimney(cx, ym, cb, ct, lw, ink, cw=0.7):
    """A brick stack on the ridge, its courses showing where it is near, a corbelled cap, and two clay pots."""
    y0, y1 = ym - cw / 2, ym + cw / 2
    o = [_face([(cx, y0, cb), (cx, y1, cb), (cx, y1, ct), (cx, y0, ct)], SHADE, lw, ink),
         _face([(cx, y0, cb - 0.3), (cx + cw, y0, cb - 0.3), (cx + cw, y0, ct), (cx, y0, ct)], WHITE, lw, ink)]
    if _span((cx, y0, ct), (cx, y0, ct - 0.16)) > 3.2:
        seg = [_d([(cx, y0, z), (cx + cw, y0, z)], False) for z in np.arange(ct - 0.32, cb - 0.25, -0.16)]
        seg += [_d([(cx, y0, z), (cx, y1, z)], False) for z in np.arange(ct - 0.32, cb + 0.05, -0.16)]
        o.append(f'<path d="{"".join(seg)}" fill="none" stroke="{BRICK}" stroke-width="1.2"/>')
    e = 0.07
    o += [_face([(cx - e, y0 - e, ct - 0.17), (cx - e, y1 + e, ct - 0.17), (cx - e, y1 + e, ct), (cx - e, y0 - e, ct)], SHADE, lw, ink),
          _face([(cx - e, y0 - e, ct - 0.17), (cx + cw + e, y0 - e, ct - 0.17), (cx + cw + e, y0 - e, ct), (cx - e, y0 - e, ct)], WHITE, lw, ink)]
    if _span((cx, y0, ct), (cx + cw, y0, ct)) > 10:
        for px in (cx + 0.12, cx + 0.42):
            o += [_face([(px, ym - 0.08, ct), (px + 0.16, ym - 0.08, ct), (px + 0.16, ym - 0.08, ct + 0.25), (px, ym - 0.08, ct + 0.25)], TERRA, lw, ink),
                  _face([(px - 0.03, ym - 0.08, ct + 0.25), (px + 0.19, ym - 0.08, ct + 0.25), (px + 0.19, ym - 0.08, ct + 0.31), (px - 0.03, ym - 0.08, ct + 0.31)], TERRA, lw, ink)]
    return ''.join(o)


def _dormer(x, u, y0, od, ym, zo, zr, lw, thin, ink, dw=1.05, dh=0.8, pk=0.42):
    """A gabled dormer on the slope of a roof that faces the water."""
    s = (zr - zo) / (ym - (y0 - od))
    zof = lambda y: zo + (y - (y0 - od)) * s                     # noqa: E731
    yof = lambda z: (y0 - od) + (z - zo) / s                     # noqa: E731
    xd, yf = x + u - dw / 2, y0 + 0.35
    zb = zof(yf)
    zt, zp = zb + dh, zb + dh + pk
    xm = xd + dw / 2
    o = [_face([(xd, yf, zb), (xd, yf, zt), (xd, yof(zt), zt)], SHADE, thin, ink)]
    e0, e1, r0, r1 = (xd - 0.1, yf - 0.12, zt - 0.05), (xd - 0.1, yof(zt - 0.05), zt - 0.05), (xm, yf - 0.12, zp + 0.04), (xm, yof(zp + 0.04), zp + 0.04)
    o.append(_face([e0, e1, r1, r0], ink, thin, ink))
    o.append(_hatch(r0, r1, e0, e1, thin))
    face = _on((xd, yf, zb), (1, 0, 0))
    o.append(_face([(xd, yf, zb), (xd + dw, yf, zb), (xd + dw, yf, zt), (xm, yf, zp), (xd, yf, zt)], WHITE, thin, ink))
    o.append(_window(face, 0.26, 0.14, dw - 0.52, dh - 0.32, thin, ink))
    o.append(f'<path d="{_d([(xd - 0.1, yf - 0.12, zt - 0.05), (xm, yf - 0.12, zp + 0.06), (xd + dw + 0.1, yf - 0.12, zt - 0.05)], False)}" fill="none" '
             f'stroke="{ink}" stroke-width="{n(float(lw) * 1.4, 2)}" stroke-linejoin="miter"/>')
    return ''.join(o)


def _lace(x, w, y, zo, zr, od, lw, ink):
    """Gingerbread: a white bargeboard under the rakes of a gable, its lower edge cut into drops, each pierced,
    with a finial over the peak and a pendant under it."""
    xm, dep = x + w / 2, 0.24
    if _span((x, y, zo), (x + 0.3, y, zo)) < 2.4:
        return ''
    halves, holes = [], []
    for a in ((x - od, zo), (x + w + od, zo)):
        bx, bz = xm, zr
        L = math.hypot(bx - a[0], bz - a[1])
        t = ((bx - a[0]) / L, (bz - a[1]) / L)
        nrm = (t[1], -t[0]) if -t[0] < 0 else (-t[1], t[0])           # square to the rake, pointing down
        k = max(3, round(L / 0.44))
        seg = L / k
        low = [(a[0] + nrm[0] * dep, a[1] + nrm[1] * dep)]
        for i in range(k):
            cx_, cz_ = a[0] + t[0] * seg * (i + 0.5) + nrm[0] * dep, a[1] + t[1] * seg * (i + 0.5) + nrm[1] * dep
            r = seg * 0.42
            for th in np.linspace(math.pi, 0, 9):
                low.append((cx_ + r * (math.cos(th) * t[0] + math.sin(th) * nrm[0]), cz_ + r * (math.cos(th) * t[1] + math.sin(th) * nrm[1])))
            holes.append((cx_ + nrm[0] * r * 0.45, cz_ + nrm[1] * r * 0.45, r))
        low.append((bx + nrm[0] * dep * 1.3, bz + nrm[1] * dep * 1.3))
        ring = [a, (bx, bz)] + low[::-1]
        halves.append(Polygon([_pt(px, y, pz) for px, pz in ring]).buffer(0))
    board = unary_union(halves)
    o = [f'<path d="{path(board, 1)}" fill="{WHITE}" stroke="{ink}" stroke-width="{lw}" stroke-linejoin="round"/>']
    k = _span((xm, y, zr), (xm, y, zr - 1))
    dots = [circle(*_pt(hx, y, hz), max(0.65, r * 0.32 * k)) for hx, hz, r in holes]
    if k * 0.08 > 1.0:
        o.append(f'<path d="{"".join(dots)}" fill="{ink}"/>')
    (fx, fy), (gx, gy) = _pt(xm, y, zr + 0.05), _pt(xm, y, zr + 0.55)
    (px_, py_), (qx, qy) = _pt(xm, y, zr - 0.3), _pt(xm, y, zr - 0.72)
    o.append(f'<path d="M{n(fx)} {n(fy)}L{n(gx)} {n(gy)}M{n(px_)} {n(py_)}L{n(qx)} {n(qy)}" stroke="{ink}" stroke-width="{lw}" stroke-linecap="round"/>'
             f'<path d="{circle(gx, gy, 0.07 * k)}{circle(qx, qy, 0.06 * k)}" fill="{ink}"/>')
    return ''.join(o)


# along the quay, in metres: where a house starts, how wide it is, how far it stands back from the edge, how deep
# it is, the height of its walls and of its roof above them, and which way its ridge runs: '-' eaves to the water,
# '|' gable to the water. Then what is particular to it: where its door is, where its chimney stands, its dormers,
# whether it has shutters, window boxes, or gingerbread under its gable.
HOUSES = [
    (0.0, 8.0, 0.7, 4.4, 3.2, 1.9, '-', dict(chimney=1.7, stack=0.72, door=5.7, dormers=(3.4,), shut=True, box=True)),
    (8.0, 5.6, 0.4, 7.0, 4.4, 2.4, '|', dict(door=1.7, lace=True, shut=True)),
    (13.6, 9.0, 1.4, 6.0, 2.9, 1.8, '-', dict(chimney=7.0, door=6.9, dormers=(2.2, 4.6), box=True)),
    (22.6, 5.4, 0.6, 6.6, 3.9, 2.3, '|', dict(door=3.5, lace=True, shut=True)),
    (28.0, 8.4, 1.2, 6.0, 3.3, 1.9, '-', dict(door=1.4, chimney=6.6, dormers=(4.2,), shut=True)),
    (36.4, 6.0, 0.6, 6.6, 4.7, 2.6, '|', dict(door=1.9, lace=True)),
    (42.4, 10.0, 1.3, 6.0, 3.0, 1.8, '-', dict(chimney=2.4, dormers=(6.0,), shut=True)),
    (52.4, 6.0, 0.7, 6.6, 3.9, 2.3, '|', dict(lace=True)),
    (58.4, 11.0, 1.3, 6.0, 3.2, 1.8, '-', dict(chimney=8.0)),
    (69.4, 7.0, 0.7, 6.6, 4.3, 2.4, '|', dict()),
    (76.4, 12.0, 1.3, 6.0, 3.0, 1.8, '-', dict(last=True)),
]


def _house(x, w, y0, dep, eave, rise, kind, ex):
    z0, ze = QUAY, QUAY + eave
    zr = ze + rise
    lw, thin = _lw(x, y0), _lw(x, y0, 0.75)
    near = _far(x, y0) < 48
    ink = _ink(x, y0)
    shut, box = (DEEP if ex.get('shut') else None), ex.get('box', False)
    o = []
    front = _on((x, y0, z0), (1, 0, 0))
    side = _on((x, y0, z0), (0, 1, 0))
    if kind == '-':
        ym = y0 + dep / 2
        ov, od = 0.3, 0.45
        ovr = ov if ex.get('last') else 0.0          # it runs into its neighbour, and stops there
        zo = ze - od * rise / (dep / 2)
        # the gable end, turned from the light
        o.append(_face([(x, y0, z0), (x, y0 + dep, z0), (x, y0 + dep, ze), (x, ym, zr), (x, y0, ze)], SHADE, lw, ink))
        o.append(_siding(side, dep, PL, eave, eave + rise, SIDING_D))
        o.append(_plinth(side, dep, thin, ink) + _corners(side, dep, PL, eave, thin, ink))
        # the front, in the light, under the shadow of its eaves
        o.append(_face([(x, y0, z0), (x + w, y0, z0), (x + w, y0, ze), (x, y0, ze)], WHITE, lw, ink))
        o.append(_siding(front, w, PL, eave))
        o.append(_flat([(x, y0, ze - 0.42), (x + w, y0, ze - 0.42), (x + w, y0, ze), (x, y0, ze)], EAVE))
        o.append(_plinth(front, w, thin, ink) + _corners(front, w, PL, eave - 0.42, thin, ink))
        # the gable end: two windows, and a small one under the ridge
        if near:
            for f in (0.27, 0.73):
                o.append(_window(side, dep * f - 0.4, 1.2, 0.8, 1.15, thin, ink, shut))
            o.append(_window(side, dep / 2 - 0.26, eave + rise * 0.2, 0.52, 0.6, thin, ink))
        # the front: a row of windows, one of them a door
        k = max(2, round(w / 2.3))
        for i in range(k):
            u = w * (i + 0.5) / k
            if 'door' in ex and abs(u - ex['door']) < w / k / 2:
                o.append(_door(front, u, thin, ink))
            else:
                o.append(_window(front, u - 0.38, 1.25, 0.76, 1.1, thin, ink, shut, box))
        # the roof: standing seams, a ridge cap, a white fascia along the eaves and a bargeboard on the gable
        r0, r1, e0, e1 = (x - ov, ym, zr), (x + w + ovr, ym, zr), (x - ov, y0 - od, zo), (x + w + ovr, y0 - od, zo)
        o.append(_face([e0, e1, r1, r0], ink, lw, ink) + _flat([e0, e1, r1, r0], 'url(#tk-sheen)'))
        o.append(_hatch(r0, r1, e0, e1, thin))
        s = rise / (dep / 2 + od)
        o.append(f'<path d="{_d([(x - ov, ym - 0.16, zr - 0.16 * s), (x + w + ovr, ym - 0.16, zr - 0.16 * s)], False)}" stroke="{TILE}" stroke-width="{lw}"/>')
        o.append(_face([e0, e1, _lift(e1, -0.18), _lift(e0, -0.18)], WHITE, thin, ink))
        xb = x - ov
        yb, zb = y0 + dep + 0.2, ze - 0.2 * rise / (dep / 2)
        o.append(_face([(xb, y0 - od, zo), (xb, ym, zr), (xb, yb, zb), (xb, yb, zb - 0.2), (xb, ym, zr - 0.27),
                        (xb, y0 - od, zo - 0.2)], WHITE, thin, ink))
        o.append(f'<path d="{_d([(xb, y0 - od, zo), (xb, ym, zr + 0.06), (xb, yb, zb)], False)}" fill="none" stroke="{ink}" '
                 f'stroke-width="{_lw(x, y0, 1.8)}" stroke-linejoin="miter"/>')
        if 'chimney' in ex:
            o.append(_chimney(x + ex['chimney'], ym, zr - 0.4, zr + ex.get('stack', 1.05), lw, ink))
        for u in ex.get('dormers', ()):
            o.append(_dormer(x, u, y0, od, ym, zo, zr, lw, thin, ink))
    else:
        xm = x + w / 2
        ov, od = 0.4, 0.4
        zo = ze - od * rise / (w / 2)
        o.append(_face([(x, y0, z0), (x, y0 + dep, z0), (x, y0 + dep, ze), (x, y0, ze)], SHADE, lw, ink))
        o.append(_siding(side, dep, PL, eave, None, SIDING_D))
        o.append(_plinth(side, dep, thin, ink) + _corners(side, dep, PL, eave, thin, ink))
        if near:
            for f in (0.3, 0.64):
                o.append(_window(side, dep * f, 1.2, 0.8, 1.15, thin, ink, shut))
        r0, r1, e0, e1 = (xm, y0 - ov, zr), (xm, y0 + dep, zr), (x - od, y0 - ov, zo), (x - od, y0 + dep, zo)
        o.append(_face([e0, e1, r1, r0], ink, lw, ink) + _flat([e0, e1, r1, r0], 'url(#tk-sheen)'))
        o.append(_hatch(r0, r1, e0, e1, thin))
        s = rise / (w / 2 + od)
        o.append(f'<path d="{_d([(xm - 0.16, y0 - ov, zr - 0.16 * s), (xm - 0.16, y0 + dep, zr - 0.16 * s)], False)}" stroke="{TILE}" stroke-width="{lw}"/>')
        o.append(_face([e0, e1, _lift(e1, -0.18), _lift(e0, -0.18)], WHITE, thin, ink))
        o.append(_face([(x, y0, z0), (x + w, y0, z0), (x + w, y0, ze), (xm, y0, zr), (x, y0, ze)], WHITE, lw, ink))
        o.append(_siding(front, w, PL, eave, eave + rise))
        o.append(_flat([(x, y0, ze), (xm, y0, zr), (x + w, y0, ze), (x + w, y0, ze - 0.4), (xm, y0, zr - 0.46), (x, y0, ze - 0.4)], EAVE))
        o.append(_plinth(front, w, thin, ink) + _corners(front, w, PL, eave - 0.4, thin, ink))
        # the gable front: a door and a window below, two windows above, a pointed one under the ridge
        if 'door' in ex:
            o.append(_door(front, ex['door'], thin, ink))
            o.append(_window(front, w - ex['door'] - 0.38, 1.2, 0.76, 1.1, thin, ink, shut))
        else:
            for f in (0.27, 0.73):
                o.append(_window(front, w * f - 0.38, 1.2, 0.76, 1.1, thin, ink, shut))
        if eave > 3.6:
            for f in (0.27, 0.73):
                o.append(_window(front, w * f - 0.38, eave - 1.5, 0.76, 1.0, thin, ink, shut))
        o.append(_lancet(front, w / 2 - 0.3, eave + rise * 0.12, 0.6, min(1.25, rise * 0.52), thin, ink))
        if ex.get('lace'):
            o.append(_lace(x, w, y0 - ov, zo, zr, od, thin, ink))
        o.append(f'<path d="{_d([e0, (xm, y0 - ov, zr + 0.08), (x + w + od, y0 - ov, zo)], False)}" fill="none" stroke="{ink}" '
                 f'stroke-width="{_lw(x, y0, 2.2)}" stroke-linejoin="miter"/>')
    return ''.join(o)


QX0, QX1, QY = -1.5, 104.0, 1.4   # the quay: where it starts and ends, and how far back its paving goes
QBACK = 5.3                      # how far back its upstream end runs, under the first house


def _quay():
    lw, thin = _lw(QX0, 0), _lw(10, 0, 0.75)
    o = [_face([(QX0, 0, QUAY), (QX1, 0, QUAY), (QX1, QY, QUAY), (QX0, QBACK, QUAY)], PAVE, lw),
         _face([(QX0, 0, 0), (QX0, QBACK, 0), (QX0, QBACK, QUAY), (QX0, 0, QUAY)], SHADE, lw),
         _face([(QX0, 0, 0), (QX1, 0, 0), (QX1, 0, QUAY), (QX0, 0, QUAY)], WHITE, lw)]
    seg = [_d([(QX0, 0, z), (50, 0, z)], False) for z in (0.3, 0.6)]
    seg += [_d([(QX0, 0, z), (QX0, QBACK, z)], False) for z in (0.3, 0.6)]
    for c, z in enumerate((0.0, 0.3, 0.6)):
        xj = QX0 + (0.8 if c % 2 else 1.6)
        while xj < 32:
            seg.append(_d([(xj, 0, z), (xj, 0, z + 0.3)], False))
            xj += 1.6 + xj * 0.04
        for yj in np.arange(0.9 if c % 2 else 1.8, QBACK, 1.8):
            seg.append(_d([(QX0, yj, z), (QX0, yj, z + 0.3)], False))
    o.append(f'<path d="{"".join(seg)}" fill="none" stroke="{STONE}" stroke-width="{thin}"/>')
    return ''.join(o)


def _steps(xs, wd, k=4, rise=0.225, tread=0.38):
    """Stone steps down from the quay into the water."""
    o = []
    lw = _lw(xs, 0, 0.85)
    for j in range(k):
        ya, yb, zt = -(j + 1) * tread, -j * tread, QUAY - (j + 1) * rise
        o.append(_face([(xs, ya, 0), (xs, yb, 0), (xs, yb, zt), (xs, ya, zt)], SHADE, lw))
        o.append(_face([(xs, ya, 0), (xs + wd, ya, 0), (xs + wd, ya, zt), (xs, ya, zt)], WHITE, lw))
        o.append(_face([(xs, ya, zt), (xs + wd, ya, zt), (xs + wd, yb, zt), (xs, yb, zt)], PAVE, lw))
    return ''.join(o)


def _lamp(x):
    """A lamp on the edge of the quay."""
    y, zt = 0.35, QUAY + 3.1
    lw = _lw(x, y, 0.9)
    ink = _ink(x, y)
    (ax, ay), (bx, by) = _pt(x, y, QUAY), _pt(x, y, zt)
    k = (ay - by) / 3.1                      # units to the metre, here
    return (f'<path d="M{n(ax)} {n(ay)}V{n(by)}" stroke="{ink}" stroke-width="{lw}"/>'
            f'<path d="M{n(bx - 0.2 * k)} {n(by)}h{n(0.4 * k)}l{n(-0.07 * k)} {n(-0.42 * k)}h{n(-0.26 * k)}z" fill="{WHITE}" stroke="{ink}" stroke-width="{lw}" stroke-linejoin="round"/>'
            f'<path d="M{n(bx - 0.26 * k)} {n(by - 0.44 * k)}h{n(0.52 * k)}" stroke="{ink}" stroke-width="{_lw(x, y, 1.5)}" stroke-linecap="round"/>')


def _post(x, y=-0.3, top=1.5):
    """A mooring post standing in the water."""
    lw = _lw(x, y, 0.85)
    return _face([(x, y, -0.05), (x + 0.24, y, -0.05), (x + 0.24, y, top), (x, y, top)], INK, lw)


# ── washes ────────────────────────────────────────────────────────────────────────────────
LEAF, LEAF_D, TRUNK = '#93E2DD', '#2DB2BC', '#167C88'

# The colours above are the water look. 08 draws the same ticket in the colours 05 first had, the sky look: build()
# takes a look and sets these names from it before it draws, and names its gradients with the look's own prefix, so
# the two can stand on one page.
KEYS = ('POOL', 'DEEP', 'GLASS', 'WOOD', 'WOOD_L', 'WELL', 'SHALLOW', 'STUB', 'LEAF', 'LEAF_D', 'TRUNK')
WATER = dict({k: globals()[k] for k in KEYS}, PRE='tk')
SKY = dict(POOL='#56B0F2', DEEP='#0E49C0', GLASS='#5FA6FF', WOOD='#D49B45', WOOD_L='#EBC078', WELL='#8F5A24',
           SHALLOW='#A8D6FA', STUB=('#63B0F6', '#B4D9FB', '#F5FAFF'), LEAF='#8DB9FF', LEAF_D='#3F84F4', TRUNK='#1C4FB8',
           PRE='tf')


def _spruce(x, base, h, rng, soft=True):
    """A spruce in two tones of wash: tiers of branches that widen towards the ground, the side away from the
    light darker. (x, base) is the foot of its trunk and h its height."""
    tiers = max(3, round(h / 10))
    half = h * 0.21
    side = []
    for i in range(1, tiers + 1):
        t = i / tiers
        y = base - h * 0.08 - h * 0.92 * (1 - t)
        wo = half * (0.16 + 0.84 * t) * rng.uniform(0.9, 1.1)
        side += [(wo, y), (wo * 0.48, y - h / tiers * 0.12)]
    side = side[:-1]
    tip = (x + rng.uniform(-0.6, 0.6), base - h)
    g = Polygon([tip] + [(x + w, y) for w, y in side] + [(x - w, y) for w, y in side[::-1]]).buffer(0)
    dark = g.intersection(Polygon([tip, (x + h, base - h), (x + h, base + 1), (x + half * 0.1, base + 1), (x - half * 0.06, base - h * 0.5)]))
    tw = max(1.6, h * 0.035)
    o = [f'<path d="M{n(x - tw / 2)} {n(base - h * 0.1)}h{n(tw)}V{n(base)}h{n(-tw)}z" fill="{TRUNK}"/>']
    if soft:
        o += [_soft(g, LEAF, gap=1.5, sigma=0.5), _soft(dark, LEAF_D, gap=1.5, sigma=0.5)]
    else:
        o += [f'<path d="{path(g, 1)}" fill="{LEAF}"/>', f'<path d="{path(dark, 1)}" fill="{LEAF_D}"/>']
    return ''.join(o)


# ── the canoe, its passenger and the geese ────────────────────────────────────────────────
LINE = '#3A220F'                 # the canoe's own line, a dark brown


def _ring(pts):
    return 'M' + 'L'.join(f'{n(x)} {n(y)}' for x, y in pts)


def _bez(p0, p1, p2, k=9):
    return [((1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * p1[0] + t * t * p2[0], (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t * t * p2[1])
            for t in np.linspace(0, 1, k)]


def _canoe(cx, cy, length, turn):
    """A cedar canoe seen a little from above, with the goat from 01 sitting in it and its paddle in the water.
    (cx, cy) is the middle of its waterline; turn is in degrees, anticlockwise."""
    hl = length / 2
    us = np.linspace(-hl, hl, 61)
    tipx, tipy = hl + 5.0, -17.0

    def sheer(u):                # the near gunwale: flat amidships, sweeping up to both ends
        return -14.5 * abs(u / hl) ** 3.3

    def far(u):                  # the far gunwale, seen over the near one
        return sheer(u) - 7.8 * max(0.0, 1 - (u / hl) ** 2) ** 0.8

    def keel(u):                 # where the hull meets the water
        return 10.5 - 1.3 * (u / hl) ** 4

    def place(g):
        return affinity.translate(affinity.rotate(g, -turn, origin=(0, 0)), cx, cy)

    def stem(sgn):               # an end, from its tip round and down to the water
        return [(sgn * x, y) for x, y in _bez((tipx, tipy), (hl + 7.5, 1.0), (hl - 17, keel(hl - 17)))]

    top = [(-tipx, tipy)] + [(u, sheer(u)) for u in us] + [(tipx, tipy)]
    hull = Polygon(top + stem(1)[1:] + [(u, keel(u)) for u in us[::-1] if abs(u) < hl - 17] + stem(-1)[::-1][:-1])
    well = Polygon([(u, far(u)) for u in us] + [(u, sheer(u)) for u in us[::-1]])
    o = []
    # its reflection: the hull again, upside down and squeezed by the water
    o.append(f'<path d="{path(place(affinity.scale(hull, 0.97, -0.5, origin=(0, 10.5))), 1)}" fill="{DEEP}" fill-opacity=".2"/>')
    # inside: the far side of the hull, its ribs, two thwarts and the decks at the ends
    o.append(f'<path d="{path(place(well), 1)}" fill="{WELL}" stroke="{LINE}" stroke-width="1.3" stroke-linejoin="round"/>')
    ribs = [LineString([(u, sheer(u) - 0.6), (u + 0.8, far(u) + 0.7)]) for u in np.arange(-hl * 0.74, hl * 0.75, 7.6)]
    o.append(f'<path d="{"".join(_ring(place(r).coords) for r in ribs)}" fill="none" stroke="#5C3716" stroke-width="1.2"/>')
    for sgn in (-1, 1):
        deck = well.intersection(box(min(sgn * hl * 0.8, sgn * hl), -40, max(sgn * hl * 0.8, sgn * hl), 20))
        o.append(f'<path d="{path(place(deck), 1)}" fill="{WOOD_L}" stroke="{LINE}" stroke-width="1.2" stroke-linejoin="round"/>')
    for u in (-hl * 0.46, hl * 0.4):
        bar = Polygon([(u - 1.8, sheer(u) - 0.3), (u + 1.8, sheer(u) - 0.3), (u + 2.6, far(u) + 0.3), (u - 1.0, far(u) + 0.3)])
        o.append(f'<path d="{path(place(bar), 1)}" fill="{WOOD_L}" stroke="{LINE}" stroke-width="1.2" stroke-linejoin="round"/>')
    # the goat sits amidships: what shows of it is what stands above the gunwale
    k, ug = 0.118, -hl * 0.1
    seat = Polygon([(-hl, -200), (hl, -200), (hl, 6), (-hl, 6)])

    def goat(g):
        return place(affinity.affine_transform(g, [k, 0, 0, k, ug - G.W / 2 * k, sheer(ug) + 1.5 - 338 * k]).intersection(seat))

    o.append(_soft(goat(poly(G.SOLID, 1.0).buffer(-3)), WHITE, gap=1.0, sigma=0.5, res=4))
    o.append(_soft(goat(poly(G.HORNS, 1.0)), '#8C6554', gap=0.8, sigma=0.4, res=4))
    for bx, by, rx, ry in G.BLUSH:
        o.append(_soft(goat(affinity.scale(Point(bx, by).buffer(1, quad_segs=12), rx * 0.9, ry * 0.9)), '#FBD8CB', gap=0.8, sigma=0.3, res=4))
    o.append(_soft(goat(poly(G.INK, 1.0).buffer(1.6)), '#1A0A05', gap=0.7, sigma=0.35, res=4))
    # the shaft of its paddle, up from the gunwale
    pu = ug + 47
    grip, dip = (pu - 15, -30.0), (pu + 9, keel(pu) + 1.5)
    shaft = LineString([grip, dip])
    o.append(f'<path d="{_ring(place(shaft).coords)}" fill="none" stroke="{LINE}" stroke-width="3.6" stroke-linecap="round"/>'
             f'<path d="{_ring(place(shaft).coords)}" fill="none" stroke="{WOOD_L}" stroke-width="1.5" stroke-linecap="round"/>')
    knob = LineString([(grip[0] - 3.0, grip[1] + 1.9), (grip[0] + 3.0, grip[1] - 1.9)])
    o.append(f'<path d="{_ring(place(knob).coords)}" fill="none" stroke="{LINE}" stroke-width="3.6" stroke-linecap="round"/>')
    # the near side: cedar planks under a pale strake
    o.append(f'<path d="{path(place(hull), 1)}" fill="{WOOD}" stroke="{LINE}" stroke-width="1.5" stroke-linejoin="round"/>')
    band = Polygon([(u, sheer(u)) for u in us] + [(u, sheer(u) + (keel(u) - sheer(u)) * 0.3) for u in us[::-1]]).intersection(hull.buffer(-0.75))
    o.append(f'<path d="{path(place(band), 1)}" fill="{WOOD_L}"/>')
    planks = []
    for t in (0.3, 0.54, 0.77):
        ln = LineString([(u, sheer(u) + (keel(u) - sheer(u)) * t) for u in us]).intersection(hull.buffer(-0.8))
        planks += [g for g in (ln.geoms if hasattr(ln, 'geoms') else [ln]) if not g.is_empty]
    o.append(f'<path d="{"".join(_ring(place(g).coords) for g in planks)}" fill="none" stroke="#9A6526" stroke-width="1.2"/>')
    o.append(f'<path d="{_ring(place(LineString(top)).coords)}" fill="none" stroke="{LINE}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')
    # the blade of the paddle, over the side and into the water
    vx, vy = dip[0] - grip[0], dip[1] - grip[1]
    vl = math.hypot(vx, vy)
    vx, vy = vx / vl, vy / vl
    b0 = (dip[0] - vx * 13, dip[1] - vy * 13)
    blade = Polygon([(b0[0] - vy * 1.2, b0[1] + vx * 1.2), (b0[0] + vx * 5 - vy * 4.6, b0[1] + vy * 5 + vx * 4.6), (dip[0] - vy * 4.9, dip[1] + vx * 4.9),
                     (dip[0] + vy * 4.9, dip[1] - vx * 4.9), (b0[0] + vx * 5 + vy * 4.6, b0[1] + vy * 5 - vx * 4.6), (b0[0] + vy * 1.2, b0[1] - vx * 1.2)])
    o.append(f'<path d="{path(place(blade.buffer(1.2).buffer(-1.2)), 1)}" fill="{WOOD_L}" stroke="{LINE}" stroke-width="1.3" stroke-linejoin="round"/>')
    # the water it sits in
    wl = [LineString([(u, 12.8 + 0.7 * math.sin(u / 7.0)) for u in np.arange(a, b + 0.1, 2.0)])
          for a, b in ((-hl * 0.9, -hl * 0.34), (-hl * 0.16, pu - 2), (pu + 20, hl * 0.93))]
    o.append(f'<path d="{"".join(_ring(place(g).coords) for g in wl)}" fill="none" stroke="{WHITE}" stroke-width="1.6" stroke-linecap="round"/>')
    ring = LineString([(dip[0] + 9 * math.cos(a), dip[1] + 2.2 + 2.6 * math.sin(a)) for a in np.linspace(0.15, math.pi - 0.15, 12)])
    o.append(f'<path d="{_ring(place(ring).coords)}" fill="none" stroke="{WHITE}" stroke-width="1.4" stroke-linecap="round"/>')
    return ''.join(o)


GOOSE_BODY = 'M-23,-9C-16,-12 -10,-13.5 -3,-13.5C4,-13.5 11,-12 14.5,-7.5C16.5,-4.5 15.5,-1 13,0L-16,0C-19,-2 -21,-5 -23,-9Z'
GOOSE_WING = 'M-21,-8.4C-14,-11.8 -8,-12.8 -2,-12.8C3,-12.8 8,-11.3 10,-7.8C4,-4.6 -8,-3.4 -21,-8.4Z'
GOOSE_TAIL = 'M-23.4,-9.4L-16.6,-9.8L-18.6,-4.6Z'
GOOSE_NECK = ('M7.5,-11.5C9.5,-17 10.5,-22 13,-26.5C14.5,-29.5 18,-31.5 21,-30C22.5,-29.2 23,-28 22.8,-27.2L27.5,-26.2L22.5,-24.6'
              'C21,-23.4 19,-23.6 18,-22C16,-18.5 16,-14 14.5,-9.5Z')
GOOSE_CHIN = 'M16,-27.8C17.2,-26.2 19.4,-25 21.8,-24.8C20.4,-23.7 18.4,-23.8 17.1,-24.9C16.2,-25.7 15.8,-26.8 16,-27.8Z'


def _goose(x, y, k, left=True):
    """A Canada goose on the water at (x, y): brown back, black neck, white chinstrap."""
    sx = -k if left else k
    tf = f'translate({n(x)} {n(y)}) scale({n(sx, 3)} {n(k, 3)})'
    return (f'<g transform="{tf}"><path d="M-20,2.2C-10,3.6 4,3.6 17,2.2" fill="none" stroke="{DEEP}" stroke-opacity=".45" stroke-width="{n(1.5 / k, 2)}" stroke-linecap="round"/>'
            f'<path d="{GOOSE_BODY}" fill="#F3ECE2" stroke="{INK}" stroke-width="{n(1.2 / k, 2)}" stroke-linejoin="round"/>'
            f'<path d="{GOOSE_WING}" fill="#A2856A"/><path d="{GOOSE_TAIL}" fill="{INK}"/>'
            f'<path d="{GOOSE_NECK}" fill="{INK}"/><path d="{GOOSE_CHIN}" fill="{WHITE}"/>'
            f'<path d="M-27,1.5C-33,0 -38,-0.6 -44,-0.4M-27,4C-34,5 -40,6.6 -46,8.6" fill="none" stroke="{WHITE}" stroke-width="{n(1.5 / k, 2)}" stroke-linecap="round"/></g>')


def _glints(at):
    """Points of light on the water: small four-pointed stars in white ink."""
    d = []
    for x, y, r in at:
        q = r * 0.17
        d.append(f'M{n(x)} {n(y - r)}Q{n(x + q)} {n(y - q)} {n(x + r)} {n(y)}Q{n(x + q)} {n(y + q)} {n(x)} {n(y + r)}'
                 f'Q{n(x - q)} {n(y + q)} {n(x - r)} {n(y)}Q{n(x - q)} {n(y - q)} {n(x)} {n(y - r)}Z')
    return f'<path d="{"".join(d)}" fill="{WHITE}"/>'


def _stub(cut, bright, basin):
    """The stub: white ink, a wash of pool blue that thins towards the scalloped end, and the lettering."""
    x0 = TEAR + 6
    area = box(x0, -BLEED, W + BLEED, H + BLEED).intersection(cut.buffer(BLEED, quad_segs=8))
    o = [f'<path d="{path(area, 1)}" fill="{WHITE}"/><path d="{path(area, 1)}" fill="url(#tk-stub)"/>']
    o.append(_soft(basin.intersection(area), DEEP, ' fill-opacity=".1"', gap=4.5, sigma=1.3))
    net = bright.intersection(area)
    o.append(_soft(affinity.translate(net, 1.5, 1.9), DEEP, ' fill-opacity=".17"'))
    o.append(_soft(net, WHITE))
    # the mark, where the title of a ticket goes
    lx, ly, lw = x0 + 30, 50, 192
    o.append(logo(lx, ly, lw, INK))
    # a postmark with no date in it: the goat, and the waves of the cancel
    px, py, pr = 846, 158, 39
    waves, run = [], W + BLEED - (px + pr * 0.72)          # the cancel runs off the end of the ticket, as far as the bleed
    for j in range(5):
        yy = py - 18 + j * 9
        waves.append(smooth_open([(px + pr * 0.72 + t, yy + 2.8 * math.sin(t / 3.4 + j * 0.6)) for t in np.linspace(0, run, 28)]))
    o.append(f'<g fill="none" stroke="{DEEP}" stroke-opacity=".75"><circle cx="{px}" cy="{py}" r="{pr}" stroke-width="2.2"/>'
             f'<circle cx="{px}" cy="{py}" r="{pr - 5.5}" stroke-width="1.2"/><circle cx="{px}" cy="{py}" r="{pr - 16}" stroke-width="1.3" stroke-dasharray="1.4 3.4" stroke-linecap="round"/>'
             f'<path d="{"".join(waves)}" stroke-width="1.5" stroke-linecap="round"/></g>')
    o.append(pixel_goat(px - 7.5 * 2, py + 6.5 * 2, 2.0, DEEP, extra=' fill-opacity=".85"'))
    # the rule, the small print and the word
    o.append(f'<path d="M{x0 + 30.6} 132V250" stroke="{INK}" stroke-width="1.2"/>')
    o.append(text('ADMIT ONE', x0 + 30, 276, 17.5, 'mono', 600, 0.12, fill=INK))
    o.append(text('TICKET', x0 + 28.5, 316, 46, 'serif', 700, 0.02, fill=INK))
    # a barcode whose bars are a histogram
    bars, bx = [], 836.0
    wd = [2.6, 1.6, 3.4, 1.6, 2.4, 4.2, 1.6, 3.0, 2.0, 3.8, 1.6, 2.6, 1.6]
    for i, bw in enumerate(wd):
        bh = 7 + 37 * math.exp(-((i - 5.8) / 2.8) ** 2)
        bars.append(f'M{n(bx)} 316v{n(-bh)}h{n(bw)}v{n(bh)}z')
        bx += bw + 1.8
    o.append(f'<path d="{"".join(bars)}" fill="{INK}"/>')
    return ''.join(o)


def _ripples(pool, rng):
    """Thin strokes on the water: short and close by the quay, longer as they come towards us."""
    seg = []
    for _ in range(400):
        if len(seg) == 26:
            break
        x, y = rng.uniform(30, 590), rng.uniform(214, 312)
        near = (y - 205) / 110
        ln = rng.uniform(9, 16) + 22 * near
        pts = [(x + t, y + (0.5 + 0.9 * near) * math.sin(t / (3.2 + 2 * near) + x)) for t in np.arange(0, ln, 2.0)]
        g = LineString(pts)
        if pool.buffer(-5).contains(g) and all(g.distance(q) > 7 for q in seg):
            seg.append(g)
    return f'<path d="{"".join(smooth_open(list(g.coords)) for g in seg)}" fill="none" stroke="{DEEP}" stroke-opacity=".5" stroke-width="1.2" stroke-linecap="round"/>', seg


def _masses(mirror=False):
    """The quay and its houses as flat shapes, walls and roofs, each only where nothing nearer covers it. With
    mirror, they stand upside down in the water: what their reflection is made of."""
    s_ = -1.0 if mirror else 1.0

    def P(pts):
        return Polygon([_pt(x, y, s_ * z) for x, y, z in pts]).buffer(0)

    faces = [(False, P([(QX0, 0, 0), (QX1, 0, 0), (QX1, 0, QUAY), (QX0, 0, QUAY)]))]
    for x, w, y0, dep, eave, rise, kind, ex in HOUSES:                  # the nearest first
        z0, ze = QUAY, QUAY + eave
        zr = ze + rise
        if kind == '-':
            ym, ov, od = y0 + dep / 2, 0.3, 0.45
            ovr = ov if ex.get('last') else 0.0
            zo = ze - od * rise / (dep / 2)
            faces += [(True, P([(x - ov, y0 - od, zo), (x + w + ovr, y0 - od, zo), (x + w + ovr, ym, zr), (x - ov, ym, zr)])),
                      (False, P([(x, y0, z0), (x + w, y0, z0), (x + w, y0, ze), (x, y0, ze)])),
                      (False, P([(x, y0, z0), (x, y0 + dep, z0), (x, y0 + dep, ze), (x, ym, zr), (x, y0, ze)]))]
        else:
            xm, ov, od = x + w / 2, 0.4, 0.4
            zo = ze - od * rise / (w / 2)
            faces += [(False, P([(x, y0, z0), (x + w, y0, z0), (x + w, y0, ze), (xm, y0, zr), (x, y0, ze)])),
                      (True, P([(x - od, y0 - ov, zo), (x - od, y0 + dep, zo), (xm, y0 + dep, zr), (xm, y0 - ov, zr)])),
                      (False, P([(x, y0, z0), (x, y0 + dep, z0), (x, y0 + dep, ze), (x, y0, ze)]))]
    out, covered = [], Polygon()
    for roof, g in faces:
        v = g.difference(covered)
        covered = covered.union(g)
        if not v.is_empty:
            out.append((roof, v))
    return out


def _reflection(water, rng):
    """The quay and its houses upside down in the water, broken by the ripples into bands that slide a little to
    either side, taller and further apart as they come towards us. They fade as they go down: see tk-fade."""
    ms = _masses(mirror=True)
    walls = unary_union([g for r, g in ms if not r])
    roofs = unary_union([g for r, g in ms if r])
    x0, y0, x1, y1 = unary_union([walls, roofs]).bounds
    bw, br = [], []
    y = y0
    while y < y1:
        near = min(1.0, max(0.0, (y - 200) / 120))
        h = 2.2 + 3.6 * near
        dx = rng.uniform(-1, 1) * (0.7 + 2.6 * near)
        band = box(x0 - 12, y, x1 + 12, y + h * rng.uniform(0.66, 0.84))
        bw.append(affinity.translate(walls.intersection(band), dx, 0))
        br.append(affinity.translate(roofs.intersection(band), dx, 0))
        y += h
    return unary_union(bw).intersection(water), unary_union(br).intersection(water)


def _surface():
    """The raised clear varnish over the body, as a field of slopes: a rippled surface drawn out a little along
    the ticket and lit from above, a little to the left. One sample a unit, on the same grid as the light."""
    nx, ny = W + 2 * LM, H + 2 * LM
    rng = np.random.default_rng(SEED + 1)
    h = gaussian_filter(rng.standard_normal((ny, nx)), (6.0, 10.0), mode='wrap')
    h += 0.3 * gaussian_filter(rng.standard_normal((ny, nx)), (2.6, 4.2), mode='wrap')
    gy, gx = np.gradient(h)
    s = -(0.5 * gx + 0.87 * gy)
    s /= s.std()
    drift = gaussian_filter(rng.standard_normal((ny, nx)), 38.0, mode='wrap')        # it gathers in drifts
    return s * (1 + 0.55 * drift / drift.std())


def _relief(region, slope):
    """The varnish where it lies on clear: white where a slope faces the light, deep water where one turns away
    and bends the light off."""
    if region.is_empty:
        return ''
    hi = _above(slope, 2.05, 3.0).buffer(-0.7).buffer(0.7).intersection(region)      # nothing under 0.14 mm across
    lo = _above(-slope, 2.2, 3.0).buffer(-0.7).buffer(0.7).intersection(region)
    return (_soft(lo, DEEP, ' fill-opacity=".42"', gap=2.0, sigma=0.6)
            + _soft(hi, WHITE, ' fill-opacity=".9"', gap=2.0, sigma=0.6))


def _shape_of(t_):
    """An outlined line of type, from text(), as a shape on the artboard."""
    tf = t_.split('transform="translate(')[1].split(')')[0].split()
    k = float(t_.split('scale(')[1].split(' ')[0])
    g = poly(t_.split(' d="')[1].split('"')[0], 8.0)
    return affinity.translate(affinity.scale(g, k, -k, origin=(0, 0)), float(tf[0]), float(tf[1]))


def build(look=WATER):
    globals().update({k: look[k] for k in KEYS})
    rng = np.random.default_rng(SEED)
    cut = _cut()
    lit = gaussian_filter(_light(), 0.8)
    bright = _above(lit, 2.0, 5.0)
    basin = _above(-gaussian_filter(lit, 2.2), -0.6, 40.0)
    art = []

    # ── the body: clear, tinted the way a pool tints what lies under it, deeper in its hollows ──
    body = cut.intersection(box(-BLEED, -BLEED, TEAR + 3, H + BLEED))
    art.append(f'<path d="{path(body, 1)}" fill="url(#tk-glass)"/>')
    art.append(_soft(basin.intersection(body.buffer(-2)), DEEP, ' fill-opacity=".045"', gap=4.5, sigma=1.3))

    # the name of the place, as the clear ones carry it: tall capitals in a white line, pressed into the clear and
    # holding a little white, each with the dark edge a ridge throws
    name = dict(s='WATERLOO', x=(INSET + TEAR - 7) / 2, y=88, size=84, font='serif', wght=430, ls=0.09, anchor='middle')
    t_ = text(fill=WHITE, **name)
    kk = float(t_.split('scale(')[1].split(' ')[0])
    sh = text(fill=DEEP, extra=' fill-opacity=".3"', **name).replace('<path transform="', '<path transform="translate(1.4 1.9) ', 1)
    art.append(sh + text(fill=WHITE, extra=f' fill-opacity=".5" stroke="{WHITE}" stroke-width="{n(1.5 / kk, 1)}" stroke-linejoin="round"', **name))

    # the varnish, raised over all of the body: it catches the light wherever it lies on clear, and keeps off the
    # name so the name stays clean. What is printed on white ink below covers it.
    art.append(_relief(body.buffer(-3).difference(_shape_of(t_).buffer(6.0)), _surface()))

    # ── the water: white ink, pool blue by the quay, paler as it comes towards us ─────────
    pool = Polygon([(22, 236), (120, 226), (300, 205), (470, 190), (598, 180), (599, 262), (584, 288), (540, 304), (470, 314), (400, 318),
                    (322, 312), (240, 322), (160, 316), (92, 320), (42, 306), (20, 272)])
    pool = _wobble(pool.buffer(9).buffer(-9), 3.0, 20, rng)
    art.append(_soft(pool, WHITE, gap=3.5, res=1) + _soft(pool, 'url(#tk-pool)', gap=3.5, res=1))
    # what the quay covers of it: its front, and the end that turns away upstream
    wall = Polygon([_pt(QX0, QBACK, QUAY), _pt(QX0, QBACK, 0), _pt(QX0, 0, 0), _pt(QX1, 0, 0), _pt(QX1, 0, QUAY + 4)]).buffer(1.5)
    water = pool.buffer(-2).difference(wall)
    art.append(_soft(basin.intersection(water), DEEP, ' fill-opacity=".11"', gap=4.5, sigma=1.3))
    # the quay and its houses in the water
    rw, rr = _reflection(water, rng)
    art.append(f'<g mask="url(#tk-refl)"><path d="{path(rr, 1)}" fill="{DEEP}" fill-opacity=".55"/>'
               f'<path d="{path(rw, 1)}" fill="{WHITE}" fill-opacity=".8"/></g>')
    art.append(_soft(bright.intersection(water), WHITE))

    # spruces behind the roofs, and beside the first house
    for x, base, h in ((322, 146, 40), (339, 150, 52), (354, 148, 36), (479, 152, 26), (491, 153, 32), (38, 230, 86), (23, 231, 54)):
        art.append(_spruce(x, base, h, rng))

    # ── the quay and its houses, the far ones first ───────────────────────────────────────
    scene = [_quay()]
    shade = [_pt(x, 0, 0) for x in np.arange(QX0, 90, 2.0)] + [_pt(x, -1.0, 0) for x in np.arange(90, QX0 - 0.1, -2.0)]
    scene.append(f'<path d="{_ring(shade)}Z" fill="{DEEP}" fill-opacity=".2"/>')
    for hs in reversed(HOUSES):
        scene.append(_house(*hs))
    for x in (66.0, 50.0, 34.5, 20.0, 5.0):
        scene.append(_lamp(x))
    scene.append(_steps(8.7, 2.2))
    for x in (12.6, 14.6):
        scene.append(_post(x))
    art.append(''.join(scene))
    ex, ey = _pt(QX1, 0, QUAY)                                # the wood the quay runs out into
    for dx, dy, h in ((-27, -1, 14), (-20, -1, 22), (-13, 0, 29), (-6.5, 1, 23), (-1, 2, 16)):
        art.append(_spruce(ex + dx, ey + dy, h, rng))

    # ── on the water ──────────────────────────────────────────────────────────────────────
    rip, _ = _ripples(water, rng)
    art.append(rip)
    art.append(_canoe(432, 262, 172, 7))
    art.append(_goose(150, 294, 0.95) + _goose(214, 302, 0.8))
    art.append(_glints(((92, 262, 5.5), (300, 290, 4.5), (556, 246, 5), (512, 296, 3.6), (690, 118, 6.5), (806, 236, 5), (742, 196, 3.4), (884, 62, 5.5), (660, 300, 3.6))))

    # ── the stub ──────────────────────────────────────────────────────────────────────────
    art.append(_stub(cut, bright, basin))
    # the tear: a row of dots between the notches
    art.append(f'<path d="M{n(TEAR)} 21V{H - 20}" fill="none" stroke="{DEEP}" stroke-opacity=".45" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="0.1 7"/>')

    (ax, ay), (bx, by) = _pt(QX0, 0, 0), _pt(QX1, 0, 0)
    ux, uy = bx - ax, by - ay
    ul = math.hypot(ux, uy)
    nx_, ny_ = -uy / ul, ux / ul                                   # down from the waterline, square to it
    mx, my = (ax + bx) / 2, (ay + by) / 2
    defs = (f'<linearGradient id="tk-glass" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{TEAR}" y2="{H}">'
            f'<stop offset="0" stop-color="{GLASS}" stop-opacity=".42"/><stop offset=".5" stop-color="{GLASS}" stop-opacity=".22"/>'
            f'<stop offset="1" stop-color="{GLASS}" stop-opacity=".3"/></linearGradient>'
            f'<linearGradient id="tk-pool" gradientUnits="userSpaceOnUse" x1="0" y1="196" x2="0" y2="316">'
            f'<stop offset="0" stop-color="{POOL}"/><stop offset=".3" stop-color="{POOL}"/><stop offset=".68" stop-color="{SHALLOW}"/><stop offset="1" stop-color="#FFFFFF"/></linearGradient>'
            f'<linearGradient id="tk-stub" gradientUnits="userSpaceOnUse" x1="{TEAR + 6}" y1="0" x2="{W}" y2="0">'
            f'<stop offset="0" stop-color="{STUB[0]}"/><stop offset=".5" stop-color="{STUB[1]}"/><stop offset="1" stop-color="{STUB[2]}"/></linearGradient>'
            f'<linearGradient id="tk-fade" gradientUnits="userSpaceOnUse" x1="{n(mx)}" y1="{n(my)}" x2="{n(mx + nx_ * 120)}" y2="{n(my + ny_ * 150)}">'
            '<stop offset="0" stop-color="#fff"/><stop offset=".6" stop-color="#999"/><stop offset="1" stop-color="#000"/></linearGradient>'
            f'<mask id="tk-refl" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#tk-fade)"/></mask>'
            '<linearGradient id="tk-sheen" gradientUnits="userSpaceOnUse" x1="0" y1="110" x2="0" y2="250">'
            '<stop offset="0" stop-color="#9FB4D6" stop-opacity="0"/><stop offset=".55" stop-color="#9FB4D6" stop-opacity=".1"/>'
            '<stop offset="1" stop-color="#B8CBE8" stop-opacity=".3"/></linearGradient>'
            '<linearGradient id="tk-gold" gradientUnits="userSpaceOnUse" x1="346" y1="232" x2="518" y2="282">'
            '<stop offset="0" stop-color="#A8752A"/><stop offset=".22" stop-color="#E2B95E"/><stop offset=".42" stop-color="#F8E3A4"/>'
            '<stop offset=".6" stop-color="#C8963B"/><stop offset=".8" stop-color="#EBC46C"/><stop offset="1" stop-color="#A2702A"/></linearGradient>')
    own = lambda m: m.replace('#tk-', f'#{look["PRE"]}-').replace('id="tk-', f'id="{look["PRE"]}-')  # noqa: E731
    return dict(
        id='ticket', anchor='ticket', no='05', name='Admit One', w=W, h=H, backing='clear', bleed=BLEED,
        art=own(''.join(art)), defs=own(defs), cut=path(cut, 2), cut_shape=cut,
        kind='The ticket', alt='Sticker 05: a clear souvenir ticket with a scalloped stub, its clear body rippled with flecks of light and '
                               'shade. Under the word WATERLOO in outlined capitals, a quay of white clapboard houses with dark roofs, '
                               'shutters, dormers and gingerbread gables runs into '
                               'the distance, mirrored in turquoise water; on the water, a goat paddles a gold canoe past two Canada '
                               'geese. The aqua stub, netted with the light on a pool floor, carries the CXC logo, a postmark with a '
                               'pixel goat, the words ADMIT ONE and TICKET, and a barcode whose bars form a histogram.',
    )
