"""05 · ADMIT ONE: the ticket, on clear vinyl.

A souvenir boat ticket, after the clear acrylic ones sold in canal towns. A body you can see through, its surface
rippled like water, so that it flashes white where a ripple faces the light and goes dark where one turns away; the
name of the place in tall outlined capitals; a dock built from the mark, standing out in turquoise water that pales
to white as it comes towards us; and a gold boat. Then a stub in pool blue, netted with the light on a pool floor,
with a scalloped end, the mark, the word TICKET and a postmark.

Here the place is Waterloo. The dock is the CXC logo drawn back into three blocks of black stone, seen nearly square
on and a little from above: a deck of planks along their tops behind a timber edge, bollards, a steel ladder down
into the water, white fenders, a life ring hung on the X, and tarred piles beside it. Behind it lies a lake, and
across it, low along the water, a wood of maples with spruce standing out of it here and there, so far off that its
trees run together. The boat is a cedar canoe, its passenger is the goat from 01, and two Canada geese swim in front
of the dock. The dock stands upside down in the water, broken into bands by the ripples. The postmark has no date in
it, and the barcode's bars are a histogram. The light on the stub is worked out, not drawn: light is sent through a
random water surface and the places where it piles up are kept. The ripples on the body come from the slopes of
another such surface, lit from above.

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
from lib import LOGO_H, LOGO_W, C, logo, logo_shape, n, path, pixel_goat, poly, rrect, smooth_open, soft_path, text

W, H = 920, 350                  # 92 × 35 mm
TEAR = 606.0                     # where the stub tears off
BLEED = 20                       # 2 mm of the stub's tint past the cut
INSET = 13.0                     # the name is centred between this and the tear
SEED = 11

INK, WHITE, BLUE = C['black'], '#FFFFFF', C['blue']
POOL = '#22BCC8'                 # the far water, turquoise, fading to white as it comes towards us
DEEP = '#0A6476'                 # deep water: at the foot of the dock, in the ripples, in the shadow of a ridge
GLASS = '#5FCFD8'                # the tint of the clear body, as a pool's water tints what lies under it
WOOD, WOOD_L = 'url(#tk-gold)', '#F1D58E'
WELL = '#9C6B22'                 # the inside of the canoe
SHALLOW = '#A6E6E6'              # the water halfway between the dock and us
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


# ── the place: the mark, built as a dock, out on the water, in perspective ───────────────
# In metres: x runs along the face of the mark, y away from us into it, z up from the water.
MH = 3.0                         # the mark stands this tall out of the water
MS = MH / LOGO_H                 # metres to a unit of the logo
ML, MD = LOGO_W * MS, 1.9        # how far it runs along the water, and how deep its blocks are
EX, EY, EZ = -1.95, -16.44, 4.0  # the eye: over the water in front of the mark, a little to its left, above its deck
YAW = math.radians(66)           # looking at it nearly square on, turned a little along it
FOC, PCX, HOR = 575.0, 252.0, 111.6       # how long the lens is, and where the middle of the view and the horizon fall
_CS, _SN = math.cos(YAW), math.sin(YAW)
SIDE = '#3E4D6C'                 # a side of a block, turned from the light
LEDGE = '#7487AA'                # a ledge inside a letter, lit from above


def _pt(x, y, z):
    dx, dy, dz = x - EX, y - EY, z - EZ
    f = dx * _CS + dy * _SN
    return PCX + FOC * (dx * _SN - dy * _CS) / f, HOR - FOC * dz / f


def _far(x, y):
    return (x - EX) * _CS + (y - EY) * _SN


def _lw(x, y, k=1.0):
    """A line's weight for how far away it is, never under 0.12 mm."""
    return n(max(1.2, min(1.7, 38 / _far(x, y)) * k), 2)


def _d(pts, close=True):
    return 'M' + 'L'.join(f'{n(a)} {n(b)}' for a, b in (_pt(*p) for p in pts)) + ('Z' if close else '')


def _face(pts, fill, lw, stroke=INK):
    return f'<path d="{_d(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{lw}" stroke-linejoin="round"/>'


def _flat(pts, fill):
    return f'<path d="{_d(pts)}" fill="{fill}"/>'


def _k(x, y):
    """Units to the metre, at that distance."""
    return FOC / _far(x, y)


def _mp(gx, gy, t=0.0):
    """A point of the mark, from a point of the logo (in its own units, y down) and how far back from the face."""
    return (gx * MS, t, (LOGO_H - gy) * MS)


GLYPHS = [g for g in logo_shape(0, 0, LOGO_W, 2.0).geoms]


def _blocks():
    """The mark as faces in space, in the order they are drawn: each letter's outline drawn back into a block, the
    sides of it that face us, the far ones first, then the faces. Each is (what it is, its corners)."""
    eye = np.array([EX, EY, EZ])
    sides, fronts = [], []
    for g in GLYPHS:
        c = list(g.exterior.coords)[:-1]
        k = len(c)
        kind = []
        for i in range(k):
            a, b = np.array(c[i]), np.array(c[(i + 1) % k])
            e = b - a
            nn = np.array([e[1], -e[0]]) / math.hypot(*e)
            if g.contains(Point(*((a + b) / 2 + nn * 0.3))):
                nn = -nn
            seen = np.dot([nn[0], 0.0, -nn[1]], eye - np.array(_mp(*((a + b) / 2), MD / 2))) > 0
            up = -nn[1] >= abs(nn[0])
            kind.append(None if not seen else 'side' if not up else 'deck' if max(a[1], b[1]) < 20 else 'ledge')
        s = next((i for i in range(k) if kind[i] != kind[i - 1]), 0)
        run = [s]
        for j in range(1, k + 1):
            i = (s + j) % k
            if j < k and kind[i] == kind[run[0]]:
                run.append(i)
                continue
            if kind[run[0]]:
                pts = [c[run[0]]] + [c[(q + 1) % k] for q in run]
                face = [_mp(*p) for p in pts] + [_mp(*p, MD) for p in reversed(pts)]
                cen = np.mean(np.array(face), axis=0)
                sides.append((float(np.linalg.norm(cen - eye)), kind[run[0]], face, pts))
            run = [i]
        fronts.append(('front', [_mp(*p) for p in c], c))
    return [(kd, f, p) for _, kd, f, p in sorted(sides, key=lambda t: -t[0])] + fronts


def _mark():
    """The mark, built as a dock: blocks of black stone, laid in courses, with a deck of planks along their tops."""
    lw, thin = _lw(ML / 2, 0), _lw(ML / 2, 0, 0.75)
    o = []
    for kd, face, pts in _blocks():
        if kd == 'front':
            continue
        o.append(_face(face, {'side': SIDE, 'deck': WOOD_L, 'ledge': LEDGE}[kd], lw))
        if kd == 'deck':                                # its planks, laid across it
            xs = [p[0] for p in pts]
            seg = [_d([_mp(gx, 0), _mp(gx, 0, MD)], False) for gx in np.arange(min(xs) + 7, max(xs) - 4, 0.2 / MS)]
            o.append(f'<path d="{"".join(seg)}" fill="none" stroke="{WELL}" stroke-opacity=".6" stroke-width="{thin}"/>')
    cap = 0.17 / MS                                     # the timber along the top of each face
    for kd, face, c in _blocks():
        if kd != 'front':
            continue
        g = Polygon(c)
        o.append(_face(face, INK, lw) + _flat(face, 'url(#tk-gloss)'))
        wet = g.intersection(box(-5, LOGO_H - 0.24 / MS, LOGO_W + 5, LOGO_H + 5))
        for t in getattr(wet, 'geoms', [wet]):
            o.append(_flat([_mp(*p) for p in t.exterior.coords], DEEP).replace('/>', ' fill-opacity=".55"/>'))
        top = g.intersection(box(-5, -5, LOGO_W + 5, cap))
        for t in getattr(top, 'geoms', [top]):
            xs = [p[0] for p in t.exterior.coords]
            seg = [_d([_mp(gx, 0), _mp(gx, cap)], False) for gx in np.arange(min(xs) + 46, max(xs) - 20, 52)]
            o.append(_face([_mp(*p) for p in t.exterior.coords], WOOD_L, thin)
                     + f'<path d="{"".join(seg)}" fill="none" stroke="{WELL}" stroke-opacity=".7" stroke-width="{thin}"/>')
    return ''.join(o)


def _fender(gx, gy):
    """A white fender hung on a rope from the ledge above it, to keep a boat off the stone."""
    x = gx * MS
    lw = _lw(x, 0)
    z = (LOGO_H - gy) * MS
    hw, hh = 0.13, 0.3
    body = [(x - hw, -0.12, z - hh + hw), (x - hw, -0.12, z + hh - hw)] + \
           [(x + hw * math.cos(a), -0.12, z + hh - hw + hw * math.sin(a)) for a in np.linspace(math.pi, 0, 10)] + \
           [(x + hw, -0.12, z - hh + hw)] + [(x + hw * math.cos(a), -0.12, z - hh + hw - hw * math.sin(a)) for a in np.linspace(0, math.pi, 10)]
    return (f'<path d="{_d([(x, -0.1, (LOGO_H - 95) * MS), (x, -0.12, z + hh)], False)}" stroke="{WOOD_L}" stroke-width="{n(float(lw) + 0.4, 2)}"/>'
            + _face(body, WHITE, lw)
            + f'<path d="{_d([(x - hw, -0.12, z + 0.08), (x + hw, -0.12, z + 0.08)], False)}{_d([(x - hw, -0.12, z - 0.08), (x + hw, -0.12, z - 0.08)], False)}" '
              f'stroke="{DEEP}" stroke-width="{lw}"/>')


def _bollard(gx, t=0.42):
    """A cast iron bollard on the deck, t metres back from its edge."""
    x, y, z = _mp(gx, 0, t)
    k = _k(x, y)
    bx, by = _pt(x, y, z)
    r, h = 0.13 * k, 0.36 * k
    lw = _lw(x, y)
    return (f'<path d="M{n(bx - r)} {n(by)}V{n(by - h + 0.1 * k)}a{n(r)} {n(0.07 * k)} 0 0 1 {n(2 * r)} 0V{n(by)}'
            f'a{n(r)} {n(0.07 * k)} 0 0 1 {n(-2 * r)} 0Z" fill="{INK}" stroke="{INK}" stroke-width="{lw}"/>'
            f'<path d="M{n(bx - r * 1.4)} {n(by - h + 0.1 * k)}a{n(r * 1.4)} {n(0.09 * k)} 0 1 0 {n(2.8 * r)} 0'
            f'a{n(r * 1.4)} {n(0.09 * k)} 0 1 0 {n(-2.8 * r)} 0Z" fill="{SIDE}" stroke="{INK}" stroke-width="{lw}"/>'
            f'<path d="M{n(bx - r * 0.45)} {n(by - h * 0.15)}V{n(by - h * 0.7)}" stroke="{LEDGE}" stroke-width="{lw}" stroke-linecap="round"/>')


def _ladder(gx0, gx1):
    """A steel ladder down the face into the water, its rails bent over the edge of the deck to hold on to."""
    lw = _lw(gx0 * MS, 0, 1.15)
    rails, rungs = [], []
    for gx in (gx0, gx1):
        x = gx * MS
        rails.append(_d([(x, -0.07, -0.15), (x, -0.07, MH + 0.55), (x, 0.08, MH + 0.75), (x, 0.3, MH + 0.75), (x, 0.42, MH)], False))
    for z in np.arange(0.12, MH, 0.3):
        rungs.append(_d([(gx0 * MS, -0.07, z), (gx1 * MS, -0.07, z)], False))
    return (f'<path d="{"".join(rails)}" fill="none" stroke="{INK}" stroke-width="{n(float(lw) + 1.6, 2)}" stroke-linejoin="round"/>'
            f'<path d="{"".join(rungs)}" fill="none" stroke="{INK}" stroke-width="{n(float(lw) + 1.2, 2)}"/>'
            f'<path d="{"".join(rungs)}" fill="none" stroke="{WHITE}" stroke-width="{lw}"/>'
            f'<path d="{"".join(rails)}" fill="none" stroke="{WHITE}" stroke-width="{lw}" stroke-linejoin="round"/>')


def _buoy(gx, gy):
    """A life ring hung on the face, white with four bands of the water's own blue, and its line."""
    lw = _lw(gx * MS, 0)
    ro, ri = 0.36, 0.22

    def ring(r, a0=0.0, a1=2 * math.pi, k=40):
        return [(gx * MS + r * math.cos(a), -0.12, (LOGO_H - gy) * MS + r * math.sin(a)) for a in np.linspace(a0, a1, k)]

    o = [f'<path d="{_d(ring(ro))}{_d(ring(ri)[::-1])}" fill="{WHITE}" fill-rule="evenodd"/>']
    for q in range(4):
        a = q * math.pi / 2 + math.pi / 4
        o.append(_flat(ring(ro, a - 0.32, a + 0.32, 8) + ring(ri, a + 0.32, a - 0.32, 8), DEEP))
    o.append(f'<path d="{_d(ring(ro))}{_d(ring(ri))}" fill="none" stroke="{INK}" stroke-width="{lw}"/>')
    rope = [ring(0.29, a - 0.42, a + 0.42, 6) for a in (math.pi * 0.0, math.pi * 0.5, math.pi, math.pi * 1.5)]
    o.append(f'<path d="{"".join(_d(r, False) for r in rope)}" fill="none" stroke="{WOOD_L}" stroke-width="{_lw(gx * MS, 0, 0.8)}" stroke-linecap="round"/>')
    return ''.join(o)


def _pile(x, y, top, r=0.17):
    """A tarred timber pile standing in the water, the end grain of its top showing, and a rope round it."""
    k = _k(x, y)
    (bx, by), (tx, ty) = _pt(x, y, -0.1), _pt(x, y, top)
    w, e = r * k, 0.35 * r * k
    lw = _lw(x, y)
    rx, ry = _pt(x, y, top - 0.3)
    return (f'<path d="M{n(bx - w)} {n(by)}V{n(ty)}h{n(2 * w)}V{n(by)}Z" fill="{INK}" stroke="{INK}" stroke-width="{lw}"/>'
            f'<path d="M{n(bx - w * 0.5)} {n(by - 0.2 * k)}V{n(ty + 0.1 * k)}" stroke="{SIDE}" stroke-width="{lw}" stroke-linecap="round"/>'
            f'<ellipse cx="{n(tx)}" cy="{n(ty)}" rx="{n(w)}" ry="{n(e)}" fill="{WOOD_L}" stroke="{INK}" stroke-width="{lw}"/>'
            f'<path d="M{n(rx - w)} {n(ry)}q{n(w)} {n(e * 1.6)} {n(2 * w)} 0m0 {n(0.11 * k)}q{n(-w)} {n(e * 1.6)} {n(-2 * w)} 0" '
            f'fill="none" stroke="{WOOD_L}" stroke-width="{n(float(lw) + 0.6, 2)}" stroke-linecap="round"/>')


def _foam():
    """The water against the foot of the mark: a broken white line along it."""
    seg = []
    for a, b in ((0.0, 2.6), (2.9, 4.8), (5.1, 7.4), (7.75, ML)):
        seg.append(_d([(x, -0.06, 0.04 * math.sin(x * 9)) for x in np.arange(a, b, 0.08)], False))
    return f'<path d="{"".join(seg)}" fill="none" stroke="{WHITE}" stroke-width="1.6" stroke-linecap="round"/>'


# ── washes ────────────────────────────────────────────────────────────────────────────────
LEAF, LEAF_D = '#93E2DD', '#2DB2BC'

# The colours above are the water look. 08 draws the same ticket in the colours 05 first had, the sky look: build()
# takes a look and sets these names from it before it draws, and names its gradients with the look's own prefix, so
# the two can stand on one page.
KEYS = ('POOL', 'DEEP', 'GLASS', 'WOOD', 'WOOD_L', 'WELL', 'SHALLOW', 'STUB', 'LEAF', 'LEAF_D')
WATER = dict({k: globals()[k] for k in KEYS}, PRE='tk')
SKY = dict(POOL='#56B0F2', DEEP='#0E49C0', GLASS='#5FA6FF', WOOD='#D49B45', WOOD_L='#EBC078', WELL='#8F5A24',
           SHALLOW='#A8D6FA', STUB=('#63B0F6', '#B4D9FB', '#F5FAFF'), LEAF='#8DB9FF', LEAF_D='#3F84F4',
           PRE='tf')


def _spruce_shape(x, base, h, rng):
    """A spruce as shapes: tiers of branches that widen towards the ground, and the side of it away from the light.
    (x, base) is the foot of its trunk and h its height."""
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
    return g, dark


FAR = 340.0                      # the far shore of the lake, in metres behind the face of the dock
X0, X1 = 16.0, 599.0             # where the water starts and ends across the picture


def _shoreline():
    """The far shore as it crosses the picture: across, the foot of its trees and units to the metre there."""
    xs = np.arange(-60.0, 900.0, 2.0)
    pts = np.array([_pt(x, FAR, 0) for x in xs])
    keep = (pts[:, 0] > X0 - 30) & (pts[:, 0] < X1 + 30)
    return pts[keep, 0], pts[keep, 1], np.array([FOC / _far(x, FAR) for x in xs[keep]])


def _shore(rng):
    """The far side of the lake, in wash: a wood along the water, two rows of the round crowns of maples lit from the
    left, with spruce standing out of it in twos and threes, so far off that it runs together into one band. It thins
    out to nothing at either end of the water. With it, the shape it makes in the water."""
    sx, sy, _ = _shoreline()

    def at(x):
        return float(np.interp(x, sx, sy))

    def taper(x):                                       # the land falls to the water at either end
        return max(0.0, min(1.0, (x - X0) / 30, (X1 - x) / 30))

    xs = np.arange(X0, X1 + 1, 2.0)
    wave = gaussian_filter1d(rng.standard_normal(800), 30, mode='nearest')
    wave = (wave - wave.min()) / (wave.max() - wave.min())
    crowns = []
    for row, (lift, r0, r1, off) in enumerate(((1.0, 5.0, 8.5, 0), (0.55, 4.0, 6.5, 200))):   # the far row, then the near
        x = X0 + 2 + 3 * row
        while x < X1 - 2:
            t = taper(x)
            r = rng.uniform(r0, r1) * (0.45 + 0.55 * t)
            top = (11 + 9 * wave[int(x) + off] + rng.uniform(-2, 2)) * lift * (0.3 + 0.7 * t)
            crowns.append((x, at(x) - max(0.9 * r, top - r), r))
            x += r * rng.uniform(1.0, 1.5)
    lit, dark = Polygon(), Polygon()
    for cx, cy, r in crowns:
        g = Point(cx, cy).buffer(r, quad_segs=12)
        dk = g.difference(Point(cx - 0.45 * r, cy - 0.5 * r).buffer(0.95 * r, quad_segs=12))
        lit, dark = lit.union(g), dark.difference(g).union(dk)
    lit = lit.union(Polygon([(x, at(x) + 4) for x in xs] + [(x, at(x) - 6 * taper(x)) for x in xs[::-1]]).buffer(0))
    for group in ((58, 65), (238, 246, 252), (446, 453)):
        for x in group:
            g, dk = (affinity.scale(q, 1.7, 1.0, origin=(x, 0)) for q in _spruce_shape(x, at(x) - 2, rng.uniform(22, 30) * (0.5 + 0.5 * taper(x)), rng))
            lit, dark = lit.union(g), dark.difference(g).union(dk)
    edge = Polygon([(x, at(x) + 4) for x in xs] + [(x, at(x) - 2.5 * taper(x)) for x in xs[::-1]]).buffer(0)    # its shadow at the water
    o = _soft(lit, LEAF, gap=1.2, sigma=0.4) + _soft(dark, LEAF_D, gap=1.2, sigma=0.4) + _soft(edge, LEAF_D, gap=1.2, sigma=0.4)
    return o, affinity.scale(lit, 1.0, -0.6, origin=(0, float(np.mean(sy)) + 1.5))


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
    """Thin strokes on the water: short and close together far off, longer as they come towards us."""
    seg = []
    for _ in range(400):
        if len(seg) == 34:
            break
        x, y = rng.uniform(30, 590), rng.uniform(126, 312)
        near = max(0.0, (y - 150) / 160)
        ln = rng.uniform(9, 16) + 22 * near
        pts = [(x + t, y + (0.5 + 0.9 * near) * math.sin(t / (3.2 + 2 * near) + x)) for t in np.arange(0, ln, 2.0)]
        g = LineString(pts)
        if pool.buffer(-5).contains(g) and all(g.distance(q) > 7 for q in seg):
            seg.append(g)
    return f'<path d="{"".join(smooth_open(list(g.coords)) for g in seg)}" fill="none" stroke="{DEEP}" stroke-opacity=".5" stroke-width="1.2" stroke-linecap="round"/>', seg


PILES = ((ML + 0.75, -1.0, 1.35), (ML + 1.2, -0.75, 1.1), (ML + 1.05, -1.35, 0.85))      # where they stand, how tall


def _masses(mirror=False):
    """The mark and the piles by it as one flat shape. With mirror, upside down in the water: what their reflection
    is made of."""
    s_ = -1.0 if mirror else 1.0

    def P(pts):
        return Polygon([_pt(x, y, s_ * z) for x, y, z in pts]).buffer(0)

    out = []
    for g in GLYPHS:
        c = list(g.exterior.coords)
        out += [P([_mp(*p) for p in c]), P([_mp(*p, MD) for p in c])]
        out += [P([_mp(*p), _mp(*q), _mp(*q, MD), _mp(*p, MD)]) for p, q in zip(c, c[1:])]
    for x, y, top in PILES:
        out.append(P([(x - 0.16, y, 0), (x + 0.16, y, 0), (x + 0.16, y, top), (x - 0.16, y, top)]))
    return unary_union(out)


def _reflection(water, rng):
    """The mark upside down in the water, broken by the ripples into bands that slide a little to either side,
    taller and further apart as they come towards us. It fades as it goes down: see tk-fade."""
    mass = _masses(mirror=True)
    x0, y0, x1, y1 = mass.bounds
    out = []
    y = y0
    while y < y1:
        near = min(1.0, max(0.0, (y - 200) / 120))
        h = 2.2 + 3.6 * near
        dx = rng.uniform(-1, 1) * (0.7 + 2.6 * near)
        out.append(affinity.translate(mass.intersection(box(x0 - 12, y, x1 + 12, y + h * rng.uniform(0.66, 0.84))), dx, 0))
        y += h
    return unary_union(out).intersection(water)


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

    # ── the water: white ink, pool blue under the far shore, paler as it comes towards us ─
    sx, sy, _ = _shoreline()
    top = [(x, float(np.interp(x, sx, sy)) + 1.5) for x in np.arange(X0, X1 + 1, 6.0)]
    pool = Polygon(top + [(599, 262), (584, 288), (540, 304), (470, 314), (400, 318), (322, 312), (240, 322),
                                       (160, 316), (92, 320), (42, 306), (18, 272)])
    pool = _wobble(pool.buffer(9).buffer(-9), 1.2, 20, rng)
    art.append(_soft(pool, WHITE, gap=3.5, res=1) + _soft(pool, 'url(#tk-pool)', gap=3.5, res=1))
    mass = _masses()
    water = pool.buffer(-2).difference(mass.buffer(1.0))
    art.append(_soft(basin.intersection(water), DEEP, ' fill-opacity=".11"', gap=4.5, sigma=1.3))
    # the far shore and the mark, in the water
    trees, mirror = _shore(rng)
    art.append(f'<path d="{path(mirror.intersection(water), 1)}" fill="{LEAF_D}" fill-opacity=".28"/>')
    art.append(f'<g mask="url(#tk-refl)"><path d="{path(_reflection(water, rng), 1)}" fill="{DEEP}" fill-opacity=".6"/></g>')
    art.append(_soft(bright.intersection(water), WHITE))
    art.append(trees)

    # ── the mark, and the piles beside it ─────────────────────────────────────────────────
    art.append(_mark())
    art.append(''.join(_bollard(gx) for gx in (34, 140, 412, 520)))
    art.append(_buoy(279.5, 81.5) + _ladder(522, 544) + _fender(128, 130) + _fender(218, 130) + _fender(478, 130) + _foam())
    art.append(''.join(_pile(*p) for p in sorted(PILES, key=lambda p: -p[1])))

    # ── on the water ──────────────────────────────────────────────────────────────────────
    rip, _ = _ripples(water, rng)
    art.append(rip)
    art.append(_canoe(476, 268, 172, 7))
    art.append(_goose(150, 296, 0.95) + _goose(214, 304, 0.8))
    art.append(_glints(((60, 210, 5.5), (300, 292, 4.5), (566, 196, 5), (420, 300, 3.6), (690, 118, 6.5), (806, 236, 5), (742, 196, 3.4), (884, 62, 5.5), (660, 300, 3.6))))

    # ── the stub ──────────────────────────────────────────────────────────────────────────
    art.append(_stub(cut, bright, basin))
    # the tear: a row of dots between the notches
    art.append(f'<path d="M{n(TEAR)} 21V{H - 20}" fill="none" stroke="{DEEP}" stroke-opacity=".45" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="0.1 7"/>')

    (ax, ay), (bx, by) = _pt(0, 0, 0), _pt(ML, 0, 0)
    ux, uy = bx - ax, by - ay
    ul = math.hypot(ux, uy)
    nx_, ny_ = -uy / ul, ux / ul                                   # down from the waterline, square to it
    mx, my = (ax + bx) / 2, (ay + by) / 2
    defs = (f'<linearGradient id="tk-glass" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{TEAR}" y2="{H}">'
            f'<stop offset="0" stop-color="{GLASS}" stop-opacity=".42"/><stop offset=".5" stop-color="{GLASS}" stop-opacity=".22"/>'
            f'<stop offset="1" stop-color="{GLASS}" stop-opacity=".3"/></linearGradient>'
            f'<linearGradient id="tk-pool" gradientUnits="userSpaceOnUse" x1="0" y1="104" x2="0" y2="316">'
            f'<stop offset="0" stop-color="{POOL}"/><stop offset=".3" stop-color="{POOL}"/><stop offset=".68" stop-color="{SHALLOW}"/><stop offset="1" stop-color="#FFFFFF"/></linearGradient>'
            f'<linearGradient id="tk-stub" gradientUnits="userSpaceOnUse" x1="{TEAR + 6}" y1="0" x2="{W}" y2="0">'
            f'<stop offset="0" stop-color="{STUB[0]}"/><stop offset=".5" stop-color="{STUB[1]}"/><stop offset="1" stop-color="{STUB[2]}"/></linearGradient>'
            f'<linearGradient id="tk-fade" gradientUnits="userSpaceOnUse" x1="{n(mx)}" y1="{n(my)}" x2="{n(mx + nx_ * 120)}" y2="{n(my + ny_ * 150)}">'
            '<stop offset="0" stop-color="#fff"/><stop offset=".6" stop-color="#999"/><stop offset="1" stop-color="#000"/></linearGradient>'
            f'<mask id="tk-refl" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="url(#tk-fade)"/></mask>'
            '<linearGradient id="tk-gloss" gradientUnits="userSpaceOnUse" x1="70" y1="130" x2="400" y2="260">'
            '<stop offset="0" stop-color="#B4C8E8" stop-opacity=".16"/><stop offset=".3" stop-color="#B4C8E8" stop-opacity=".03"/>'
            '<stop offset=".44" stop-color="#B4C8E8" stop-opacity=".1"/><stop offset=".56" stop-color="#B4C8E8" stop-opacity=".02"/>'
            '<stop offset="1" stop-color="#B4C8E8" stop-opacity="0"/></linearGradient>'
            '<linearGradient id="tk-gold" gradientUnits="userSpaceOnUse" x1="346" y1="232" x2="518" y2="282">'
            '<stop offset="0" stop-color="#A8752A"/><stop offset=".22" stop-color="#E2B95E"/><stop offset=".42" stop-color="#F8E3A4"/>'
            '<stop offset=".6" stop-color="#C8963B"/><stop offset=".8" stop-color="#EBC46C"/><stop offset="1" stop-color="#A2702A"/></linearGradient>')
    own = lambda m: m.replace('#tk-', f'#{look["PRE"]}-').replace('id="tk-', f'id="{look["PRE"]}-')  # noqa: E731
    return dict(
        id='ticket', anchor='ticket', no='05', name='Admit One', w=W, h=H, backing='clear', bleed=BLEED,
        art=own(''.join(art)), defs=own(defs), cut=path(cut, 2), cut_shape=cut,
        kind='The ticket', alt='Sticker 05: a clear souvenir ticket with a scalloped stub, its clear body rippled with flecks of light and '
                               'shade. Under the word WATERLOO in outlined capitals, the CXC logo stands in turquoise water as a dock '
                               'of black stone blocks, with a planked deck, bollards, a ladder, fenders and a life ring, mirrored in '
                               'the water, with tarred piles beside it and a wooded far shore behind; on the water, a goat paddles '
                               'a gold canoe towards it and two Canada geese swim by. The aqua stub, netted with the light on a pool '
                               'floor, carries the CXC logo, a postmark with a pixel goat, the words ADMIT ONE and TICKET, and a '
                               'barcode whose bars form a histogram.',
    )
