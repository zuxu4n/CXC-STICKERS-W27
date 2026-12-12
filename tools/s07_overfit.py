"""07 · OVERFIT: the band logo, bare foil on black.

A model that has learned its training set by heart, drawn the way extreme metal draws a name:
every stroke grown into thorns, roots and horns until the word almost disappears. The logo is
its own subject. Black ink on holographic vinyl; the logo is where there is no ink.
"""
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from lib import fit_path, n, sweep, text, text_shape, text_w

W, H = 840.0, 520.0                 # 84 × 52 mm artboard; the cut is found from the logo
CX, CY = W / 2, 236.0               # the logo's axis, and the centre line of its letters
BLEED = 20
SEED = 27
WORD = 'OVERFIT'
FACE, WGHT, SIZE, SQUASH = 'rocker', 400, 170.0, 0.66
SCALES = (1.5, 1.24, 1.07, 1.0, 1.07, 1.24, 1.5)      # the letters swell toward both ends
GAP = 4.0                           # air between letters
BLACK = '#09090C'


# ── the letters ───────────────────────────────────────────────────────────────────────────
def _letters():
    """OVERFIT on a centre line, the stem of the R standing on x = 0: that stem is the logo's axis."""
    cap = -text_shape('E', 0, 0, SIZE, FACE, WGHT).bounds[1]
    row, x = [], 0.0
    for (g, _, _), s in zip(text_shape(WORD, 0, 0, SIZE, FACE, WGHT, each=True, step=0.4), SCALES):
        x0, _, x1, _ = g.bounds
        g = affinity.translate(g, -(x0 + x1) / 2, cap / 2)            # the middle of its cap height on the origin
        g = affinity.scale(g, s * SQUASH, s, origin=(0, 0))
        x0, _, x1, _ = g.bounds
        row.append(affinity.translate(g, x - x0, 0))
        x += x1 - x0 + GAP
    r = row[3]
    y = r.bounds[1] + 0.3 * (r.bounds[3] - r.bounds[1])
    cross = r.intersection(LineString([(r.bounds[0] - 5, y), (r.bounds[2] + 5, y)]))
    first = min((s.bounds for s in getattr(cross, 'geoms', [cross])), key=lambda b: b[0])
    return [affinity.translate(g, -(first[0] + first[2]) / 2, 0) for g in row]


def _mirror(g):
    return affinity.scale(g, -1, 1, origin=(0, 0))


def _parts(g):
    if g.is_empty:
        return []
    return [g] if g.geom_type == 'Polygon' else [q for part in getattr(g, 'geoms', []) for q in _parts(part)]


def _clean(g, grid=0.02, tol=0.04):
    """Shapes that have been through unions and offsets carry dust: steps a thousandth of a unit long that
    read as corners. Snap to a fine grid and drop what the eye cannot see, before any curve is fitted."""
    g = shapely.set_precision(g, grid).buffer(0)
    g = unary_union([Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 1.5]) for q in _parts(g) if q.area > 1.5])
    return g.simplify(tol)


def _runs(g, x):
    """The stretches of ink on the vertical line at x, top to bottom."""
    it = g.intersection(LineString([(x, -500), (x, 500)]))
    return sorted((s.bounds[1], s.bounds[3]) for s in getattr(it, 'geoms', [it]) if not s.is_empty and s.length > 0.5)


class Ground:
    """The edge of the word, seen from above and from below. Ornament grows only beyond it, so no thorn
    ever crosses a letter or falls into the slot between two: open(True) is everything over the letters,
    open(False) everything under them."""

    def __init__(self, row):
        self.ink = unary_union(row)
        self.twin = _mirror(self.ink)
        self.shade = {}
        thin = self.ink.simplify(0.05)
        for top in (True, False):
            lids = []                                    # shut the slots between neighbours
            for a, b in zip(row, row[1:]):
                xa, xb = a.bounds[2] - 2.5, b.bounds[0] + 2.5
                ya, yb = _runs(a, xa), _runs(b, xb)
                ya, yb = (ya[0][0], yb[0][0]) if top else (ya[-1][1], yb[-1][1])
                d = 5 if top else -5
                lids.append(Polygon([(xa, ya), (xb, yb), (xb, yb + d), (xa, ya + d)]))
            self.shade[top] = sweep(unary_union([thin, *lids]).buffer(0), 0, 1500 if top else -1500)

    def y(self, x, top):
        """How deep a root at x has to start so that it is in ink on both halves of the word."""
        a, b = _runs(self.ink, x), _runs(self.twin, x)
        assert a and b, f'no ink to root in at x = {x}'
        return max(a[0][0], b[0][0]) if top else min(a[-1][1], b[-1][1])

    def open(self, top, lap=0.0):
        """Everything beyond the letters on that side, and `lap` units into them."""
        return box(-2000, -2000, 2000, 2000).difference(affinity.translate(self.shade[top], 0, lap if top else -lap))


# ── thorns ────────────────────────────────────────────────────────────────────────────────
def _taper(u, body):
    """Half-width along a thorn, as a share of its root: u runs from 1 at the root to 0 at the point.
    It flares where it leaves the stroke, the way a forged spike does, then runs out long and thin."""
    return body * u + (1 - body) * u ** 4


def _blade(p, ang, ln, w, bend=0.0, body=0.5, sink=10.0, steps=22):
    """A thorn rooted at p. ang is its heading in degrees clockwise from straight up, ln its length, w its
    width at the root; bend bows it (a share of its length, + to the right of its heading).
    Returns the shape and its centre line as (x, y, tx, ty, half-width)."""
    a = math.radians(ang)
    dx, dy = math.sin(a), -math.cos(a)
    nx, ny = -dy, dx
    x0, y0 = p
    x2, y2 = x0 + dx * ln, y0 + dy * ln
    x1, y1 = (x0 + x2) / 2 + nx * bend * ln, (y0 + y2) / 2 + ny * bend * ln
    left, right, mid = [], [], []
    for i in range(steps + 1):
        t = (i / steps) ** 1.25                               # more points where it flares
        u = 1 - t
        px, py = u * u * x0 + 2 * u * t * x1 + t * t * x2, u * u * y0 + 2 * u * t * y1 + t * t * y2
        gx, gy = 2 * u * (x1 - x0) + 2 * t * (x2 - x1), 2 * u * (y1 - y0) + 2 * t * (y2 - y1)
        gl = math.hypot(gx, gy)
        tx, ty = gx / gl, gy / gl
        hw = w / 2 * _taper(u, body)
        mid.append((px, py, tx, ty, hw))
        left.append((px + ty * hw, py - tx * hw))
        right.append((px - ty * hw, py + tx * hw))
    # the root goes on down into the ink, as wide as it started
    px, py, tx, ty, hw = mid[0]
    left.insert(0, (px + ty * hw - tx * sink, py - tx * hw - ty * sink))
    right.insert(0, (px - ty * hw - tx * sink, py + tx * hw - ty * sink))
    return Polygon(left + right[-2::-1]).buffer(0), mid


def _along(mid, d):
    """The point d units along a centre line (clamped to its ends), with the heading there."""
    acc = 0.0
    for q, r in zip(mid, mid[1:]):
        seg = math.hypot(r[0] - q[0], r[1] - q[1])
        if acc + seg >= d:
            f = max(0.0, (d - acc) / seg)
            return q[0] + (r[0] - q[0]) * f, q[1] + (r[1] - q[1]) * f, q[2], q[3]
        acc += seg
    return mid[-1][:4]


def _length(mid):
    return sum(math.hypot(r[0] - q[0], r[1] - q[1]) for q, r in zip(mid, mid[1:]))


def _barb(mid, t, side, turn, ln, foot=None, hook=0.12, steps=10):
    """A thorn off the side of a larger one, the way a rose stem carries them: its foot lies along the
    parent, t of the way up it, and it leaves turned `turn` degrees from the parent's heading."""
    total = _length(mid)
    foot = foot or ln * 0.34
    d = t * total
    px, py, tx, ty = _along(mid, d)
    ax, ay, _, _ = _along(mid, d - foot * 0.55)
    bx, by, _, _ = _along(mid, d + foot * 0.45)
    a = math.radians(side * turn)
    hx, hy = tx * math.cos(a) - ty * math.sin(a), tx * math.sin(a) + ty * math.cos(a)     # the barb's heading
    cx, cy = px + hx * ln, py + hy * ln
    nx, ny = -hy * side, hx * side                                                          # away from the parent's point
    k1 = (px + hx * ln * 0.34 + nx * ln * hook, py + hy * ln * 0.34 + ny * ln * hook)      # under side: hollow
    k2 = (px + hx * ln * 0.46 + nx * ln * hook * 0.6, py + hy * ln * 0.46 + ny * ln * hook * 0.6)
    pts = []
    for i in range(steps + 1):
        v = i / steps
        u = 1 - v
        pts.append((u * u * ax + 2 * u * v * k1[0] + v * v * cx, u * u * ay + 2 * u * v * k1[1] + v * v * cy))
    for i in range(1, steps + 1):
        v = i / steps
        u = 1 - v
        pts.append((u * u * cx + 2 * u * v * k2[0] + v * v * bx, u * u * cy + 2 * u * v * k2[1] + v * v * by))
    return Polygon(pts).buffer(0)


def build():
    row = _letters()
    ink = unary_union(row)
    gnd = Ground(row)
    rng = np.random.default_rng(SEED)
    tops, bots, mids = [], [], []               # the ornament of the right half; the left is its reflection

    def grow(into, x, ang, ln, w, bend, barbs, top):
        g, mid = _blade((x, gnd.y(x, top) + (3 if top else -3)), ang, ln, w, bend)
        into.append(g)
        for t, side, turn, share in barbs:
            jl, ja = rng.uniform(0.94, 1.06), rng.uniform(-2.0, 2.0)
            into.append(_barb(mid, t, side, turn + ja, ln * share * jl))

    # the crown: a thorn from the head of every stroke, the wing from the outer corner
    #      x  heading length root  bend   barbs (how far along, which side, turn, share of the length)
    for x, ang, ln, w, bend, barbs in (
            (32, 4, 44, 13, 0.05, ()),
            (78, 11, 86, 17, 0.07, ((0.34, 1, 34, 0.30),)),
            (114, 18, 58, 14, 0.07, ()),
            (175, 25, 108, 19, 0.09, ((0.28, 1, 36, 0.34), (0.52, -1, 30, 0.22))),
            (226, 13, 74, 16, 0.05, ()),
            (258, 33, 112, 21, 0.11, ((0.32, -1, 32, 0.26),)),
            (290, 52, 132, 27, 0.15, ((0.17, 1, 34, 0.48), (0.35, 1, 34, 0.38), (0.53, 1, 32, 0.27), (0.70, 1, 30, 0.17),
                                      (0.30, -1, 30, 0.18)))):
        grow(tops, x, ang, ln, w, bend, barbs, True)
    # the roots: the same again, hung under the word, the tusk from the outer foot
    for x, ang, ln, w, bend, barbs in (
            (40, 176, 64, 13, -0.05, ()),
            (80, 170, 104, 15, -0.07, ((0.32, -1, 34, 0.30),)),
            (152, 161, 88, 15, -0.09, ((0.30, -1, 36, 0.30), (0.55, 1, 28, 0.20))),
            (258, 145, 146, 25, -0.14, ((0.19, -1, 34, 0.44), (0.38, -1, 34, 0.32), (0.57, -1, 32, 0.21), (0.30, 1, 30, 0.20)))):
        grow(bots, x, ang, ln, w, bend, barbs, False)
    # the axis: a spire over the R and a longer root under it
    spire, sm = _blade((0, gnd.y(0, True) + 3), 0, 138, 24, body=0.46)
    dagger, dm = _blade((0, gnd.y(0, False) - 3), 180, 150, 22, body=0.46)
    axis_t = [spire] + [_barb(sm, t, sd, turn, ln) for t, turn, ln in ((0.20, 30, 46), (0.44, 27, 28)) for sd in (1, -1)]
    axis_b = [dagger] + [_barb(dm, t, sd, turn, ln) for t, turn, ln in ((0.20, 30, 50), (0.44, 27, 30)) for sd in (1, -1)]

    tops = unary_union(tops)
    bots = unary_union(bots)
    over = unary_union([tops, _mirror(tops), *axis_t]).intersection(gnd.open(True, 1.5))
    under = unary_union([bots, _mirror(bots), *axis_b]).intersection(gnd.open(False, 1.5))
    orn = unary_union([over, under])
    logo = unary_union([ink, orn])
    # every joint gets a fillet, as if the thing were drawn in one piece: but never between two letters
    R = 4.5
    web = logo.buffer(R, quad_segs=16).buffer(-R, quad_segs=16)
    web = web.intersection(unary_union([gnd.open(True), gnd.open(False)]))
    logo = _clean(unary_union([logo, web]))
    logo = affinity.translate(logo, CX, CY)

    both = unary_union([logo, affinity.scale(logo, -1, 1, origin=(CX, 0))])
    cut = both.buffer(30, quad_segs=16).buffer(50, quad_segs=16).buffer(-50, quad_segs=16)
    cut = _clean(cut, tol=0.1)
    art = [f'<path d="{fit_path(cut.buffer(BLEED), 0.3)}" fill="{BLACK}"/>',
           f'<path d="{fit_path(logo, 0.2)}" fill="#DDD"/>']
    return dict(
        id='overfit', anchor='overfit', no='07', name='Overfit', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs='', cut=fit_path(cut, 0.3), cut_shape=cut,
        kind='Metal logo', alt='Sticker 07: the word OVERFIT as an extreme-metal band logo.',
    )
