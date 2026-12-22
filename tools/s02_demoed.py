"""02 · I DEMOED: the demo badge, a standard hex.

The sticker a hacker gets for getting up and showing what they built. It is a trail map: one
mountain, tinted by height the way survey sheets are, in the CXC blues, with snow at the top. A
dotted trail climbs past two waypoints to the summit, where the goat already stands. Over it go
the two things that make it one of MLH's "I Demoed" hexes: MLH in a curved cap at the top, and
I DEMOED on an arch, in heavy square letters that are drawn here, not set. The mark sits at the foot.

It is cut to the hex that data people already collect (1.73 × 2 in, point up), so it tiles with
the rest of a laptop lid. It names no year.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from skimage import measure

from lib import C, logo, n, path, pixel_goat, smooth_open, smooth_path

R = 254.0                              # 2 in point to point
W, H = 2 * R * math.cos(math.radians(30)), 2 * R
CX, CY = W / 2, H / 2
STEP = 2.0
SEED = 27
BLEED = 20                             # 2 mm of terrain past the cut
FRAME = 22                             # the neatline sits 2.2 mm inside the cut
DROP = 28                              # the mountain stands 2.8 mm below the middle, to leave the words their sky
ARCH_R, ARCH_Y = 290.0, 177.0          # the arch the words stand on: its radius, and its top
LETTER = 42.0                          # how tall the letters are: 4.2 mm
CAP_R, CAP_Y = 201.0, 121.0            # the cap behind MLH: a circle this big, reaching down to here
WHT = '#FFFFFF'
TINTS = ['#082B71', '#0A3791', '#0C42AD', '#0E4DC8', '#145AE4', '#1B66FF', '#4A85FF', '#7EA7FF', '#B6CCFF', '#F7F7F7']


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def hex_d(r=R):
    p = hexagon(r)
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in p) + 'Z'


# ── the block letters, 100 units tall ─────────────────────────────────────────────────────
def _rr(x0, y0, x1, y1, tl=0.0, tr=0.0, br=0.0, bl=0.0):
    """A rectangle with a radius of its own at each corner."""
    pts = []
    for cx, cy, r, a in ((x0 + tl, y0 + tl, tl, 180), (x1 - tr, y0 + tr, tr, 270), (x1 - br, y1 - br, br, 0), (x0 + bl, y1 - bl, bl, 90)):
        pts += [(cx + r * math.cos(math.radians(a + t)), cy + r * math.sin(math.radians(a + t))) for t in ((0, 15, 30, 45, 60, 75, 90) if r else (0,))]
    return Polygon(pts)


def _ease(g, r=2.6):
    """Take the point off every corner."""
    return g.buffer(-r, join_style=2).buffer(r, quad_segs=6)


GLYPHS = {
    'I': (28, _ease(box(0, 0, 28, 100))),
    'D': (84, _ease(_rr(0, 0, 84, 100, 0, 22, 22, 0)).difference(_rr(28, 26, 56, 74, 2, 6, 6, 2))),
    'O': (86, _rr(0, 0, 86, 100, 22, 22, 22, 22).difference(_rr(28, 26, 58, 74, 6, 6, 6, 6))),
    'E': (74, _ease(unary_union([box(0, 0, 28, 100), box(0, 0, 74, 26), box(0, 38, 68, 62), box(0, 74, 74, 100)]))),
    'M': (114, _ease(Polygon([(0, 0), (31, 0), (57, 54), (83, 0), (114, 0), (114, 100), (87, 100), (87, 45), (67, 88), (47, 88), (27, 45), (27, 100), (0, 100)]))),
}
TRACK, SPACE = 24, 66


def arch(words):
    """The words standing on the arch, each letter turned to face out from its middle."""
    k, x, spots = LETTER / 100, 0.0, []
    for ch in words:
        if ch == ' ':
            x += SPACE - TRACK
            continue
        w, g = GLYPHS[ch]
        spots.append((x + w / 2, w, g))
        x += w + TRACK
    total = x - TRACK
    mid = ARCH_R + LETTER / 2                              # letters are spaced along the middle of their height
    out = []
    for c, w, g in spots:
        a = (c - total / 2) * k / mid
        g = affinity.translate(g, -w / 2, -100)            # its foot, in the middle, at the origin
        g = affinity.scale(g, k, k, origin=(0, 0))
        g = affinity.rotate(affinity.translate(g, 0, -ARCH_R), a, origin=(0, 0), use_radians=True)
        out.append(affinity.translate(g, CX, ARCH_Y + ARCH_R))
    return unary_union(out)


# ── MLH's own lettering, measured off its badge ───────────────────────────────────────────
def mlh(x, y, w):
    """For the print run, put the file MLH sends its events here instead."""
    m = [_rr(64, 79, 383, 151, 0, 48, 0, 0), box(64, 100, 141, 388), box(188, 100, 259, 388), box(305, 127, 383, 388)]
    parts = [unary_union(m), unary_union([box(427, 79, 510, 388), box(427, 311, 650, 388)]),
             unary_union([box(696, 79, 777, 388), box(881, 79, 963, 388), box(696, 193, 963, 270)])]
    g = unary_union([_ease(p, 7) for p in parts])
    k = w / (963 - 64)
    return affinity.translate(affinity.scale(g, k, k, origin=(64, 79)), x - 64, y - 79)


def cap():
    """The top of the frame, filled in navy down to a curve, with foil along the curve."""
    rf = R - FRAME / math.cos(math.radians(30))
    s, top, cy = math.tan(math.radians(30)), CY - rf, CAP_Y - CAP_R
    a, b, c = 1 + s * s, 2 * s * (top - cy), (top - cy) ** 2 - CAP_R ** 2
    dx = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    y = top + s * dx
    arc = f'{n(CX - dx, 2)} {n(y, 2)}A{n(CAP_R)} {n(CAP_R)} 0 0 0 {n(CX + dx, 2)} {n(y, 2)}'
    return (f'<path d="M{arc}L{n(CX, 2)} {n(top, 2)}Z" fill="{C["navy"]}"/>'
            f'<path d="M{arc}" fill="none" stroke="url(#holo)" stroke-width="2"/>')


# ── the mountain ──────────────────────────────────────────────────────────────────────────
def _field():
    m = 40
    xs = np.arange(-m, W + m + STEP, STEP)
    ys = np.arange(-m, H + m + STEP, STEP)
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(SEED)

    def noise(sig):
        v = gaussian_filter(rng.standard_normal(X.shape), sig / STEP, mode='wrap')
        return v / np.abs(v).max()

    def hill(cx, cy, sx, sy, rot):
        a = math.radians(rot)
        u = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
        v = -(X - cx) * math.sin(a) + (Y - cy) * math.cos(a)
        return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    h = (1.00 * hill(236, 196, 66, 52, -24)          # the summit
         + 0.50 * hill(150, 296, 84, 44, 38)         # the south-west ridge, where the trail climbs
         + 0.34 * hill(338, 300, 46, 70, -8)         # an east shoulder
         + 0.20 * hill(110, 150, 50, 40, 20)         # a north-west spur
         + 0.15 * noise(46) + 0.055 * noise(15))
    k = int(DROP / STEP)                                   # slide it down, and carry the top row up into the gap
    return xs, np.concatenate([ys[:k], ys + DROP]), np.pad(h, ((k, 0), (0, 0)), mode='edge')


def _above(xs, ys, h, level):
    pad = np.pad(h, 1, constant_values=h.min() - 1)
    out = None
    for c in measure.find_contours(pad, level):
        pts = [(xs[0] + (q[1] - 1) * STEP, ys[0] + (q[0] - 1) * STEP) for q in c]
        if len(pts) < 8:
            continue
        p = Polygon(pts).buffer(0)
        if p.area < 40:
            continue
        out = p if out is None else out.symmetric_difference(p)
    return out


def build():
    xs, ys, h = _field()
    lo, hi = float(np.quantile(h[int(DROP / STEP):], 0.30)), float(h.max())
    fr = (0.0, 0.11, 0.22, 0.33, 0.45, 0.57, 0.69, 0.80, 0.905)
    cuts = [lo + (hi - lo) * t for t in fr]
    lines = []
    art = ['<g clip-path="url(#demoed-hex)">',
           f'<rect x="-40" y="-40" width="{n(W + 80)}" height="{n(H + 80)}" fill="{TINTS[0]}"/>']
    for i, lv in enumerate(cuts):
        g = _above(xs, ys, h, lv)
        if g is None:
            continue
        d = smooth_path(g, gap=5, sigma=1.1, tol=0.3)
        art.append(f'<path d="{d}" fill="{TINTS[i + 1]}"/>')
        if i == len(cuts) - 1:                             # the snow cap is bare foil
            art.append(f'<path d="{d}" fill="url(#holo)" fill-opacity=".62"/>')
        nxt = cuts[i + 1] if i + 1 < len(cuts) else hi
        if i < len(cuts) - 1:                              # two form lines inside every tint, bare foil too
            for f in (1 / 3, 2 / 3):
                gg = _above(xs, ys, h, lv + (nxt - lv) * f)
                if gg is not None:
                    lines.append(smooth_path(gg, gap=5, sigma=1.1, tol=0.3))
    art.append(f'<path d="{"".join(lines)}" fill="none" stroke="url(#holo)" stroke-opacity=".5" stroke-width="1.15"/>')
    art.append('</g>')

    # where the summit is
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    sx, sy = float(xs[ix]), float(ys[iy])

    # ── the trail: from the trailhead, past camp, to the summit ───────────────────────────
    trail = [(x, y + DROP) for x, y in ((94, 340), (118, 322), (152, 314), (136, 289), (170, 271), (199, 254), (184, 231), (208, 219))]
    art.append(f'<path d="{smooth_open(trail)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7.4"/>')

    def waypoint(x, y):
        return f'<rect x="{n(x - 6.5)}" y="{n(y - 6.5)}" width="13" height="13" fill="{C["navy"]}" stroke="{WHT}" stroke-width="2.6"/>'

    art.append(waypoint(*trail[0]))
    art.append(waypoint(*trail[4]))

    # the summit: the goat got there first
    cell = 3.0
    art.append(pixel_goat(sx - 7.5 * cell - 2, sy + 10, cell, C['navy']))

    # ── the cap, and the frame ────────────────────────────────────────────────────────────
    art.append(cap())
    art.append(f'<path d="{hex_d(R - FRAME / math.cos(math.radians(30)))}" fill="none" stroke="url(#holo)" stroke-width="2"/>')

    # ── MLH, the words on their arch, and the mark ────────────────────────────────────────
    art.append(f'<path d="{path(mlh(CX - 52, 68, 104), 2)}" fill="{WHT}"/>')
    art.append(f'<path d="{path(arch("I DEMOED"), 2)}" fill="{WHT}"/>')
    lw, ly = 146, 382
    art.append(logo(CX - lw / 2, ly, lw, WHT))

    cut = Polygon(hexagon())
    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='demoed', anchor='demoed', was='summit', no='02', name='I Demoed', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=f'<clipPath id="demoed-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=cut,
        kind='The demo badge', alt='Sticker 02, the demo badge: a blue hexagon contour map of one mountain, with MLH in white in a curved navy cap at the top and I DEMOED in white block letters on an arch under it. A dotted trail climbs past two waypoints to the snowy summit, where a pixel goat stands. At the foot, the CXC logo.',
    )
