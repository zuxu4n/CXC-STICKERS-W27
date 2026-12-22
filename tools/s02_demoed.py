"""02 · I DEMOED: the demo badge, a standard hex.

The sticker a hacker gets for getting up and showing what they built, laid out the way MLH's
"I Demoed" hexes are, so it sits with the ones already on the laptop: a dark frame, MLH in a cap
with a curved lower edge, I DEMOED on an arch, then the event's own picture and its name.

The picture is CXC's. The demo is the summit: a trail climbs an island of contour lines, tinted
by height in the CXC blues, to a snow cap of bare foil, where the goat stands beside the flag it
has just planted. The name under it is the mark. The letters of the arch are drawn here, not set:
heavy square strokes with the corners taken off, cut from the same cloth as the mark.

It is cut to the hex that data people already collect (1.73 × 2 in, point up). It names no year.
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
BLEED = 20                             # 2 mm of frame past the cut
FRAME = 23                             # the dark frame is 2.3 mm wide
CAP_R, CAP_Y = 201.0, 141.0            # the cap at the top: a circle this big, reaching down to here
ARCH_R, ARCH_Y = 256.0, 221.0          # the arch the words stand on: its radius, and its top
LETTER = 47.0                          # how tall the letters are: 4.7 mm
WHT = '#FFFFFF'
PAPER = '#F7F7F7'
SHORE = ((40, '#EFF4FF'), (25, '#E2EBFF'), (11, '#CFDDFF'))        # shallows round the island, widest first
TINTS = ['#082B71', '#0A3791', '#0E4DC8', '#1B66FF', '#4A85FF', '#7EA7FF', '#B6CCFF', '#F7F7F7']     # shore to snow


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def hex_d(r=R):
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in hexagon(r)) + 'Z'


def window_d(out=0.0):
    """The opening in the frame: a hex with the cap's curve taken out of its top. `out` moves its edge into the frame."""
    p = hexagon(R - (FRAME - out) / math.cos(math.radians(30)))
    r, cy = CAP_R - out, CAP_Y - CAP_R                     # the cap's circle, and where it crosses the hex's top edges
    slope = math.tan(math.radians(30))
    a, b, c = 1 + slope ** 2, 2 * slope * (p[0][1] - cy), (p[0][1] - cy) ** 2 - r ** 2
    dx = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    y = p[0][1] + slope * dx
    pts = [p[1], p[2], p[3], p[4], p[5]]
    return (f'M{n(CX - dx, 2)} {n(y, 2)}A{n(r, 2)} {n(r, 2)} 0 0 0 {n(CX + dx, 2)} {n(y, 2)}'
            + ''.join(f'L{n(q[0], 2)} {n(q[1], 2)}' for q in pts) + 'Z')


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


# ── the island ────────────────────────────────────────────────────────────────────────────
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

    h = (1.00 * hill(228, 300, 50, 31, -6)           # the summit
         + 0.52 * hill(150, 334, 44, 24, 16)         # the west ridge, where the trail climbs
         + 0.44 * hill(300, 326, 42, 27, -20)        # an east shoulder
         + 0.12 * noise(34) + 0.05 * noise(13))
    return xs, ys, h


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
    lo, hi = 0.21, float(h.max())
    fr = (0.0, 0.10, 0.21, 0.33, 0.45, 0.57, 0.69, 0.80)
    cuts = [lo + (hi - lo) * t for t in fr]
    navy, blue = C['navy'], C['blue']

    def land(level):                                       # the island only: no stray ground out at the edges
        g = _above(xs, ys, h, level)
        return max(getattr(g, 'geoms', [g]), key=lambda q: q.area)

    art = ['<g clip-path="url(#demoed-hex)">',
           f'<rect x="-40" y="-40" width="{n(W + 80)}" height="{n(H + 80)}" fill="{PAPER}"/>']
    coast = Polygon(land(cuts[0]).exterior)
    for out, tint in SHORE:
        art.append(f'<path d="{smooth_path(coast.buffer(out), gap=6, sigma=2.4, tol=0.06)}" fill="{tint}"/>')
    lines = []
    for i, lv in enumerate(cuts):
        d = smooth_path(land(lv), gap=4, sigma=1.8, tol=0.05)
        art.append(f'<path d="{d}" fill="{TINTS[i]}"/>')
        if i == len(cuts) - 1:                             # the snow cap is bare foil
            art.append(f'<path d="{d}" fill="url(#holo)" fill-opacity=".62"/>')
        else:                                              # and so is a form line inside each tint
            lines.append(smooth_path(land((lv + cuts[i + 1]) / 2), gap=4, sigma=1.8, tol=0.05))
    art.append(f'<path d="{"".join(lines)}" fill="none" stroke="url(#holo)" stroke-opacity=".6" stroke-width="1.1"/>')

    # ── the summit, the trail up to it, and the goat with its flag ────────────────────────
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    sx, sy = float(xs[ix]), float(ys[iy])
    trail = [(112, 346), (136, 352), (158, 340), (150, 325), (172, 318), (196, 322), (200, 309)]
    art.append(f'<path d="{smooth_open(trail)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7"/>')
    for x, y in (trail[0], trail[4]):
        art.append(f'<rect x="{n(x - 6)}" y="{n(y - 6)}" width="12" height="12" fill="{navy}" stroke="{WHT}" stroke-width="2.6"/>')
    cell = 3.4
    gx, ground = sx - 7.5 * cell + 3, sy + 11
    px, top = gx - 9, ground - 58
    art.append(f'<path d="M{n(px)} {n(ground + 1)}V{n(top)}" stroke="{navy}" stroke-width="3.2" stroke-linecap="round"/>'
               f'<path d="M{n(px)} {n(top + 1)}L{n(px - 30)} {n(top + 10.5)}L{n(px)} {n(top + 20)}Z" fill="{WHT}" '
               f'stroke="{navy}" stroke-width="2.4" stroke-linejoin="round"/>')
    art.append(pixel_goat(gx, ground, cell, navy))

    # ── the frame and its cap, with a line of foil let into it all the way round ──────────
    art.append(f'<path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}{window_d()}" fill="{navy}" fill-rule="evenodd"/>'
               f'<path d="{window_d(6)}" fill="none" stroke="url(#holo)" stroke-width="2" stroke-linejoin="round"/>')
    art.append('</g>')

    # ── MLH, the words, and the name of the event ─────────────────────────────────────────
    art.append(f'<path d="{path(mlh(CX - 66, 65, 132), 2)}" fill="{WHT}"/>')
    art.append(f'<path d="{path(arch("I DEMOED"), 2)}" fill="{navy}"/>')
    lw, ly = 136, 394
    art.append(logo(CX - lw / 2, ly, lw, blue))

    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='demoed', anchor='demoed', was='summit', no='02', name='I Demoed', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=f'<clipPath id="demoed-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=Polygon(hexagon()),
        kind='The demo badge', alt='Sticker 02, the demo badge, laid out like the MLH I Demoed hexagon: a navy frame with MLH in white in a curved cap at the top, then I DEMOED in navy block letters on an arch. Under the arch, a dotted trail climbs a blue contour-line island to its snowy summit, where a pixel goat stands beside a white flag. At the foot, the CXC logo in blue.',
    )
