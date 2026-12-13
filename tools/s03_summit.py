"""03 · SUMMIT: the badge, a standard hex.

Set out like MLH's I DEMOED badge: a dark band round the whole hex that drops at its head into a
bowl, with MLH in it, and I DEMOED arched large below. Inside the band, a trail map with no names on it:
one mountain, tinted by height the way survey sheets are, in the CXC blues, with snow at the top.
A dotted trail climbs past two waypoints to the summit, where the goat already stands, and the
mark sits at the foot. The words are the only other lettering, because the sticker is only 44 mm
across. It is cut to the hex that data people already collect (1.73 × 2 in, point up), so it
tiles with the rest of a laptop lid.
"""
import math

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point, Polygon
from skimage import measure

import lib
from lib import C, CAP, logo, n, path, pixel_goat, smooth_open, smooth_path, text

R = 254.0                              # 2 in point to point
W, H = 2 * R * math.cos(math.radians(30)), 2 * R
CX, CY = W / 2, H / 2
STEP = 2.0
SEED = 27
BLEED = 20                             # 2 mm of terrain past the cut
FRAME = 22                             # the neatline sits 2.2 mm inside the cut
# The cap and the words, measured off MLH's I DEMOED badge and scaled to this hex. A dark band runs round the whole
# hex, as wide as the frame; at the head it drops into a bowl, a circle that leaves the band on each side where the
# band's inner edge is 0.39 of the way down to its corner and sags to 0.28 of the hex's height, and MLH sits in it.
# I DEMOED runs on a wider arch below, its middle at 0.395 of the height, nearly the width of the inner hex.
BOWL_C, BOWL_R = (W / 2, -60.0), 200.8
MLH_SIZE, MLH_BASE = 57, 108.0
WORDS_C, WORDS_R, WORDS_SIZE, WORDS_LS = (W / 2, 497.0), 296.6, 61, 0.12   # WORDS_R: to the middle of the capitals
CAP_INK = '#061B4C'                    # the band and the cap: a blue deeper than the lowest ground
TINTS = ['#082B71', '#0A3791', '#0C42AD', '#0E4DC8', '#145AE4', '#1B66FF', '#4A85FF', '#7EA7FF', '#B6CCFF', '#F7F7F7']


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def _at(x, y):
    """Where a point of the first survey now lies: the mountain moved down and drawn in, under the cap and the words."""
    return CX + (x - 236) * 0.95 - 4, 292 + (y - 196) * 0.62


def hex_d(r=R):
    p = hexagon(r)
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in p) + 'Z'


def arch_text(s, c, r, size, wght, ls):
    """A line of type on an arch over the centre c, reading left to right with the letters standing on it."""
    f, glyphs, w, upm = lib._shape(s, 'grot', wght, ls, None)
    k = size / upm
    a0 = -math.pi / 2 - (w * k) / 2 / r
    out = []
    for gid, gx, _ in glyphs:
        pen = SVGPathPen(None, ntos=lambda v: str(int(round(v))))
        f.draw_glyph_with_pen(gid, pen)
        d = pen.getCommands()
        if not d:
            continue
        a = a0 + gx * k / r
        px, py = c[0] + r * math.cos(a), c[1] + r * math.sin(a)
        out.append(f'<path transform="translate({n(px, 2)} {n(py, 2)}) rotate({math.degrees(a) + 90:.3f}) scale({k:.5f} {-k:.5f})" d="{d}"/>')
    return ''.join(out)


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

    h = (1.00 * hill(*_at(236, 196), 56, 40, -24)     # the summit
         + 0.50 * hill(*_at(150, 296), 72, 32, 38)    # the south-west ridge, where the trail climbs
         + 0.34 * hill(*_at(338, 300), 40, 50, -8)    # an east shoulder
         + 0.20 * hill(*_at(110, 150), 42, 30, 20)    # a north-west spur
         + 0.15 * noise(46) + 0.055 * noise(15))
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
    lo, hi = float(np.quantile(h, 0.30)), float(h.max())
    fr = (0.0, 0.11, 0.22, 0.33, 0.45, 0.57, 0.69, 0.80, 0.905)
    cuts = [lo + (hi - lo) * t for t in fr]
    lines = []
    art = ['<g clip-path="url(#summit-hex)">',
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
    WHT = '#FFFFFF'

    # ── the trail: from the trailhead, past camp, to the summit ───────────────────────────
    trail = [_at(x, y) for x, y in ((90, 350), (116, 327), (152, 316), (136, 289), (170, 271), (199, 254), (184, 231), (208, 219))]
    art.append(f'<path d="{smooth_open(trail)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7.4"/>')

    def waypoint(x, y):
        return f'<rect x="{n(x - 6.5)}" y="{n(y - 6.5)}" width="13" height="13" fill="{C["navy"]}" stroke="{WHT}" stroke-width="2.6"/>'

    art.append(waypoint(*trail[0]))
    art.append(waypoint(*trail[4]))

    # the summit: the goat got there first
    cell = 3.0
    art.append(pixel_goat(sx - 7.5 * cell - 2, sy + 10, cell, C['navy']))

    # ── the band and the bowl, as MLH's badge has them: one dark shape round the map ──────
    inner = Polygon(hexagon(R - FRAME / math.cos(math.radians(30))))
    field = inner.difference(Point(*BOWL_C).buffer(BOWL_R, quad_segs=96))
    field = max(getattr(field, 'geoms', [field]), key=lambda g: g.area)
    outer = Polygon(hexagon(R + BLEED / math.cos(math.radians(30))))
    art.append(f'<path d="{path(outer.difference(field), 2)}" fill="{CAP_INK}" fill-rule="evenodd"/>')
    art.append(f'<path d="{path(field, 2)}" fill="none" stroke="url(#holo)" stroke-width="2" stroke-linejoin="miter"/>')
    art.append(text('MLH', CX, MLH_BASE, MLH_SIZE, 'grot', 900, 0.06, 'middle', fill=WHT))

    # ── I DEMOED, on its arch, white with a keyline of the low ground round it ────────────
    words = arch_text('I DEMOED', WORDS_C, WORDS_R - WORDS_SIZE * CAP['grot'] / 2, WORDS_SIZE, 900, WORDS_LS)
    art.append(f'<g fill="{WHT}" stroke="{TINTS[0]}" stroke-width="7" stroke-linejoin="round" paint-order="stroke">{words}</g>')

    # ── the mark, at the foot ─────────────────────────────────────────────────────────────
    lw, ly = 146, 374
    art.append(logo(CX - lw / 2, ly, lw, WHT))

    cut = Polygon(hexagon())
    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='summit', anchor='summit', no='03', name='Summit', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=f'<clipPath id="summit-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=cut,
        kind='The badge', alt='Sticker 03: a blue hexagon badge. A dark band runs round its edge and drops at the top into a bowl that holds the letters MLH; below it the words I DEMOED arch over a contour map of one mountain. A dotted trail climbs past two waypoints to the snowy summit, where a pixel goat stands. At the foot, the CXC logo.',
    )
