"""03 · I DEMOED: the badge, a standard hex.

The one you get for getting up there. A stage in the dark, and a spotlight hung from the top point with its
barn doors open. Its beam is a halftone printed straight onto the holographic film: the screen opens up into bare
film where the light is strong, so the beam and the pool it makes on the boards are the film itself, and they
catch real light. On the stage stand the words, cut from the same block as the logo: heavy rounded slabs with
thin slots, the way the C is made. Their tops catch the light only where the beam falls on them. The goat is
centre stage on the m, at a microphone. The logo is on the front of the stage, and the house watches in
silhouette: headphones, a bun, curls, a toque against February in Waterloo, and two phones up, filming.

It is cut to the hex that data people already collect (1.73 × 2 in, point up), so it tiles with the rest of a
laptop lid. The words are drawn, not set: no font is needed to print them.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from skimage import measure

from lib import C, GOAT_PX, logo, n, path, pixel_goat, rrect, sweep

R = 254.0                              # 2 in point to point
W, H = 2 * R * math.cos(math.radians(30)), 2 * R
CX, CY = W / 2, H / 2
BLEED = 20                             # 2 mm of artwork past the cut
WHT, BLUE = '#FFFFFF', C['blue']
WALLC, BOARDS, SIDE, HOUSE = C['navy'], '#0A3791', '#0E4DC8', '#05173F'

# ── the stage, top to bottom ──────────────────────────────────────────────────────────────
LENS = (CX, 70.0)                      # the spotlight's lens: the beam starts here
BACKLINE = 258.0                       # where the boards meet the back wall
BASE = 290.0                           # where the letters stand
POOL = (CX, BASE + 4, 182.0, 24.0)     # the pool of light on the boards: centre and radii
FLOOR = 316.0                          # the lip of the stage
LIP = 440.0                            # the foot of the stage front
WORD_W = 384.0                         # the words, from the i to the last d: 1.6 mm inside the 2 mm margin
TOP = 6.0                              # the tops of the letters, as the house sees them
KEY = 2.6                              # the wall's ink kept round the letters and the goat, so no dot touches them
PITCH = 6.5                            # the halftone screen: 0.65 mm, at 45°
DOT_MIN = 1.0                          # no dot of bare film smaller than 0.2 mm across: ink would close it


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def hex_d(r=R):
    p = hexagon(r)
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in p) + 'Z'


# ── the lettering, cut from the same block as the logo ────────────────────────────────────
# In the logo's own units: its letters are 163 tall, every outer corner is rounded at 10, the C's wall is 36 and its
# slot 27, a slot's inner corners are rounded at 8 and its mouth at 4. Lowercase here is the same block at the same
# height, with the slots moved: one through the middle of the o and the d, two in the e (the upper one closed, the
# lower one open to the right), two up from the foot of the m. An ascender rises a little over half the x-height.
XH, WALL, SLOT = 163.0, 36.0, 27.0
ASC, STEM = 96.0, 50.0                 # the d's ascender: how far it rises, and how wide its stem is
NARROW, WIDE, I_W = 140.0, 220.0, 56.0
TRACK, SPACE = 20.0, 50.0              # the logo's gap between letters, and the space after the i


def _finish(g):
    """Round a letter's corners the way the logo's are: the inner ends of its slots at 8, their mouths at 4."""
    g = g.buffer(8, join_style='round', quad_segs=16).buffer(-8, join_style='round', quad_segs=16)
    return g.buffer(-4, join_style='round', quad_segs=16).buffer(4, join_style='round', quad_segs=16)


def _block(x0, y0, x1, y1):
    return rrect(x0, y0, x1 - x0, y1 - y0, 10)


def glyph(ch):
    """One letter as a shape, its x-height from y = 0 down to y = XH, and how wide it is."""
    mid = box(WALL, (XH - SLOT) / 2, NARROW - WALL, (XH + SLOT) / 2)
    if ch == 'i':
        return unary_union([_block(0, 0, I_W, XH), _block(0, -SLOT - I_W, I_W, -SLOT)]), I_W
    if ch == 'o':
        return _finish(_block(0, 0, NARROW, XH).difference(mid)), NARROW
    if ch == 'd':
        g = unary_union([_block(0, 0, NARROW, XH), _block(NARROW - STEM, -ASC, NARROW, XH)])
        return _finish(g.difference(box(WALL, (XH - SLOT) / 2, NARROW - STEM, (XH + SLOT) / 2))), NARROW
    if ch == 'e':
        t = (XH - 2 * SLOT) / 3
        g = _block(0, 0, NARROW, XH).difference(box(WALL, t, NARROW - WALL, t + SLOT))
        return _finish(g.difference(box(WALL, 2 * t + SLOT, NARROW + 10, 2 * t + 2 * SLOT))), NARROW
    if ch == 'm':
        leg, g = (WIDE - 2 * SLOT) / 3, _block(0, 0, WIDE, XH)
        for k in (1, 2):
            x = k * leg + (k - 1) * SLOT
            g = g.difference(box(x, 50, x + SLOT, XH + 10))
        return _finish(g), WIDE
    raise KeyError(ch)


def word(s):
    """A word in these letters: its shape, its width, and where each letter starts and ends."""
    parts, at, x = [], [], 0.0
    for ch in s:
        if ch == ' ':
            x += SPACE
            continue
        g, w = glyph(ch)
        parts.append(affinity.translate(g, x, 0))
        at.append((ch, x, x + w))
        x += w + TRACK
    return unary_union(parts), x - TRACK, at


# ── the light ─────────────────────────────────────────────────────────────────────────────
def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def light(x, y):
    """How lit the stage is at (x, y), from 0 to 1: the beam, brightest at the lens and thinning as it spreads, and
    the pool where it lands. Works on single points and on whole grids."""
    ax, ay = LENS
    px, py, rx, ry = POOL
    t = np.clip((y - ay) / (py - ay), 0, 1)
    u = np.abs(x - ax) / (7 + (rx * 0.74 - 7) * t)
    beam = _smooth(1.0, 0.62, u) * (0.10 + 0.95 * (1 - t) ** 1.6) * (y < py) * (y > ay)
    pool = _smooth(1.0, 0.5, np.sqrt(((x - px) / rx) ** 2 + ((y - py) / ry) ** 2))
    return np.clip(np.maximum(beam, pool), 0, 1)


def _coverage():
    """How much of its cell a dot of each radius covers. Past half the pitch a dot runs over its cell's sides, so
    the area of a circle is no longer the answer."""
    rs = np.linspace(0, 1 / math.sqrt(2), 400)
    g = np.linspace(-0.5, 0.5, 401)
    d = np.hypot(*np.meshgrid(g, g))
    return rs, np.array([(d <= r).mean() for r in rs])


_RS, _COV = _coverage()


def halftone(fn):
    """A light map as one screen of round dots at 45°, each as large as its cell is lit. Past half lit, neighbours
    run together, and what is left of the ink between them is the dark dot of the screen."""
    s, dots = math.sqrt(0.5), []
    for i in range(-90, 90):
        for j in range(-90, 90):
            x, y = CX + (i - j) * PITCH * s, CY + (i + j) * PITCH * s
            if -30 < x < W + 30 and -30 < y < H + 30:
                r = PITCH * float(np.interp(fn(x, y), _COV, _RS))
                if r >= DOT_MIN:
                    dots.append((x, y, r))
    return dots


def dots_d(ds):
    """Round dots as path data. Every one turns the same way, so where they overlap they fill as one."""
    return ''.join(f'M{n(x - r, 2)} {n(y, 2)}a{n(r, 2)} {n(r, 2)} 0 1 0 {n(2 * r, 2)} 0a{n(r, 2)} {n(r, 2)} 0 1 0 {n(-2 * r, 2)} 0'
                   for x, y, r in ds)


def lit_area(level, y0, y1):
    """Where the light is over `level`, between two heights, as a shape."""
    xs, ys = np.arange(-10, W + 10, 1.0), np.arange(y0, y1, 1.0)
    X, Y = np.meshgrid(xs, ys)
    out = None
    for c in measure.find_contours(np.pad(light(X, Y), 1), level):
        pts = [(xs[0] + q[1] - 1, ys[0] + q[0] - 1) for q in c]
        if len(pts) > 8:
            p = Polygon(pts).buffer(0)
            out = p if out is None else out.symmetric_difference(p)
    return out


def lamp():
    """The spotlight, hung from the top point in its yoke, its barn doors open: (its body, its vents, its lens)."""
    ax, ay = LENS
    can = Polygon([(ax - 11, ay - 30), (ax + 11, ay - 30), (ax + 13, ay - 4), (ax - 13, ay - 4)])
    doors = [Polygon([(ax + s * 13, ay - 4), (ax + s * 24, ay + 6), (ax + s * 21, ay + 8), (ax + s * 11, ay - 1)]) for s in (-1, 1)]
    yoke = LineString([(ax - 15, ay - 12), (ax - 15, ay - 36), (ax + 15, ay - 36), (ax + 15, ay - 12)]).buffer(1.6, join_style='round')
    rod = box(ax - 2, -30, ax + 2, ay - 36)
    vents = ''.join(f'M{n(ax - w)} {n(ay - h)}H{n(ax + w)}' for w, h in ((9, 24), (10, 18), (11, 12)))
    return unary_union([can, rod, yoke] + doors), vents, (ax, ay - 3, 12, 3)


# ── the house ─────────────────────────────────────────────────────────────────────────────
def person(x, y, r, look='plain', arm=None):
    """Someone in the house, from behind, the centre of their head at (x, y): their silhouette, and the screen of
    the phone they hold up, if they hold one. `arm` is (which side, how high the hand is, how the phone leans)."""
    head = Point(x, y).buffer(r, quad_segs=24)
    parts = [head, rrect(x - r * 2.1, y + r * 1.05, r * 4.2, r * 6, r * 1.6), box(x - r * 0.45, y, x + r * 0.45, y + r * 1.4)]
    gap = None
    if look == 'toque':                  # a taller crown, a cuff, and a pompom with some fuzz to it
        crown = affinity.scale(head, 1.0, 1.3, origin=(x, y + r * 0.1))
        px, py, pr = x, y - r * 1.62, r * 0.34
        parts += [crown.intersection(box(x - 2 * r, y - 3 * r, x + 2 * r, y)), rrect(x - r * 1.1, y - r * 0.5, r * 2.2, r * 0.52, r * 0.2),
                  Point(px, py).buffer(pr, quad_segs=16)]
        parts += [Point(px + pr * math.cos(a), py + pr * math.sin(a)).buffer(pr * 0.36, quad_segs=8) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
    elif look == 'phones':               # headphones: the band stands off the head
        top = box(x - 2 * r, y - 2 * r, x + 2 * r, y - r * 0.1)
        ring = Point(x, y).buffer(r * 1.34, quad_segs=24).difference(Point(x, y).buffer(r * 1.13, quad_segs=24))
        parts.append(ring.intersection(top))
        parts += [rrect(x + s * r * 1.02 - r * 0.32, y - r * 0.38, r * 0.64, r * 0.98, r * 0.28) for s in (-1, 1)]
        gap = Point(x, y).buffer(r * 1.13, quad_segs=24).difference(head).intersection(top)
    elif look == 'bun':
        parts.append(Point(x + r * 0.1, y - r * 1.05).buffer(r * 0.48, quad_segs=16))
    elif look == 'curls':                # the outline is all curls, except where the neck is
        for i in range(11):
            a = 2 * math.pi * i / 11 + 0.3
            if math.sin(a) < 0.55:
                parts.append(Point(x + r * math.cos(a), y - r * 0.08 + r * math.sin(a)).buffer(r * 0.36, quad_segs=12))
        parts.append(Point(x, y - r * 0.08).buffer(r * 1.04, quad_segs=24))
    screen = None
    if arm:
        side, lift, tilt = arm
        hx, hy = x + side * r * 1.9, y - lift
        parts.append(LineString([(x + side * r * 1.5, y + r * 1.6), (hx, hy)]).buffer(r * 0.42, cap_style='round'))
        parts.append(affinity.rotate(rrect(hx - r * 0.62, hy - r * 2.2, r * 1.24, r * 2.1, r * 0.22), tilt, origin=(hx, hy)))
        screen = affinity.rotate(rrect(hx - r * 0.47, hy - r * 2.05, r * 0.94, r * 1.62, r * 0.12), tilt, origin=(hx, hy))
    g = unary_union(parts)
    return (g.difference(gap) if gap is not None else g), screen


HOUSE_ROW = [(30, 434, 17, 'plain', None), (100, 420, 17.5, 'toque', (-1, 22, -10)), (162, 412, 18, 'phones', None),
             (226, 418, 17.5, 'bun', None), (292, 410, 18, 'curls', None), (350, 422, 17.5, 'plain', (1, 22, 10)),
             (424, 436, 17, 'plain', None)]

# a stage microphone on its stand, in the pixel goat's own cells (col, row, run), its foot on the goat's ground line
MIC_PX = [(1, 3, 2), (0, 4, 3), (1, 5, 2), (1, 6, 1)] + [(1, r, 1) for r in range(7, 12)] + [(0, 12, 3)]


def cells(px, x, y, cell, rows=13):
    """Pixel cells as shapes, standing on the line y, the way lib.pixel_goat draws them."""
    return [box(x + c * cell, y - (rows - r) * cell, x + (c + k) * cell, y - (rows - r - 1) * cell) for c, r, k in px]


def build():
    art = [f'<rect x="-40" y="-40" width="{n(W + 80)}" height="{n(H + 80)}" fill="{WALLC}"/>',
           f'<path d="{path(box(-40, BACKLINE, W + 40, FLOOR))}" fill="{BOARDS}"/>']

    # ── the spotlight and its beam, and the pool on the boards: the beam is bare film ─────
    body, vents, (lx, ly, lrx, lry) = lamp()
    art.append(f'<path d="{dots_d(halftone(light))}" fill="url(#holo)"/>')
    art.append(f'<path d="{path(body)}" fill="{HOUSE}"/>')
    art.append(f'<path d="{vents}" stroke="{SIDE}" stroke-width="1.6"/>')
    art.append(f'<ellipse cx="{n(lx)}" cy="{n(ly)}" rx="{n(lrx)}" ry="{n(lry)}" fill="url(#holo)"/>')

    # ── the stage front, its lip, and the logo on it ──────────────────────────────────────
    art.append(f'<path d="{path(box(-40, FLOOR, W + 40, LIP))}" fill="{BLUE}"/>')
    art.append(f'<path d="M-40 {n(FLOOR + 1.2)}H{n(W + 40)}" stroke="{WHT}" stroke-width="2.4"/>')
    lw = 132
    art.append(logo(CX - lw / 2, FLOOR + 16, lw, WHT))

    # ── the words, standing on the stage ──────────────────────────────────────────────────
    g, ww, at = word('i demoed')
    k = WORD_W / ww
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, _, x1, y1 = g.bounds
    dx = CX - (x0 + x1) / 2
    g = affinity.translate(g, dx, BASE - y1)
    solid = unary_union([Polygon(p.exterior) for p in g.geoms])
    tops = sweep(solid, 0, -TOP).difference(solid)

    # the goat, centre stage on the m, at the microphone, its feet on the m's top
    cell = 3.0
    gx, gy = CX - 9.5 * cell, BASE - XH * k - TOP
    m0, m1 = next((dx + a * k, dx + b * k) for ch, a, b in at if ch == 'm')
    assert m0 < gx and gx + 19 * cell < m1 + 0.5, 'the goat and the microphone both stand on the m'
    figs = unary_union(cells(GOAT_PX, gx, gy, cell) + cells(MIC_PX, gx + 16 * cell, gy, cell))

    art.append(f'<path d="{path(unary_union([solid, tops, figs]).buffer(KEY, join_style="round", quad_segs=8))}" fill="{WALLC}"/>')
    lit = lit_area(0.12, BASE - 150, BASE + 2)                     # the tops catch the light only under the beam
    art.append(f'<path d="{path(tops.difference(lit))}" fill="{SIDE}"/>')
    art.append(f'<path d="{path(tops.intersection(lit))}" fill="url(#holo)"/>')
    art.append(f'<path d="{path(g)}" fill="{WHT}"/>')
    art.append(pixel_goat(gx, gy, cell, WHT))
    art.append(f'<path d="{path(unary_union(cells(MIC_PX, gx + 16 * cell, gy, cell)))}" fill="{WHT}"/>')

    # ── the house, two of them filming ────────────────────────────────────────────────────
    crowd, screens = [], []
    for x, y, r, look, arm in HOUSE_ROW:
        body, screen = person(x, y, r, look, arm)
        crowd.append(body)
        if screen is not None:
            screens.append(screen)
    art.append(f'<path d="{path(unary_union(crowd))}" fill="{HOUSE}"/>')
    for s in screens:                    # each screen is bare film, with the camera's record button on it
        c, (_, sy0, _, sy1) = s.centroid, s.bounds
        art.append(f'<path d="{path(s)}" fill="url(#holo)"/>'
                   f'<circle cx="{n(c.x)}" cy="{n(c.y + (sy1 - sy0) * 0.3)}" r="2.6" fill="none" stroke="{WHT}" stroke-width="1.2"/>')

    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='demoed', anchor='demoed', no='03', name='I Demoed', w=W, h=H, bleed=BLEED, holo=True,
        art=f'<g clip-path="url(#demoed-hex)">{"".join(art)}</g>',
        defs=f'<clipPath id="demoed-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=Polygon(hexagon()),
        kind='The badge',
        alt='Sticker 03: the words i demoed in heavy white letters cut like the CXC logo, standing on a dark stage in a '
            'holographic spotlight. The pixel goat stands on the m at a microphone, the CXC logo is on the front of the '
            'stage, and the crowd watches in silhouette, two of them filming on their phones.',
    )
