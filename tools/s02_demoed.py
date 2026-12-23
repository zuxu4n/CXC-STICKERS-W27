"""02 · I DEMOED: the demo badge, a standard hex.

The hex a hacker gets for showing what they built. A trail map of one mountain, tinted by height the way survey
sheets are, in the CXC blues, with snow at the top. A dotted trail climbs past two waypoints to the summit, where
the goat already stands. Over the map, MLH and, on an arch under it, I DEMOED, both in white. It is cut to the hex
that hackathons hand out (1.73 × 2 in, point up), so it tiles with the rest of a laptop lid.

05 is the same badge with MLH on a header of bare foil instead of on the map: draw() makes both.
"""
import functools
import math
import re

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from skimage import measure

from lib import C, CAP, LOGO_H, LOGO_W, MLH_AR, arc_text, logo, mlh, n, pixel_goat, smooth_open, smooth_path

R = 254.0                              # 2 in point to point
COS30, TAN30 = math.cos(math.radians(30)), math.tan(math.radians(30))
W, H = 2 * R * COS30, 2 * R
CX, CY = W / 2, H / 2
STEP = 2.0
SEED = 27
BLEED = 20                             # 2 mm of terrain past the cut
FRAME = 22                             # the neatline sits 2.2 mm inside the cut
TINTS = ['#082B71', '#0A3791', '#0C42AD', '#0E4DC8', '#145AE4', '#1B66FF', '#4A85FF', '#7EA7FF', '#B6CCFF', '#F7F7F7']
WHT = '#FFFFFF'

# ── the map ───────────────────────────────────────────────────────────────────────────────
MOVE = (-20, 52)                       # the mountain stands this far from where it was first drawn: see _field
# the trail, from the trailhead to just short of the goat. The first point and the fifth are its waypoints
TRAIL = [(70, 358), (96, 342.73), (132, 335.42), (116, 317.49), (150, 305.53), (179, 294.24), (164, 278.97), (181.36, 273.21)]
CELL = 4.0                             # one pixel of the goat
STAND = 14.27                          # its hooves are this far under the highest point of the map

# ── the layout ────────────────────────────────────────────────────────────────────────────
# One unit is what the corners of the logo's box keep from the neatline, 2.07 mm, and everything else keeps whole
# units: MLH is one unit inside the neatline, the lettering one unit under MLH, two units inside the neatline at each
# end, and three units over the tip of the goat's horn.
MARK_W, MARK_Y = 146.0, 374.0          # the logo: how wide, and where its top edge is
UNIT = (H - FRAME / COS30 - MARK_W / 2 * TAN30 - (MARK_Y + MARK_W * LOGO_H / LOGO_W)) * COS30
WORDS = 'I DEMOED'
FACE = {'wdth': 125, 'wght': 900}      # Archivo at its widest and blackest
TRACK = 0.05                           # letterspacing, in em
CAPS = 31.155                          # cap height: 3.1 mm
APEX = 148.282                         # the baseline where it is highest, on the centre line. It is an arc about the
#                                        hexagon's bottom point, so the letters fan out the way its top edges do
MLH_H = 25.474                         # how tall MLH is, printed on the map
RHO = 235.0                            # 05: the radius of the arc that the header ends in

# ── where the map's form lines are left out ───────────────────────────────────────────────
# They stop short of the lettering and the marks, as the lines of a map stop short of the names on it.
HALO = 4.5                             # how far a line stays from a letter
CLOSE = 20.0                           # gaps narrower than twice this, between and inside the letters, hold no line
JOIN = 30.0                            # the same between the lettering and what stands above it: they are one title
LANE = 95.0                            # 05: the header counts as part of the title only this far each side of the centre
GRAZE = 6.0                            # a line that dips into a clearing for less than this is left whole


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def hex_d(r=R):
    p = hexagon(r)
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in p) + 'Z'


@functools.lru_cache(maxsize=None)
def _field(dx=0, dy=0):
    """The heights of the map on a grid → (xs, ys, heights). The mountain was first drawn with nothing over it, higher
    up the hexagon. (dx, dy) moves the whole map, by whole steps of the grid: the hills are placed that much further
    on and the noise is rolled along with them, so it is the same mountain, with room over it for the lettering."""
    m = 40
    xs = np.arange(-m, W + m + STEP, STEP)
    ys = np.arange(-m, H + m + STEP, STEP)
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(SEED)
    ix, iy = round(dx / STEP), round(dy / STEP)
    assert ix * STEP == dx and iy * STEP == dy, 'the map moves by whole steps of its grid'

    def noise(sig):
        v = gaussian_filter(rng.standard_normal(X.shape), sig / STEP, mode='wrap')
        return np.roll(v / np.abs(v).max(), (iy, ix), axis=(0, 1))

    def hill(cx, cy, sx, sy, rot):
        a = math.radians(rot)
        u = (X - cx - dx) * math.cos(a) + (Y - cy - dy) * math.sin(a)
        v = -(X - cx - dx) * math.sin(a) + (Y - cy - dy) * math.cos(a)
        return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    h = (1.00 * hill(236, 196, 66, 52, -24)          # the summit
         + 0.50 * hill(150, 296, 84, 44, 38)         # the south-west ridge, where the trail climbs
         + 0.34 * hill(338, 300, 46, 70, -8)         # an east shoulder
         + 0.20 * hill(110, 150, 50, 40, 20)         # a north-west spur
         + 0.15 * noise(46) + 0.055 * noise(15))
    return xs, ys, h


def _levels():
    """The heights the tints change at. They are read from the map before it is moved: moving it must not redraw it."""
    _, _, h = _field()
    lo, hi = float(np.quantile(h, 0.30)), float(h.max())
    return [lo + (hi - lo) * t for t in (0.0, 0.11, 0.22, 0.33, 0.45, 0.57, 0.69, 0.80, 0.905)]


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


@functools.lru_cache(maxsize=None)
def _map():
    """The mountain → ([(tint, its path data)], the form lines' path data, where the summit is)."""
    xs, ys, h = _field(*MOVE)
    cuts = _levels()
    tints, lines = [], []
    for i, lv in enumerate(cuts):
        g = _above(xs, ys, h, lv)
        if g is None:
            continue
        tints.append((TINTS[i + 1], smooth_path(g, gap=5, sigma=1.1, tol=0.3)))
        if i < len(cuts) - 1:                              # two form lines inside every tint
            for f in (1 / 3, 2 / 3):
                gg = _above(xs, ys, h, lv + (cuts[i + 1] - lv) * f)
                if gg is not None:
                    lines.append(smooth_path(gg, gap=5, sigma=1.1, tol=0.3))
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    return tints, ''.join(lines), (float(xs[ix]), float(ys[iy]))


# ── the form lines, cut where they would run under a label ────────────────────────────────
def _at(c, t):
    """The point of a cubic at t."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = c
    u = 1 - t
    return (u ** 3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
            u ** 3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3)


def _part(c, a, b):
    """The stretch of a cubic from a to b, as a cubic of its own: the same curve, not one like it."""
    def mix(r, s, t):
        w = ((1 - r) * (1 - s) * (1 - t), r * (1 - s) * (1 - t) + (1 - r) * s * (1 - t) + (1 - r) * (1 - s) * t,
             r * s * (1 - t) + r * (1 - s) * t + (1 - r) * s * t, r * s * t)
        return (sum(k * p[0] for k, p in zip(w, c)), sum(k * p[1] for k, p in zip(w, c)))
    return mix(a, a, a), mix(a, a, b), mix(a, b, b), mix(b, b, b)


def _long(c):
    """How long a cubic is, near enough."""
    x, y = _at(c, np.linspace(0, 1, 9))
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def _outside(d, off):
    """Closed curves, as smooth_path writes them (M, cubics, Z), with what lies inside `off` left out. A curve is cut
    at the very point where it crosses the edge of `off`, and what is kept of it is not redrawn. Where a curve dips
    into `off` for less than GRAZE it is left whole. Curves that are not cut come back as they were."""
    shapely.prepare(off)

    def inside(x, y):
        return shapely.contains_xy(off, x, y)

    def turned(pieces):
        """The pieces in the same order, beginning where a kept stretch begins: none is then written in two."""
        i = next(i for i, (_, keep) in enumerate(pieces) if keep and not pieces[i - 1][1])
        return pieces[i:] + pieces[:i]

    out = []
    for sub in d.split('M')[1:]:
        v = [float(t) for t in re.findall(r'-?\d*\.?\d+', sub)]
        pts = list(zip(v[0::2], v[1::2]))
        pieces = []                                        # (a cubic, whether it is kept), in order round the curve
        for i in range(1, len(pts) - 2, 3):
            c = pts[i - 1:i + 3]
            ts = np.linspace(0, 1, max(4, math.ceil(sum(math.dist(p, q) for p, q in zip(c, c[1:])))) + 1)   # every 0.1 mm
            inn = inside(*_at(c, ts))
            at = [0.0]
            for j in np.nonzero(inn[1:] != inn[:-1])[0]:   # it crosses between two looks: find where
                a, b = ts[j], ts[j + 1]
                for _ in range(40):
                    mid = (a + b) / 2
                    a, b = (mid, b) if inside(*_at(c, mid)) == inn[j] else (a, mid)
                at.append((a + b) / 2)
            at.append(1.0)
            for a, b in zip(at, at[1:]):
                pieces.append((c if len(at) == 2 else _part(c, a, b), not inside(*_at(c, (a + b) / 2))))
        if not any(keep for _, keep in pieces):            # all of it is under a label
            continue
        if not all(keep for _, keep in pieces):
            pieces = turned(pieces)
            i = 0
            while i < len(pieces):                         # stretch by stretch: one left out that is a graze is kept
                j = next((j for j in range(i, len(pieces)) if pieces[j][1] != pieces[i][1]), len(pieces))
                if not pieces[i][1] and sum(_long(c) for c, _ in pieces[i:j]) < GRAZE:
                    pieces[i:j] = [(c, True) for c, _ in pieces[i:j]]
                i = j
        if all(keep for _, keep in pieces):
            out.append('M' + sub)
            continue
        was = False
        for c, keep in turned(pieces):
            if keep:
                if not was:
                    out.append(f'M{n(c[0][0], 2)} {n(c[0][1], 2)}')
                out.append('C' + ' '.join(f'{n(x, 2)} {n(y, 2)}' for x, y in c[1:]))
            was = keep
    return ''.join(out)


def _clearing(letters, above, lane):
    """Where no form line runs → shape. The lettering with its counters and the gaps between its letters filled in,
    joined to what stands above it (MLH, or the header MLH is on), and the logo's box, each with HALO round it. With
    `lane`, the two are joined only that far each side of the centre line: a header reaches to the cut at both ends,
    and the map beyond the lettering keeps its lines."""
    word = unary_union([Polygon(q.exterior) for g in letters for q in (g.geoms if hasattr(g, 'geoms') else [g])])
    word = word.buffer(CLOSE).buffer(-CLOSE)
    title = unary_union([word, above]).buffer(JOIN).buffer(-JOIN)
    if lane:
        title = title.intersection(box(CX - lane, 0, CX + lane, H))
    mark = box(CX - MARK_W / 2, MARK_Y, CX + MARK_W / 2, MARK_Y + MARK_W * LOGO_H / LOGO_W)
    return unary_union([unary_union([word, title]).buffer(HALO), mark.buffer(HALO)])


def _header(foot, grow=BLEED):
    """The header: the top corner of the hexagon, out to the edge of the bleed, down to an arc that hangs lowest on
    the centre line, at `foot` → (path data, shape)."""
    top, yc = -grow / COS30, foot - RHO
    a, b, c = 1 + TAN30 ** 2, 2 * TAN30 * (top - yc), (top - yc) ** 2 - RHO ** 2
    x = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)      # where the arc meets the top edges
    y = top + x * TAN30
    d = f'M{n(CX, 2)} {n(top, 2)}L{n(CX + x, 2)} {n(y, 2)}A{n(RHO, 2)} {n(RHO, 2)} 0 0 1 {n(CX - x, 2)} {n(y, 2)}Z'
    return d, Point(CX, yc).buffer(RHO, quad_segs=256).intersection(Polygon(hexagon(R + grow / COS30)))


def draw(sid, mlh_h, header=False):
    """The badge → (artwork, defs). MLH is mlh_h tall. Without `header` it is printed on the map, in white; with it,
    it stands in navy on a header of bare foil that runs to the cut."""
    holo = f'url(#{sid}-holo)'
    tints, lines, (sx, sy) = _map()
    half = mlh_h * MLH_AR / 2
    if header:                         # MLH one unit inside the cut, and the header's foot one unit under MLH
        mlh_top = UNIT / COS30 + half * TAN30
        head_d, above = _header(mlh_top + mlh_h - math.sqrt((RHO - UNIT) ** 2 - half ** 2) + RHO)
    else:                              # MLH one unit inside the neatline
        mlh_top = (FRAME + UNIT) / COS30 + half * TAN30
        above = box(CX - half, mlh_top, CX + half, mlh_top + mlh_h)
    words, letters = arc_text(WORDS, CX, H, H - APEX, CAPS / CAP['wide'], 'wide', FACE, TRACK, WHT)
    off = _clearing(letters, above, LANE if header else None)

    art = [f'<g clip-path="url(#{sid}-hex)">',
           f'<rect x="-40" y="-40" width="{n(W + 80)}" height="{n(H + 80)}" fill="{TINTS[0]}"/>']
    for fill, d in tints:
        art.append(f'<path d="{d}" fill="{fill}"/>')
    art.append(f'<path d="{tints[-1][1]}" fill="{holo}" fill-opacity=".62"/>')          # the snow cap, the last tint, is bare foil
    art.append(f'<path d="{_outside(lines, off)}" fill="none" stroke="{holo}" stroke-opacity=".5" stroke-width="1.15"/>')
    art.append('</g>')

    # the trail: from the trailhead, past camp, to the summit
    art.append(f'<path d="{smooth_open(TRAIL)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7.4"/>')
    for x, y in (TRAIL[0], TRAIL[4]):
        art.append(f'<rect x="{n(x - 6.5)}" y="{n(y - 6.5)}" width="13" height="13" fill="{C["navy"]}" stroke="{WHT}" stroke-width="2.6"/>')

    # the summit: the goat got there first
    art.append(pixel_goat(sx - 7.5 * CELL - 2, sy + STAND, CELL, C['navy']))

    # the neatline, and over it the header
    art.append(f'<path d="{hex_d(R - FRAME / COS30)}" fill="none" stroke="{holo}" stroke-width="2"/>')
    if header:
        art.append(f'<path d="{head_d}" fill="{WHT}"/><path d="{head_d}" fill="{holo}" fill-opacity=".62"/>')

    # the marks and the lettering
    art.append(logo(CX - MARK_W / 2, MARK_Y, MARK_W, WHT))
    art.append(mlh(CX, mlh_top, mlh_h, C['navy'] if header else WHT))
    art.append(words)

    defs = (f'<clipPath id="{sid}-hex"><path d="{hex_d(R + BLEED / COS30)}"/></clipPath>'
            f'<linearGradient id="{sid}-holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return ''.join(art), defs


def build():
    art, defs = draw('demoed', MLH_H)
    return dict(
        id='demoed', anchor='demoed', no='02', name='I Demoed', w=W, h=H, bleed=BLEED, holo=True,
        art=art, defs=defs, cut=hex_d(), cut_shape=Polygon(hexagon()),
        kind='The demo badge', alt='Sticker 02: a blue hexagon contour map of one mountain. At the top, the letters MLH and, on an arch under them, '
                                   'I DEMOED, in white. A dotted trail climbs past two waypoints to the snowy summit, where a pixel goat stands. '
                                   'Under it, the CXC logo.',
    )
