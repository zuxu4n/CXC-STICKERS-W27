"""07 · OVERFIT: the band logo, bare foil on black.

A model that knows its training set by heart, drawn the way extreme metal draws a name. The stems
stand at the same distances either side of the R, so the crown and the roots can mirror exactly
although the letters do not. How long each thorn is comes from the textbook picture of overfitting:
a polynomial put through fifteen samples of a bell curve is flawless at every sample and swings
between them, wider and wider toward the ends. Black ink on holographic vinyl: the logo is the foil.
"""
import math

import numpy as np
import shapely
from scipy.spatial import Voronoi
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from lib import fit_path, text_shape

W, H = 840.0, 520.0                 # 84 × 52 mm artboard; the cut is found from the logo
BLEED = 20
BLACK = '#0A0A0C'
# the foil as a screen shows it: silver first, with the spectrum only as a sheen passing over it
HOLO = (('0', '#F5F7FA'), ('.09', '#BCC6D4'), ('.18', '#C4E6FB'), ('.27', '#F7F8FB'), ('.36', '#CFC6F4'), ('.46', '#F3CFE2'),
        ('.55', '#F8F7F3'), ('.64', '#F3E6C4'), ('.73', '#CDEFE0'), ('.82', '#F5F7FA'), ('.91', '#B4BFCE'), ('1', '#F5F7FA'))

STEM, BAR = 23.0, 14.5              # the two weights of the letters, where they are heaviest
WAIST = 0.9                         # a stem at mid height, as a share of its width at the ends
P1, P2, P3, P4 = 84.0, 168.0, 222.0, 296.0     # where the stems stand, either side of the R
PT = (P3 + P4) / 2                  # the stem of the T, and the keel of the O
KEEL = 28.0                         # how far the foot of the O drops to its point
H0, H1 = 58.0, 94.0                 # half the height of the letters: at the R, and at the ends
DA, DB = 19.0, 17.0                 # the diamond at the end of a stem: half its width, half its height
DEGREE = 14                         # of the polynomial that sets the thorns
SHORT, GROW = 34.0, 41.0            # the shortest thorn, and what ten times the error adds to it
LIGHT = (0.5, 0.866)                # the way the light travels: from the upper left
MARGIN, HOLLOW = 33.0, 1600.0       # black around the logo, and the radius of the hollows in the cut


# ── the lettering ─────────────────────────────────────────────────────────────────────────
def _hh(x):
    """Half the height of the letters at x: the word swells toward both ends."""
    return H0 + (H1 - H0) * (abs(x) / P4) ** 1.5


def _k(x):
    """How heavy the strokes are at x: they swell with the letters."""
    return 0.9 + 0.2 * (abs(x) / P4) ** 1.5


def _diamond(x, y, size=1.0):
    a, b = DA * _k(x) * size, DB * _k(x) * size
    return Polygon([(x - a, y), (x, y - b), (x + a, y), (x, y + b)])


def _stem(x, top=None, bot=None):
    """An upright from the cap line to the base line, drawn in a little at the waist, with a diamond at
    each end that is not given."""
    h, w = _hh(x), STEM * _k(x)
    ys = np.linspace(-h if top is None else top, h if bot is None else bot, 15)
    hw = w / 2 * (WAIST + (1 - WAIST) * (ys / h) ** 2)
    g = [Polygon([(x - a, y) for a, y in zip(hw, ys)] + [(x + a, y) for a, y in zip(hw[::-1], ys[::-1])])]
    if top is None:
        g.append(_diamond(x, -h))
    if bot is None:
        g.append(_diamond(x, h))
    return unary_union(g)


def _bar(x0, x1, side):
    """A bar along the cap line (side -1) or the base line (side 1)."""
    (y0, t0), (y1, t1) = ((side * _hh(x), BAR * _k(x) / 2) for x in (x0, x1))
    return Polygon([(x0, y0 - t0), (x1, y1 - t1), (x1, y1 + t1), (x0, y0 + t0)])


def _blade(p, ang, ln, w, bend=0.0, body=0.45, sink=0.0, steps=26):
    """A thorn rooted at p. ang is its heading in degrees clockwise from straight up, ln its length, w its
    width at the root; bend bows it (a share of its length, + to the right of its heading). It flares where
    it leaves the stroke, the way a forged spike does, then runs out long and thin.
    Returns the shape and its centre line as (x, y, tx, ty)."""
    a = math.radians(ang)
    dx, dy = math.sin(a), -math.cos(a)
    x0, y0 = p
    x2, y2 = x0 + dx * ln, y0 + dy * ln
    x1, y1 = (x0 + x2) / 2 - dy * bend * ln, (y0 + y2) / 2 + dx * bend * ln
    left, right, mid = [], [], []
    for i in range(steps + 1):
        t = (i / steps) ** 1.2                                # more points where it flares
        u = 1 - t
        px, py = u * u * x0 + 2 * u * t * x1 + t * t * x2, u * u * y0 + 2 * u * t * y1 + t * t * y2
        gx, gy = 2 * u * (x1 - x0) + 2 * t * (x2 - x1), 2 * u * (y1 - y0) + 2 * t * (y2 - y1)
        gl = math.hypot(gx, gy)
        tx, ty = gx / gl, gy / gl
        hw = w / 2 * (body * u + (1 - body) * u ** 3)
        mid.append((px, py, tx, ty))
        left.append((px + ty * hw, py - tx * hw))
        right.append((px - ty * hw, py + tx * hw))
    if sink:                                                  # the root goes on back into the ink
        tx, ty = mid[0][2:]
        left.insert(0, (left[0][0] - tx * sink, left[0][1] - ty * sink))
        right.insert(0, (right[0][0] - tx * sink, right[0][1] - ty * sink))
    return Polygon(left + right[-2::-1]).buffer(0), mid


def _arm(x, side, ln, w):
    """The arm of an E or an F: a thorn laid on its side, pointing right from the stem at x. It follows the
    cap line (side -1) or the base line (side 1), or lies level at mid height (side 0)."""
    lean = math.degrees(math.atan2(_hh(x + ln) - _hh(x), ln))
    return _blade((x + (0 if side else 6), side * _hh(x)), 90 + side * lean, ln + (3 if side else 0), w * _k(x), body=0.5)[0]


def _letters():
    """OVERFIT, drawn rather than set. The stem of the R is the axis; the other stems stand at the same
    four distances on either side of it, so that whatever grows from them can be the same on both."""
    hr, h2, ht = _hh(0), _hh(P2), _hh(PT)
    flag, tick = 2 * DB * 0.92, 19.0                           # arms at the cap and base lines, and at mid height
    # the O is a shield: its foot is one point, where the T has its foot
    run, t = KEEL / (PT - P3), BAR * _k(PT) / 2
    tip = ht + t * math.hypot(1, run)                          # the point of the shield, on its outer edge
    sides = [_stem(-P4, bot=tip), _stem(-P3, bot=tip)]
    keel = LineString([(-PT - 80, ht - 80 * run), (-PT, ht), (-PT + 80, ht - 80 * run)]).buffer(t, cap_style='flat', join_style='mitre')
    keel = keel.intersection(unary_union([*sides, box(-P4, -500, -P3, 500)]))
    shield = Polygon([(-PT - 80, tip - 80 * run), (-PT, tip), (-PT + 80, tip - 80 * run), (-PT + 80, -500), (-PT - 80, -500)])
    o = [unary_union([*sides, keel]).intersection(shield), _bar(-P4, -P3, -1), _diamond(-PT, ht)]
    # the V is the stem that answers the I, and a bar up from its foot
    vx = -P2 + 46
    v = [_stem(-P2), LineString([(-P2, h2), (vx, -_hh(vx))]).buffer(BAR * _k(P2) / 2 + 0.5, cap_style='flat'),
         _diamond(vx, -_hh(vx), 0.68)]
    e = [_stem(-P1), _arm(-P1, -1, 53, flag), _arm(-P1, 0, 38, tick), _arm(-P1, 1, 53, flag)]
    # the R: a bowl that is one bar out and one bar back, and a leg thrown from where they meet
    kx = 52.0
    ky = -_hh(kx) + 3
    t = BAR * _k(0) / 2
    r = [_stem(0), Polygon([(0, -hr - t), (kx - 4, ky - t - 3), (kx + 8, ky + 3), (8, 13), (8, -6), (kx - 14, ky + t + 2), (0, -hr + t)]),
         _blade((5, -4), 145, 88, 21, bend=-0.045, body=0.55, sink=6)[0]]
    f = [_stem(P1), _arm(P1, -1, 53, flag), _arm(P1, 0, 38, tick)]
    i = [_stem(P2)]
    tt = [_stem(PT, top=-ht), _bar(P3, P4, -1), _diamond(P3, -_hh(P3)), _diamond(P4, -_hh(P4))]
    return [unary_union(g).buffer(0) for g in (o, v, e, r, f, i, tt)]


# ── the thorns ────────────────────────────────────────────────────────────────────────────
def _swing(n=DEGREE):
    """The polynomial of degree n through n + 1 evenly spaced samples of a bell curve (Runge's example):
    its widest miss between each pair of neighbouring samples, from the middle outwards. The sign says
    whether it overshoots or undershoots; the size grows about tenfold from one end lobe to the next."""
    xs = np.linspace(-1, 1, n + 1)
    bell = lambda x: 1 / (1 + 25 * x * x)
    wts = np.array([(-1) ** j * math.comb(n, j) for j in range(n + 1)], float)       # barycentric weights
    out = []
    for a, b in zip(xs[n // 2:], xs[n // 2 + 1:]):
        t = np.linspace(a, b, 203)[1:-1]
        d = t[:, None] - xs[None, :]
        miss = (wts * bell(xs) / d).sum(1) / (wts / d).sum(1) - bell(t)
        out.append(float(miss[np.argmax(np.abs(miss))]))
    return out


def _reach(err, base):
    """How long a thorn the error err earns: every tenfold of it adds the same length."""
    return SHORT + GROW * math.log10(abs(err) / abs(base))


def _thorns():
    """The right half of the crown and of the roots, the two thorns on the axis, and the line from the tip
    of the horn to the tip of the outer root. The crown takes the lobes where the polynomial overshoots,
    the roots the ones where it undershoots; the spire is the bell itself."""
    swing = _swing()
    up = [_reach(e, swing[0]) for e in swing if e > 0]
    down = [_reach(e, swing[0]) for e in swing if e < 0]
    #         stem  heading  bend   root
    crown = ((P1, 4, 0.03, 16), (P2, 9, 0.05, 16), (P3, 14, 0.07, 16), (P4, 30, 0.16, 18))
    roots = ((P1, 177, -0.03, 16), (P2, 174, -0.05, 16), (PT, 172, -0.06, 16))
    side, tips = [], []
    for row, reach, sign, sink in ((crown, up, -1, 6), (roots, down, 1, 3)):
        for (x, ang, bend, w), ln in zip(row, reach):
            g, mid = _blade((x, sign * _hh(x)), ang, ln + DB, w * _k(x), bend=bend, sink=sink)
            side.append(g)
        tips.append(mid[-1][:2])                              # the outermost of the row
    spire, w = _reach(1.0, swing[0]), 16 * _k(0)
    axis = [_blade((0, -_hh(0)), 0, spire + DB, w, sink=6)[0], _blade((0, _hh(0)), 180, 0.62 * spire + DB, w, sink=6)[0]]
    return unary_union(side), unary_union(axis), LineString(tips)


# ── shapes and surfaces ───────────────────────────────────────────────────────────────────
def _mirror(g, x=0.0):
    return affinity.scale(g, -1, 1, origin=(x, 0))


def _parts(g):
    if g.is_empty:
        return []
    return [g] if g.geom_type == 'Polygon' else [q for part in getattr(g, 'geoms', []) for q in _parts(part)]


def _clean(g, grid=0.02, tol=0.04, least=1.5):
    """Shapes that have been through unions and offsets carry dust: steps a thousandth of a unit long that
    read as corners. Snap to a fine grid and drop what the eye cannot see, before any curve is fitted."""
    g = shapely.set_precision(g, grid).buffer(0)
    g = unary_union([Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > least]) for q in _parts(g) if q.area > least])
    return g.simplify(tol)


def _faces(g, levels, gap=1.2):
    """The logo as if it were cut from bar: every stroke rises to a ridge along its middle, and the faces
    that turn away from the light are the ones that get ink. A point belongs to the face of the edge it is
    nearest to, so the faces are the cells of the edge (sampled every `gap`) in a Voronoi diagram, and the
    ridges fall out as the lines where two edges are equally near. Returns one shape per level: the faces
    whose lighting is below it (1 faces the light squarely, -1 has its back to it)."""
    pts, lit = [], []
    for q in _parts(g):
        q = orient(q, 1.0)                                    # ink on the left of every edge
        for ring in [q.exterior, *q.interiors]:
            c = np.asarray(ring.coords)
            for (ax, ay), (bx, by) in zip(c[:-1], c[1:]):
                ln = math.hypot(bx - ax, by - ay)
                if ln < 1e-6:
                    continue
                k = max(1, math.ceil(ln / gap))
                nx, ny = -(by - ay) / ln, (bx - ax) / ln      # the way the face climbs: in from the edge
                for i in range(k):
                    f = (i + 0.5) / k
                    pts.append((ax + (bx - ax) * f, ay + (by - ay) * f))
                    lit.append(nx * LIGHT[0] + ny * LIGHT[1])
    far = 4 * max(W, H)
    vor = Voronoi(np.array(pts + [(-far, -far), (far, -far), (far, far), (-far, far)]))
    cells = []
    for i in range(len(pts)):
        ring = vor.regions[vor.point_region[i]]
        if -1 in ring or len(ring) < 3:
            cells.append(None)
            continue
        v = vor.vertices[ring]
        c = v.mean(0)
        cells.append(Polygon(v[np.argsort(np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]))]))
    out = []
    for level in levels:
        shape = unary_union([c for c, s in zip(cells, lit) if c is not None and s < level]).intersection(g)
        shape = shape.buffer(-0.4, join_style='mitre').buffer(0.4, join_style='mitre')       # no hairs
        out.append(_clean(shape, tol=0.06, least=5.0))
    return out


def build():
    side, axis, flank = _thorns()
    logo = _clean(unary_union([*_letters(), side, _mirror(side), axis]))

    # the caption hangs between the two outer roots
    y = _hh(PT) + 96
    words = unary_union([text_shape('FLAWLESS ON THE TRAINING SET', 0, y, 16.5, 'grot', 500, 0.44, 'middle'),
                         text_shape('CXC W27', 0, y + 27, 15.5, 'grot', 500, 0.44, 'middle')])

    # the cut: straight from horn to root down each flank, level under the caption, one long hollow either
    # side of the spire. Half of it is found and the other half is its reflection.
    live = unary_union([logo, _mirror(logo), box(*words.bounds), _mirror(box(*words.bounds)), flank, _mirror(flank)])
    cut = live.buffer(MARGIN, quad_segs=24).buffer(HOLLOW, quad_segs=96).buffer(-HOLLOW, quad_segs=96)
    half = _clean(cut.intersection(box(0, -2000, 2000, 2000)), tol=0.1)
    cut = unary_union([half, _mirror(half)])
    x0, y0, x1, y1 = cut.bounds
    assert x1 - x0 <= W and y1 - y0 <= H, f'the cut is {x1 - x0:.0f} × {y1 - y0:.0f}'
    dx, dy = W / 2, (H - y0 - y1) / 2
    cut, logo, words = (affinity.translate(g, dx, dy) for g in (cut, logo, words))

    mid, dark = _faces(logo, (0.12, -0.62))
    sheet = cut.buffer(BLEED - 0.2, quad_segs=24)             # the black: past the cut by the bleed, and no further
    foil = 'url(#overfit-holo)'
    art = [f'<path d="{fit_path(sheet, 0.15)}" fill="{BLACK}"/>',
           f'<path d="{fit_path(logo, 0.15)}" fill="{foil}"/>',
           f'<path d="{fit_path(mid, 0.2)}" fill="{BLACK}" fill-opacity=".12"/>',
           f'<path d="{fit_path(dark, 0.2)}" fill="{BLACK}" fill-opacity=".18"/>',
           f'<path d="{fit_path(words, 0.1)}" fill="{foil}"/>']
    holo = ('<linearGradient id="overfit-holo" data-holo="" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="520" y2="340" spreadMethod="repeat">'
            + ''.join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in HOLO) + '</linearGradient>')
    return dict(
        id='overfit', anchor='overfit', no='07', name='Overfit', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=holo, cut=fit_path(cut, 0.1), cut_shape=cut,
        kind='Metal logo', alt='Sticker 07: the word OVERFIT drawn as a symmetric metal band logo in holographic foil on black, '
                               'every stem running out into a fine thorn, over the line FLAWLESS ON THE TRAINING SET.',
    )
