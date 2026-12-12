"""08 · WRONG: the statistician's motto, lettered for a 1974 record sleeve.

ALL MODELS ARE WRONG, in fat cream letters that swell in the middle and throw a rainbow behind
them, under an arch and a low teal sun. Then, on the ribbon, the half of the sentence people
forget: but some are useful. George Box said it; his name is the small print under the ribbon.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from lib import fit_path, poly, sweep, text_shape, warp

CREAM, GOLD, MUSTARD, ORANGE, TOMATO, PLUM, CHOC = '#FFF1D4', '#FFDB8A', '#F7B52C', '#F07C1E', '#DD3F27', '#8A1F4D', '#2A130F'
RAINBOW = (MUSTARD, ORANGE, TOMATO, PLUM)          # the steps behind every letter, from the face outward
SKY = (('#114845', '#186662'), ('#14524E', '#1D7772'), ('#18605B', '#238A83'))    # sky and ray, from the rim in to the sun
BAND, TAIL, FOLD, PIN = '#1F8F89', '#17706C', '#0D4744', '#4FB3AC'                 # the ribbon
CAP = 0.676                                        # Caprasimo's cap height, in em
KEY = 10                                           # the dark backing shows this far round everything
EDGE = 25                                          # white border, backing to cut
SCALE = 0.9                                        # drawn large, then brought to size
# a little bounce for the arch, letter by letter: a turn in degrees and a nudge up or down
JIG = ((-2.2, 1.5), (1.6, -2.5), (-1.2, 2.0), (2.0, -1.0), (-1.8, -2.5), (1.4, 2.2), (-2.0, 0.5), (1.8, -2.0), (-1.5, 1.8))


def fan(g, r, ky=1.0):
    """Set a line (baseline y = 0, centred on x = 0) on an arch of radius r, its centre below it."""
    def fn(x, y):
        rr = r - y * ky
        return rr * np.sin(x / r), r - rr * np.cos(x / r)
    return warp(g, fn, 1.2)


def between(g, cap, xa, xb, top, bot):
    """Stretch a line (baseline y = 0, caps `cap` tall) to fill the band between two curves."""
    x0, _, x1, _ = g.bounds

    def fn(x, y):
        X = xa + (x - x0) / (x1 - x0) * (xb - xa)
        t, b = top(X), bot(X)
        return X, b + y / cap * (b - t)
    return warp(g, fn, 1.2)


def centre(g):
    x0, _, x1, _ = g.bounds
    return affinity.translate(g, -(x0 + x1) / 2, 0)


def line(s, size, font, ls=0.0, wght=400):
    return centre(text_shape(s, 0, 0, size, font, wght, ls, step=0.35))


def cast(face, step, k=len(RAINBOW)):
    """The rainbow behind a face: k swept areas, each one step further down and to the right."""
    one = sweep(face.simplify(0.15), step, step)
    out, acc = [], None
    for i in range(k):
        t = affinity.translate(one, i * step, i * step)
        acc = t if acc is None else acc.union(t)
        out.append(acc)
    return out


def tidy(g, least=1.0):
    """Drop the slivers that cutting shapes out of each other leaves behind."""
    keep = []
    for pg in getattr(g, 'geoms', [g]):
        if pg.geom_type == 'Polygon' and pg.area >= least:
            keep.append(Polygon(pg.exterior, [h for h in pg.interiors if Polygon(h).area >= least]))
    return unary_union(keep) if keep else Polygon()


def sparkle(cx, cy, r, pinch=0.16):
    """A four-pointed star with hollow sides."""
    pts = []
    for q in range(4):
        a0, a1 = math.pi / 2 * q, math.pi / 2 * (q + 1)
        p0, p1 = (math.cos(a0) * r, math.sin(a0) * r), (math.cos(a1) * r, math.sin(a1) * r)
        am = (a0 + a1) / 2
        c = (math.cos(am) * r * pinch, math.sin(am) * r * pinch)
        for t in np.linspace(0, 1, 14, endpoint=False):
            u = 1 - t
            pts.append((cx + u * u * p0[0] + 2 * u * t * c[0] + t * t * p1[0], cy + u * u * p0[1] + 2 * u * t * c[1] + t * t * p1[1]))
    return Polygon(pts)


def build():
    # ── WRONG: nearly flat on top, bellied underneath, so the O in the middle is the biggest letter ──
    half, r_top, r_bel, deep = 295.0, 1200.0, 740.0, 232.0
    top3 = lambda x: r_top - np.sqrt(r_top ** 2 - x * x)                 # noqa: E731
    bot3 = lambda x: deep - (r_bel - np.sqrt(r_bel ** 2 - x * x))        # noqa: E731
    wrong = between(line('WRONG', 142, 'capra', -0.012), CAP * 142, -half, half, top3, bot3)

    # ── ALL MODELS: an arch over it, each letter a little off true ──
    ra, lift = 330.0, -168.0
    glyphs = [g for g, _, _ in text_shape('ALL MODELS', 0, 0, 76, 'capra', 400, step=0.35, each=True) if g is not None]
    row = centre(unary_union([affinity.translate(affinity.rotate(g, a, origin=(g.centroid.x, -25)), 0, dy) for g, (a, dy) in zip(glyphs, JIG)]))
    arch = affinity.translate(fan(row, ra, ky=1.45), 0, lift)

    # ── ARE: small, in the gap under the arch, between two sparkles ──
    are = affinity.translate(line('ARE', 62, 'capra', 0.02), 0, -40)
    stars = [sparkle(-108, -62, 20), sparkle(108, -62, 20)]
    specks = [sparkle(sx * 204, -30, 10) for sx in (-1, 1)]

    # ── the ribbon hangs under the belly, on the belly's own circle ──
    yc = deep - r_bel                               # the centre of that circle
    r_in, thick = r_bel + 50, 72.0
    r_ref = r_in + thick / 2

    def bend(x, y):
        """Flat ribbon coordinates (x along it, y down from its top edge) to the page."""
        rr = r_in + y
        return rr * np.sin(x / r_ref), yc + rr * np.cos(x / r_ref)

    def strip(xa, xb, ya, yb, notch=0.0):
        xs = np.linspace(xa, xb, max(8, int(abs(xb - xa) / 4)))
        pts = [(x, ya) for x in xs]
        if notch:
            pts.append((xb - notch, (ya + yb) / 2))
        pts += [(x, yb) for x in xs[::-1]]
        return warp(Polygon(pts), bend, 3)

    L, T, drop, fold, notch = 248.0, 80.0, 17.0, 15.0, 26.0
    band = strip(-L, L, 0, thick)
    tails, folds = [], []
    for sgn in (-1, 1):
        tails.append(strip(sgn * (L - fold), sgn * (L + T), drop, thick + drop, notch=sgn * notch))
        folds.append(warp(Polygon([(sgn * (L - fold), thick), (sgn * L, thick), (sgn * (L - fold), thick + drop)]), bend, 3))
    script = warp(affinity.translate(line('but some are useful', 58, 'pacifico'), 0, 49), bend, 1.2)
    # two pinstripes along the ribbon, broken where the script crosses them
    pins = unary_union([strip(-L + 7, L - 7, y, y + 2.9) for y in (6.0, thick - 8.9)]).difference(script.buffer(6))
    pins = unary_union([pg for pg in getattr(pins, 'geoms', [pins]) if pg.area > 2.9 * 26])
    # the event on the tails, the author on a lip under the ribbon
    marks = [warp(affinity.translate(line(t, 17.5, 'mono', 0.1, 700), sx * (L + (T - notch) / 2 + 1), drop + thick / 2 + 6), bend, 1.2)
             for sx, t in ((-1, 'CXC'), (1, 'W27'))]
    credit = warp(affinity.translate(line('G. E. P. BOX', 18, 'mono', 0.2, 700), 0, thick + 24), bend, 1.2)
    lx = np.linspace(-232, 232, 120)
    lip = warp(Polygon([(-232, thick - 4), (232, thick - 4)] + [(x, thick + KEY + 32 * math.cos(math.pi * x / 464) ** 2) for x in lx[::-1]]), bend, 3)

    faces = [(wrong, 8.0), (arch, 4.4), (are, 3.0)]
    casts = [cast(f, st) for f, st in faces]
    solid = unary_union([f for f, _ in faces] + [c[-1] for c in casts] + stars)          # all that stands in front of the sky
    held = solid.buffer(KEY, quad_segs=10)
    ribbon = unary_union([band] + tails)

    # ── the backing: one dark shape under it all ──
    crown = unary_union([arch, casts[1][-1]]).buffer(KEY + 26, quad_segs=10).buffer(-26, quad_segs=10)      # the arch on one band
    lens = Polygon([((ra + 4) * math.cos(a), lift + ra - (ra + 4) * math.sin(a)) for a in np.linspace(0, math.pi, 90)])
    lens = lens.intersection(Polygon([(-half, 40), (-half - 60, -420), (half + 60, -420), (half, 40)]))     # the sky under the arch
    apron = strip(-L + 6, L - 6, -60, 6)             # between the belly and the ribbon
    back = unary_union([held, crown, ribbon.buffer(KEY, quad_segs=10), lens, apron, lip])
    back = back.buffer(12, quad_segs=10).buffer(-12, quad_segs=10)

    # ── a low sun behind ARE: rays, and two rings of glow ──
    sun, k = (0.0, 36.0), 27                         # an odd count, so one ray stands straight up
    rays = unary_union([Polygon([sun] + [(sun[0] + 640 * math.cos(math.pi * j / k), sun[1] - 640 * math.sin(math.pi * j / k)) for j in (i, i + 1)])
                        for i in range(1, k, 2)])
    sky = lens.buffer(-KEY).difference(held)
    layers = [(back, CHOC, 0.3)]
    for (c_sky, c_ray), r in zip(SKY, (None, 178, 112)):
        zone = sky if r is None else sky.intersection(Point(sun).buffer(r, quad_segs=40))
        layers += [(zone, c_sky, 0.3), (zone.intersection(rays), c_ray, 0.3)]

    # ── the letters: rainbow first, then the faces, and a soft sunset in the foot of WRONG ──
    for c in casts:
        layers += [(c[i], RAINBOW[i], 0.25) for i in range(len(RAINBOW) - 1, -1, -1)]
    layers.append((unary_union([f for f, _ in faces]), CREAM, 0.2))
    xs = np.linspace(-half - 5, half + 5, 160)
    bars = [Polygon([(x, bot3(x) - a) for x in xs] + [(x, bot3(x) - b) for x in xs[::-1]]) for a, b in ((16, 30), (40, 50), (60, 65))]
    layers.append((unary_union(bars).intersection(wrong), GOLD, 0.2))
    layers += [(unary_union(stars), MUSTARD, 0.2), (unary_union(specks), CREAM, 0.2),
               (unary_union(tails), TAIL, 0.25), (unary_union(folds), FOLD, 0.25), (band, BAND, 0.25), (pins, PIN, 0.2),
               (script, CREAM, 0.2), (credit, CREAM, 0.15), (unary_union(marks), CREAM, 0.15)]

    # ── the cut: the backing, grown by the border, hollows closed to a 4 mm radius ──
    cut = back.buffer(EDGE / SCALE + 44, quad_segs=16).buffer(-44, quad_segs=16)
    x0, y0, x1, y1 = cut.bounds

    def place(g):
        return affinity.scale(affinity.translate(g, -x0, -y0), SCALE, SCALE, origin=(0, 0))

    art = ''.join(f'<path d="{fit_path(place(tidy(g)), tol)}" fill="{fill}"/>' for g, fill, tol in layers if not g.is_empty)
    cut_d = fit_path(place(cut), 0.3)
    return dict(
        id='wrong', anchor='wrong', no='08', name='Wrong', w=(x1 - x0) * SCALE, h=(y1 - y0) * SCALE,
        art=art, defs='', cut=cut_d, cut_shape=poly(cut_d, 0.5),
        kind='Groovy quote',
        alt='Sticker 08: All models are wrong, in fat cream 1970s lettering with a rainbow cast behind it and a teal sunburst, and on the ribbon underneath, but some are useful.',
    )
