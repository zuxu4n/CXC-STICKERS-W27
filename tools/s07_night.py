"""07 · Night Shift: the foil, round, 80 mm across.

After the round foil stickers that space agencies hand out: a disc of silver with the stars raised in it, a moon
engraved in blue, gold craters, clouds and a planet, in foils that turn as the sticker does. It is night: the sky and
the wheel are a deep blue ink printed over the silver, so the foil turns under the ink, and every star, figure and
line on the chart is the bare foil let through it.

Here the disc is a star wheel set the way a planisphere is set: the pole at its rivet, the stars where they stand
over Waterloo, 43°28'N, on a February night near midnight. The figures are the real ones, from d3-celestial
(data/sky.json, cut down by data/sky_trim.py). The mark sits across the wheel in CXC blue, engraved in rippling
lines of rainbow foil and edged in gold, with the goat in gold foil on its first C. CXC × HACKATHON × WATERLOO runs
round the wheel's edge in gold.

The wheel is silver turned on a lathe under the night ink, like the dial of a watch, catching the light in a bow tie
through its rivet that falls away without an edge. Everything on it stays inside its hour ring. Its figures are raised
hairlines of bare silver that stop the same distance short of every star; the stars are discs of rainbow foil pressed
into it in five sizes, as a chart's key would give them, each with a point of light in it, the brightest ringed and
haloed in a lighter ink and the very brightest crossed by a fine gold glint; behind the figures the fainter stars are
fine points of silver; Polaris is the rivet; and the Pleiades are drawn at four times their spread so the seven can
be told apart. The Milky Way is engraved across it in rainbow foil, along the galaxy's own latitude, its lines swelling
where it is brightest, over a glow where the ink lightens in soft steps. The mark stands on its own shadow. A band of
rainbow foil runs round the wheel's limb, and past it a fainter one of silver under a thin veil of the night.

The moon is engraved in white out of deep blue, the way a banknote is: lines that run round the globe on parallel
planes, bend into rings round each crater, swell toward the light, which comes from the white body's side, and thin
to hairlines away from it, every one coming to a point at its ends. Its craters are cut clean: gold rims with the
near wall in shadow and a white lip, a central peak in the largest, a young crater throwing long and short white
rays round an eight-pointed gold star, small craters with a shadowed wall and a lit one, and a chain of craters in
rainbow foil, each smaller than the last. In front of it stands a white body whose limb turns to gold, engraved
with arcs that grow heavier toward its edge, and on its shoulder a cloud of rainbow film edged twice in gold, with a
paler cloud behind. Each lobe's curl leaves the cusp along the inner gold edge, peels away from it, winds in and
ends in a round terminal. The planet at the bottom is a banded giant: rainbow foil engraved in blue along its
latitudes, the lines crowded and heavier in its belts and in its shade, parted round one storm that turns in on
itself as a single spiral. Down in the lower left, where the sky comes down to the planet, more clouds gather the
same way: a tall bank at the rim, rainbow film in front of a paler one, a small cloud trailing from it into the dip,
and one drifting across the planet's limb. The chart itself is left clear of them.

The edge is a band of CXC blue engraved the way the mark is: three lines of rainbow foil weave round it like the
border of a banknote, heavier toward the light, and a fine line of gold edges it on the inside.

The flat artwork stands the foils in with gradients. build() also returns the silhouettes the live page (night.html)
lights each foil through, and the embossed lines it lifts.
"""
import json
import math
import os
import re

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import erf
from shapely import affinity, contains_xy
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union
from skimage import measure

import lib
from lib import C, logo_d, logo_shape, n, pixel_goat

SKY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sky.json')

S = 800.0
CX = CY = 400.0
R = 400.0
RIM = 14.0                                 # the blue edge, inside the cut
BLEED = 20                                 # 2 mm of the blue edge past the cut

DC, DR = (238.0, 316.0), 330.0             # the star wheel
MC, MR = (736.0, 742.0), 424.0             # the moon
PC, PR = (196.0, 934.0), 306.0             # the rainbow planet

LAT = 43.47                                # Waterloo, 43°28'N 80°32'W
LST = 9.2 * 15                             # sidereal time, in degrees: a February night, near midnight
K = 112.0                                  # stereographic scale: the wheel's edge falls near dec −22

BLUE, BLUE_D, NAVY = C['blue'], C['blue_d'], C['navy']
INK = '#1546C8'                            # the moon's ink, between CXC blue and its dark
# the night: a deep blue ink printed over the silver, so the foil still turns under it, and knocked out wherever a star,
# a figure or the Milky Way lets the bare foil through
NIGHT_HI, NIGHT, NIGHT_LO = '#16296A', '#0E1C50', '#091238'
DIAL_HI, DIAL, DIAL_LO = '#203F95', '#14296E', '#0B1A4C'
SILVER = '#D5DDF0'                         # bare silver, seen against the night
CUT = Point(CX, CY).buffer(R, quad_segs=128)


def f2(v):
    return n(v, 2)


def pts_d(pts, closed=False, p=2):
    pts = list(pts)
    if not pts:
        return ''
    d = f'M{n(pts[0][0], p)} {n(pts[0][1], p)}' + ''.join(f'L{n(x, p)} {n(y, p)}' for x, y in pts[1:])
    return d + ('Z' if closed else '')


def polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [q for p in getattr(g, 'geoms', []) for q in polys(p)]


def lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g]
    if g.geom_type == 'LinearRing':
        return [LineString(g.coords)]
    return [q for p in getattr(g, 'geoms', []) for q in lines(p)]


def shape_d(g, p=2):
    out = []
    for pg in polys(g):
        for r in [pg.exterior, *pg.interiors]:
            out.append(pts_d(list(r.coords)[:-1], True, p))
    return ''.join(out)


def lines_d(g, p=2):
    return ''.join(pts_d(ln.coords, False, p) for ln in lines(g))


def circle_d(x, y, r):
    return f'M{f2(x - r)} {f2(y)}a{f2(r)} {f2(r)} 0 1 0 {f2(2 * r)} 0a{f2(r)} {f2(r)} 0 1 0 {f2(-2 * r)} 0Z'


def disc(c, r, q=96):
    return Point(*c).buffer(r, quad_segs=q)


# ── the scene, in the order it is printed ─────────────────────────────────────────────────
# Each piece is drawn twice: once as art, and once as a silhouette for the masks the live page lights the foils through.
ART, SIL, EMB, DEFS = [], [], [], []


def add(art, sil=None):
    ART.append(art)
    if sil:
        SIL.append(sil)


def sil_f(d, mat=None, a=None, rule=''):
    cls = 'f' + (f' f-{mat}' if mat else '') + (f' a{a}' if a else '')
    r = ' fill-rule="evenodd"' if rule else ''
    return f'<path class="{cls}" d="{d}"{r}/>'


def sil_s(d, w, mat=None):
    cls = 's' + (f' s-{mat}' if mat else '')
    return f'<path class="{cls}" d="{d}" stroke-width="{f2(w)}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'


# ── shapes ────────────────────────────────────────────────────────────────────────────────
WHEEL = disc(DC, DR, 160)
CRES1_C = (DC[0] + 40 * math.cos(math.radians(-38)), DC[1] + 40 * math.sin(math.radians(-38)))
CRES2_C = (DC[0] + 56 * math.cos(math.radians(-36)), DC[1] + 56 * math.sin(math.radians(-36)))
LIMB1 = disc(CRES1_C, DR + 3, 160)
LIMB2 = disc(CRES2_C, DR + 4, 160)
CRES1 = LIMB1.difference(WHEEL).intersection(CUT)
CRES2 = LIMB2.difference(LIMB1).difference(WHEEL).intersection(CUT)
MOON = disc(MC, MR, 200)
WB_C, WB_R = (745.0, 262.0), 128.0         # a white body, in front of the moon, that the cloud rests on
WBODY = disc(WB_C, WB_R, 160)
PLANET = disc(PC, PR, 160)

LW = 340.0
LX, LY = 116.0, 341.0                     # clear of the clouds below, the goat looking up at the rivet
LH = LW * 163 / 559
GOAT_CELL = 4.5


# ── the sky ───────────────────────────────────────────────────────────────────────────────
def project(ra, dec):
    """Equatorial → the wheel: stereographic from the south pole, so the north pole sits at the rivet.
    Seen from below, the way the sky is: right ascension runs clockwise, and the meridian is straight up."""
    z = math.radians(90 - dec)
    r = 2 * K * math.tan(z / 2)
    ph = math.radians(ra - LST)
    return DC[0] + r * math.sin(ph), DC[1] - r * math.cos(ph)


def sky():
    """Stars as [ra, dec, mag], the figures as {name: [strands]}, where each name can go, and the Milky Way."""
    with open(SKY) as fh:
        d = json.load(fh)
    return d['stars'], d['lines'], d['names'], d['milky_way']


def star_r(mag):
    return float(np.clip(1.5 + 1.0 * (4.6 - mag), 1.75, 6.0))


PLEIADES = ((56.871, 24.105, 2.87), (57.291, 24.054, 3.62), (56.219, 24.113, 3.70), (56.456, 24.368, 3.87),
            (56.581, 23.948, 4.18), (56.302, 24.467, 4.30), (57.297, 24.137, 5.05))


def wedge_d(c, r, a0, a1):
    """A slice of a disc, from screen angle a0 to a1 in degrees."""
    p0 = (c[0] + r * math.cos(math.radians(a0)), c[1] + r * math.sin(math.radians(a0)))
    p1 = (c[0] + r * math.cos(math.radians(a1)), c[1] + r * math.sin(math.radians(a1)))
    return f'M{f2(c[0])} {f2(c[1])}L{f2(p0[0])} {f2(p0[1])}A{f2(r)} {f2(r)} 0 0 1 {f2(p1[0])} {f2(p1[1])}Z'


def emboss(d, w, body='#CDD7F0', ref=None):
    """A raised line of bare silver in the night ink: its shadow below and to the right, its body, and light along its
    upper left edge."""
    return (f'<path d="{d}" stroke="#01041A" stroke-opacity=".7" stroke-width="{f2(w + .45)}" fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate(.65 .8)"/>'
            f'<path d="{d}" stroke="#FFFFFF" stroke-width="{f2(w * .85)}" fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate(-.4 -.5)"/>'
            f'<path d="{d}" stroke="{body}" stroke-width="{f2(w * .8)}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')


def emboss_fill(d, body='#E1E7F5'):
    """Raised lettering: the same, for shapes that are filled."""
    return (f'<path d="{d}" fill="#01041A" fill-opacity=".7" transform="translate(.6 .75)"/>'
            f'<path d="{d}" fill="#FFFFFF" transform="translate(-.35 -.45)"/>'
            f'<path d="{d}" fill="{body}"/>')


# ── type along a curve ────────────────────────────────────────────────────────────────────
def arc_text(s, c, r, mid, size, font='grot', wght=600, ls=0.3):
    """A line of type on a circle, reading upward (anticlockwise) with the tops of the letters toward the centre.
    mid is the screen angle of the middle of the line, in degrees, clockwise from +x."""
    f, glyphs, w, upm = lib._shape(s, font, wght, ls, None)
    k = size / upm
    a0 = math.radians(mid) + (w * k) / 2 / r
    out = []
    for gid, gx, _ in glyphs:
        pen = SVGPathPen(None, ntos=lambda v: str(int(round(v))))
        f.draw_glyph_with_pen(gid, pen)
        d = pen.getCommands()
        if not d:
            continue
        a = a0 - gx * k / r
        px, py = c[0] + r * math.cos(a), c[1] + r * math.sin(a)
        rot = math.degrees(math.atan2(-math.cos(a), math.sin(a)))
        out.append(f'<path transform="translate({f2(px)} {f2(py)}) rotate({f2(rot)}) scale({k:.5f} {-k:.5f})" d="{d}"/>')
    return out


def text_shape(markup_paths):
    """Outlined glyph paths (with transforms) → a shapely shape, for keeping stars off the lettering."""
    shp = []
    for m in re.finditer(r'transform="translate\(([-\d.]+) ([-\d.]+)\)(?: rotate\(([-\d.]+)\))? scale\(([-\d.]+) ([-\d.]+)\)" d="([^"]+)"', markup_paths):
        tx, ty, rot, sx, sy, d = m.groups()
        g = lib.poly(d, 20)
        if g is None or g.is_empty:
            continue
        g = affinity.scale(g, float(sx), float(sy), origin=(0, 0))
        if rot:
            g = affinity.rotate(g, float(rot), origin=(0, 0))
        shp.append(affinity.translate(g, float(tx), float(ty)))
    return unary_union(shp)


# ── engraving: lines cut the way a burin cuts them ────────────────────────────────────────
def field_lines(region, centre, radius, field_fn, step=1.1, simplify=0.2):
    """The level lines of a field over a sphere, inside region: each a smooth run of points. Also returns a function
    that reads the light anywhere, for setting the weight of each line as it goes."""
    x0, y0, x1, y1 = region.bounds
    xs = np.arange(x0 - 4, x1 + 4, step)
    ys = np.arange(y0 - 4, y1 + 4, step)
    X, Y = np.meshgrid(xs, ys)
    u = (X - centre[0]) / radius
    v = (Y - centre[1]) / radius
    rr = u * u + v * v
    w = np.sqrt(np.clip(1 - rr, 0, 1))
    f, b = field_fn(X, Y, u, v, w, step)
    mask = (rr < 0.9995) & contains_xy(region.buffer(3), X, Y)
    out = []
    for lev in np.arange(math.floor(np.nanmin(f[mask])), math.ceil(np.nanmax(f[mask])) + 1):
        for cnt in measure.find_contours(np.where(mask, f, np.nan), lev):
            if len(cnt) > 3:
                ln = LineString(np.column_stack([xs[0] + cnt[:, 1] * step, ys[0] + cnt[:, 0] * step])).simplify(simplify)
                if ln.length > 3:
                    out.append(np.asarray(ln.coords))

    def light_at(px, py):
        return map_coordinates(b, [(np.asarray(py) - ys[0]) / step, (np.asarray(px) - xs[0]) / step], order=1, mode='nearest')
    return out, light_at


def resample(pts, ds):
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], max(2, int(cum[-1] / ds) + 1))
    return np.column_stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])]), t


def ribbon_d(runs, width_at, ds=1.4, w_min=0.2, entry=3.0, simplify=0.1):
    """Engraved lines as filled ribbons. Each swells and thins with width_at(points), and wherever it starts, stops
    or runs out of width it comes to a point, the way a burin enters and leaves the plate, never a blunt end."""
    out = []
    for pts in runs:
        q, s_ = resample(pts, ds)
        if len(q) < 3:
            continue
        w = width_at(q)
        ok = np.concatenate([[False], w >= w_min, [False]])
        starts = np.flatnonzero(~ok[:-1] & ok[1:])
        ends = np.flatnonzero(ok[:-1] & ~ok[1:])
        for i0, i1 in zip(starts, ends):
            if i1 - i0 < 3:
                continue
            p, ww, ss = q[i0:i1], w[i0:i1].copy(), s_[i0:i1] - s_[i0]
            L = ss[-1]
            if L < 2.5:
                continue
            ww *= np.clip(np.minimum(ss, L - ss) / entry, 0, 1) ** 0.7
            t = np.gradient(p, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            nrm = np.column_stack([-t[:, 1], t[:, 0]]) * (ww / 2)[:, None]
            ring = LineString(np.vstack([p + nrm, (p - nrm)[::-1]])).simplify(simplify)
            out.append(pts_d(np.asarray(ring.coords), True, 1))
    return ''.join(out)


def bump(P, c, a):
    """A smooth hill of angular radius about a on a sphere, 1 at c, for seas and belts."""
    return np.exp(-(np.arccos(np.clip(P @ c, -1, 1)) / a) ** 2)


def crater_relief(P, craters):
    h = np.zeros(P.shape[:-1])
    for c, a, dep in craters:
        d = np.arccos(np.clip(P @ c, -1, 1)) / a
        h += np.where(d < 1, (d * d - 1) * dep, 0) + dep * 0.55 * np.exp(-((d - 1) / 0.2) ** 2)
    return h


def moon_field(craters, seas):
    """The moon's plate: parallel planes cut through the globe, bent into rings by each crater; light from the upper
    left, a little in front, and dimmer over the seas."""
    light = np.array([0.5, -0.62, 0.6])
    light /= np.linalg.norm(light)
    axis = np.array([0.42, -0.62, 0.66])
    axis /= np.linalg.norm(axis)

    def fn(X, Y, u, v, w, step):
        P = np.stack([u, v, w], -1)
        h = crater_relief(P, craters)
        gy, gx = np.gradient(h * MR, step)
        nx, ny, nz = u - gx * 0.9, v - gy * 0.9, w + 1e-3
        b = np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / np.sqrt(nx * nx + ny * ny + nz * nz), 0, 1)
        for c, a, k in seas:
            b = b * (1 - k * bump(P, c, a))
        f = ((P @ axis) * MR * 0.8 + h * MR * 2.2) / 3.4
        return f, b
    return fn


def to_sphere(x, y, c=MC, r=MR):
    u, v = (x - c[0]) / r, (y - c[1]) / r
    return np.array([u, v, math.sqrt(max(0.0, 1 - u * u - v * v))])


def sphere_ring(c, a, k=120, centre=MC, radius=MR):
    """The circle of angular radius a about c on the sphere, as screen points (its near side only)."""
    c = c / np.linalg.norm(c)
    t = np.array([0, 0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(c, t)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    out = []
    for th in np.linspace(0, 2 * math.pi, k, endpoint=False):
        p = math.cos(a) * c + math.sin(a) * (math.cos(th) * e1 + math.sin(th) * e2)
        out.append((centre[0] + radius * p[0], centre[1] + radius * p[1]))
    return out


def great_path(c, bearing, length, k=16, centre=MC, radius=MR):
    """Points along a great circle leaving c at a bearing, out to an angular length."""
    c = c / np.linalg.norm(c)
    t = np.array([0, 0, 1.0])
    e1 = np.cross(c, t)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    d = math.cos(bearing) * e1 + math.sin(bearing) * e2
    out = []
    for s in np.linspace(0, length, k):
        p = math.cos(s) * c + math.sin(s) * d
        out.append((centre[0] + radius * p[0], centre[1] + radius * p[1], p, d))
    return out


# ── clouds ────────────────────────────────────────────────────────────────────────────────
INSET = 3.4                                # how far in the clouds' inner gold edge runs

# The lower left's clouds, each as lobes (x, y, radius, bearing its curl starts at, turns), the way cloud() takes them:
# a top row of big lobes that curl, a row of smaller ones under it, flat along the bottom.
LOW_A = ((-30, 4, 18, 160, -1.15), (0, -14, 25, 195, 1.25), (38, -24, 26, 205, 1.3), (70, -6, 19, 225, 1.15),
         (-14, 22, 14, 0, 0), (16, 24, 15, 150, -1.05), (46, 22, 15, 0, 0), (74, 16, 12, 200, 1.0))
LOW_B = ((-24, 2, 20, 160, -1.15), (8, -18, 27, 190, 1.25), (50, -28, 30, 200, 1.3), (92, -12, 25, 215, 1.25),
         (124, 4, 18, 230, 1.15), (-8, 24, 15, 120, -1.1), (22, 27, 16, 0, 0), (54, 24, 16, 160, -1.05),
         (86, 25, 15, 0, 0), (118, 22, 14, 150, -1.0), (144, 14, 11, 200, 1.0))
LOW_D = ((-36, 6, 16, 160, -1.1), (-6, -12, 23, 195, 1.25), (32, -18, 24, 205, 1.25), (66, -2, 18, 225, 1.15),
         (-20, 22, 13, 0, 0), (10, 24, 14, 150, -1.05), (40, 22, 14, 0, 0), (66, 16, 11, 200, 1.0))
LOW_E = ((-60, 8, 17, 160, -1.15), (-30, -10, 24, 190, 1.25), (8, -22, 28, 200, 1.3), (48, -12, 24, 215, 1.25),
         (80, 4, 18, 230, 1.15), (-44, 24, 14, 120, -1.1), (-16, 26, 15, 0, 0), (14, 24, 15, 160, -1.05),
         (44, 25, 14, 0, 0), (74, 22, 13, 150, -1.0), (100, 14, 10, 200, 1.0))


def cloud(ox, oy, sc, lobes, extra=None):
    """A cloud of round lobes, each with the curl that the old cloud patterns give it.

    A lobe is (x, y, r, start, turns): its curl starts on its own edge at the bearing `start` (degrees, clockwise
    from east on the page), winds inward for `turns`, and ends in a bead. turns 0 means no curl.
    extra, if given, is folded into the shape, with no curl of its own."""
    lob = [Point(ox + x * sc, oy + y * sc).buffer(r * sc, quad_segs=48) for x, y, r, *_ in lobes]
    shape = unary_union(lob + ([extra] if extra is not None else [])).buffer(1.6 * sc, quad_segs=24).buffer(-1.6 * sc, quad_segs=24)
    shape = unary_union([Polygon(pg.exterior) for pg in polys(shape)])        # no pinholes where three lobes meet
    inner = shape.buffer(-INSET * sc, quad_segs=24)
    edge = unary_union([pg.exterior for pg in polys(inner)])
    curls, beads = [], []
    for x, y, r, start, turns in lobes:
        if not turns:
            continue
        cx_, cy_, rr = ox + x * sc, oy + y * sc, r * sc
        r0 = rr - INSET * sc
        # where this lobe's own stretch of the inner edge runs, cusp to cusp
        th = np.radians(np.arange(0, 360, 1.0))
        free = np.array([edge.distance(Point(cx_ + r0 * math.cos(t_), cy_ + r0 * math.sin(t_))) < 0.4 for t_ in th])
        if not free.any() or free.all():
            continue
        k0 = int(np.argmin(free))                          # roll so the run does not wrap
        fr = np.roll(free, -k0)
        best, i = (0, 0), 0
        while i < len(fr):
            if fr[i]:
                j = i
                while j < len(fr) and fr[j]:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
        a0, a1 = np.radians(best[0] + k0), np.radians(best[1] - 1 + k0)
        sgn = 1 if turns > 0 else -1
        a_start = a0 if sgn > 0 else a1
        ride = 0.42 * (a1 - a0)
        # it leaves the cusp along the edge, then peels away and winds in
        t = np.linspace(0, 1, 320)
        tot = ride + abs(turns) * 2 * math.pi
        ang = a_start + sgn * t * tot
        k_ = np.clip((t * tot - ride) / (tot - ride), 0, 1)
        rad = r0 - (r0 - rr * 0.3) * (1 - (1 - k_) ** 1.45)
        pts = np.column_stack([cx_ + rad * np.cos(ang), cy_ + rad * np.sin(ang)])
        curls.append(pts)
        beads.append((pts[-1][0], pts[-1][1], max(1.5, rr * 0.085)))
    return shape, curls, beads



def curl_d(pts, w0, w1, bead):
    """A curl as one cut: it leaves the gold edge at that edge's own weight, swells, and ends in a round terminal."""
    q, s_ = resample(pts, 0.6)
    t = s_ / s_[-1]
    w = w0 + (w1 - w0) * np.sin(np.pi * np.clip((t - 0.12) * 1.3, 0, 1) * 0.5) ** 1.5
    tg = np.gradient(q, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nrm = np.column_stack([-tg[:, 1], tg[:, 0]]) * (w / 2)[:, None]
    body = Polygon(np.vstack([q + nrm, (q - nrm)[::-1]])).buffer(0)
    return unary_union([body, Point(*q[-1]).buffer(bead, quad_segs=16)])


# ── sparkles ──────────────────────────────────────────────────────────────────────────────
def sparkle_d(x, y, r, pinch=0.16, rot=0.0):
    """Four points drawn in to a waist by curves, turned rot degrees."""
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))

    def P(u, v):
        return f'{f2(x + u * c - v * s_)} {f2(y + u * s_ + v * c)}'
    p = r * pinch
    tips = ((0, -r), (r, 0), (0, r), (-r, 0))
    waists = ((p, -p), (p, p), (-p, p), (-p, -p))
    d = f'M{P(*tips[0])}'
    for i in range(4):
        d += f'C{P(*waists[i])} {P(*waists[i])} {P(*tips[(i + 1) % 4])}'
    return d + 'Z'


def twinkle_d(x, y, r):
    """A twinkle: four long fine points, and four short ones between them."""
    return sparkle_d(x, y, r, 0.07) + sparkle_d(x, y, r * 0.42, 0.12, 45)


# ══════════════════════════════════════════════════════════════════════════════════════════
def build():
    for parts in (ART, SIL, EMB, DEFS):
        parts.clear()
    rng = np.random.default_rng(27)

    # ── defs: inks and foils as they stand flat ────────────────────────────────────────────
    DEFS.append(f'<clipPath id="bleed"><circle cx="{f2(CX)}" cy="{f2(CY)}" r="{f2(R + BLEED)}"/></clipPath>')
    DEFS.append('<linearGradient id="g-sky" x1="0" y1="0" x2="1" y2="1">'
                f'<stop offset="0" stop-color="{NIGHT_HI}"/><stop offset=".45" stop-color="{NIGHT}"/>'
                f'<stop offset="1" stop-color="{NIGHT_LO}"/></linearGradient>')
    DEFS.append(f'<radialGradient id="g-lathe" cx="{DC[0]}" cy="{DC[1]}" r="{DR}" gradientUnits="userSpaceOnUse">'
                f'<stop offset="0" stop-color="{DIAL_HI}"/><stop offset=".55" stop-color="{DIAL}"/>'
                f'<stop offset="1" stop-color="{DIAL_LO}"/></radialGradient>')
    DEFS.append(f'<radialGradient id="g-turn" cx="{DC[0]}" cy="{DC[1]}" r="{DR}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#B4C8FF" stop-opacity="0"/><stop offset=".25" stop-color="#B4C8FF" stop-opacity=".5"/>'
                '<stop offset=".7" stop-color="#B4C8FF" stop-opacity=".32"/><stop offset="1" stop-color="#B4C8FF" stop-opacity=".16"/></radialGradient>')
    DEFS.append(f'<linearGradient id="g-star" x1="{DC[0] - 300}" y1="{DC[1] - 250}" x2="{DC[0] + 280}" y2="{DC[1] + 300}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#E9B95A"/><stop offset=".2" stop-color="#E99AB8"/><stop offset=".4" stop-color="#A99BEB"/>'
                '<stop offset=".6" stop-color="#6FBFE6"/><stop offset=".8" stop-color="#86CFA8"/><stop offset="1" stop-color="#E3B861"/></linearGradient>')
    DEFS.append('<radialGradient id="g-halo"><stop offset="0" stop-color="#8FB0FF" stop-opacity=".42"/>'
                '<stop offset=".35" stop-color="#7698F5" stop-opacity=".16"/><stop offset="1" stop-color="#6D8BEA" stop-opacity="0"/></radialGradient>')
    DEFS.append('<linearGradient id="g-gold" x1="0" y1="0" x2="1" y2="1">'
                '<stop offset="0" stop-color="#8a5a18"/><stop offset=".28" stop-color="#d6a447"/>'
                '<stop offset=".5" stop-color="#f6dd92"/><stop offset=".66" stop-color="#c58d2f"/>'
                '<stop offset="1" stop-color="#7c4f14"/></linearGradient>')
    DEFS.append('<linearGradient id="g-gold-u" x1="0" y1="0" x2="800" y2="800" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#9a6a22"/><stop offset=".3" stop-color="#e2b45a"/>'
                '<stop offset=".45" stop-color="#f7e3a3"/><stop offset=".62" stop-color="#c99434"/>'
                '<stop offset=".8" stop-color="#e8c06a"/><stop offset="1" stop-color="#8d5f1c"/></linearGradient>')
    DEFS.append('<linearGradient id="g-holo-u" x1="40" y1="800" x2="560" y2="380" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#bfe3f7"/><stop offset=".18" stop-color="#e3d4f7"/>'
                '<stop offset=".36" stop-color="#f8cfe0"/><stop offset=".52" stop-color="#fde3c8"/>'
                '<stop offset=".7" stop-color="#e2f5d8"/><stop offset=".86" stop-color="#c6ebf5"/>'
                '<stop offset="1" stop-color="#dcd2f6"/></linearGradient>')
    DEFS.append('<linearGradient id="g-pearl" x1="0" y1="0" x2="1" y2="1">'
                '<stop offset="0" stop-color="#ffffff"/><stop offset=".35" stop-color="#f3f1fb"/>'
                '<stop offset=".6" stop-color="#eef7f8"/><stop offset=".8" stop-color="#fbf1f2"/>'
                '<stop offset="1" stop-color="#e9ecf2"/></linearGradient>')
    DEFS.append('<linearGradient id="g-cres2" x1="0" y1="0" x2="1" y2="1">'
                '<stop offset="0" stop-color="#B9C8EE"/><stop offset=".5" stop-color="#8EA3DA"/><stop offset="1" stop-color="#6F86C6"/></linearGradient>')
    DEFS.append('<filter id="grain" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">'
                '<feTurbulence type="fractalNoise" baseFrequency="1.1" numOctaves="2" seed="7" result="t"/>'
                '<feColorMatrix type="matrix" values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  2.2 0 0 0 -1.05"/></filter>')

    # ── 1 · the sky: silver foil, brushed straight across, under the night ink ────────────
    sky_d = 'M0 0H800V800H0Z'
    brush = {}
    for y in np.arange(0.5, 800, 1.05):
        v = rng.normal()
        k = int(np.clip(round(v * 1.6), -4, 4))
        if k:
            brush.setdefault(k, []).append(f'M0 {f2(y + rng.uniform(-.2, .2))}H800')
    # under the night ink the brushing only just shows, a little lighter where it catches
    bl_night = ''.join(f'<path d="{"".join(ds)}" stroke="{"#7F9CFF" if k > 0 else "#02071C"}" stroke-opacity="{abs(k) * (0.03 if k > 0 else 0.05):.3f}" stroke-width="0.85" fill="none"/>'
                       for k, ds in sorted(brush.items()))
    add(f'<rect width="800" height="800" fill="url(#g-sky)"/>{bl_night}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".07"/>', sil_f(sky_d, 'sky'))

    # ── 2 · the moon, engraved in white out of deep blue, the way a banknote is ──────────
    # The ink is the dark. What the light falls on is left as white lines that run round the globe on parallel planes,
    # bend into rings round each crater, swell where the light is strong and come to a point where it fails.
    front_of_moon = unary_union([WHEEL, LIMB2, PLANET, WBODY])
    moon_vis = MOON.intersection(CUT).difference(front_of_moon.buffer(-1.5))

    def crater_at(x, y, a, dep=0.2):
        return (to_sphere(x, y), a, dep * a)
    named = {
        'rays': crater_at(588, 548, 0.03, 0.28),
        'g1': crater_at(694, 650, 0.062, 0.24),
        'g2': crater_at(612, 718, 0.04, 0.24),
        'g3': crater_at(748, 470, 0.036, 0.22),
        'g4': crater_at(512, 640, 0.026, 0.22),
        'g5': crater_at(660, 400, 0.03, 0.2),
    }
    craters = list(named.values())
    # smaller craters, set evenly over the rest of the face, sizes in a fixed run so none repeats its neighbour
    placed = [(MC[0] + MR * c_[0], MC[1] + MR * c_[1], a_) for c_, a_, _ in craters]
    rs_ = np.random.default_rng(41)
    for a_ in (0.022, 0.014, 0.018, 0.011, 0.026, 0.013, 0.016, 0.02, 0.012, 0.015, 0.019, 0.011, 0.024, 0.013, 0.017):
        for _ in range(3000):
            x, y = rs_.uniform(400, 800), rs_.uniform(330, 800)
            if moon_vis.buffer(-10).contains(Point(x, y)) and all(math.dist((x, y), q[:2]) > (a_ + q[2]) * MR + 24 for q in placed):
                craters.append(crater_at(x, y, a_, 0.07))
                placed.append((x, y, a_))
                break
    seas = [(to_sphere(640, 560), 0.17, 0.32), (to_sphere(752, 712), 0.12, 0.28), (to_sphere(540, 770), 0.1, 0.26)]
    WHT = '#F4F6FF'
    mruns, moon_light = field_lines(moon_vis, MC, MR, moon_field(craters, seas))
    mlines = ribbon_d(mruns, lambda q: 0.32 + 2.05 * np.clip((moon_light(q[:, 0], q[:, 1]) - 0.12) / 0.8, 0, 1) ** 1.35)
    moon_d = shape_d(moon_vis)
    DEFS.append(f'<clipPath id="moon-clip"><path d="{moon_d}"/></clipPath>')
    DEFS.append(f'<radialGradient id="g-moon" cx="{MC[0] - MR * .3}" cy="{MC[1] - MR * .38}" r="{MR * 1.15}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#2D58D6"/><stop offset=".55" stop-color="#1C40B0"/><stop offset=".85" stop-color="#12308C"/>'
                '<stop offset="1" stop-color="#0C2472"/></radialGradient>')
    add(f'<g clip-path="url(#moon-clip)"><path d="{moon_d}" fill="url(#g-moon)"/><path d="{mlines}" fill="{WHT}"/></g>',
        sil_f(moon_d, 'sky', 'a30'))

    # gold craters: the near wall in shadow, a rim of gold that is heavier where it faces the light, a white lip
    # outside it on the lit side, and in the largest a central peak
    gold_parts, ink_parts, white_parts = [], [], []
    toward = np.array([0.6, -0.8])
    toward /= np.linalg.norm(toward)
    INKD = '#081A55'
    for key in ('g1', 'g2', 'g3', 'g4', 'g5'):
        c, a, _ = named[key]
        rim_o = Polygon(sphere_ring(c, a * 1.07)).buffer(0)
        rs = math.sqrt(rim_o.area / math.pi)
        rim_o = affinity.translate(rim_o, *(toward * rs * 0.035))
        rim_i = Polygon(sphere_ring(c, a * 0.93)).buffer(0)
        rim_i = affinity.translate(rim_i, *(-toward * rs * 0.02))
        rim = rim_o.difference(rim_i)
        shadow = rim_i.difference(affinity.translate(rim_i, *(-toward * rs * 0.42))).buffer(-0.3)
        lip = Polygon(sphere_ring(c, a * 1.2)).buffer(0).difference(rim_o.buffer(0.7))
        lip = lip.difference(affinity.translate(lip, *(-toward * rs * 0.28))).buffer(-0.2)
        ink_parts.append(shape_d(shadow))
        white_parts.append(shape_d(lip))
        gold_parts.append(shape_d(rim))
        if key == 'g1':
            pk = Point(MC[0] + MR * c[0], MC[1] + MR * c[1])
            peak = pk.buffer(rs * 0.16, quad_segs=24)
            pk_sh = peak.difference(affinity.translate(peak, *(-toward * rs * 0.1)))
            gold_parts.append(shape_d(peak))
            ink_parts.append(shape_d(affinity.translate(pk_sh, *(-toward * rs * 0.12))))
    small_floor, small_shadow, small_wall = [], [], []
    for c, a, _ in craters[len(named):]:
        e = Polygon(sphere_ring(c, a)).buffer(0)
        rs = math.sqrt(e.area / math.pi)
        small_floor.append(e.buffer(0.6))
        small_shadow.append(e.difference(affinity.translate(e, *(-toward * rs * 0.45))).buffer(-0.15))
        small_wall.append(e.difference(affinity.translate(e, *(toward * rs * 0.3))).buffer(-0.15))
    ink_parts.append(shape_d(unary_union(small_shadow)))
    white_parts.append(shape_d(unary_union(small_wall)))
    # the young crater: rays thrown along great circles, long and short in turn, and an eight-pointed gold star at its
    # heart round a black floor
    c, a, _ = named['rays']

    def ray(bear, length, w0):
        P = great_path(c, bear, length, 24)
        left, right = [], []
        for j, (_, _, p_, d_) in enumerate(P):
            t = j / (len(P) - 1)
            side = np.cross(p_, d_)
            ww = w0 * (1 - t) ** 1.6 * min(1.0, 0.35 + t * 5)
            left.append((MC[0] + MR * (p_ + side * ww)[0], MC[1] + MR * (p_ + side * ww)[1]))
            right.append((MC[0] + MR * (p_ - side * ww)[0], MC[1] + MR * (p_ - side * ww)[1]))
        return Polygon(left + right[::-1]).buffer(0)
    pattern = (1.0, 0.42, 0.66, 0.38, 0.84, 0.4, 0.58, 0.36)
    rays = unary_union([ray(2 * math.pi * i / 40 + 0.05, a * (3.2 + 7.6 * pattern[i % 8]), a * (0.07 + 0.04 * pattern[i % 8]))
                        for i in range(40)])
    core = Polygon(sphere_ring(c, a * 0.95)).buffer(0)
    white_parts.append(shape_d(rays.difference(core)))
    star8 = unary_union([ray(math.pi / 4 * i - 0.1, a * (2.5 if i % 2 == 0 else 1.55), a * 0.26) for i in range(8)]).difference(core)
    floor = Polygon(sphere_ring(c, a * 0.62)).buffer(0)
    ray_rim = Polygon(sphere_ring(c, a * 1.04)).buffer(0).difference(Polygon(sphere_ring(c, a * 0.9)).buffer(0))
    gold_parts += [shape_d(star8), shape_d(ray_rim)]
    ink_parts.append(shape_d(floor))
    # a chain of small craters in rainbow foil, one after another along a great circle, each smaller than the last
    cat_c, cat_b = to_sphere(690, 520), 2.35
    chain = []
    for j, (dist_, r_) in enumerate(((0.0, 3.4), (0.024, 2.9), (0.045, 2.5), (0.063, 2.1), (0.078, 1.75), (0.09, 1.45))):
        q = great_path(cat_c, cat_b, max(dist_, 1e-4), 2)[-1]
        chain.append((q[0], q[1], r_))
    chain_d = ''.join(circle_d(x, y, r_) for x, y, r_ in chain)
    chain_rim = ''.join(circle_d(x - toward[0] * 0.35, y - toward[1] * 0.35, r_ + 0.45) for x, y, r_ in chain)
    gd_, wd_, id_ = ''.join(gold_parts), ''.join(white_parts), ''.join(ink_parts)
    floor_d = shape_d(unary_union(small_floor))
    add(f'<g clip-path="url(#moon-clip)"><path d="{floor_d}" fill="url(#g-moon)"/>'
        f'<path d="{wd_}" fill="{WHT}"/><path d="{id_}" fill="{INKD}"/>'
        f'<path d="{gd_}" fill="url(#g-gold-u)"/><path d="{chain_rim}" fill="{INKD}"/>'
        f'<path d="{chain_d}" fill="url(#g-holo-u)" stroke="#FFFFFF" stroke-width=".45"/></g>',
        sil_f(floor_d, 'sky', 'a30') + sil_f(id_) + sil_f(gd_, 'gold') + sil_f(chain_rim) + sil_f(chain_d, 'holo'))

    # ── 2b · a white body in front of the moon, its lower limb shaded in gold ────────────
    wb_vis = WBODY.intersection(CUT).difference(unary_union([WHEEL, LIMB2]).buffer(-1.0))
    wb_d = shape_d(wb_vis)
    # lit from above and a little right, so its limb turns away into gold, then brown, at the lower left
    sh_c = (WB_C[0] + 9, WB_C[1] - 30)
    band = WBODY.difference(disc(sh_c, WB_R - 2, 200)).intersection(wb_vis)
    term = LineString(disc(sh_c, WB_R - 2, 200).exterior.coords).intersection(WBODY.buffer(-0.8)).intersection(wb_vis)
    # the limb engraved: arcs that run with the curve, each heavier than the one inside it, every one coming to a
    # point at both ends where the crescent narrows
    arcs = []
    for i in range(1, 12):
        t_ = i / 12
        ring = disc((WB_C[0] + 9 * t_, WB_C[1] - 30 * t_), WB_R - 2 * t_, 240).exterior
        for piece in lines(LineString(ring.coords).intersection(band.buffer(-0.7))):
            arcs.append((np.asarray(piece.coords), 1 - t_))
    hatch_d = ''.join(ribbon_d([pts], lambda q, k=k: np.full(len(q), 0.3 + 0.75 * k ** 1.2), ds=1.0, entry=14)
                      for pts, k in arcs)
    DEFS.append(f'<radialGradient id="g-wb" cx="{WB_C[0] + 30}" cy="{WB_C[1] - 70}" r="{WB_R * 1.5}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#FFFFFF"/><stop offset=".55" stop-color="#F5F4FA"/><stop offset="1" stop-color="#DCDDE8"/></radialGradient>')
    DEFS.append(f'<radialGradient id="g-limb" cx="{sh_c[0]}" cy="{sh_c[1]}" r="{WB_R + 32}" gradientUnits="userSpaceOnUse">'
                f'<stop offset="{(WB_R - 4) / (WB_R + 32):.3f}" stop-color="#F7E3A6"/><stop offset="{(WB_R + 6) / (WB_R + 32):.3f}" stop-color="#E2B65C"/>'
                f'<stop offset="{(WB_R + 18) / (WB_R + 32):.3f}" stop-color="#C38E36"/><stop offset="1" stop-color="#A06C22"/></radialGradient>')
    add(f'<path d="{wb_d}" fill="url(#g-wb)"/><path d="{shape_d(band)}" fill="url(#g-limb)"/>'
        f'<path d="{hatch_d}" fill="#6E4511" fill-opacity=".85"/>'
        f'<path d="{lines_d(term)}" stroke="url(#g-gold-u)" stroke-width="1.6" fill="none"/>',
        sil_f(wb_d, 'pearl') + sil_f(shape_d(band), 'gold') + sil_f(hatch_d) + sil_s(lines_d(term), 1.6, 'gold'))

    # ── 3 · the star wheel: silver turned on a lathe ──────────────────────────────────────
    wheel_d = circle_d(DC[0], DC[1], DR)
    DEFS.append(f'<clipPath id="disc-clip"><path d="{wheel_d}"/></clipPath>')
    lathe = {}
    for r_ in np.arange(2.0, DR, 1.0):
        v = rng.normal()
        k = int(np.clip(round(v * 1.7), -4, 4))
        if k:
            lathe.setdefault(k, []).append(circle_d(DC[0], DC[1], r_ + rng.uniform(-.25, .25)))
    ll = ''.join(f'<path d="{"".join(ds)}" stroke="{"#A8BCFF" if k > 0 else "#020717"}" stroke-opacity="{abs(k) * (0.035 if k > 0 else 0.05):.3f}" stroke-width="0.7" fill="none"/>'
                 for k, ds in sorted(lathe.items()))
    # turned metal catches the light in a bow tie through its centre, and goes grey across it: each a stack of thin
    # slices, wider ones fainter, so the sheen falls away smoothly with the angle and has no edge
    axis_ = -38

    def sheen(o_list, sigma, n_):
        hs = [sigma * math.sqrt(math.log(n_ / k)) for k in range(1, n_)]
        return ''.join(wedge_d(DC, DR, axis_ + o - h, axis_ + o + h) for o in o_list for h in hs)
    bow = sheen((0, 180), 13.0, 22)
    dim = sheen((90, 270), 20.0, 12)
    add(f'<g clip-path="url(#disc-clip)"><path d="{wheel_d}" fill="url(#g-lathe)"/>'
        f'<path d="{dim}" fill="#02061A" fill-opacity=".03"/><path d="{bow}" fill="url(#g-turn)" fill-opacity=".06"/>{ll}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".06"/></g>'
        f'<path d="{wheel_d}" stroke="{SILVER}" stroke-opacity=".8" stroke-width="1.1" fill="none"/>',
        sil_f(wheel_d, 'wheel'))

    # ── what stands in front of the silver, so the stars can stay clear of it ─────────────
    goat_gx = LX + 22
    goat = box(goat_gx + GOAT_CELL, LY - 13 * GOAT_CELL, goat_gx + 14 * GOAT_CELL, LY)
    logo_sh = logo_shape(LX, LY, LW).buffer(0)
    # closed over its counters and the gaps between its letters, so no star or line shows through the mark
    logo_hull = logo_sh.buffer(14).buffer(-9.5)
    arc_r = DR - 17.5
    arc_paths = arc_text('CXC × HACKATHON × WATERLOO', DC, arc_r, 7.0, 19.0, 'grot', 700, 0.34)
    arc_markup = ''.join(arc_paths)
    arc_shape = text_shape(arc_markup)

    # the clouds are built now, drawn later, so the stars know where they will be
    planet_vis = PLANET.intersection(CUT)

    # the cloud sits on the white body's left shoulder, over the wheel's limb; a paler one stands behind it
    cl_back = cloud(664, 262, 1.0, [(0, 0, 17, 200, 1.1), (26, -12, 21, 210, 1.2), (54, -4, 17, 230, 1.1), (74, 8, 12, 0, 0),
                                    (12, 12, 13, 0, 0), (40, 12, 14, 0, 0)])
    cl_main = cloud(606, 318, 1.08, [(-30, 6, 16, 150, -1.15), (-2, -10, 24, 190, 1.25), (36, -25, 28, 200, 1.3),
                                     (75, -13, 24, 215, 1.25), (104, 2, 17, 230, 1.15), (-14, 22, 14, 120, -1.1),
                                     (14, 25, 15, 0, 0), (43, 22, 15, 160, -1.05), (72, 23, 14, 0, 0), (100, 21, 13, 150, -1.0),
                                     (124, 13, 10, 200, 1.0)])
    # and in the lower left, where the sky comes down to the planet, a bank of them: a tall one standing at the rim
    # with a paler one behind it, a low one in the dip, and one drifting across the planet's limb, none of them out
    # over the chart. Each is (its lobes, pale or not), back to front.
    low = [
        (cloud(46, 486, 0.82, LOW_A), True),
        (cloud(20, 548, 0.92, LOW_B), False),
        (cloud(176, 588, 0.66, LOW_D), False),
        (cloud(196, 664, 0.86, LOW_E), False),
    ]
    cloud_shape = unary_union([cl_main[0], cl_back[0]] + [c_[0][0] for c_ in low]).buffer(3)
    by_rim = CUT.difference(Point(CX, CY).buffer(R - RIM - 3, quad_segs=128))

    front = unary_union([
        logo_hull, goat.buffer(4), arc_shape.buffer(3.5),
        CRES1.buffer(2), CRES2.buffer(2), planet_vis.buffer(3), cloud_shape,
        by_rim,
    ])
    silver = unary_union([CUT.difference(MOON).difference(WBODY), WHEEL]).difference(front)

    # ── 4 · the stars, embossed through the foil ──────────────────────────────────────────
    # everything on the chart stays inside the hour ring and clear of what stands in front of it
    chart = Point(*DC).buffer(DR - 16, quad_segs=180).intersection(silver)
    stars, cons, _, mw = sky()
    # the Milky Way, engraved: lines that follow the galaxy's own latitude across the wheel, swelling where it is
    # brightest and coming to a point at its edges
    bands = []
    for f in mw:
        g = None
        for poly_ in f:
            for ring in poly_:
                pts = [project(ra % 360, dec) for ra, dec in ring if dec > -70]
                if len(pts) < 3:
                    continue
                p_ = Polygon(pts).buffer(0)
                g = p_ if g is None else g.symmetric_difference(p_)
        if g is not None:
            bands.append(g)
    st_ = 1.0
    x0, y0, x1, y1 = chart.bounds
    gx_, gy_ = np.arange(x0 - 4, x1 + 4, st_), np.arange(y0 - 4, y1 + 4, st_)
    GX, GY = np.meshgrid(gx_, gy_)
    lev = sum(contains_xy(g, GX, GY).astype(float) for g in bands) / max(1, len(bands))
    lev = gaussian_filter(lev, 4.0 / st_)
    dx_, dy_ = GX - DC[0], GY - DC[1]
    dec_ = np.radians(90 - np.degrees(2 * np.arctan(np.hypot(dx_, dy_) / (2 * K))))
    ra_ = np.radians(LST + np.degrees(np.arctan2(dx_, -dy_)))
    a_ngp, d_ngp = math.radians(192.859), math.radians(27.128)
    gal_b = np.degrees(np.arcsin(np.sin(dec_) * math.sin(d_ngp) + np.cos(dec_) * math.cos(d_ngp) * np.cos(ra_ - a_ngp)))
    inside = contains_xy(chart.buffer(-2), GX, GY) & (lev > 0.02)
    runs = []
    for lv in np.arange(-40, 40.01, 1.15):
        for cnt in measure.find_contours(np.where(inside, gal_b, np.nan), lv):
            if len(cnt) > 4:
                runs.append(np.column_stack([gx_[0] + cnt[:, 1] * st_, gy_[0] + cnt[:, 0] * st_]))

    def mw_w(q):
        v = map_coordinates(lev, [(q[:, 1] - gy_[0]) / st_, (q[:, 0] - gx_[0]) / st_], order=1, mode='nearest')
        return 1.35 * np.clip(v, 0, 1) ** 0.9
    mw_d = ribbon_d(runs, mw_w, ds=1.2, w_min=0.16, entry=5)
    # under the engraving the night ink lightens in a few soft steps where the galaxy is brightest, so the band glows
    glow = np.pad(gaussian_filter(lev, 10.0 / st_), 1)
    dial_in = Point(*DC).buffer(DR - 2, quad_segs=160)
    glow_d = []
    for lv in (0.06, 0.16, 0.28, 0.42, 0.58):
        g = None
        for cnt in measure.find_contours(glow, lv):
            if len(cnt) > 8:
                p_ = Polygon(np.column_stack([gx_[0] + (cnt[:, 1] - 1) * st_, gy_[0] + (cnt[:, 0] - 1) * st_])).buffer(0)
                g = p_ if g is None else g.symmetric_difference(p_)
        if g is not None:
            glow_d.append(shape_d(g.simplify(0.4).intersection(dial_in), 1))

    # constellation figures
    star_xy = np.array([(ra % 360, dec) for ra, dec, _ in stars])
    star_mag = np.array([m for _, _, m in stars])

    def mag_at(ra, dec):
        d = np.hypot((star_xy[:, 0] - ra % 360 + 180) % 360 - 180, star_xy[:, 1] - dec)
        i = int(np.argmin(d))
        return star_mag[i] if d[i] < 0.08 else 4.5

    def size(m):                              # five classes, as a chart's key would give them
        return 5.4 if m < 0.5 else 4.4 if m < 1.5 else 3.5 if m < 2.5 else 2.8 if m < 3.5 else 2.2
    GAP = 1.8
    segs, fig_stars = [], {}
    for strands in cons.values():
        for strand in strands:
            for (ra1, d1), (ra2, d2) in zip(strand, strand[1:]):
                p1, p2 = project(ra1 % 360, d1), project(ra2 % 360, d2)
                if math.dist(p1, DC) > DR + 200 and math.dist(p2, DC) > DR + 200:
                    continue
                m1, m2 = mag_at(ra1, d1), mag_at(ra2, d2)
                k1, k2 = (round(p1[0], 2), round(p1[1], 2)), (round(p2[0], 2), round(p2[1], 2))
                fig_stars[k1], fig_stars[k2] = m1, m2
                segs.append((k1, k2))
    # the stars: the figures' own, and every other star brighter than 3.6; where two would touch, the brighter wins
    cand = dict(fig_stars)
    for (ra, dec), m in zip(star_xy, star_mag):
        if m <= 3.6:
            p = project(ra, dec)
            if math.dist(p, DC) < DR:
                cand.setdefault((round(p[0], 2), round(p[1], 2)), m)
    pl = [(project(ra, dec), m) for ra, dec, m in PLEIADES]
    pc_ = np.mean([p for p, _ in pl], axis=0)
    cand = {k: v for k, v in cand.items() if math.dist(k, pc_) > 12}
    shown, alias, srad = {}, {}, {}
    for (x, y), m in sorted(cand.items(), key=lambda kv: kv[1]):
        r_ = size(m)
        if math.dist((x, y), DC) < 7.5 + r_ + 3:          # Polaris, and anything on top of it: the rivet stands for them
            alias[(x, y)] = 'rivet'
            continue
        while r_ > 2.6 and not chart.contains(Point(x, y).buffer(r_ + 1.0)):
            r_ -= 0.4                                      # a bright star pressed against the type steps down a size
        if not chart.contains(Point(x, y).buffer(r_ + 1.0)):
            continue
        near = [q for q in shown if math.dist((x, y), q) < r_ + srad[q] + 2.5]
        if near:                                           # too close to a brighter one: that one stands for it
            alias[(x, y)] = near[0]
            continue
        shown[(x, y)], srad[(x, y)] = m, r_
    # the seven sisters, spread four times their true distance apart so each can be told from the next
    sisters = []
    for (px_, py_), m in pl:
        q = (pc_[0] + (px_ - pc_[0]) * 4.2, pc_[1] + (py_ - pc_[1]) * 4.2)
        if chart.contains(Point(q).buffer(2.5)):
            sisters.append((q[0], q[1], 1.75 if m < 3 else 1.3))
    # figure lines: hairlines that stop the same distance short of every star, and run only between stars that are shown
    def stand_off(k):
        k = alias.get(k, k)
        if k == 'rivet':
            return tuple(DC), 7.5 + GAP
        return k, (srad[k] + GAP if k in shown else 0)
    line_segs, done = [], set()
    for k1, k2 in segs:
        (k1, g1), (k2, g2) = stand_off(k1), stand_off(k2)
        if k1 == k2 or (k1, k2) in done or (k2, k1) in done:
            continue
        if any(not g and chart.contains(Point(k)) for k, g in ((k1, g1), (k2, g2))):
            continue                                       # a star with no room to be drawn takes its lines with it
        done.add((k1, k2))
        L = math.dist(k1, k2)
        if L <= g1 + g2 + 4:
            continue
        ux, uy = (k2[0] - k1[0]) / L, (k2[1] - k1[1]) / L
        seg = LineString([(k1[0] + ux * g1, k1[1] + uy * g1), (k2[0] - ux * g2, k2[1] - uy * g2)])
        for piece in lines(seg.intersection(chart.buffer(-1.5))):
            if piece.length >= 16 or (g1 and g2 and abs(piece.length - seg.length) < 0.05):
                line_segs.append(piece)
    fig_lines = MultiLineString(line_segs) if line_segs else LineString()
    star_body = [(x, y, srad[(x, y)]) for (x, y) in shown] + sisters
    ring_d = ''.join(circle_d(x, y, srad[(x, y)] + 2.3) for (x, y), m in shown.items()
                     if m < 1.6 and chart.contains(Point(x, y).buffer(srad[(x, y)] + 3)))
    # the brightest catch the light: a fine gold cross, long and short, behind the star. Its arms may reach to the
    # gold edge of the rim, but over nothing else.
    rim_gap = Point(CX, CY).buffer(R - RIM - 1, quad_segs=128).difference(Point(CX, CY).buffer(R - RIM - 3, quad_segs=128))
    glints = ''.join(sparkle_d(x, y, srad[(x, y)] * 3.6, 0.06) + sparkle_d(x, y, srad[(x, y)] * 1.9, 0.08, 45)
                     for (x, y), m in shown.items()
                     if m < 0.6 and chart.union(rim_gap).contains(Point(x, y).buffer(srad[(x, y)] * 3.6 + 1)))
    star_d = ''.join(circle_d(x, y, r_) for x, y, r_ in star_body)
    star_sh = ''.join(circle_d(x + .42, y + .52, r_ + .25) for x, y, r_ in star_body)
    star_hl = ''.join(circle_d(x - .3, y - .38, r_) for x, y, r_ in star_body)
    # each pressed disc holds a point of bare light, up and to the left of its middle
    star_core = ''.join(circle_d(x - r_ * .2, y - r_ * .24, r_ * .42) for x, y, r_ in star_body if r_ >= 2.2)
    # the bright ones light the ink round them, the way a star lights the air
    halos = ''.join(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{f2(srad[(x, y)] * (5.2 if m < 0.6 else 3.8))}" fill="url(#g-halo)"/>'
                    for (x, y), m in shown.items() if m < 1.6)
    # and behind the figures, the fainter stars, as fine points of bare silver, the way the eye finds them after a while
    faint = []
    fig_buf = fig_lines.buffer(2.2) if not fig_lines.is_empty else Point(-999, -999)
    room = chart.buffer(-2.0)
    for (ra, dec), m in sorted(zip(star_xy.tolist(), star_mag.tolist()), key=lambda t: t[1]):
        if not 3.6 < m <= 4.75:
            continue
        x, y = project(ra, dec)
        if (round(x, 2), round(y, 2)) in fig_stars or not room.contains(Point(x, y)) or fig_buf.contains(Point(x, y)):
            continue
        if any(math.dist((x, y), q) < srad[q] + 3.2 for q in shown) or any(math.dist((x, y), q[:2]) < 3.6 for q in faint):
            continue
        if math.dist(pc_, (x, y)) < 30:
            continue
        faint.append((x, y, 1.0 + 0.4 * (4.75 - m)))
    faint_d = ''.join(circle_d(x, y, r_) for x, y, r_ in faint)

    # the wheel's hour ring and its rivet: Polaris
    ticks = []
    for i in range(24 * 6):
        ph = math.radians(i * 2.5 + (0 - LST) % 2.5)
        L = 9.0 if i % 6 == 0 else (5.5 if i % 3 == 0 else 3.2)
        r1 = DR - 3.5
        a_ = LineString([(DC[0] + (r1 - L) * math.sin(ph), DC[1] - (r1 - L) * math.cos(ph)),
                         (DC[0] + r1 * math.sin(ph), DC[1] - r1 * math.cos(ph))])
        ticks.append(a_)
    tick_g = MultiLineString(ticks).intersection(silver)
    ring_r = DR - 3.5
    hour_ring = LineString(Point(*DC).buffer(ring_r, quad_segs=180).exterior.coords).intersection(silver)
    rivet = (circle_d(DC[0], DC[1], 7.5), circle_d(DC[0], DC[1], 3.9))
    FL = 1.1
    con_art = (''.join(f'<path d="{d_}" fill="#7393F2" fill-opacity=".1" fill-rule="evenodd"/>' for d_ in glow_d)
               + f'<path d="{mw_d}" fill="url(#g-star)" fill-opacity=".85"/>'
               + f'<path d="{faint_d}" fill="{SILVER}"/>' + halos
               + emboss(lines_d(fig_lines), FL) + emboss(lines_d(hour_ring) + lines_d(tick_g), 0.9)
               + emboss(ring_d, 0.55) + emboss(rivet[0], 1.3)
               + f'<path d="{rivet[1]}" fill="#01041A" fill-opacity=".7" transform="translate(.42 .52)"/>'
               + f'<path d="{rivet[1]}" fill="#FFFFFF" transform="translate(-.3 -.38)"/><path d="{rivet[1]}" fill="url(#g-star)"/>'
               + f'<path d="{glints}" fill="url(#g-gold-u)"/>'
               + f'<path d="{star_sh}" fill="#01041A" fill-opacity=".7"/><path d="{star_hl}" fill="#FFFFFF"/>'
               + f'<path d="{star_d}" fill="url(#g-star)"/><path d="{star_core}" fill="#FFFFFF" fill-opacity=".92"/>')
    con_sil = (sil_f(mw_d, 'holo') + sil_f(faint_d, 'wheel') + sil_s(lines_d(fig_lines), FL, 'holo')
               + sil_s(lines_d(hour_ring) + lines_d(tick_g), 0.9, 'holo') + sil_s(ring_d, 0.55, 'holo')
               + sil_f(glints, 'gold') + sil_f(star_d + rivet[1], 'holo') + sil_s(rivet[0], 1.2, 'holo'))
    add(con_art, con_sil)
    # the emboss: every raised line again, as light and as shadow, for the page to slide apart
    EMB.append(f'<path d="{lines_d(fig_lines)}" stroke-width="{FL}" fill="none" stroke-linecap="round"/>'
               f'<path d="{lines_d(hour_ring)}{lines_d(tick_g)}" stroke-width=".9" fill="none"/>'
               f'<path d="{ring_d}" stroke-width=".55" fill="none"/>'
               f'<path d="{star_d}" stroke-width=".6" fill="none"/>'
               f'<path d="{rivet[0]}" stroke-width="1.3" fill="none"/>')

    # ── 5 · the limb of the wheel: a pearl crescent, and a fainter one past it ────────────
    c2 = shape_d(CRES2)
    c1 = shape_d(CRES1)
    cres_lines = []
    for i in range(1, 9):
        t_ = i / 9
        cc = (DC[0] + (CRES1_C[0] - DC[0]) * t_, DC[1] + (CRES1_C[1] - DC[1]) * t_)
        ring = LineString(Point(*cc).buffer(DR + 3 * t_, quad_segs=180).exterior.coords).intersection(CRES1.buffer(-0.5))
        cres_lines.append(lines_d(ring))
    DEFS.append(f'<clipPath id="cres2-clip"><path d="{c2}"/></clipPath>')
    add(f'<path d="{c2}" fill="url(#g-cres2)"/><g clip-path="url(#cres2-clip)">{bl_night}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".12"/></g>', sil_f(c2, 'sky'))
    # the near one in rainbow foil, running teal to violet round the curve the way the light comes off it
    DEFS.append(f'<linearGradient id="g-cres1" x1="{DC[0] + 120}" y1="{DC[1] - 330}" x2="{DC[0] + 250}" y2="{DC[1] + 260}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#E9F4FF"/><stop offset=".22" stop-color="#BFEFF0"/><stop offset=".42" stop-color="#9FD8F7"/>'
                '<stop offset=".6" stop-color="#C2C3F6"/><stop offset=".78" stop-color="#EBC8EA"/><stop offset="1" stop-color="#F6E6F0"/></linearGradient>')
    add(f'<path d="{c1}" fill="url(#g-cres1)"/>'
        f'<path d="{"".join(cres_lines)}" stroke="#FFFFFF" stroke-width=".5" stroke-opacity=".55" fill="none"/>',
        sil_f(c1, 'holo'))

    # ── 6 · the planet rising at the bottom: rainbow foil, engraved in blue ────────────────
    pl_vis = planet_vis
    pl_d = shape_d(planet_vis)
    # a banded giant: lines of latitude round a tilted axis, crowded closer and cut heavier in its belts, heavier again
    # where the globe turns from the light, and parted round one storm, which turns in on itself as a single spiral
    p_axis = np.array([0.55, -0.62, -0.56])
    p_axis /= np.linalg.norm(p_axis)
    p_light = np.array([0.45, -0.7, 0.55])
    p_light /= np.linalg.norm(p_light)
    SP = 3.9
    BELTS = ((0.1, 0.028, 0.5), (0.27, 0.05, 0.75), (0.4, 0.018, 0.4), (0.6, 0.04, 0.65), (0.73, 0.016, 0.35))

    def belt(q):
        return sum(k * np.exp(-((q - q0) / bw) ** 2) for q0, bw, k in BELTS)

    def belt_int(q):
        return sum(k * bw * math.sqrt(math.pi) / 2 * erf((q - q0) / bw) for q0, bw, k in BELTS)
    storm = to_sphere(352, 712, PC, PR)
    s_e1 = np.cross(p_axis, storm)
    s_e1 /= np.linalg.norm(s_e1)
    s_e2 = np.cross(storm, s_e1)
    S_A, S_B = 0.085, 0.042

    def storm_r(P):
        return np.sqrt(((P - storm) @ s_e1 / S_A) ** 2 + ((P - storm) @ s_e2 / S_B) ** 2)
    f_storm = (storm @ p_axis + belt_int(storm @ p_axis)) * PR / SP

    def planet_fn(X, Y, u, v, w, step):
        P = np.stack([u, v, w], -1)
        q = P @ p_axis
        f = (q + belt_int(q)) * PR / SP
        m = np.exp(-(storm_r(P) / 1.08) ** 6)
        f = f + m * (math.floor(f_storm) + 0.5 - f)
        return f, np.clip(P @ p_light, 0, 1)

    def p_sphere(x, y):
        u, v = (np.asarray(x) - PC[0]) / PR, (np.asarray(y) - PC[1]) / PR
        return np.stack([u, v, np.sqrt(np.clip(1 - u * u - v * v, 0, 1))], -1)

    def pl_width(q):
        P = p_sphere(q[:, 0], q[:, 1])
        return 0.2 + 1.05 * (1 - pl_read(q[:, 0], q[:, 1])) ** 1.5 + 0.6 * belt(P @ p_axis)
    pruns, pl_read = field_lines(pl_vis, PC, PR, planet_fn)
    t_ = np.linspace(0, 1, 900)
    r_ = 0.92 - 0.8 * t_
    ang = 2 * math.pi * 3.25 * t_ + 0.6
    sp_P = storm + (r_ * np.cos(ang))[:, None] * S_A * s_e1 + (r_ * np.sin(ang))[:, None] * S_B * s_e2
    sp_P /= np.linalg.norm(sp_P, axis=1)[:, None]
    spiral = np.column_stack([PC[0] + PR * sp_P[:, 0], PC[1] + PR * sp_P[:, 1]])
    pl_lines = ribbon_d(pruns, pl_width, ds=1.3) + ribbon_d([spiral], lambda q: 0.35 + 0.9 * np.sin(np.pi * np.clip(
        np.arange(len(q)) / max(1, len(q) - 1), 0, 1)) ** 0.6, ds=0.8, entry=6)

    pl_rim_in = disc((PC[0] - 6, PC[1] + 8), PR - 0.5, 160)
    pl_rim = PLANET.difference(pl_rim_in).intersection(CUT)
    DEFS.append('<linearGradient id="g-planet" x1="20" y1="640" x2="470" y2="820" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#FFB98E"/><stop offset=".18" stop-color="#FFE27C"/><stop offset=".36" stop-color="#BDF0A6"/>'
                '<stop offset=".54" stop-color="#8ED9F6"/><stop offset=".72" stop-color="#B7A9FB"/><stop offset=".88" stop-color="#F7B0D6"/>'
                '<stop offset="1" stop-color="#FFC59E"/></linearGradient>')
    DEFS.append(f'<clipPath id="planet-clip"><path d="{pl_d}"/></clipPath>')
    add(f'<g clip-path="url(#planet-clip)"><path d="{pl_d}" fill="url(#g-planet)"/>'
        f'<path d="{pl_lines}" fill="#2347BE"/>'
        f'<path d="{shape_d(pl_rim)}" fill="#ffffff" fill-opacity=".9"/></g>',
        sil_f(pl_d, 'holo') + sil_f(pl_lines) + sil_f(shape_d(pl_rim), 'pearl'))

    # ── 7 · clouds: rainbow film, edged twice in gold, every lobe curled ───────────────────
    DEFS.append('<linearGradient id="g-cloud" x1="560" y1="250" x2="760" y2="370" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#EAF0FF"/><stop offset=".25" stop-color="#DCD5FA"/><stop offset=".5" stop-color="#D3EEF8"/>'
                '<stop offset=".72" stop-color="#F4E1F1"/><stop offset="1" stop-color="#DCE6FF"/></linearGradient>')
    DEFS.append('<linearGradient id="g-cloud-low" x1="0" y1="440" x2="330" y2="720" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#DCE6FF"/><stop offset=".3" stop-color="#F4E1F1"/><stop offset=".55" stop-color="#D3EEF8"/>'
                '<stop offset=".8" stop-color="#DCD5FA"/><stop offset="1" stop-color="#EAF0FF"/></linearGradient>')
    DEFS.append(f'<clipPath id="rim-cut"><circle cx="400" cy="400" r="{R - RIM}"/></clipPath>')
    cl_art, cl_sil = [], []
    for k, ((shape, curls, beads), back) in enumerate([(cl_back, True), (cl_main, False)] + low):
        sd = shape_d(shape)
        inner = shape.buffer(-INSET * (1.0 if back else 1.08), quad_segs=24)
        w_out, w_in, w_sp, op = (1.5, 0.65, 1.4, '1') if back else (2.2, 0.8, 1.9, '1')
        cut = unary_union([curl_d(c_, w_in, w_sp, b_[2]) for c_, b_ in zip(curls, beads)]).intersection(shape.buffer(-1.2))
        cud = shape_d(cut)
        ind = lines_d(MultiLineString([LineString(r.coords) for pg in polys(inner) for r in [pg.exterior]]))
        fill = 'url(#g-pearl)' if back else ('url(#g-cloud)' if k < 2 else 'url(#g-cloud-low)')
        cl_art.append(f'<g opacity="{op}"><path d="{sd}" fill="{fill}"/>'
                      f'<path d="{ind}" stroke="url(#g-gold-u)" stroke-width="{w_in}" fill="none" stroke-linejoin="round"/>'
                      f'<path d="{cud}" fill="url(#g-gold-u)"/>'
                      f'<path d="{sd}" stroke="url(#g-gold-u)" stroke-width="{w_out}" fill="none" stroke-linejoin="round"/></g>')
        cl_sil.append(sil_f(sd, 'pearl' if back else 'film') + sil_s(ind, w_in, 'gold') + sil_f(cud, 'gold')
                      + sil_s(sd, w_out, 'gold'))
    add(f'<g clip-path="url(#rim-cut)">{"".join(cl_art)}</g>', ''.join(cl_sil))

    # ── 8 · gold foil type round the limb ─────────────────────────────────────────────────
    add(f'<g fill="url(#g-gold-u)">{arc_markup}</g>', arc_markup.replace('<path ', '<path class="f f-gold" '))

    # ── 9 · the mark and the goat ───────────────────────────────────────────────────────
    # The mark keeps its own outline and its own blue, and is cut the way everything else here is: engraved across in
    # rippling lines of rainbow foil, each a beat behind the one above, so the ripples run on a slant like the swell
    # below them; the lines swell toward the light, which falls from the upper left, and come to a point short of the
    # edge, so a rim of solid blue holds each letter; the whole edged in a fine line of gold. The goat stands on it
    # in gold foil.
    ld = logo_d(LX, LY, LW)
    L_GAP, L_RIM = 2.3, 2.4
    inset = logo_sh.buffer(-L_RIM)
    rows = []
    xs_ = np.arange(LX - 6, LX + LW + 6, 0.8)
    for k, y in enumerate(np.arange(LY + L_RIM - 2 * L_GAP, LY + LH + 2 * L_GAP, L_GAP)):
        ys_ = y + 0.45 * L_GAP * np.sin(2 * np.pi * (xs_ - LX) / 26.0 + k * 0.32)     # ripples a beat apart
        rows += [np.asarray(ln.coords) for ln in lines(LineString(np.column_stack([xs_, ys_])).intersection(inset))]

    def logo_lit(q):
        t = np.clip(0.45 * (q[:, 0] - LX) / LW + 0.55 * (q[:, 1] - LY) / LH, 0, 1)
        return L_GAP * (0.08 + 0.34 * (1 - t) ** 1.3)
    rows_d = ribbon_d(rows, logo_lit, ds=1.0, w_min=0.14, entry=2.5)
    DEFS.append(f'<linearGradient id="g-logo-holo" x1="{LX}" y1="{LY}" x2="{LX + LW}" y2="{LY + LH}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#86D3F2"/><stop offset=".2" stop-color="#9DB4F7"/><stop offset=".38" stop-color="#BBA6F2"/>'
                '<stop offset=".55" stop-color="#EDB1DA"/><stop offset=".72" stop-color="#F4CDA2"/><stop offset=".86" stop-color="#A6E3C9"/>'
                '<stop offset="1" stop-color="#86D3F2"/></linearGradient>')
    goat_d = re.search(r' d="([^"]+)"', pixel_goat(goat_gx, LY + 0.01, GOAT_CELL, BLUE)).group(1)
    add(f'<path d="{ld}" fill="#01041A" fill-opacity=".55" stroke="#01041A" stroke-opacity=".55" stroke-width="2.4" stroke-linejoin="round" transform="translate(1.6 2.6)"/>'
        f'<path d="{goat_d}" fill="#01041A" fill-opacity=".55" transform="translate(1.2 2)"/>'
        f'<path d="{ld}" fill="{BLUE}"/><path d="{rows_d}" fill="url(#g-logo-holo)"/>'
        f'<path d="{ld}" stroke="url(#g-gold)" stroke-width="2.1" fill="none" stroke-linejoin="round"/>'
        f'<path d="{goat_d}" fill="url(#g-gold)"/>',
        sil_f(ld) + sil_f(rows_d, 'holo') + sil_s(ld, 2.1, 'gold') + sil_f(goat_d, 'gold'))

    # ── 10 · sparkles ─────────────────────────────────────────────────────────────────────
    # only in the open sky past the wheel, and one on the moon; none among the stars, where they would pass for stars
    spk_h, spk_g = [], []
    for x, y, r_, kind in ((543, 58, 10, 'h'), (609, 87, 5, 'g'), (689, 162, 6.5, 'g'), (763, 304, 5, 'g'),
                           (474, 604, 8, 'h'), (640, 132, 3.4, 'g'), (604, 178, 2.8, 'h'), (668, 74, 2.6, 'g')):
        (spk_h if kind == 'h' else spk_g).append(twinkle_d(x, y, r_))
    hd, gd = ''.join(spk_h), ''.join(spk_g)
    add(f'<path d="{hd}" fill="url(#g-holo-u)" stroke="#ffffff" stroke-width=".5"/><path d="{gd}" fill="url(#g-gold-u)"/>',
        sil_f(hd, 'holo') + sil_f(gd, 'gold'))

    # ── 11 · the blue edge: engraved like the mark, and edged in gold ─────────────────────
    # A band of CXC blue, the mark's own, cut with three lines of rainbow foil that weave round it the way the border
    # of a banknote does. Like the mark's, they swell toward the light, from the upper left, and thin away from it.
    # A fine line of gold edges it on the inside. Past the weave the blue runs on, plain, into the bleed, so a cut
    # that wanders a little only takes some plain blue.
    r_in, r_out = R - RIM, R - 4.5                               # the band the weave runs in
    rc, amp, wave = (r_in + 2.4 + r_out) / 2, (r_out - r_in - 2.4) / 2 - 1.0, 120
    th = np.linspace(0, 2 * np.pi, wave * 16, endpoint=False)
    lit = 0.5 + 0.5 * np.cos(th - np.radians(225))                 # 1 facing the light, 0 turned from it
    weave = []
    for i in range(3):
        rr = rc + amp * np.sin(wave * th + 2 * np.pi * i / 3)
        dr = amp * wave * np.cos(wave * th + 2 * np.pi * i / 3)
        P = np.column_stack([CX + rr * np.cos(th), CY + rr * np.sin(th)])
        T = np.column_stack([dr * np.cos(th) - rr * np.sin(th), dr * np.sin(th) + rr * np.cos(th)])
        T /= np.linalg.norm(T, axis=1)[:, None]
        Nn = np.column_stack([-T[:, 1], T[:, 0]]) * ((0.42 + 0.78 * lit ** 1.2) / 2)[:, None]
        weave.append(pts_d(P + Nn, True, 1) + pts_d((P - Nn)[::-1], True, 1))
    weave_d = ''.join(weave)
    DEFS.append('<linearGradient id="g-rim-holo" x1="0" y1="0" x2="800" y2="800" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#86D3F2"/><stop offset=".1" stop-color="#BBA6F2"/><stop offset=".2" stop-color="#EDB1DA"/>'
                '<stop offset=".3" stop-color="#F4CDA2"/><stop offset=".4" stop-color="#A6E3C9"/><stop offset=".5" stop-color="#86D3F2"/>'
                '<stop offset=".6" stop-color="#BBA6F2"/><stop offset=".7" stop-color="#EDB1DA"/><stop offset=".8" stop-color="#F4CDA2"/>'
                '<stop offset=".9" stop-color="#A6E3C9"/><stop offset="1" stop-color="#86D3F2"/></linearGradient>')
    edge_d = circle_d(CX, CY, R + BLEED) + circle_d(CX, CY, r_in)
    gold_d = circle_d(CX, CY, r_in + 0.9) + circle_d(CX, CY, r_in - 0.9)
    add(f'<path d="{edge_d}" fill="{BLUE}" fill-rule="evenodd"/><path d="{weave_d}" fill="url(#g-rim-holo)"/>'
        f'<path d="{gold_d}" fill="url(#g-gold-u)" fill-rule="evenodd"/>',
        sil_f(edge_d, None, None, 'evenodd') + sil_f(weave_d, 'holo') + sil_f(gold_d, 'gold', None, 'evenodd'))

    # ── the sticker ───────────────────────────────────────────────────────────────────────
    # every id gets the sticker's name in front, so nothing clashes with the other stickers on the page
    own = lambda m: re.sub(r'(id="|url\(#)', r'\1night-', m)  # noqa: E731
    sil = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800" width="800" height="800">'
           '<style>/*S*/</style><defs><mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="800" height="800">'
           f'<rect width="800" height="800" fill="#000"/>{"".join(SIL)}</mask></defs>'
           '<rect width="800" height="800" fill="#fff" mask="url(#m)"/></svg>')
    assert '</script' not in sil
    return dict(
        id='night', anchor='night', no='07', name='Night Shift', w=int(S), h=int(S), bleed=BLEED,
        art=own(f'<g clip-path="url(#bleed)">{"".join(ART)}</g>'), defs=own(''.join(DEFS)),
        cut=circle_d(CX, CY, R), cut_shape=CUT,
        kind='The foil', alt="Sticker 07: a round foil sticker of the night. A star wheel of turned silver under midnight blue, like a watch "
                                    'dial, shows the sky over Waterloo, its constellations raised in fine silver lines, their stars pressed in as '
                                    'pearly rainbow discs, the brightest haloed and glinting gold, fainter stars as points of silver, and the Milky Way '
                                    'glowing across it in rainbow lines, '
                                    'ringed in gold by the words CXC × HACKATHON × WATERLOO, with a '
                                    "rainbow band round its edge. Across it, the CXC logo in blue engraved with rippling rainbow lines and edged in gold, raised on its shadow, with a gold pixel goat. Behind it, a moon cut in white lines out of deep blue, with gold craters and one "
                                    'throwing white rays; a white body shading to gold at its edge, with a rainbow cloud edged in gold '
                                    'and curled in gold resting on it; a banded rainbow planet engraved in blue, with one spiral storm; and more '
                                    'clouds like it in the lower left, rainbow and pale, banked at the rim, trailing into the sky and '
                                    'drifting across the planet, all inside a blue rim woven round with rainbow lines and edged in gold.',
        live=dict(sil=sil, emb=''.join(EMB)),
    )
