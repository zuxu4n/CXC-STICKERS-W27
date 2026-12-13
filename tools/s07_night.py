"""07 · Night Shift: the foil, round, 80 mm across.

After the round foil stickers that space agencies hand out: a disc of silver with the stars raised in it, a moon
engraved in blue, gold craters, a cloud, a planet and waves, in foils that turn as the sticker does.

Here the disc is a star wheel set the way a planisphere is set: the pole at its rivet, the stars where they stand
over Waterloo, 43°28'N, on a February night near midnight. The figures are the real ones, from d3-celestial
(data/sky.json, cut down by data/sky_trim.py). The mark sits across the wheel in CXC blue, engraved in rippling
lines of rainbow foil and edged in gold, with the goat in gold foil on its first C. CXC × HACKATHON × WATERLOO runs
round the wheel's edge in gold.

The wheel is silver turned on a lathe, catching the light in a bow tie through its rivet that falls away without an
edge. Everything on it stays inside its hour ring. Its figures are raised hairlines that stop the same distance
short of every star; the stars are discs of rainbow foil pressed into it in five sizes, as a chart's key would give
them, the brightest ringed and the very brightest crossed by a fine gold glint; Polaris is the rivet; and the
Pleiades are drawn at four times their spread so the seven can be told apart. The Milky Way is engraved across it in
rainbow foil, along the galaxy's own latitude, its lines swelling where it is brightest. A band of rainbow foil runs
round its limb.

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
itself as a single spiral. Across the lower left the sea rises the way the old wave screens paint it: a tall wave
stands at the rim and curls to the right, the sea dips between rolling crests that lean the way they run, and a
second tall wave rises out of the dip and curls back to the left, so that between them they hold the stars in a
bowl; in front of the planet a breaker rolls across it. Each mass of water is its own blue, deeper toward the sea,
and carries lines of rainbow foil that run with it, each a set depth under the crest it follows, measured through
the water, so they climb a face into its curl and run down the slopes of a crest; they are heaviest near the top,
where the light catches it, and the edge of each is a fine line of gold. Where a crest breaks it wears foam: a froth
of small round pearl lobes, thickest in the middle of its run and thinning to nothing at both ends, with fingers that
drip from its underside, longer ones that reach on over the water at its leading edge and curl under, small blue
curls through the froth, and a gold edge round it all. Spray flies off the breaker in pearl drops.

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
from skimage.graph import MCP_Geometric

import lib
from lib import C, logo_d, logo_shape, n, pixel_goat

SKY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sky.json')

S = 800.0
CX = CY = 400.0
R = 400.0
RIM = 6.5                                  # the blue edge
BLEED = 20                                 # 2 mm of the blue edge past the cut

DC, DR = (238.0, 316.0), 330.0             # the star wheel
MC, MR = (736.0, 742.0), 424.0             # the moon
PC, PR = (196.0, 934.0), 306.0             # the rainbow planet

LAT = 43.47                                # Waterloo, 43°28'N 80°32'W
LST = 9.2 * 15                             # sidereal time, in degrees: a February night, near midnight
K = 112.0                                  # stereographic scale: the wheel's edge falls near dec −22

BLUE, BLUE_D, NAVY = C['blue'], C['blue_d'], C['navy']
INK = '#1546C8'                            # the moon's ink, between CXC blue and its dark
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

LW = 326.0
LX, LY = 125.0, 344.0                     # clear of the far wave, the goat looking up at the rivet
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


def emboss(d, w, body='#E3E6EB', ref=None):
    """A raised line on silver: its shadow below and to the right, its body, and light along its upper left edge."""
    return (f'<path d="{d}" stroke="#6E7584" stroke-opacity=".5" stroke-width="{f2(w + .3)}" fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate(.65 .8)"/>'
            f'<path d="{d}" stroke="#FFFFFF" stroke-width="{f2(w * .85)}" fill="none" stroke-linecap="round" stroke-linejoin="round" transform="translate(-.4 -.5)"/>'
            f'<path d="{d}" stroke="{body}" stroke-width="{f2(w * .8)}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')


def emboss_fill(d, body='#E9EBEF'):
    """Raised lettering: the same, for shapes that are filled."""
    return (f'<path d="{d}" fill="#6E7584" fill-opacity=".5" transform="translate(.6 .75)"/>'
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


# ── the sea ───────────────────────────────────────────────────────────────────────────────
# The sea fills the lower left the way a wave screen does: a tall wave stands at the left edge and curls toward the
# middle, crowned in foam; a second stands where the planet meets the moon and curls back toward the first; between
# them the sea drops into rolling peaks, the low point of the bowl where the stars show through; and in front of the
# planet the near sea breaks in foam along the rim. Each mass of water is cut with lines that run with it: in the
# tall waves they follow the face up into the curl, in the rolling ones they follow the peaks, the way a brush
# follows the water.
# For each mass, back to front: its top edge, as runs of points the line passes through (a new run is a corner); the
# stretch of that edge its lines run with (from, to: points on it), all of it if none; the gap between its lines;
# its ink; and its foam: caps on its crests (from, to, depth, lobe size), and spray (where, how far, how many).
SEA = (
    dict(edge=(((372, 720), (356, 650), (340, 588), (326, 536), (310, 502), (292, 484), (274, 478), (258, 482),
                (246, 492), (241, 506), (244, 518)),
               ((244, 518), (250, 510), (258, 506), (265, 512), (264, 530), (254, 552), (238, 572), (214, 588),
                (188, 598), (160, 606))),
         surf=((310, 502), (160, 606)), gap=6.2, tone='right',
         caps=(dict(at=((312, 504), (245, 495)), depth=13, lobe=3.6, claws=(4, 115, 9)),)),
    dict(edge=(((-30, 660), (-18, 520), (-6, 452), (12, 414), (34, 398), (58, 394), (78, 400), (92, 412), (98, 428),
                (95, 442), (89, 450)),
               ((89, 450), (84, 440), (76, 434), (68, 438), (63, 456), (61, 482), (64, 512), (74, 542), (92, 566),
                (118, 582), (150, 592), (184, 600), (214, 620))),
         surf=((12, 414), (214, 620)), gap=6.8, tone='left',
         caps=(dict(at=((-6, 452), (97, 434)), depth=24, lobe=4.2, claws=(5, 70, 12)),)),
    dict(edge=(((50, 650), (84, 606), (108, 580), (126, 566), (138, 559), (145, 564), (150, 577), (166, 585),
                (188, 575), (206, 563), (218, 556), (225, 561), (230, 575), (246, 596), (268, 622), (300, 660)),),
         gap=6.0, tone='mid',
         caps=(dict(at=((114, 576), (149, 572)), depth=7, lobe=3.0, claws=(3, 60, 6)),
               dict(at=((196, 570), (229, 569)), depth=7, lobe=3.0, claws=(3, 60, 6)))),
    dict(edge=(((40, 690), (70, 650), (96, 624), (116, 612), (130, 605), (137, 611), (142, 623), (164, 628),
                (186, 618), (204, 606), (216, 599), (223, 605), (228, 619), (252, 634), (296, 666), (340, 720)),),
         gap=5.8, tone='low',
         caps=(dict(at=((200, 609), (227, 612)), depth=6, lobe=2.8, claws=(2, 60, 5)),)),
    dict(edge=(((50, 712), (80, 680), (106, 660), (128, 648), (150, 644), (168, 650), (180, 662), (184, 676)),
               ((184, 676), (177, 671), (171, 676), (172, 690), (184, 704), (204, 712), (226, 712), (244, 704),
                (256, 697), (266, 699), (272, 710)),
               ((272, 710), (284, 728), (302, 750), (330, 776), (360, 800))),
         gap=6.4, tone='near',
         caps=(dict(at=((98, 666), (184, 672)), depth=17, lobe=3.8, claws=(5, 80, 11)),
               dict(at=((240, 706), (272, 708)), depth=8, lobe=3.0, claws=(3, 70, 7))),
         spray=(((200, 664), 26, 12), ((280, 694), 20, 8))),
)
N_BACK = 4                                 # the first four stand behind the planet, the last in front of it


def spline(pts, k=12):
    """A smooth curve through the points (Catmull-Rom)."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, k, endpoint=False)[:, None]
    out = [0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
           for p0, p1, p2, p3 in zip(P, P[1:], P[2:], P[3:])]
    return np.vstack(out + [P[-2][None]])


def _near(e, p):
    return int(np.argmin(np.hypot(e[:, 0] - p[0], e[:, 1] - p[1])))


def make_mass(spec, i):
    """A mass of water: its edge, its body, the stretch of edge its lines run with, and its foam."""
    runs = [spline(r) for r in spec['edge']]
    e = np.vstack([runs[0]] + [r[1:] for r in runs[1:]])
    body = Polygon(np.vstack([e, [(e[-1][0], 900), (e[0][0], 900)]])).buffer(0)
    a, b = (_near(e, p) for p in spec['surf']) if 'surf' in spec else (0, len(e) - 1)
    m = dict(spec, i=i, e=e, body=body, surf=e[min(a, b):max(a, b) + 1])
    m['foam'] = [foam_cap(m, **c, seed=7 * i + k) for k, c in enumerate(spec.get('caps', ()))]
    m['spray'] = [d for k, s_ in enumerate(spec.get('spray', ())) for d in spray(m, *s_, seed=11 * i + k)]
    m['shape'] = unary_union([body] + [f[0] for f in m['foam']])
    return m


def _out(m, j):
    """The way out of the water at point j of a mass's edge."""
    e = m['e']
    t = e[min(j + 2, len(e) - 1)] - e[max(j - 2, 0)]
    o = np.array([t[1], -t[0]]) / (np.hypot(*t) + 1e-9)
    return o if not m['body'].contains(Point(*(e[j] + o * 1.5))) else -o


def _claw(p0, heading, length, width, turn, bead):
    """A finger of foam: it reaches out from the heap, bends over and curls under at its end, thinning as it goes
    and ending round."""
    u = np.linspace(0, 1, 40)
    th = heading + turn * u ** 1.5
    step = np.column_stack([np.cos(th), np.sin(th)]) * (length / (len(u) - 1))
    pts = p0 + np.vstack([[0.0, 0.0], np.cumsum(step[:-1], axis=0)])
    w = width * (1 - 0.7 * u)
    tg = np.gradient(pts, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nrm = np.column_stack([-tg[:, 1], tg[:, 0]]) * (w / 2)[:, None]
    return unary_union([Polygon(np.vstack([pts + nrm, (pts - nrm)[::-1]])).buffer(0), Point(*pts[-1]).buffer(bead, quad_segs=12)])


def foam_cap(m, at, depth, lobe, claws=None, seed=0):
    """Foam on a crest, between two points of its edge: a froth of small round lobes, a row riding the edge and more
    heaped under it, thickest in the middle of its run and thinning to nothing at both ends; fingers that drip from
    its underside and lean the way the wave is going; and at its leading end longer fingers that reach on over the
    water and curl under. Inside it the froth is drawn in small blue curls, the way the old wave screens draw it.
    Returns its shape, its curls and their terminals."""
    rng = np.random.default_rng(seed)
    e = m['e']
    lead = _near(e, at[1])
    a, b = sorted((_near(e, at[0]), lead))
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(e, axis=0).T))])
    L = cum[b] - cum[a]
    lobes, fingers = [], []
    s_, k_f = 0.0, 0
    while s_ <= L:
        j = min(b, a + int(np.searchsorted(cum[a:b + 1] - cum[a], s_)))
        f = s_ / max(L, 1e-9)
        th = math.sin(math.pi * min(1.0, max(0.0, f))) ** 0.7
        o = _out(m, j)
        fw = e[min(j + 2, len(e) - 1)] - e[max(j - 2, 0)]
        fw = fw / (np.hypot(*fw) + 1e-9) * (1 if lead == b else -1)            # along the edge, toward the lead
        r_top = lobe * (0.7 + 0.55 * rng.uniform()) * (0.3 + 0.7 * th)
        lobes.append((*(e[j] - o * r_top * 0.3), r_top))
        d_ = depth * th
        k_ = 1
        while d_ > lobe * 0.8 * k_:
            r_ = lobe * (0.5 + 0.5 * rng.uniform())
            c_ = e[j] - o * (lobe * 0.8 * k_ + rng.uniform(-0.3, 0.3) * lobe) + fw * rng.uniform(-0.5, 0.5) * lobe
            lobes.append((*c_, r_))
            k_ += 1
        # a finger drips from the underside every so often, leaning toward the lead
        if depth >= 12 and th > 0.35 and rng.uniform() < 0.5:
            k_f += 1
            hd = -o * 0.75 + fw * 0.65
            ln = lobe * (1.3 + 1.2 * rng.uniform()) * (0.6 + 0.4 * th)
            fingers.append(_claw(e[j] - o * max(d_, lobe) * 0.95, math.atan2(hd[1], hd[0]), ln, ln * 0.34,
                                 1.7 * (1 if lead == b else -1) * (1 if fw[0] * o[1] - fw[1] * o[0] < 0 else -1), ln * 0.1))
        s_ += max(1.0, r_top * (1.1 + 0.4 * rng.uniform()))         # close enough that each lobe meets the next
    if claws:
        n_, hd, ln = claws
        o = _out(m, lead)
        for c in range(n_):
            f = c / max(1, n_ - 1)
            h_ = math.radians(hd) + (f - 0.5) * 1.2
            ln_ = ln * (0.7 + 0.5 * rng.uniform()) * (1 - 0.35 * f)
            fingers.append(_claw(e[lead] - o * (1.5 + depth * 0.4 * f), h_, ln_, ln_ * 0.3, 1.9, ln_ * 0.09))
    shape = unary_union([Point(x, y).buffer(r, quad_segs=12) for x, y, r in lobes] + fingers)
    shape = unary_union([Polygon(pg.exterior) for pg in polys(shape.buffer(0.5, quad_segs=8).buffer(-0.5, quad_segs=8))])
    # the curls: in lobes spread through the froth, none too near another, each winding in from its rim
    curls, beads, taken = [], [], []
    for x, y, r in sorted(lobes, key=lambda q: -q[2]):
        if r < lobe * 0.6 or any(math.dist((x, y), q) < r * 1.5 for q in taken):
            continue
        taken.append((x, y))
        a0 = rng.uniform(0, 2 * math.pi)
        sg = 1 if rng.uniform() < 0.5 else -1
        t = np.linspace(0, 1, 60)
        rad = r * (0.72 - 0.55 * t)
        ang = a0 + sg * t * 2 * math.pi * 1.05
        curls.append(np.column_stack([x + rad * np.cos(ang), y + rad * np.sin(ang)]))
        beads.append((x, y, max(0.45, r * 0.12)))
    return shape, curls, beads


def spray(m, at, reach, n_, seed=0):
    """Spray thrown from a breaking crest: drops of a few sizes, thicker near the crest."""
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_ * 40):
        if len(drops) >= n_:
            break
        t = rng.uniform() ** 1.3
        ang = rng.uniform(-math.pi, 0)
        p_ = np.array(at, float) + reach * t * np.array([math.cos(ang), math.sin(ang) * 0.8])
        r = 1.0 + 1.6 * rng.uniform() * (1 - 0.6 * t)
        if m['body'].buffer(1.5).contains(Point(*p_)) or any(math.dist(p_, q[:2]) < r + q[2] + 1.6 for q in drops):
            continue
        drops.append((p_[0], p_[1], r))
    return drops


def sea_lines(m, show, res=3.0):
    """The lines that run with a mass of water: each a set depth under the stretch of edge it follows, measured
    through the water, so they follow a face up into its curl and a peak down its slopes. Heaviest just under the
    edge, thinning as they go down into the sea; cut where the mass is hidden, a little past, so they run under what
    stands in front."""
    gap = m['gap']
    x0, y0, x1, y1 = m['body'].intersection(CUT).bounds
    x0, y0, x1, y1 = x0 - 4, y0 - 4, x1 + 4, y1 + 4
    nx, ny = int((x1 - x0) * res) + 1, int((y1 - y0) * res) + 1
    gx, gy = x0 + np.arange(nx) / res, y0 + np.arange(ny) / res
    GX, GY = np.meshgrid(gx, gy)
    water = contains_xy(m['body'], GX, GY)
    surf = _along(m['surf'], int(LineString(m['surf']).length * res * 3))
    ci, ri = np.round((surf[:, 0] - x0) * res).astype(int), np.round((surf[:, 1] - y0) * res).astype(int)
    ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
    cost = np.where(water, 1.0, np.inf)
    cost[ri[ok], ci[ok]] = 1.0
    depth, _ = MCP_Geometric(cost).find_costs(list(zip(ri[ok], ci[ok])))
    # smoothed within the water alone, so that the dry ground round it does not pull the depth up at its edges
    wet = np.isfinite(depth)
    depth = (gaussian_filter(np.where(wet, depth, 0.0), 2.2 * res)
             / np.maximum(gaussian_filter(wet.astype(float), 2.2 * res), 1e-6) / res)
    light = 0.55 + 0.9 * np.exp(-depth / 22.0)
    f = np.where(water & contains_xy(show.buffer(3), GX, GY), depth / gap, np.nan)
    runs = []
    for lev in np.arange(0.7, np.nanmax(f), 1.0):
        for cnt in measure.find_contours(f, lev):
            if len(cnt) > 6:
                runs.append(np.column_stack([x0 + cnt[:, 1] / res, y0 + cnt[:, 0] / res]))

    def width_at(q):
        return map_coordinates(light, [(q[:, 1] - y0) * res, (q[:, 0] - x0) * res], order=1, mode='nearest')
    return ribbon_d(runs, width_at, ds=1.0, w_min=0.16, entry=5, simplify=0.12)


def _along(p, k):
    """k points evenly along a polyline."""
    s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.linspace(0, s_[-1], k)
    return np.column_stack([np.interp(t, s_, p[:, 0]), np.interp(t, s_, p[:, 1])])


# ── clouds ────────────────────────────────────────────────────────────────────────────────
INSET = 3.4                                # how far in the clouds' inner gold edge runs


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
                '<stop offset="0" stop-color="#e9ebee"/><stop offset=".45" stop-color="#cdd1d7"/>'
                '<stop offset=".7" stop-color="#bcc1c9"/><stop offset="1" stop-color="#d4d7dc"/></linearGradient>')
    DEFS.append(f'<radialGradient id="g-lathe" cx="{DC[0]}" cy="{DC[1]}" r="{DR}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#EEF0F3"/><stop offset=".6" stop-color="#E2E5E9"/>'
                '<stop offset="1" stop-color="#D0D4DA"/></radialGradient>')
    DEFS.append(f'<radialGradient id="g-turn" cx="{DC[0]}" cy="{DC[1]}" r="{DR}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".25" stop-color="#fff" stop-opacity=".5"/>'
                '<stop offset=".7" stop-color="#fff" stop-opacity=".3"/><stop offset="1" stop-color="#fff" stop-opacity=".12"/></radialGradient>')
    DEFS.append(f'<linearGradient id="g-star" x1="{DC[0] - 300}" y1="{DC[1] - 250}" x2="{DC[0] + 280}" y2="{DC[1] + 300}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#E9B95A"/><stop offset=".2" stop-color="#E99AB8"/><stop offset=".4" stop-color="#A99BEB"/>'
                '<stop offset=".6" stop-color="#6FBFE6"/><stop offset=".8" stop-color="#86CFA8"/><stop offset="1" stop-color="#E3B861"/></linearGradient>')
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
                '<stop offset="0" stop-color="#eef0f3"/><stop offset=".5" stop-color="#dadde2"/><stop offset="1" stop-color="#cdd1d8"/></linearGradient>')
    DEFS.append('<filter id="grain" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">'
                '<feTurbulence type="fractalNoise" baseFrequency="1.1" numOctaves="2" seed="7" result="t"/>'
                '<feColorMatrix type="matrix" values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  2.2 0 0 0 -1.05"/></filter>')

    # ── 1 · the sky: silver foil, brushed straight across ─────────────────────────────────
    sky_d = 'M0 0H800V800H0Z'
    brush = {}
    for y in np.arange(0.5, 800, 1.05):
        v = rng.normal()
        k = int(np.clip(round(v * 1.6), -4, 4))
        if k:
            brush.setdefault(k, []).append(f'M0 {f2(y + rng.uniform(-.2, .2))}H800')
    bl = ''.join(f'<path d="{"".join(ds)}" stroke="{"#ffffff" if k > 0 else "#4b5260"}" stroke-opacity="{abs(k) * (0.06 if k > 0 else 0.035):.3f}" stroke-width="0.85" fill="none"/>'
                 for k, ds in sorted(brush.items()))
    add(f'<rect width="800" height="800" fill="url(#g-sky)"/>{bl}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".16"/>', sil_f(sky_d, 'sky'))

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
    ll = ''.join(f'<path d="{"".join(ds)}" stroke="{"#ffffff" if k > 0 else "#454c59"}" stroke-opacity="{abs(k) * (0.03 if k > 0 else 0.016):.3f}" stroke-width="0.7" fill="none"/>'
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
        f'<path d="{dim}" fill="#5D6472" fill-opacity=".012"/><path d="{bow}" fill="url(#g-turn)" fill-opacity=".075"/>{ll}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".07"/></g>'
        f'<path d="{wheel_d}" stroke="#8d939d" stroke-opacity=".55" stroke-width=".8" fill="none"/>',
        sil_f(wheel_d, 'wheel'))

    # ── what stands in front of the silver, so the stars can stay clear of it ─────────────
    goat_gx = LX + 22
    goat = box(goat_gx + GOAT_CELL, LY - 13 * GOAT_CELL, goat_gx + 14 * GOAT_CELL, LY)
    logo_sh = logo_shape(LX, LY, LW).buffer(0)
    # closed over its counters and the gaps between its letters, so no star or line shows through the mark
    logo_hull = logo_sh.buffer(14).buffer(-9.5)
    arc_r = DR - 17.5
    arc_paths = arc_text('CXC × HACKATHON × WATERLOO', DC, arc_r, 7.0, 18.5, 'grot', 620, 0.34)
    arc_markup = ''.join(arc_paths)
    arc_shape = text_shape(arc_markup)

    # the waves and the clouds are built now, drawn later, so the stars know where they will be
    planet_vis = PLANET.intersection(CUT)

    sea = [make_mass(m, i) for i, m in enumerate(SEA)]
    # the stars keep out of the sea, and of a little sky round it
    wave_shape = unary_union([m['shape'] for m in sea] + [Point(x, y).buffer(r + 2) for m in sea for x, y, r in m['spray']]).buffer(3)
    # the cloud sits on the white body's left shoulder, over the wheel's limb; a paler one stands behind it
    cl_back = cloud(664, 262, 1.0, [(0, 0, 17, 200, 1.1), (26, -12, 21, 210, 1.2), (54, -4, 17, 230, 1.1), (74, 8, 12, 0, 0),
                                    (12, 12, 13, 0, 0), (40, 12, 14, 0, 0)])
    cl_main = cloud(606, 318, 1.08, [(-30, 6, 16, 150, -1.15), (-2, -10, 24, 190, 1.25), (36, -25, 28, 200, 1.3),
                                     (75, -13, 24, 215, 1.25), (104, 2, 17, 230, 1.15), (-14, 22, 14, 120, -1.1),
                                     (14, 25, 15, 0, 0), (43, 22, 15, 160, -1.05), (72, 23, 14, 0, 0), (100, 21, 13, 150, -1.0),
                                     (124, 13, 10, 200, 1.0)])
    cloud_shape = unary_union([cl_main[0], cl_back[0]]).buffer(3)

    front = unary_union([
        logo_hull, goat.buffer(4), arc_shape.buffer(3.5),
        CRES1.buffer(2), CRES2.buffer(2), planet_vis.buffer(3), wave_shape, cloud_shape,
        CUT.difference(Point(CX, CY).buffer(R - RIM - 3, quad_segs=128)),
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
    # the brightest catch the light: a fine gold cross, long and short, behind the star
    glints = ''.join(sparkle_d(x, y, srad[(x, y)] * 3.6, 0.06) + sparkle_d(x, y, srad[(x, y)] * 1.9, 0.08, 45)
                     for (x, y), m in shown.items() if m < 0.6 and chart.contains(Point(x, y).buffer(srad[(x, y)] * 3.6 + 1)))
    star_d = ''.join(circle_d(x, y, r_) for x, y, r_ in star_body)
    star_sh = ''.join(circle_d(x + .42, y + .52, r_ + .2) for x, y, r_ in star_body)
    star_hl = ''.join(circle_d(x - .3, y - .38, r_) for x, y, r_ in star_body)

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
    con_art = (f'<path d="{mw_d}" fill="url(#g-star)" fill-opacity=".7"/>'
               + emboss(lines_d(fig_lines), FL) + emboss(lines_d(hour_ring) + lines_d(tick_g), 0.9)
               + emboss(ring_d, 0.55) + emboss(rivet[0], 1.3)
               + f'<path d="{rivet[1]}" fill="#59606F" fill-opacity=".4" transform="translate(.42 .52)"/>'
               + f'<path d="{rivet[1]}" fill="#FFFFFF" transform="translate(-.3 -.38)"/><path d="{rivet[1]}" fill="url(#g-star)"/>'
               + f'<path d="{glints}" fill="url(#g-gold-u)"/>'
               + f'<path d="{star_sh}" fill="#59606F" fill-opacity=".4"/><path d="{star_hl}" fill="#FFFFFF"/>'
               + f'<path d="{star_d}" fill="url(#g-star)"/>')
    con_sil = (sil_f(mw_d, 'holo') + sil_s(lines_d(fig_lines), FL, 'holo')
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
    add(f'<path d="{c2}" fill="url(#g-cres2)"/><g clip-path="url(#cres2-clip)">{bl}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".2"/></g>', sil_f(c2, 'sky'))
    # the near one in rainbow foil, running teal to violet round the curve the way the light comes off it
    DEFS.append(f'<linearGradient id="g-cres1" x1="{DC[0] + 120}" y1="{DC[1] - 330}" x2="{DC[0] + 250}" y2="{DC[1] + 260}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#E9F4FF"/><stop offset=".22" stop-color="#BFEFF0"/><stop offset=".42" stop-color="#9FD8F7"/>'
                '<stop offset=".6" stop-color="#C2C3F6"/><stop offset=".78" stop-color="#EBC8EA"/><stop offset="1" stop-color="#F6E6F0"/></linearGradient>')
    add(f'<path d="{c1}" fill="url(#g-cres1)"/>'
        f'<path d="{"".join(cres_lines)}" stroke="#FFFFFF" stroke-width=".5" stroke-opacity=".55" fill="none"/>',
        sil_f(c1, 'holo'))

    # ── 6 · the sea: it fills the lower left and breaks over the planet ──────────────────
    DEFS.append(f'<clipPath id="wave-cut"><circle cx="400" cy="400" r="{R - RIM}"/></clipPath>')
    # Cut from the sticker's own foils: the water deep blue, lighter toward its edge and darker in the trough, as a
    # wash of ink settles; its lines rainbow foil; its edges a fine line of gold; its foam and spray pearl, edged and
    # curled in gold as the clouds are.
    DEFS.append('<linearGradient id="g-wave-holo" x1="0" y1="400" x2="360" y2="800" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#8FD6F4"/><stop offset=".22" stop-color="#93B4F8"/><stop offset=".42" stop-color="#ABA6F4"/>'
                '<stop offset=".56" stop-color="#E4B3E3"/><stop offset=".7" stop-color="#9EE0EC"/><stop offset="1" stop-color="#8DB9F7"/></linearGradient>')
    DEFS.append('<linearGradient id="g-wave" x1="0" y1="0" x2="1" y2="1">'
                '<stop offset="0" stop-color="#FFFFFF"/><stop offset=".45" stop-color="#F6F4FD"/>'
                '<stop offset=".75" stop-color="#F0F8FA"/><stop offset="1" stop-color="#FBF3F6"/></linearGradient>')
    DEFS.append('<linearGradient id="g-gold-w" x1="0" y1="400" x2="360" y2="800" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#a87526"/><stop offset=".25" stop-color="#dcaa4c"/><stop offset=".45" stop-color="#f3d991"/>'
                '<stop offset=".65" stop-color="#c99434"/><stop offset=".85" stop-color="#e6bd66"/><stop offset="1" stop-color="#9a6a22"/></linearGradient>')
    TONES = dict(right=('#4170E2', '#1B3EA6'), left=('#3363DC', '#0F2E90'), mid=('#2550C6', '#0D2A80'),
                 low=('#3D6CE0', '#183BA0'), near=('#2C58D4', '#09216A'))
    for tone, (c0, c1) in TONES.items():
        DEFS.append(f'<linearGradient id="g-sea-{tone}" x1="0" y1="0" x2=".15" y2="1">'
                    f'<stop offset="0" stop-color="{c0}"/><stop offset=".7" stop-color="{c1}"/></linearGradient>')
    inside = Point(CX, CY).buffer(R - RIM, quad_segs=128)

    def foam_d(fm):
        shape, curls, beads = fm
        sd = shape_d(shape)
        cut = unary_union([curl_d(c_, 0.22, 0.55, b_[2]) for c_, b_ in zip(curls, beads)]).intersection(shape.buffer(-0.4))
        cud = shape_d(cut)
        w_out = 0.7
        return (f'<path d="{sd}" fill="url(#g-wave)"/><path d="{cud}" fill="#3A6BDE"/>'
                f'<path d="{sd}" stroke="url(#g-gold-w)" stroke-width="{w_out}" fill="none" stroke-linejoin="round"/>',
                sil_f(sd, 'pearl') + sil_f(cud) + sil_s(sd, w_out, 'gold'))

    def draw_sea(group):
        art, sil = [], []
        for m in group:
            front = unary_union([n_['shape'] for n_ in sea[m['i'] + 1:]] + ([planet_vis] if m['i'] < N_BACK else []))
            show = m['body'].difference(front).intersection(inside)
            if show.is_empty:
                continue
            bd = shape_d(show)
            ld = sea_lines(m, show)
            ed = lines_d(LineString(m['e']).difference(front.buffer(0.2)).intersection(inside))
            w_ed = 0.7
            art.append(f'<path d="{bd}" fill="url(#g-sea-{m["tone"]})"/><path d="{ld}" fill="url(#g-wave-holo)"/>'
                       f'<path d="{ed}" stroke="url(#g-gold-w)" stroke-width="{w_ed}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
            sil.append(sil_f(bd) + sil_f(ld, 'holo') + sil_s(ed, w_ed, 'gold'))
            for fm in m['foam']:
                a_, s_ = foam_d(fm)
                art.append(a_)
                sil.append(s_)
            if m['spray']:
                spd = ''.join(circle_d(x, y, r) for x, y, r in m['spray'])
                art.append(f'<path d="{spd}" fill="url(#g-wave)" stroke="url(#g-gold-w)" stroke-width=".4"/>')
                sil.append(sil_f(spd, 'pearl') + sil_s(spd, 0.4, 'gold'))
        add(f'<g clip-path="url(#wave-cut)">{"".join(art)}</g>', ''.join(sil))

    draw_sea(sea[:N_BACK])

    # ── 7 · the planet rising at the bottom: rainbow foil, engraved in blue ────────────────
    pl_vis = planet_vis.difference(unary_union([m['shape'] for m in sea[N_BACK:]]).buffer(-3))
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

    draw_sea(sea[N_BACK:])

    # ── 8 · clouds: rainbow film, edged twice in gold, every lobe curled ───────────────────
    DEFS.append('<linearGradient id="g-cloud" x1="560" y1="250" x2="760" y2="370" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#EAF0FF"/><stop offset=".25" stop-color="#DCD5FA"/><stop offset=".5" stop-color="#D3EEF8"/>'
                '<stop offset=".72" stop-color="#F4E1F1"/><stop offset="1" stop-color="#DCE6FF"/></linearGradient>')
    cl_art, cl_sil = [], []
    for (shape, curls, beads), back in ((cl_back, True), (cl_main, False)):
        sd = shape_d(shape)
        inner = shape.buffer(-INSET * (1.0 if back else 1.08), quad_segs=24)
        w_out, w_in, w_sp, op = (1.4, 0.6, 1.35, '.78') if back else (2.2, 0.8, 1.9, '1')
        cut = unary_union([curl_d(c_, w_in, w_sp, b_[2]) for c_, b_ in zip(curls, beads)]).intersection(shape.buffer(-1.2))
        cud = shape_d(cut)
        ind = lines_d(MultiLineString([LineString(r.coords) for pg in polys(inner) for r in [pg.exterior]]))
        fill = 'url(#g-pearl)' if back else 'url(#g-cloud)'
        cl_art.append(f'<g opacity="{op}"><path d="{sd}" fill="{fill}"/>'
                      f'<path d="{ind}" stroke="url(#g-gold-u)" stroke-width="{w_in}" fill="none" stroke-linejoin="round"/>'
                      f'<path d="{cud}" fill="url(#g-gold-u)"/>'
                      f'<path d="{sd}" stroke="url(#g-gold-u)" stroke-width="{w_out}" fill="none" stroke-linejoin="round"/></g>')
        cl_sil.append(sil_f(sd, 'pearl' if back else 'film') + sil_s(ind, w_in, 'gold') + sil_f(cud, 'gold')
                      + sil_s(sd, w_out, 'gold'))
    add(f'<g clip-path="url(#wave-cut)">{"".join(cl_art)}</g>', ''.join(cl_sil))

    # ── 9 · gold foil type round the limb ─────────────────────────────────────────────────
    add(f'<g fill="url(#g-gold-u)">{arc_markup}</g>', arc_markup.replace('<path ', '<path class="f f-gold" '))

    # ── 10 · the mark and the goat ───────────────────────────────────────────────────────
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
        return L_GAP * (0.1 + 0.42 * (1 - t) ** 1.3)
    rows_d = ribbon_d(rows, logo_lit, ds=1.0, w_min=0.14, entry=2.5)
    DEFS.append(f'<linearGradient id="g-logo-holo" x1="{LX}" y1="{LY}" x2="{LX + LW}" y2="{LY + LH}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#86D3F2"/><stop offset=".2" stop-color="#9DB4F7"/><stop offset=".38" stop-color="#BBA6F2"/>'
                '<stop offset=".55" stop-color="#EDB1DA"/><stop offset=".72" stop-color="#F4CDA2"/><stop offset=".86" stop-color="#A6E3C9"/>'
                '<stop offset="1" stop-color="#86D3F2"/></linearGradient>')
    goat_d = re.search(r' d="([^"]+)"', pixel_goat(goat_gx, LY + 0.01, GOAT_CELL, BLUE)).group(1)
    add(f'<path d="{ld}" fill="{BLUE}"/><path d="{rows_d}" fill="url(#g-logo-holo)"/>'
        f'<path d="{ld}" stroke="url(#g-gold)" stroke-width="1.1" fill="none" stroke-linejoin="round"/>'
        f'<path d="{goat_d}" fill="url(#g-gold)"/>',
        sil_f(ld) + sil_f(rows_d, 'holo') + sil_s(ld, 1.1, 'gold') + sil_f(goat_d, 'gold'))

    # ── 11 · sparkles ─────────────────────────────────────────────────────────────────────
    # only in the open sky past the wheel, and one on the moon; none among the stars, where they would pass for stars
    spk_h, spk_g = [], []
    for x, y, r_, kind in ((548, 46, 10, 'h'), (618, 74, 5, 'g'), (703, 150, 6.5, 'g'), (778, 300, 5, 'g'),
                           (474, 604, 8, 'h')):
        (spk_h if kind == 'h' else spk_g).append(twinkle_d(x, y, r_))
    hd, gd = ''.join(spk_h), ''.join(spk_g)
    add(f'<path d="{hd}" fill="url(#g-holo-u)" stroke="#ffffff" stroke-width=".5"/><path d="{gd}" fill="url(#g-gold-u)"/>',
        sil_f(hd, 'holo') + sil_f(gd, 'gold'))

    # ── 12 · the blue edge ────────────────────────────────────────────────────────────────
    edge_d = circle_d(CX, CY, R + BLEED) + circle_d(CX, CY, R - RIM)
    add(f'<path d="{edge_d}" fill="{BLUE}" fill-rule="evenodd"/>',
        sil_f(edge_d, None, None, 'evenodd'))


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
        kind='The foil', alt="Sticker 07: a round foil sticker. A star wheel of turned silver shows the "
                                    'sky over Waterloo, its constellations raised out of the foil in fine lines, their stars pressed in as rainbow '
                                    'discs, the brightest with gold glints, the Milky Way engraved across it in rainbow lines, '
                                    'ringed in gold by the words CXC × HACKATHON × WATERLOO, with a '
                                    "rainbow band round its edge. Across it, the CXC logo in blue engraved with rippling rainbow lines and edged in gold, with a gold pixel goat. Behind it, a moon cut in white lines out of deep blue, with gold craters and one "
                                    'throwing white rays; a white body shading to gold at its edge, with a rainbow cloud edged in gold '
                                    'and curled in gold resting on it; a banded rainbow planet engraved in blue, with one spiral storm; and a sea rising across the lower left: a tall wave curling right at the rim, rolling crests in a dip, a tall '
                                    'wave curling back to the left, and a breaker in front of the planet, the water in deep blues with flowing '
                                    'rainbow lines and gold edges, the crests capped with white foam full of small blue curls, with pearl spray, '
                                    'all inside a thin blue rim.',
        live=dict(sil=sil, emb=''.join(EMB)),
    )
