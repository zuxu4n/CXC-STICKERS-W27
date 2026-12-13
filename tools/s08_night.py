"""08 · Night Shift: the foil again, round, 80 mm across.

The star wheel of 07, taken further toward the foil stickers it follows. Same sky, same mark, same words round the
edge; most of what stands around them is redrawn.

The wheel is silver turned on a lathe, catching the light in a bow tie through its rivet. Its figures are raised
out of the foil, their stars set in it as beads of rainbow foil, their names raised with them, and the Pleiades
drawn at four times their spread so the seven can be told apart. A band of rainbow foil runs round its limb.

The moon is cut in white out of deep blue, the way a woodcut is: contour lines that widen toward the light, broken
into flicks and stipple in the half tones, gold craters with white lips, a young crater throwing long white rays,
and a few beads of rainbow foil. In front of it stands a white body whose limb turns gold and then brown, and on its
shoulder a cloud of rainbow film edged twice in gold, every lobe curled, with a paler cloud behind. The planet at
the bottom is rainbow foil engraved in blue. The waves rise up the edge the way the woodblock printers drew them:
lines that follow the back of each wave and stop at the hollow, a lip thrown forward and clawed with foam.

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
from shapely import affinity, contains_xy
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union
from skimage import measure

import lib
from lib import C, logo_d, logo_shape, n, pixel_goat, text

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
LX, LY = 92.0, 352.0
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


KNOWN = {'And', 'Aql', 'Aqr', 'Ari', 'Aur', 'Boo', 'Cnc', 'CMa', 'CMi', 'Cap', 'Cas', 'Cep', 'Cet', 'Com', 'CrB', 'Crv',
         'Crt', 'Cyg', 'Del', 'Dra', 'Eri', 'Gem', 'Her', 'Hya', 'Leo', 'LMi', 'Lep', 'Lib', 'Lyn', 'Lyr', 'Mon', 'Oph', 'Ori',
         'Peg', 'Per', 'Psc', 'Sge', 'Ser', 'Tau', 'Tri', 'UMa', 'UMi', 'Vir', 'Vul', 'Equ', 'Lac', 'CVn', 'Cam'}


def star_r(mag):
    return float(np.clip(1.5 + 1.0 * (4.6 - mag), 1.75, 6.0))


LAB = 15.0                                 # the names of the constellations, in units of font size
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


# ── engraving: lines that run over a surface and swell where it turns from the light ──────
def engrave(region, centre, radius, field_fn, bins, step=1.2, simplify=0.25):
    """Contours of a field over a sphere, cut into runs by how much light falls there.
    Returns {bin: [runs]} and a function that reads the light anywhere."""
    x0, y0, x1, y1 = region.bounds
    xs = np.arange(x0 - 4, x1 + 4, step)
    ys = np.arange(y0 - 4, y1 + 4, step)
    X, Y = np.meshgrid(xs, ys)
    u = (X - centre[0]) / radius
    v = (Y - centre[1]) / radius
    rr = u * u + v * v
    w = np.sqrt(np.clip(1 - rr, 0, 1))
    f, b = field_fn(X, Y, u, v, w, step)
    inside = rr < 0.9995
    reg = region.buffer(3)
    mask = inside & contains_xy(reg, X, Y)
    out = {k: [] for k in range(len(bins))}
    for lev in np.arange(math.floor(np.nanmin(f[mask])), math.ceil(np.nanmax(f[mask])) + 1):
        for cnt in measure.find_contours(np.where(mask, f, np.nan), lev):
            if len(cnt) < 3:
                continue
            ln = LineString(np.column_stack([xs[0] + cnt[:, 1] * step, ys[0] + cnt[:, 0] * step])).simplify(simplify)
            pts = np.asarray(ln.coords)
            if len(pts) < 2:
                continue
            # resample to an even step, so a run can change weight anywhere along the line
            seg = np.hypot(*np.diff(pts, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            tot = cum[-1]
            if tot < 2.5:
                continue
            t = np.linspace(0, tot, max(2, int(tot / 2.2) + 1))
            q = np.column_stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
            bb = map_coordinates(b, [(q[:, 1] - ys[0]) / step, (q[:, 0] - xs[0]) / step], order=1, mode='nearest')
            ks = np.digitize(bb, [lo for lo, _, _ in bins][1:])
            start = 0
            for i in range(1, len(q) + 1):
                if i == len(q) or ks[i] != ks[start]:
                    run = q[start:min(i + 1, len(q))]
                    if len(run) >= 2:
                        out[int(ks[start])].append(LineString(run).simplify(simplify * 0.8))
                    start = i

    def light_at(px, py):
        return map_coordinates(b, [(np.asarray(py) - ys[0]) / step, (np.asarray(px) - xs[0]) / step], order=1, mode='nearest')
    return out, light_at


def dashes(line, rng, on=(5.0, 16.0), off=(0.8, 2.6)):
    """A line broken the way a graver breaks it: runs of uneven length with small gaps between."""
    pts = np.asarray(line.coords)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    tot, t, out = cum[-1], rng.uniform(0, off[1]), []
    while t < tot:
        t1 = min(tot, t + rng.uniform(*on))
        if t1 - t > 1.2:
            ss = np.concatenate([[t], cum[(cum > t) & (cum < t1)], [t1]])
            out.append(np.column_stack([np.interp(ss, cum, pts[:, 0]), np.interp(ss, cum, pts[:, 1])]))
        t = t1 + rng.uniform(*off)
    return out


def moon_field(craters):
    light = np.array([-0.42, -0.5, 0.76])
    light /= np.linalg.norm(light)
    axis = np.array([0.42, -0.62, 0.66])
    axis /= np.linalg.norm(axis)
    rng = np.random.default_rng(41)

    def fn(X, Y, u, v, w, step):
        P = np.stack([u, v, w], -1)
        h = np.zeros_like(u)
        for c, a, dep in craters:
            d = np.arccos(np.clip(P @ c, -1, 1)) / a
            h += np.where(d < 1, (d * d - 1) * dep, 0)
            h += dep * 0.62 * np.exp(-((d - 1) / 0.17) ** 2)
            h += np.where(d > 1, dep * 0.22 * np.exp(-(d - 1) * 1.8), 0)
        rough = smooth_noise(u.shape, 4 / step, rng) * 0.45 + smooth_noise(u.shape, 11 / step, rng) * 1.1
        swell = smooth_noise(u.shape, 38 / step, rng) * 4.2
        H = h * MR + rough                                         # height in units
        gy, gx = np.gradient(gaussian_filter(H, 0.8), step)
        nx, ny, nz = u - gx * 0.9, v - gy * 0.9, w + 1e-3
        nn = np.sqrt(nx * nx + ny * ny + nz * nz)
        b = np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / nn, 0, 1)
        b = np.clip(b * 1.02 - 0.06 + 0.05 * smooth_noise(u.shape, 2.0, rng), 0, 1)
        seas = 1 / (1 + np.exp(-2.6 * (smooth_noise(u.shape, 46 / step, rng) - 0.35)))     # the dark seas
        b = b * (1 - 0.42 * seas)
        q = u * axis[0] + v * axis[1] + w * axis[2]
        # the lines follow the ground: round every crater in rings, and wander with the swell between
        f = (q * MR * 0.8 + h * MR * 3.0 + rough * 1.3 + swell * 2.3) / 3.1
        return f, b
    return fn


def smooth_noise(shape, sigma, rng):
    v = gaussian_filter(rng.standard_normal(shape), sigma)
    return v / (v.std() + 1e-9)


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


# ── waves ─────────────────────────────────────────────────────────────────────────────────
def clothoid(x0, y0, th0, k0, a, L, ds=0.6):
    pts = [(x0, y0)]
    th, x, y, s = th0, x0, y0, 0.0
    while s < L:
        th += (k0 + a * s) * ds
        x += math.cos(th) * ds
        y += math.sin(th) * ds
        s += ds
        pts.append((x, y))
    return np.array(pts)


def taper(pts, w0, w1=0.0, p=1.0):
    """A run of points → a filled stroke that thins from w0 to w1."""
    pts = np.asarray(pts, float)
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    u = np.linspace(0, 1, len(pts))[:, None]
    w = w0 + (w1 - w0) * u ** p
    left, right = pts + nrm * w / 2, pts - nrm * w / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def wave(ox, oy, sc, rot=0.0, th0=-5, th_min=-60, th_end=215, L=250, seed=0, n_lines=22, gap=3.3):
    """One wave, built in its own frame: it rises from (0, 0), tops out and throws its lip forward and down.

    The water is drawn the way the woodblock printers drew it: lines that run with the back of the wave, stacked
    inward from the crest and stopping where they meet the hollow under the lip, never wound into an eye."""
    rng = np.random.default_rng(seed)
    # the back steepens as it rises (curvature from negative), then the top rolls over (curvature growing):
    # a clothoid through its inflection, set by where it starts, how steep it gets and how far the lip turns
    th0r = math.radians(th0)
    D, E = math.radians(th0 - th_min), math.radians(th_end - th0)
    k0 = -2 * D * (1 + math.sqrt(1 + E / D)) / L
    a = k0 * k0 / (2 * D)
    ds = 0.6
    crest = clothoid(0, 0, th0r, k0, a, L, ds)
    s_ = np.arange(len(crest)) * ds
    heading = th0r + k0 * s_ + a * s_ ** 2 / 2
    i_top = int(np.searchsorted(heading, 0.0))
    i_down = int(np.searchsorted(heading, math.pi / 2))
    drop = crest[i_down]
    # the face under the lip falls away concave and runs forward into the trough
    tq = np.linspace(0, 1, 60)[:, None]
    P0, P1, P2 = drop, drop + np.array([-6.0, 78.0]), drop + np.array([120.0, 150.0])
    face = (1 - tq) ** 2 * P0 + 2 * (1 - tq) * tq * P1 + tq ** 2 * P2
    body = Polygon(np.vstack([[[-46, 320], [-20, 70]], crest[:i_down + 1], face[1:], [[face[-1][0] + 60, face[-1][1] + 20], [face[-1][0] + 60, 320]]])).buffer(0)
    # the hollow: what the lip closes over
    hollow = Polygon(crest[i_down - 20:]).buffer(0)
    lip_in = LineString(crest[i_top:]).offset_curve(4.0)
    inside = []
    if not lip_in.is_empty:
        inside = [np.asarray(g.coords) for g in getattr(lip_in, 'geoms', [lip_in]) if len(g.coords) > 3]
    # flow lines: the crest again, stepped inward, cut where they reach the hollow
    flow = []
    cl = LineString(crest[:i_down])
    for k in range(1, n_lines + 1):
        off = cl.offset_curve(gap * k)
        for g in getattr(off, 'geoms', [off]):
            g = g.intersection(body.buffer(-0.6)).difference(hollow.buffer(2.5 + 0.35 * k))
            for ln in lines(g):
                if ln.length > 6:
                    flow.append((k, np.asarray(ln.coords)))
    # the face: lines that run down it, inside the ones that came over the top
    zone = unary_union([LineString(pts).buffer(gap * 0.8) for _, pts in flow])
    fc = LineString(face)
    for k in range(1, 16):
        g = fc.offset_curve(gap * 1.15 * k)
        g = g.intersection(body.buffer(-0.6)).difference(zone.buffer(1.6)).difference(hollow.buffer(3.0))
        for ln in lines(g):
            if ln.length > 8:
                flow.append((n_lines - 3 + k // 3, np.asarray(ln.coords)))
    # foam along the lip: fingers that reach forward and hook down
    claws, spray = [], []
    s0, s1 = s_[i_top] - 40, s_[-1] - 26
    marks = np.linspace(s0, s1, 11)
    for j, sc_ in enumerate(marks):
        i = min(int(sc_ / ds), len(crest) - 2)
        p = crest[i]
        th = heading[i]
        mid = math.sin(math.pi * (j + 0.6) / (len(marks) + 0.2))
        L_ = 6 + 17 * mid + rng.uniform(-2.5, 2.5)
        c_ = clothoid(p[0], p[1], th - math.radians(42 + 10 * mid), -0.004, 0.011 - 0.004 * mid + rng.uniform(-.0008, .0008), L_, 0.35)
        claws.append(c_)
        if L_ > 14:
            k_ = int(len(c_) * 0.45)
            q = c_[k_]
            dq = c_[k_ + 1] - c_[k_ - 1]
            th2 = math.atan2(dq[1], dq[0])
            claws.append(clothoid(q[0], q[1], th2 - math.radians(48), 0.0, 0.03, L_ * 0.38, 0.3))
        if rng.random() < 0.7:
            spray.append(c_[-1] + rng.normal(0, 2.2, 2) + np.array([math.cos(th - 0.6), math.sin(th - 0.6)]) * 6)
    T = lambda pts: _place(pts, ox, oy, sc, rot, False)  # noqa: E731
    TP = lambda pg: Polygon(T(np.asarray(pg.exterior.coords))).buffer(0)  # noqa: E731
    return {'body': TP(body), 'hollow': TP(hollow) if not hollow.is_empty else hollow, 'crest': T(crest),
            'lip': T(crest[i_top - 30:]), 'inside': [T(x) for x in inside], 'flow': [(k, T(x)) for k, x in flow],
            'claws': [T(c) for c in claws], 'spray': T(np.array(spray)) if spray else np.zeros((0, 2)), 'sc': sc, 'n': n_lines}


def _place(pts, ox, oy, sc, rot, flip):
    pts = np.asarray(pts, float).copy()
    if flip:
        pts[:, 0] *= -1
    a = math.radians(rot)
    x = pts[:, 0] * math.cos(a) - pts[:, 1] * math.sin(a)
    y = pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a)
    return np.column_stack([ox + x * sc, oy + y * sc])


# ── clouds ────────────────────────────────────────────────────────────────────────────────
def cloud(ox, oy, sc, lobes):
    """A cloud of round lobes, each with the curl that the old cloud patterns give it.

    A lobe is (x, y, r, start, turns): its curl starts on its own edge at the bearing `start` (degrees, clockwise
    from east on the page), winds inward for `turns`, and ends in a bead. turns 0 means no curl."""
    lob = [Point(ox + x * sc, oy + y * sc).buffer(r * sc, quad_segs=48) for x, y, r, *_ in lobes]
    shape = unary_union(lob).buffer(1.6 * sc, quad_segs=24).buffer(-1.6 * sc, quad_segs=24)
    shape = unary_union([Polygon(pg.exterior) for pg in polys(shape)])        # no pinholes where three lobes meet
    curls, beads = [], []
    for x, y, r, start, turns in lobes:
        if not turns:
            continue
        cx_, cy_, rr = ox + x * sc, oy + y * sc, r * sc
        sgn = 1 if turns > 0 else -1
        t = np.linspace(0, 1, 160)
        ang = math.radians(start) + sgn * t * abs(turns) * 2 * math.pi
        rad = rr * (0.9 - 0.68 * t ** 0.9)
        pts = np.column_stack([cx_ + rad * np.cos(ang), cy_ + rad * np.sin(ang)])
        curls.append(pts)
        beads.append((pts[-1][0], pts[-1][1], max(1.3, rr * 0.075)))
    return shape, curls, beads


# ── sparkles ──────────────────────────────────────────────────────────────────────────────
def sparkle_d(x, y, r, pinch=0.16):
    p = r * pinch
    return (f'M{f2(x)} {f2(y - r)}C{f2(x + p)} {f2(y - p)} {f2(x + p)} {f2(y - p)} {f2(x + r)} {f2(y)}'
            f'C{f2(x + p)} {f2(y + p)} {f2(x + p)} {f2(y + p)} {f2(x)} {f2(y + r)}'
            f'C{f2(x - p)} {f2(y + p)} {f2(x - p)} {f2(y + p)} {f2(x - r)} {f2(y)}'
            f'C{f2(x - p)} {f2(y - p)} {f2(x - p)} {f2(y - p)} {f2(x)} {f2(y - r)}Z')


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
    DEFS.append('<linearGradient id="g-bead" x1="0" y1="0" x2="230" y2="140" gradientUnits="userSpaceOnUse" spreadMethod="reflect">'
                '<stop offset="0" stop-color="#F2C65E"/><stop offset=".18" stop-color="#A8E6A6"/><stop offset=".36" stop-color="#62D3EA"/>'
                '<stop offset=".54" stop-color="#9FA6F4"/><stop offset=".72" stop-color="#F29BC6"/><stop offset=".88" stop-color="#F7B97C"/>'
                '<stop offset="1" stop-color="#F2C65E"/></linearGradient>')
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
    DEFS.append('<linearGradient id="g-sea" x1="0" y1="560" x2="320" y2="820" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#d7ecfb"/><stop offset=".3" stop-color="#c9dcfb"/>'
                '<stop offset=".55" stop-color="#e2d8f8"/><stop offset=".75" stop-color="#d1f0f3"/>'
                '<stop offset="1" stop-color="#b9d3f7"/></linearGradient>')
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

    # ── 2 · the moon, cut in white out of deep blue, the way a woodcut is ────────────────
    # The ink is the dark: what the light falls on is left as white lines, wider where it is brighter.
    front_of_moon = unary_union([WHEEL, LIMB2, PLANET, WBODY])
    moon_vis = MOON.intersection(CUT).difference(front_of_moon.buffer(-1.5))

    # craters, placed by hand where they matter and scattered where they don't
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
    tries = 0
    while len(craters) < 74 and tries < 8000:
        tries += 1
        x, y = rng.uniform(380, 800), rng.uniform(300, 800)
        if not MOON.buffer(-8).contains(Point(x, y)):
            continue
        a = 0.01 + 0.046 * rng.random() ** 2.3
        craters.append(crater_at(x, y, a, rng.uniform(0.14, 0.26)))
    WHT = '#F4F6FF'
    bins = [(0.0, 0, None), (0.2, 0.38, WHT), (0.32, 0.6, WHT), (0.44, 0.85, WHT), (0.56, 1.1, WHT),
            (0.68, 1.4, WHT), (0.8, 1.72, WHT), (0.9, 2.05, WHT)]
    runs, moon_light = engrave(moon_vis, MC, MR, moon_field(craters), bins)
    moon_d = shape_d(moon_vis)
    rd_ = np.random.default_rng(12)
    mlines = []
    for k, (_, wdt, col) in enumerate(bins):
        if not col or not runs[k]:
            continue
        # the middle tones break up into flicks; the brightest stay whole
        on = (4.0, 13.0) if k < 4 else (8.0, 26.0)
        segs = [d_ for ln in runs[k] for d_ in dashes(ln, rd_, on)]
        mlines.append(f'<path d="{"".join(pts_d(q, False, 1) for q in segs)}" stroke="{col}" stroke-width="{wdt}" '
                      'fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    # stipple where the light is half way, as the graver's point leaves it
    sx_, sy_ = rd_.uniform(380, 800, 9000), rd_.uniform(300, 800, 9000)
    ok = contains_xy(moon_vis.buffer(-3), sx_, sy_)
    sx_, sy_ = sx_[ok], sy_[ok]
    lt = moon_light(sx_, sy_)
    keep = rd_.random(len(lt)) < np.clip(1 - np.abs(lt - 0.42) / 0.2, 0, 1) * 0.7
    stip = ''.join(circle_d(x, y, rd_.choice([0.55, 0.75, 1.0], p=[.5, .35, .15])) for x, y in zip(sx_[keep], sy_[keep]))
    DEFS.append(f'<clipPath id="moon-clip"><path d="{moon_d}"/></clipPath>')
    DEFS.append(f'<radialGradient id="g-moon" cx="{MC[0] - MR * .3}" cy="{MC[1] - MR * .38}" r="{MR * 1.15}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#2D58D6"/><stop offset=".55" stop-color="#1C40B0"/><stop offset=".85" stop-color="#12308C"/>'
                '<stop offset="1" stop-color="#0C2472"/></radialGradient>')
    add(f'<g clip-path="url(#moon-clip)"><path d="{moon_d}" fill="url(#g-moon)"/>{"".join(mlines)}'
        f'<path d="{stip}" fill="{WHT}"/></g>',
        sil_f(moon_d, 'sky', 'a30'))

    # gold craters: a floor, a shadow inside the near wall, a rim, a white lip round it, and a fainter ring of ejecta
    gold_parts, gold_sil, shade_parts, white_parts = [], [], [], []
    light2 = np.array([-0.56, -0.66])
    light2 /= np.linalg.norm(light2)
    for key in ('g1', 'g2', 'g3', 'g4', 'g5'):
        c, a, _ = named[key]
        rim = Polygon(sphere_ring(c, a)).buffer(0)
        floor = Polygon(sphere_ring(c, a * 0.8)).buffer(0)
        rs = math.sqrt(rim.area / math.pi)
        shadow = floor.difference(affinity.translate(floor, -light2[0] * rs * 0.55, -light2[1] * rs * 0.55))
        ring_d = pts_d(sphere_ring(c, a), True)
        ej_d = pts_d(sphere_ring(c, a * 1.32), True)
        lip = Polygon(sphere_ring(c, a * 1.16)).buffer(0).difference(rim.buffer(0.4))
        lip_lit = lip.difference(affinity.translate(lip, light2[0] * rs * 0.3, light2[1] * rs * 0.3))
        white_parts.append(f'<path d="{shape_d(lip_lit)}" fill="{WHT}"/>')
        gold_parts.append(f'<path d="{shape_d(floor)}" fill="url(#g-gold)"/>')
        shade_parts.append(f'<path d="{shape_d(shadow)}" fill="#3b2306" fill-opacity=".62"/>')
        hx0, hy0, hx1, hy1 = floor.bounds
        hl = []
        for yy in np.arange(hy0 + 0.9, hy1, 1.7):
            seg_ = LineString([(hx0 - 2, yy), (hx1 + 2, yy + (hx1 - hx0) * 0.18)]).intersection(floor.buffer(-0.5))
            hl += lines(seg_)
        hatch_g = MultiLineString(hl) if hl else None
        if hatch_g is not None:
            dark = hatch_g.intersection(shadow.buffer(rs * 0.12))
            lite = hatch_g.difference(shadow.buffer(rs * 0.12))
            shade_parts.append(f'<path d="{lines_d(lite)}" stroke="#7a4c12" stroke-width=".45" stroke-opacity=".55" fill="none"/>'
                               f'<path d="{lines_d(dark)}" stroke="#2a1702" stroke-width=".9" stroke-opacity=".7" fill="none"/>')
        gold_parts.append(f'<path d="{ring_d}" stroke="url(#g-gold-u)" stroke-width="{f2(max(1.6, rs * .085))}" fill="none"/>')
        gold_parts.append(f'<path d="{ej_d}" stroke="url(#g-gold-u)" stroke-width="0.9" stroke-dasharray="1.2 3.4" stroke-linecap="round" fill="none"/>')
        gold_sil.append(sil_f(shape_d(floor.difference(shadow)), 'gold'))
        gold_sil.append(sil_f(shape_d(shadow)))
        gold_sil.append(sil_s(ring_d, max(1.6, rs * .085), 'gold'))
        gold_sil.append(sil_s(ej_d, 0.9, 'gold'))
    # the young crater: long white rays thrown across the surface, and a short gold star at its heart
    c, a, _ = named['rays']

    def ray_fan(count, reach, width, seed, jitter=0.07, every=5):
        rr = np.random.default_rng(seed)
        out = []
        for i in range(count):
            bear = 2 * math.pi * i / count + rr.uniform(-jitter, jitter)
            length = a * rr.uniform(*reach) * (1.5 if i % every == 0 else 1.0)
            w0 = a * rr.uniform(*width)
            P = great_path(c, bear, length, 18)
            left, right = [], []
            for j, (sx, sy, p, d) in enumerate(P):
                t = j / (len(P) - 1)
                side = np.cross(p, d)
                ww = w0 * (1 - t) ** 1.3 * (0.6 + 0.4 * math.sin(math.pi * min(1, t * 3)))
                lp, rp = p + side * ww, p - side * ww
                left.append((MC[0] + MR * lp[0], MC[1] + MR * lp[1]))
                right.append((MC[0] + MR * rp[0], MC[1] + MR * rp[1]))
            out.append(Polygon(left + right[::-1]).buffer(0))
        return unary_union(out)
    core = Polygon(sphere_ring(c, a * 0.95)).buffer(0)
    white_rays = ray_fan(64, (3.0, 11.0), (0.05, 0.12), 3, 0.05, 4).difference(core)
    gold_star = ray_fan(14, (1.3, 2.6), (0.22, 0.34), 5, 0.12, 2).difference(core)
    crater_floor = Polygon(sphere_ring(c, a * 0.62)).buffer(0)
    ray_rim = pts_d(sphere_ring(c, a), True)
    white_parts.append(f'<path d="{shape_d(white_rays)}" fill="{WHT}"/>')
    gold_parts.append(f'<path d="{shape_d(gold_star)}" fill="url(#g-gold-u)"/>')
    gold_parts.append(f'<path d="{ray_rim}" stroke="url(#g-gold-u)" stroke-width="2.1" fill="none"/>')
    gold_parts.append(f'<path d="{shape_d(crater_floor)}" fill="#2a1702"/>')
    gold_sil += [sil_f(shape_d(gold_star), 'gold'), sil_s(ray_rim, 2.1, 'gold'), sil_f(shape_d(crater_floor))]
    # craterlets picked out in gold
    dots = []
    for _ in range(140):
        x, y = rng.uniform(420, 800), rng.uniform(330, 800)
        if moon_vis.buffer(-6).contains(Point(x, y)) and rng.random() < 0.55:
            r_ = rng.choice([0.9, 1.2, 1.6, 2.2], p=[.45, .3, .17, .08])
            if r_ > 1.5:
                dots.append(('ring', x, y, r_ + 0.8))
            else:
                dots.append(('dot', x, y, r_))
    dd = ''.join(circle_d(x, y, r_) for kind, x, y, r_ in dots if kind == 'dot')
    rd = ''.join(circle_d(x, y, r_) for kind, x, y, r_ in dots if kind == 'ring')
    gold_parts.append(f'<path d="{dd}" fill="url(#g-gold-u)"/><path d="{rd}" stroke="url(#g-gold-u)" stroke-width="0.9" fill="none"/>')
    gold_sil += [sil_f(dd, 'gold'), sil_s(rd, 0.9, 'gold')]
    # and a few beads of rainbow foil, the way they are scattered over the moon on the sticker this follows
    hb, tries = [], 0
    while len(hb) < 9 and tries < 400:
        tries += 1
        x, y = rng.uniform(430, 790), rng.uniform(380, 790)
        r_ = rng.uniform(2.2, 3.6)
        if moon_vis.buffer(-10).contains(Point(x, y)) and all(math.dist((x, y), (q[0], q[1])) > 46 for q in hb) \
                and all(math.dist((x, y), (MC[0] + MR * c_[0], MC[1] + MR * c_[1])) > 40 for c_, _, _ in named.values()):
            hb.append((x, y, r_))
    hbd = ''.join(circle_d(x, y, r_) for x, y, r_ in hb)
    gold_parts.append(f'<path d="{hbd}" fill="url(#g-bead)" stroke="#FFFFFF" stroke-width=".5"/>')
    gold_sil.append(sil_f(hbd, 'holo'))
    add(f'<g clip-path="url(#moon-clip)">{"".join(white_parts)}{"".join(gold_parts)}{"".join(shade_parts)}</g>', ''.join(gold_sil))

    # ── 2b · a white body in front of the moon, its lower limb shaded in gold ────────────
    wb_vis = WBODY.intersection(CUT).difference(unary_union([WHEEL, LIMB2]).buffer(-1.0))
    wb_d = shape_d(wb_vis)
    # lit from above and a little right, so its limb turns away into gold, then brown, at the lower left
    sh_c = (WB_C[0] + 9, WB_C[1] - 30)
    band = WBODY.difference(disc(sh_c, WB_R - 2, 200)).intersection(wb_vis)
    term = LineString(disc(sh_c, WB_R - 2, 200).exterior.coords).intersection(WBODY.buffer(-0.8)).intersection(wb_vis)
    hatch = []
    for i in range(1, 12):
        t_ = i / 12
        ring = disc((WB_C[0] + 9 * t_, WB_C[1] - 30 * t_), WB_R - 2 * t_, 200).exterior
        hatch.append(LineString(ring.coords).intersection(band.buffer(-0.6)))
    DEFS.append(f'<radialGradient id="g-wb" cx="{WB_C[0] + 30}" cy="{WB_C[1] - 70}" r="{WB_R * 1.5}" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#FFFFFF"/><stop offset=".55" stop-color="#F5F4FA"/><stop offset="1" stop-color="#DCDDE8"/></radialGradient>')
    DEFS.append(f'<radialGradient id="g-limb" cx="{sh_c[0]}" cy="{sh_c[1]}" r="{WB_R + 32}" gradientUnits="userSpaceOnUse">'
                f'<stop offset="{(WB_R - 4) / (WB_R + 32):.3f}" stop-color="#F0D592"/><stop offset="{(WB_R + 6) / (WB_R + 32):.3f}" stop-color="#C08A38"/>'
                f'<stop offset="{(WB_R + 18) / (WB_R + 32):.3f}" stop-color="#8A5A1C"/><stop offset="1" stop-color="#4E300A"/></radialGradient>')
    add(f'<path d="{wb_d}" fill="url(#g-wb)"/><path d="{shape_d(band)}" fill="url(#g-limb)"/>'
        f'<path d="{"".join(lines_d(h) for h in hatch)}" stroke="#3E2406" stroke-width=".55" stroke-opacity=".7" fill="none"/>'
        f'<path d="{lines_d(term)}" stroke="url(#g-gold-u)" stroke-width="1.6" fill="none"/>',
        sil_f(wb_d, 'pearl') + sil_f(shape_d(band), 'gold') + sil_s(lines_d(term), 1.6, 'gold'))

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
    # turned metal catches the light in a bow tie through its centre, and goes grey across it
    axis_ = -38
    bow = ''.join(wedge_d(DC, DR, axis_ + o - h, axis_ + o + h) for o in (0, 180) for h in (5, 11, 19))
    dim = ''.join(wedge_d(DC, DR, axis_ + o - h, axis_ + o + h) for o in (90, 270) for h in (12, 26))
    add(f'<g clip-path="url(#disc-clip)"><path d="{wheel_d}" fill="url(#g-lathe)"/>'
        f'<path d="{dim}" fill="#5D6472" fill-opacity=".045"/><path d="{bow}" fill="url(#g-turn)" fill-opacity=".4"/>{ll}'
        f'<rect width="800" height="800" filter="url(#grain)" opacity=".07"/></g>'
        f'<path d="{wheel_d}" stroke="#8d939d" stroke-opacity=".55" stroke-width=".8" fill="none"/>',
        sil_f(wheel_d, 'wheel'))

    # ── what stands in front of the silver, so the stars can stay clear of it ─────────────
    goat_gx = LX + 22
    goat = box(goat_gx + GOAT_CELL, LY - 13 * GOAT_CELL, goat_gx + 14 * GOAT_CELL, LY)
    logo_sh = logo_shape(LX, LY, LW).buffer(0)
    coord_size, coord_lead = 19.0, 23.5
    coord_x = LX + LW - 1
    coord_y1 = LY - 30
    coords = (text("43°28'N", coord_x, coord_y1 - coord_lead, coord_size, 'mono', 600, 0.06, 'end', fill=BLUE)
              + text("80°32'W", coord_x, coord_y1, coord_size, 'mono', 600, 0.06, 'end', fill=BLUE))
    coord_shape = text_shape(coords)
    arc_r = DR - 17.5
    arc_paths = arc_text('CXC × HACKATHON × WATERLOO', DC, arc_r, 7.0, 18.5, 'grot', 620, 0.34)
    arc_markup = ''.join(arc_paths)
    arc_shape = text_shape(arc_markup)

    # waves and clouds are built now, drawn later, so the stars know where they will be
    waves = []
    # a staircase of them up the lower left edge, each one standing up and breaking to the right, the nearer
    # ones lower and in front
    for i, (bx, by, sc_, rot_) in enumerate(((-52, 566, 1.1, -6), (-10, 676, 1.4, -4), (92, 782, 1.0, -8))):
        waves.append(wave(bx, by, sc_, rot_, seed=i + 1))
    N_BACK = 2                             # the first two stand behind the planet, the last in front of it
    wave_shape = unary_union([w['body'] for w in waves]).buffer(3)
    # the cloud sits on the white body's left shoulder, over the wheel's limb; a paler one stands behind it
    cl_back = cloud(664, 262, 1.0, [(0, 0, 17, 200, 1.1), (26, -12, 21, 210, 1.2), (54, -4, 17, 230, 1.1), (74, 8, 12, 0, 0),
                                    (12, 12, 13, 0, 0), (40, 12, 14, 0, 0)])
    cl_main = cloud(606, 318, 1.08, [(-30, 6, 16, 150, -1.15), (-2, -10, 24, 190, 1.25), (36, -25, 28, 200, 1.3),
                                     (75, -13, 24, 215, 1.25), (104, 2, 17, 230, 1.15), (-14, 22, 14, 120, -1.1),
                                     (14, 25, 15, 0, 0), (43, 22, 15, 160, -1.05), (72, 23, 14, 0, 0), (100, 21, 13, 150, -1.0),
                                     (124, 13, 10, 200, 1.0)])
    cloud_shape = unary_union([cl_main[0], cl_back[0]]).buffer(3)
    planet_vis = PLANET.intersection(CUT)

    front = unary_union([
        logo_sh.buffer(4.5), goat.buffer(4), coord_shape.buffer(3.5), arc_shape.buffer(3.5),
        CRES1.buffer(2), CRES2.buffer(2), planet_vis.buffer(3), wave_shape, cloud_shape,
        CUT.difference(Point(CX, CY).buffer(R - RIM - 3, quad_segs=128)),
    ])
    silver = unary_union([CUT.difference(MOON).difference(WBODY), WHEEL]).difference(front)

    # ── 4 · the stars, embossed through the foil ──────────────────────────────────────────
    stars, cons, names, mw = sky()
    # the Milky Way, as a powder of tiny stars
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
        bands.append(g.intersection(CUT.buffer(10)) if g is not None else None)
    dust = []
    for lvl, g in enumerate(bands):
        if g is None or g.is_empty:
            continue
        x0, y0, x1, y1 = g.bounds
        count = int(g.area * (0.006, 0.007, 0.009)[lvl])
        xs = rng.uniform(x0, x1, count * 3)
        ys = rng.uniform(y0, y1, count * 3)
        ok = contains_xy(g, xs, ys) & contains_xy(silver.buffer(-1.5), xs, ys)
        for x, y in list(zip(xs[ok], ys[ok]))[:count]:
            dust.append((x, y, rng.choice([0.5, 0.65, 0.85, 1.1], p=[.42, .3, .18, .1])))
    dust_d = ''.join(circle_d(x, y, r_) for x, y, r_ in dust)

    # constellation figures
    star_xy = np.array([(ra % 360, dec) for ra, dec, _ in stars])
    star_mag = np.array([m for _, _, m in stars])

    def mag_at(ra, dec):
        d = np.hypot((star_xy[:, 0] - ra % 360 + 180) % 360 - 180, star_xy[:, 1] - dec)
        i = int(np.argmin(d))
        return star_mag[i] if d[i] < 0.08 else 4.5

    line_segs, fig_stars = [], {}
    for strands in cons.values():
        for strand in strands:
            for (ra1, d1), (ra2, d2) in zip(strand, strand[1:]):
                p1, p2 = project(ra1 % 360, d1), project(ra2 % 360, d2)
                if math.dist(p1, (CX, CY)) > R + 120 and math.dist(p2, (CX, CY)) > R + 120:
                    continue
                m1, m2 = mag_at(ra1, d1), mag_at(ra2, d2)
                fig_stars[(round(p1[0], 2), round(p1[1], 2))] = m1
                fig_stars[(round(p2[0], 2), round(p2[1], 2))] = m2
                L = math.dist(p1, p2)
                g1, g2 = star_r(m1) + 2.2, star_r(m2) + 2.2
                if L <= g1 + g2 + 1.5:
                    continue
                ux, uy = (p2[0] - p1[0]) / L, (p2[1] - p1[1]) / L
                line_segs.append(LineString([(p1[0] + ux * g1, p1[1] + uy * g1), (p2[0] - ux * g2, p2[1] - uy * g2)]))
    fig_lines = MultiLineString(line_segs).intersection(silver)
    # the stars themselves: the figures' stars and every other star brighter than 4.3
    dots_ = dict(fig_stars)
    for (ra, dec), m in zip(star_xy, star_mag):
        if m <= 3.6:
            p = project(ra, dec)
            if math.dist(p, (CX, CY)) < R:
                dots_.setdefault((round(p[0], 2), round(p[1], 2)), m)
    pl = [(project(ra, dec), m) for ra, dec, m in PLEIADES]
    pc_ = np.mean([p for p, _ in pl], axis=0)
    dots_ = {k: v for k, v in dots_.items() if math.dist(k, pc_) > 9}
    for (px_, py_), m in pl:                  # drawn four times their true spread, so the seven can be seen
        dots_[(round(pc_[0] + (px_ - pc_[0]) * 4.2, 2), round(pc_[1] + (py_ - pc_[1]) * 4.2, 2))] = min(4.4, m + 0.6)
    star_d, ring_d, bright = [], [], []
    for (x, y), m in dots_.items():
        r_ = star_r(m)
        if not silver.contains(Point(x, y).buffer(r_ + 0.8)):
            continue
        star_d.append((x, y, r_))
        if m < 1.6:
            ring_d.append(circle_d(x, y, r_ + 2.4))
        if m < 0.6:
            bright.append((x, y, r_, m))
    bead_sh = ''.join(circle_d(x + .55, y + .75, r_) for x, y, r_ in star_d)
    bead_hi = ''.join(circle_d(x - r_ * .32, y - r_ * .36, r_ * .3) for x, y, r_ in star_d if r_ > 2.2)
    star_d, ring_d = ''.join(circle_d(x, y, r_) for x, y, r_ in star_d), ''.join(ring_d)

    # names: the three-letter IAU abbreviations, set small, in capitals
    glints = []
    for (ra, dec), m in zip(star_xy, star_mag):
        if m < 0.6:
            glints.append(project(ra, dec))
    lab_parts = []
    taken = front.buffer(2)
    seen = set()
    for desig, ra, dec in ((k, ra, dec) for k, spots in names.items() for ra, dec in spots):
        if desig not in KNOWN:
            continue
        x, y = project(ra % 360, dec)
        if math.dist((x, y), (CX, CY)) > R - 20:
            continue
        if any(math.dist((x, y + 5), (bx, by)) < 26 for bx, by in glints):
            continue
        lab = desig.upper()
        if lab in seen:
            continue
        seen.add(lab)
        t = text(lab, x, y + LAB * .36, LAB, 'mono', 700, 0.12, 'middle', fill='#fff')
        sh = text_shape(t)
        if sh.is_empty or not silver.buffer(-1).contains(sh.envelope.buffer(1.5)):
            continue
        if sh.envelope.buffer(4).intersects(taken):
            continue
        hit = fig_lines.intersection(sh.envelope.buffer(2.5))
        if not hit.is_empty and hit.length > 4:
            # nudge it off the figure, down then up
            for dy in (16, -16, 24, -24):
                t2 = text(lab, x, y + LAB * .36 + dy, LAB, 'mono', 700, 0.12, 'middle', fill='#fff')
                sh2 = text_shape(t2)
                if (silver.buffer(-1).contains(sh2.envelope.buffer(1.5)) and not sh2.envelope.buffer(4).intersects(taken)
                        and fig_lines.intersection(sh2.envelope.buffer(2.5)).length < 2):
                    t, sh = t2, sh2
                    break
            else:
                continue
        lab_parts.append(t)
        taken = taken.union(sh.envelope.buffer(3))
    lab_d = ''.join(lab_parts).replace(' fill="#fff"', '')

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
    rivet = (circle_d(DC[0], DC[1], 7.5), circle_d(DC[0], DC[1], 4.2))

    lab_glyphs = ''.join(re.findall(r'<path [^>]*/>', lab_d))
    con_art = (f'<path d="{dust_d}" fill="url(#g-holo-u)"/>'
               + emboss(lines_d(fig_lines), 1.6) + emboss(lines_d(hour_ring) + lines_d(tick_g), 0.9)
               + emboss(ring_d, 0.8) + emboss(rivet[0], 1.3)
               + f'<g fill="#6E7584" fill-opacity=".5" transform="translate(.6 .75)">{lab_glyphs}</g>'
               f'<g fill="#FFFFFF" transform="translate(-.35 -.45)">{lab_glyphs}</g><g fill="#E9EBEF">{lab_glyphs}</g>'
               f'<path d="{bead_sh}" fill="#4F5767" fill-opacity=".42"/><path d="{star_d}" fill="url(#g-bead)"/>'
               f'<path d="{star_d}" fill="none" stroke="#FFFFFF" stroke-opacity=".55" stroke-width=".5"/>'
               f'<path d="{bead_hi}" fill="#FFFFFF" fill-opacity=".85"/>')
    con_sil = (sil_f(dust_d, 'holo') + sil_s(lines_d(fig_lines), 1.6, 'holo')
               + sil_s(lines_d(hour_ring) + lines_d(tick_g), 0.9, 'holo') + sil_s(ring_d, 0.8, 'holo')
               + sil_f(star_d, 'holo') + ''.join(p.replace('<path ', '<path class="f f-holo" ') for p in lab_parts).replace(' fill="#fff"', '')
               + sil_s(rivet[0], 1.2, 'holo'))
    add(con_art, con_sil)
    # the emboss: every raised line again, as light and as shadow, for the page to slide apart
    EMB.append(f'<path d="{lines_d(fig_lines)}" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
               f'<path d="{lines_d(hour_ring)}{lines_d(tick_g)}" stroke-width=".9" fill="none"/>'
               f'<path d="{ring_d}" stroke-width=".8" fill="none"/>'
               f'<path d="{star_d}" stroke-width=".8" fill="none"/>'
               f'<g stroke="none">{lab_d}</g>'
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

    # ── 6 · waves, curling up from the edge ───────────────────────────────────────────────
    DEFS.append(f'<clipPath id="wave-cut"><circle cx="400" cy="400" r="{R - RIM}"/></clipPath>')
    rdw = np.random.default_rng(31)

    def draw_waves(group):
        wv_art, wv_sil = [], []
        for wv in group:
            body = wv['body'].intersection(CUT.buffer(20))
            k = wv['sc']
            bd = shape_d(body)
            hol = wv['hollow'].intersection(body) if not wv['hollow'].is_empty else None
            hd = shape_d(hol) if hol is not None and not hol.is_empty else ''
            # flow lines, heavier near the crest, broken the way a graver breaks them
            by_w = {}
            for j, pts in wv['flow']:
                w = round(1.05 - 0.65 * (j - 1) / max(1, wv['n'] - 1), 2)
                for q in dashes(LineString(pts), rdw, (9.0, 40.0), (1.4, 3.6)):
                    by_w.setdefault(w, []).append(pts_d(q, False, 1))
            fl = ''.join(f'<path d="{"".join(v)}" stroke="{BLUE_D}" stroke-width="{f2(w)}" fill="none" stroke-linecap="round"/>'
                         for w, v in sorted(by_w.items()))
            fl_sil = ''.join(sil_s("".join(v), w) for w, v in by_w.items())
            ins = ''.join(pts_d(x) for x in wv['inside'])
            cd = pts_d(wv['crest'])
            foam = unary_union([taper(c_, 3.0 * k, 0.25, 0.8) for c_ in wv['claws']] + [taper(wv['lip'], 0.8, 5.2 * k, 1.3)])
            fd = shape_d(foam)
            spd = ''.join(circle_d(x, y, 1.1 * k + 0.4) for x, y in wv['spray'])
            wv_art.append(f'<path d="{bd}" fill="url(#g-sea)"/>'
                          + (f'<path d="{hd}" fill="#F6F9FF" fill-opacity=".88"/>' if hd else '')
                          + fl
                          + f'<path d="{ins}" stroke="{BLUE_D}" stroke-width="{f2(0.7 * k)}" fill="none" stroke-linecap="round"/>'
                          f'<path d="{cd}" stroke="{BLUE_D}" stroke-width="2.4" fill="none" stroke-linecap="round"/>'
                          f'<path d="{fd}" fill="#ffffff" stroke="{BLUE_D}" stroke-width="{f2(0.7 * k + .2)}" stroke-linejoin="round"/>'
                          f'<path d="{spd}" fill="#ffffff" stroke="{BLUE_D}" stroke-width=".5"/>')
            wv_sil.append(sil_f(bd, 'film') + (sil_f(hd, 'pearl') if hd else '') + fl_sil + sil_s(ins, 0.7 * k) + sil_s(cd, 2.4)
                          + sil_f(fd, 'pearl') + sil_s(fd, 0.7 * k + .2) + sil_f(spd, 'pearl'))
        add(f'<g clip-path="url(#wave-cut)">{"".join(wv_art)}</g>', ''.join(wv_sil))

    draw_waves(waves[:N_BACK])

    # ── 7 · the planet rising at the bottom: rainbow foil, engraved in blue ────────────────
    pl_vis = planet_vis.difference(unary_union([w['body'] for w in waves[N_BACK:]]).buffer(-3)) if waves[N_BACK:] else planet_vis
    pl_d = shape_d(planet_vis)
    pc = [(to_sphere(x, y, PC, PR), a, a * 0.2) for x, y, a in
          ((250, 700, 0.07), (330, 760, 0.05), (180, 742, 0.045), (300, 668, 0.03), (390, 700, 0.035), (220, 660, 0.025))]
    rng2 = np.random.default_rng(9)

    def planet_fn(X, Y, u, v, w, step):
        P = np.stack([u, v, w], -1)
        h = np.zeros_like(u)
        for c_, a_, dep in pc:
            d = np.arccos(np.clip(P @ c_, -1, 1)) / a_
            h += np.where(d < 1, (d * d - 1) * dep, 0) + dep * 0.6 * np.exp(-((d - 1) / 0.18) ** 2)
        H = h * PR + smooth_noise(u.shape, 6 / step, rng2) * 0.8 + smooth_noise(u.shape, 30 / step, rng2) * 3.0
        gy, gx = np.gradient(H, step)
        L_ = np.array([-0.4, -0.75, 0.52])
        L_ /= np.linalg.norm(L_)
        nx, ny, nz = u - gx, v - gy, w + 1e-3
        b = np.clip((nx * L_[0] + ny * L_[1] + nz * L_[2]) / np.sqrt(nx * nx + ny * ny + nz * nz), 0, 1)
        ax = np.array([-0.5, -0.35, 0.79])
        f = ((u * ax[0] + v * ax[1] + w * ax[2]) * PR + H * 1.4) / 3.6
        return f, b
    # the ink is where the light is not: heavy lines in the shadow, fine ones toward the light, none in it
    pbins = [(0.0, 1.05, '#1F44B8'), (0.26, 0.78, '#2B50C2'), (0.42, 0.55, '#3B5FCB'), (0.58, 0.34, '#5675D6'), (0.74, 0.2, '#6A88DE')]
    pr_runs, pl_light = engrave(pl_vis, PC, PR, planet_fn, pbins)
    rdp = np.random.default_rng(14)
    pl_lines = []
    for k_, (_, wdt, col) in enumerate(pbins):
        if not col or not pr_runs[k_]:
            continue
        segs = [d_ for ln in pr_runs[k_] for d_ in dashes(ln, rdp, (3.0, 11.0) if k_ > 1 else (7.0, 24.0), (0.9, 2.4))]
        pl_lines.append((wdt, col, ''.join(pts_d(q, False, 1) for q in segs)))
    # and a stipple of blue where the light turns, as on the moon but the other way round
    sx_, sy_ = rdp.uniform(-110, 510, 7000), rdp.uniform(620, 800, 7000)
    ok = contains_xy(pl_vis.buffer(-2), sx_, sy_)
    sx_, sy_ = sx_[ok], sy_[ok]
    lt = pl_light(sx_, sy_)
    keep = rdp.random(len(lt)) < np.clip(1 - np.abs(lt - 0.66) / 0.14, 0, 1) * 0.75
    pst = ''.join(circle_d(x, y, rdp.choice([0.45, 0.6, 0.8], p=[.5, .35, .15])) for x, y in zip(sx_[keep], sy_[keep]))
    pl_rim_in = disc((PC[0] + 5, PC[1] + 9), PR - 0.5, 160)
    pl_rim = PLANET.difference(pl_rim_in).intersection(CUT)
    DEFS.append('<linearGradient id="g-planet" x1="20" y1="640" x2="470" y2="820" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#FFB98E"/><stop offset=".18" stop-color="#FFE27C"/><stop offset=".36" stop-color="#BDF0A6"/>'
                '<stop offset=".54" stop-color="#8ED9F6"/><stop offset=".72" stop-color="#B7A9FB"/><stop offset=".88" stop-color="#F7B0D6"/>'
                '<stop offset="1" stop-color="#FFC59E"/></linearGradient>')
    DEFS.append(f'<clipPath id="planet-clip"><path d="{pl_d}"/></clipPath>')
    add(f'<g clip-path="url(#planet-clip)"><path d="{pl_d}" fill="url(#g-planet)"/>'
        + ''.join(f'<path d="{d_}" stroke="{col}" stroke-width="{wdt}" fill="none" stroke-linecap="round"/>' for wdt, col, d_ in pl_lines)
        + f'<path d="{pst}" fill="#2B50C2"/>'
        f'<path d="{shape_d(pl_rim)}" fill="#ffffff" fill-opacity=".9"/></g>',
        sil_f(pl_d, 'holo') + ''.join(sil_s(d_, wdt) for wdt, col, d_ in pl_lines) + sil_f(pst) + sil_f(shape_d(pl_rim), 'pearl'))

    draw_waves(waves[N_BACK:])

    # ── 8 · clouds: rainbow film, edged twice in gold, every lobe curled ───────────────────
    DEFS.append('<linearGradient id="g-cloud" x1="560" y1="250" x2="760" y2="370" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#EAF0FF"/><stop offset=".25" stop-color="#DCD5FA"/><stop offset=".5" stop-color="#D3EEF8"/>'
                '<stop offset=".72" stop-color="#F4E1F1"/><stop offset="1" stop-color="#DCE6FF"/></linearGradient>')
    cl_art, cl_sil = [], []
    for (shape, curls, beads), back in ((cl_back, True), (cl_main, False)):
        sd = shape_d(shape)
        inner = shape.buffer(-3.4)
        sp = MultiLineString([LineString(c_) for c_ in curls]).intersection(inner.buffer(-0.6)) if curls else None
        spd = lines_d(sp) if sp is not None else ''
        bd_ = ''.join(circle_d(x, y, r_) for x, y, r_ in beads if inner.contains(Point(x, y)))
        ind = lines_d(MultiLineString([LineString(r.coords) for pg in polys(inner) for r in [pg.exterior]]))
        w_out, w_in, w_sp, op = (1.5, 0.6, 1.1, '.75') if back else (2.4, 0.8, 1.6, '1')
        fill = 'url(#g-pearl)' if back else 'url(#g-cloud)'
        cl_art.append(f'<g opacity="{op}"><path d="{sd}" fill="{fill}"/>'
                      f'<path d="{ind}" stroke="url(#g-gold-u)" stroke-width="{w_in}" fill="none"/>'
                      f'<path d="{spd}" stroke="url(#g-gold-u)" stroke-width="{w_sp}" fill="none" stroke-linecap="round"/>'
                      f'<path d="{bd_}" fill="url(#g-gold-u)"/>'
                      f'<path d="{sd}" stroke="url(#g-gold-u)" stroke-width="{w_out}" fill="none" stroke-linejoin="round"/></g>')
        cl_sil.append(sil_f(sd, 'pearl' if back else 'film') + sil_s(ind, w_in, 'gold') + sil_s(spd, w_sp, 'gold')
                      + sil_f(bd_, 'gold') + sil_s(sd, w_out, 'gold'))
    add(f'<g clip-path="url(#wave-cut)">{"".join(cl_art)}</g>', ''.join(cl_sil))

    # ── 9 · gold foil type round the limb ─────────────────────────────────────────────────
    add(f'<g fill="url(#g-gold-u)">{arc_markup}</g>', arc_markup.replace('<path ', '<path class="f f-gold" '))

    # ── 10 · the mark, the goat and where it is, in CXC blue ──────────────────────────────
    ld = logo_d(LX, LY, LW)
    goat_svg = pixel_goat(goat_gx, LY + 0.01, GOAT_CELL, BLUE)
    add(f'<path d="{ld}" fill="{BLUE}"/>{goat_svg}{coords}',
        sil_f(ld, 'wheel', 'a30') + goat_svg.replace('<path ', '<path class="f f-wheel a30" ').replace(f' fill="{BLUE}"', '')
        + coords.replace('<path ', '<path class="f f-wheel a30" ').replace(f' fill="{BLUE}"', ''))

    # ── 11 · sparkles ─────────────────────────────────────────────────────────────────────
    spk_h, spk_g = [], []
    for x, y, r_, kind in ((548, 46, 9, 'h'), (705, 150, 7, 'h'), (392, 238, 6, 'h'), (120, 168, 7.5, 'h'),
                           (452, 556, 6, 'g'), (742, 232, 5, 'g'), (60, 312, 5.5, 'h'), (338, 620, 7, 'h'),
                           (618, 70, 4.5, 'g'), (176, 520, 6, 'h')):
        (spk_h if kind == 'h' else spk_g).append(sparkle_d(x, y, r_))
    for x, y, r_, m in bright:
        spk_g.append(sparkle_d(x, y, r_ * 3.2, 0.1))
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
        id='night', anchor='night', no='08', name='Night Shift', w=int(S), h=int(S), bleed=BLEED,
        art=own(f'<g clip-path="url(#bleed)">{"".join(ART)}</g>'), defs=own(''.join(DEFS)),
        cut=circle_d(CX, CY, R), cut_shape=CUT,
        kind='The foil, again', alt="Sticker 08: a round foil sticker, the star wheel taken further. A wheel of turned silver shows the "
                                    'sky over Waterloo, its constellations raised out of the foil, their stars set as rainbow beads and their '
                                    'three-letter names raised with them, ringed in gold by the words CXC × HACKATHON × WATERLOO, with a '
                                    "rainbow band round its edge. Across it, the CXC logo in blue with a pixel goat, under the coordinates "
                                    "43°28'N 80°32'W. Behind it, a moon cut in white lines out of deep blue, with gold craters and one "
                                    'throwing white rays; a white body shading to gold at its edge, with a rainbow cloud edged in gold '
                                    'resting on it; a rainbow planet engraved in blue; and breaking waves drawn in blue lines rising up '
                                    'the edge, all inside a thin blue rim.',
        live=dict(sil=sil, emb=''.join(EMB)),
    )
