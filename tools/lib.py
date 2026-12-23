"""CXC W27 stickers: shared drawing kit.

Units: every sticker is drawn in tenths of a millimetre (10 user units = 1 mm), so a
line weight of 2.5 is a quarter of a millimetre on the printed sticker.

Type is set with HarfBuzz and written out as outlines, the way artwork goes to a printer:
the stickers look the same in every browser and need no fonts once exported.
"""
import math
import os
import re
import tempfile

import numpy as np
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, 'fonts')

# ── colour: the CXC design system (Figma › Design System) ─────────────────────────────────
C = dict(
    white='#FFFFFF', smoke='#F7F7F7', grey='#E8E8E8', grid='#DBDBDB', semi='#CECECE',
    mid='#757271', dark='#333130', black='#101010',
    blue='#1B66FF', blue_d='#0E49C0', navy='#082B71',
)

# ── the CXC logo, as drawn in the merch portfolio (559 × 163) ─────────────────────────────
LOGO_W, LOGO_H = 559.0, 163.0
_LC = ('M10,0H163A10,10 0 0 1 173,10V64A4,4 0 0 1 169,68H44A8,8 0 0 0 36,76V87A8,8 0 0 0 44,95H169'
       'A4,4 0 0 1 173,99V153A10,10 0 0 1 163,163H10A10,10 0 0 1 0,153V10A10,10 0 0 1 10,0Z')
_LX = ('M10,0H68A4,4 0 0 1 72,4V38A8,8 0 0 0 80,46H94A8,8 0 0 0 102,38V4A4,4 0 0 1 106,0H163'
       'A10,10 0 0 1 173,10V64A4,4 0 0 1 169,68H131A8,8 0 0 0 123,76V87A8,8 0 0 0 131,95H169'
       'A4,4 0 0 1 173,99V153A10,10 0 0 1 163,163H106A4,4 0 0 1 102,159V125A8,8 0 0 0 94,117H80'
       'A8,8 0 0 0 72,125V159A4,4 0 0 1 68,163H10A10,10 0 0 1 0,153V99A4,4 0 0 1 4,95H42'
       'A8,8 0 0 0 50,87V76A8,8 0 0 0 42,68H4A4,4 0 0 1 0,64V10A10,10 0 0 1 10,0Z')
LOGO_GLYPHS = ((_LC, 0.0), (_LX, 193.0), (_LC, 386.0))

# the pixel goat that stands on the logo: 15 × 13 cells, as (col, row, run)
GOAT_PX = [(8, 0, 1), (9, 1, 1), (9, 2, 2), (8, 3, 5), (9, 4, 6), (0, 5, 1), (9, 5, 4), (1, 6, 11), (13, 6, 1),
           (1, 7, 11), (1, 8, 11), (2, 9, 9)] + [(c, r, 1) for r in (10, 11, 12) for c in (2, 4, 9, 11)]
GOAT_COLS, GOAT_ROWS = 15, 13


# ── numbers ───────────────────────────────────────────────────────────────────────────────
def n(v, p=1):
    """A number as short as it can be written."""
    s = f'{v:.{p}f}'
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


# ── path data → points ────────────────────────────────────────────────────────────────────
_TOK = re.compile(r'([MmLlHhVvCcSsQqTtAaZz])|(-?\d*\.?\d+(?:[eE][-+]?\d+)?)')


def _arc(x1, y1, rx, ry, phi, fa, fs, x2, y2, step=2.0):
    """SVG endpoint arc → points (the end point included, the start point not)."""
    if rx == 0 or ry == 0:
        return [(x2, y2)]
    phi = math.radians(phi)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = x1p ** 2 / rx ** 2 + y1p ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * y1p ** 2 - ry ** 2 * x1p ** 2
    den = rx ** 2 * y1p ** 2 + ry ** 2 * x1p ** 2
    co = math.sqrt(max(0, num / den)) * (-1 if fa == fs else 1)
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx, cy = cp * cxp - sp * cyp + (x1 + x2) / 2, sp * cxp + cp * cyp + (y1 + y2) / 2
    a1 = math.atan2((y1p - cyp) / ry, (x1p - cxp) / rx)
    a2 = math.atan2((-y1p - cyp) / ry, (-x1p - cxp) / rx)
    da = a2 - a1
    if fs and da < 0:
        da += 2 * math.pi
    if not fs and da > 0:
        da -= 2 * math.pi
    k = max(4, int(abs(da) * max(rx, ry) / step) + 1)
    out = []
    for i in range(1, k + 1):
        a = a1 + da * i / k
        ex, ey = rx * math.cos(a), ry * math.sin(a)
        out.append((cx + cp * ex - sp * ey, cy + sp * ex + cp * ey))
    out[-1] = (x2, y2)
    return out


def flatten(d, step=2.0):
    """Path data → a list of sub-paths, each a list of (x, y). Curves become short straight runs."""
    toks = [(m.group(1), m.group(2)) for m in _TOK.finditer(d)]
    i, subs, cur = 0, [], []
    x = y = sx = sy = 0.0
    lcx = lcy = None
    cmd = None

    def num():
        nonlocal i
        v = float(toks[i][1])
        i += 1
        return v

    while i < len(toks):
        if toks[i][0]:
            cmd = toks[i][0]
            i += 1
            if cmd in 'Zz':
                if cur:
                    subs.append(cur)
                cur, x, y = [], sx, sy
                continue
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == 'M':
            if cur:
                subs.append(cur)
            x, y = num() + ox, num() + oy
            sx, sy, cur = x, y, [(x, y)]
            cmd = 'l' if rel else 'L'
        elif c == 'L':
            x, y = num() + ox, num() + oy
            cur.append((x, y))
        elif c == 'H':
            x = num() + ox
            cur.append((x, y))
        elif c == 'V':
            y = num() + oy
            cur.append((x, y))
        elif c in 'CS':
            if c == 'C':
                x1, y1 = num() + ox, num() + oy
            else:
                x1, y1 = (2 * x - lcx, 2 * y - lcy) if lcx is not None else (x, y)
            x2, y2, x3, y3 = num() + ox, num() + oy, num() + ox, num() + oy
            ln = math.dist((x, y), (x1, y1)) + math.dist((x1, y1), (x2, y2)) + math.dist((x2, y2), (x3, y3))
            k = max(6, int(ln / step))
            for j in range(1, k + 1):
                t = j / k
                u = 1 - t
                cur.append((u ** 3 * x + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
                            u ** 3 * y + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3))
            x, y, lcx, lcy = x3, y3, x2, y2
            continue
        elif c in 'QT':
            if c == 'Q':
                x1, y1 = num() + ox, num() + oy
            else:
                x1, y1 = (2 * x - lcx, 2 * y - lcy) if lcx is not None else (x, y)
            x2, y2 = num() + ox, num() + oy
            ln = math.dist((x, y), (x1, y1)) + math.dist((x1, y1), (x2, y2))
            k = max(5, int(ln / step))
            for j in range(1, k + 1):
                t = j / k
                u = 1 - t
                cur.append((u * u * x + 2 * u * t * x1 + t * t * x2, u * u * y + 2 * u * t * y1 + t * t * y2))
            x, y, lcx, lcy = x2, y2, x1, y1
            continue
        elif c == 'A':
            rx, ry, phi, fa, fs = num(), num(), num(), int(num()), int(num())
            x2, y2 = num() + ox, num() + oy
            cur.extend(_arc(x, y, rx, ry, phi, fa, fs, x2, y2, step))
            x, y = x2, y2
        lcx = lcy = None
    if cur:
        subs.append(cur)
    return subs


def poly(d, step=2.0):
    """Path data → a shapely shape (even-odd, like a compound path)."""
    out = None
    for s in flatten(d, step):
        if len(s) < 3:
            continue
        p = Polygon(s).buffer(0)
        out = p if out is None else out.symmetric_difference(p)
    return out


# ── shapes → path data ────────────────────────────────────────────────────────────────────
def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for p in getattr(g, 'geoms', []) for p in _polys(p)]


def path(g, p=1):
    """A shapely shape → straight-edged path data."""
    out = []
    for pg in _polys(g):
        for r in [pg.exterior, *pg.interiors]:
            cs = list(r.coords)[:-1]
            out.append('M' + 'L'.join(f'{n(x, p)} {n(y, p)}' for x, y in cs) + 'Z')
    return ''.join(out)


def _resample(pts, gap):
    pts = np.asarray(pts, float)
    seg = np.hypot(*(np.roll(pts, -1, 0) - pts).T)
    tot = seg.sum()
    k = max(8, int(tot / gap))
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, tot, k, endpoint=False)
    ext = np.vstack([pts, pts[:1]])
    return np.column_stack([np.interp(t, cum, ext[:, 0]), np.interp(t, cum, ext[:, 1])])


def _gauss_closed(pts, sigma):
    if sigma <= 0:
        return pts
    r = int(sigma * 3) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(pts)
    for c in range(2):
        v = np.concatenate([pts[-r:, c], pts[:, c], pts[:r, c]])
        out[:, c] = np.convolve(v, k, 'valid')
    return out


def _cr_closed(pts, p=1, lines=False):
    """Closed Catmull-Rom spline through the points, as cubic Béziers. With `lines`, the pieces that lie along one
    straight line, end to end, are written as a single line: the same curve in fewer pieces."""
    k = len(pts)
    at = [(pts[i - 1], pts[i], pts[(i + 1) % k], pts[(i + 2) % k]) for i in range(k)]

    def straight(q0, q1, q2, q3):
        """The four points a piece is made from lie in a row along one line: the piece is a straight line."""
        ux, uy = q2[0] - q1[0], q2[1] - q1[1]
        long = math.hypot(ux, uy)
        if long < 1e-9:
            return False
        off = max(abs((q[0] - q1[0]) * uy - (q[1] - q1[1]) * ux) / long for q in (q0, q3))
        return off < 1e-4 and (q1[0] - q0[0]) * ux + (q1[1] - q0[1]) * uy > 0 and (q3[0] - q2[0]) * ux + (q3[1] - q2[1]) * uy > 0

    flat = [lines and straight(*q) for q in at]
    first = next((i for i in range(k) if flat[i - 1] and not flat[i]), 0) if any(flat) and not all(flat) else 0
    out = [f'M{n(pts[first][0], p)} {n(pts[first][1], p)}']
    for j in range(k):
        i = (first + j) % k
        p0, p1, p2, p3 = at[i]
        if flat[i]:
            if j == k - 1 or not flat[(i + 1) % k]:           # the last piece of a straight run: one line to its end
                out.append(f'L{n(p2[0], p)} {n(p2[1], p)}')
            continue
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        out.append(f'C{n(c1[0], p)} {n(c1[1], p)} {n(c2[0], p)} {n(c2[1], p)} {n(p2[0], p)} {n(p2[1], p)}')
    return ''.join(out) + 'Z'


def smooth_ring(pts, gap=6.0, sigma=1.2, tol=0.5, p=1):
    """A closed run of points → a smooth closed curve (resample, relax, thin, spline).

    The spline wants its points evenly spaced, and thinning leaves them uneven where a shape has long straight sides:
    the curve then wavers at both ends of each side. For such a shape pass tol=None: nothing is thinned, and each
    straight side is written as one line."""
    q = _gauss_closed(_resample(pts, gap), sigma)
    if tol is None:
        return _cr_closed([tuple(v) for v in q], p, lines=True)
    ring = Polygon(q).exterior.simplify(tol)
    cs = list(ring.coords)[:-1]
    if len(cs) < 4:
        cs = [tuple(v) for v in q]
    return _cr_closed(cs, p)


def smooth_path(g, gap=6.0, sigma=1.2, tol=0.5, p=1):
    """A shapely shape → smooth path data. For organic shapes: it rounds every corner."""
    out = []
    for pg in _polys(g):
        for r in [pg.exterior, *pg.interiors]:
            out.append(smooth_ring(list(r.coords)[:-1], gap, sigma, tol, p))
    return ''.join(out)


def smooth_open(pts, p=1):
    """Open Catmull-Rom spline through the points."""
    pts = [tuple(v) for v in pts]
    if len(pts) < 3:
        return 'M' + 'L'.join(f'{n(x, p)} {n(y, p)}' for x, y in pts)
    ext = [pts[0]] + pts + [pts[-1]]
    out = [f'M{n(pts[0][0], p)} {n(pts[0][1], p)}']
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        out.append(f'C{n(c1[0], p)} {n(c1[1], p)} {n(c2[0], p)} {n(c2[1], p)} {n(p2[0], p)} {n(p2[1], p)}')
    return ''.join(out)


def _tight(vals):
    """Whole numbers one after another, as tightly as path data allows: a minus sign is its own separator."""
    out = []
    for v in vals:
        t = str(int(v))
        out.append(t if not out or t[0] == '-' else ' ' + t)
    return ''.join(out)


def soft_ring(pts, gap=4.0, sigma=1.0, tol=0.15, res=2):
    """A closed run of points → a soft closed curve, written small: for shapes with a great many points.

    The points are evened out and used as the corners of a control polygon, and the curve runs through the middle of
    every side (a quadratic B-spline). It is written as relative steps in whole numbers of 1/res of a unit, so the
    path must be drawn at scale(1/res). Each step costs a handful of characters, where smooth_ring's costs thirty.
    Rounding is carried forward from step to step, so it never builds up along the curve."""
    q = _gauss_closed(_resample(pts, gap), sigma)
    cs = [(x * res, y * res) for x, y in list(Polygon(q).exterior.simplify(tol).coords)[:-1]]
    k = len(cs)
    if k < 4:
        cs = [(x * res, y * res) for x, y in q]
        k = len(cs)
    sx, sy = round((cs[0][0] + cs[1][0]) / 2), round((cs[0][1] + cs[1][1]) / 2)
    cx, cy = round(cs[1][0]), round(cs[1][1])                       # the first corner is written out
    ex, ey = round((cx + cs[2 % k][0]) / 2), round((cy + cs[2 % k][1]) / 2)
    out = [f'M{sx} {sy}q', _tight((cx - sx, cy - sy, ex - sx, ey - sy)), 't']
    steps = []
    for j in range(1, k):
        cx, cy = 2 * ex - cx, 2 * ey - cy                           # every later corner is the last one, mirrored
        nx, ny = cs[(j + 2) % k]
        px, py = (sx, sy) if j == k - 1 else (round((cx + nx) / 2), round((cy + ny) / 2))
        steps += [px - ex, py - ey]
        ex, ey = px, py
    out.append(_tight(steps))
    return ''.join(out) + 'Z'


def soft_path(g, gap=4.0, sigma=1.0, tol=0.15, res=2):
    """A shapely shape → soft path data in whole numbers of 1/res of a unit: draw it at scale(1/res). See soft_ring."""
    out = []
    for pg in _polys(g):
        for r in [pg.exterior, *pg.interiors]:
            out.append(soft_ring(list(r.coords)[:-1], gap, sigma, tol, res))
    return ''.join(out)


def sweep(g, dx, dy):
    """The area a shape covers as it slides by (dx, dy): its side walls, seen from the front."""
    parts = []
    for pg in _polys(g):
        parts += [pg, affinity.translate(pg, dx, dy)]
        for r in [pg.exterior, *pg.interiors]:
            cs = list(r.coords)
            for (ax, ay), (bx, by) in zip(cs, cs[1:]):
                q = Polygon([(ax, ay), (bx, by), (bx + dx, by + dy), (ax + dx, ay + dy)])
                if q.area > 1e-6:
                    parts.append(q.buffer(0))
    return unary_union(parts)


def rrect(x, y, w, h, r):
    """Rounded rectangle as a shapely shape."""
    r = min(r, w / 2, h / 2)
    return box(x + r, y + r, x + w - r, y + h - r).buffer(r, quad_segs=24) if r > 0 else box(x, y, x + w, y + h)


def rrect_d(x, y, w, h, r):
    """Rounded rectangle as path data, with true arcs."""
    r = min(r, w / 2, h / 2)
    return (f'M{n(x + r, 2)} {n(y, 2)}H{n(x + w - r, 2)}A{n(r, 2)} {n(r, 2)} 0 0 1 {n(x + w, 2)} {n(y + r, 2)}'
            f'V{n(y + h - r, 2)}A{n(r, 2)} {n(r, 2)} 0 0 1 {n(x + w - r, 2)} {n(y + h, 2)}H{n(x + r, 2)}'
            f'A{n(r, 2)} {n(r, 2)} 0 0 1 {n(x, 2)} {n(y + h - r, 2)}V{n(y + r, 2)}A{n(r, 2)} {n(r, 2)} 0 0 1 {n(x + r, 2)} {n(y, 2)}Z')


# ── the logo ──────────────────────────────────────────────────────────────────────────────
def logo_d(x=0.0, y=0.0, w=LOGO_W):
    """The logo as exact path data (arcs kept), placed at (x, y) and w wide."""
    k = w / LOGO_W
    out = []
    for d, tx in LOGO_GLYPHS:
        toks = [(m.group(1), m.group(2)) for m in _TOK.finditer(d)]
        i, cmd, s = 0, None, []
        while i < len(toks):
            if toks[i][0]:
                cmd = toks[i][0]
                i += 1
                if cmd == 'Z':
                    s.append('Z')
                continue
            if cmd in 'M':
                s.append(f'M{n(x + (float(toks[i][1]) + tx) * k, 2)} {n(y + float(toks[i + 1][1]) * k, 2)}')
                i += 2
            elif cmd == 'H':
                s.append(f'H{n(x + (float(toks[i][1]) + tx) * k, 2)}')
                i += 1
            elif cmd == 'V':
                s.append(f'V{n(y + float(toks[i][1]) * k, 2)}')
                i += 1
            elif cmd == 'A':
                rx, ry, ph, fa, fs, ex, ey = (float(toks[i + j][1]) for j in range(7))
                s.append(f'A{n(rx * k, 2)} {n(ry * k, 2)} 0 {int(fa)} {int(fs)} {n(x + (ex + tx) * k, 2)} {n(y + ey * k, 2)}')
                i += 7
        out.append(''.join(s))
    return ''.join(out)


def logo_shape(x=0.0, y=0.0, w=LOGO_W, step=0.6):
    """The logo as a shapely shape."""
    return poly(logo_d(x, y, w), step)


def logo(x, y, w, fill, extra=''):
    return f'<path d="{logo_d(x, y, w)}" fill="{fill}"{extra}/>'


def pixel_goat(x, y, cell, fill, flip=False, extra=''):
    """The pixel goat with its feet on (x … x + 15 cells, y): y is the ground line."""
    d = []
    for c, r, run in GOAT_PX:
        cx = (GOAT_COLS - c - run) if flip else c
        d.append(f'M{n(x + cx * cell, 2)} {n(y - (GOAT_ROWS - r) * cell, 2)}h{n(run * cell, 2)}v{n(cell, 2)}h{n(-run * cell, 2)}z')
    return f'<path d="{"".join(d)}" fill="{fill}"{extra}/>'


# ── the MLH letters ───────────────────────────────────────────────────────────────────────
# Path data in a box 24 wide, from the Simple Icons set (simpleicons.org, CC0). They stand in for the mark as Major
# League Hacking supplies it: artwork that goes to print should carry their own file, placed where these letters are.
_MLH = ('M23.769 6.947c.063 0 .119.02.16.063a.225.225 0 0 1 .071.161v7.778a.213.213 0 0 1-.07.161.222.222 0 0 1-.'
        '161.064H22.07a.228.228 0 0 1-.231-.224v-2.715a.206.206 0 0 0-.063-.154c-.042-.042-.091-.056-.162-.056h-2'
        '.377a.25.25 0 0 0-.161.056.212.212 0 0 0-.07.154v2.714c0 .147-.078.225-.232.225h-1.683c-.155 0-.232-.078'
        '-.232-.225V7.171c0-.147.077-.224.232-.224h1.683c.154 0 .231.077.231.224v2.63c0 .148.078.225.232.225h2.37'
        '7c.064 0 .12-.021.162-.063a.222.222 0 0 0 .063-.162v-2.63a.21.21 0 0 1 .07-.161.222.222 0 0 1 .161-.063z'
        'm-8.374 6.207c.063 0 .119.02.154.063a.222.222 0 0 1 .063.161v1.55a.234.234 0 0 1-.063.161.206.206 0 0 1-'
        '.154.064h-5.45c-.154 0-.231-.078-.231-.225V7.171c0-.147.077-.224.231-.224h1.67c.154 0 .23.077.23.224v5.7'
        '8a.19.19 0 0 0 .07.154c.043.042.099.056.162.056h3.318zm-7.75-6.102c.161.07.301.168.42.288.12.119.21.26.2'
        '88.42.07.162.105.337.105.52v6.648a.206.206 0 0 1-.063.154.206.206 0 0 1-.154.064H6.649a.181.181 0 0 1-.1'
        '48-.064.231.231 0 0 1-.056-.154V8.883H5.162v6.045a.231.231 0 0 1-.056.154.191.191 0 0 1-.147.064H3.514a.'
        '206.206 0 0 1-.155-.064.206.206 0 0 1-.063-.154V8.883H2.013v6.045c0 .147-.07.218-.218.218H.217c-.147 0-.'
        '217-.07-.217-.218V7.164c0-.147.07-.217.217-.217H7.12c.189 0 .357.035.526.105z')
_MLH_TOP, _MLH_FOOT = 6.947, 15.174          # where the letters stand in that box
MLH_AR = 24.0 / (_MLH_FOOT - _MLH_TOP)       # how wide the three letters are for their height


def mlh(cx, top, h, fill, extra=''):
    """The MLH letters, h tall, centred on cx with their top edge at `top`."""
    k = h / (_MLH_FOOT - _MLH_TOP)
    return f'<path transform="translate({n(cx - 12 * k, 2)} {n(top - _MLH_TOP * k, 2)}) scale({k:.5f})" d="{_MLH}" fill="{fill}"{extra}/>'


# ── type, set and outlined ────────────────────────────────────────────────────────────────
_FILES = {'grot': 'InterTight-latin.woff2', 'mono': 'AtkinsonHyperlegibleMono-latin.woff2', 'wide': 'Archivo-latin.woff2'}
_faces = {}


def _face(key):
    if key not in _faces:
        src = os.path.join(FONT_DIR, _FILES[key])
        ttf = os.path.join(tempfile.gettempdir(), 'cxc-' + _FILES[key].replace('.woff2', '.ttf'))
        if not os.path.exists(ttf) or os.path.getmtime(ttf) < os.path.getmtime(src):
            f = TTFont(src)
            f.flavor = None
            f.save(ttf)
        _faces[key] = hb.Face(hb.Blob.from_file_path(ttf))
    return _faces[key]


def _shape(s, font, wght, ls, feats):
    """→ (the font, [(glyph, x, y, advance)], the line's width, units per em). `wght` is a weight, or, for a font
    with more than one axis, all of them: {'wdth': 125, 'wght': 900}."""
    face = _face(font)
    f = hb.Font(face)
    f.set_variations(wght if isinstance(wght, dict) else {'wght': wght})
    buf = hb.Buffer()
    buf.add_str(s)
    buf.guess_segment_properties()
    hb.shape(f, buf, feats or {})
    upm = face.upem
    x, glyphs = 0.0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs.append((info.codepoint, x + pos.x_offset, pos.y_offset, pos.x_advance))
        x += pos.x_advance + ls * upm
    return f, glyphs, (x - ls * upm if glyphs else 0.0), upm


def text_w(s, size, font='grot', wght=800, ls=0.0, feats=None):
    """How wide a line sets."""
    _, _, w, upm = _shape(s, font, wght, ls, feats)
    return w * size / upm


def text(s, x, y, size, font='grot', wght=800, ls=0.0, anchor='start', fill='#101010', feats=None, extra=''):
    """A line of type as one outlined path. (x, y) is the baseline; ls is tracking in em."""
    f, glyphs, w, upm = _shape(s, font, wght, ls, feats)
    k = size / upm
    x0 = x - (w * k if anchor == 'end' else w * k / 2 if anchor == 'middle' else 0)
    pen = SVGPathPen(None, ntos=lambda v: str(int(round(v))))
    for gid, gx, gy, _ in glyphs:
        f.draw_glyph_with_pen(gid, TransformPen(pen, (1, 0, 0, 1, gx, gy)))
    d = pen.getCommands()
    fl = f' fill="{fill}"' if fill else ''
    return f'<path transform="translate({n(x0, 2)} {n(y, 2)}) scale({k:.5f} {-k:.5f})" d="{d}"{fl}{extra}/>'


def _ink(d, step):
    """A glyph's path data → its ink as a shape, filled the way a renderer fills it: contours that run one way are
    ink, even where two of them overlap, and those that run the other way are counters."""
    subs = [q for q in flatten(d, step) if len(q) > 2]
    area = [sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(q, q[1:] + q[:1])) for q in subs]
    way = math.copysign(1, max(area, key=abs))
    ink = unary_union([Polygon(q).buffer(0) for q, ar in zip(subs, area) if ar * way > 0])
    holes = [Polygon(q).buffer(0) for q, ar in zip(subs, area) if ar * way < 0]
    return ink.difference(unary_union(holes)) if holes else ink


def arc_text(s, cx, cy, r, size, font='grot', wght=800, ls=0.0, fill='#101010', extra='', space=None):
    """A line of type round a circle about (cx, cy), as one outlined path: its baseline has radius r, every letter
    stands upright on it, and the middle of the line is at the top of the circle. It is the ink that is centred, not
    the letters' boxes: the line reaches as far to the left of cx as to the right. With `space`, a word space is
    that wide, in em, with no letterspacing added to either side of it, which would open it too far.
    → (the path, each letter as a shapely shape)."""
    f, glyphs, _, upm = _shape(s, font, wght, ls, None)
    k = size / upm
    inked, moved = [], 0.0
    for gid, gx, _, adv in glyphs:
        pen = SVGPathPen(None)
        f.draw_glyph_with_pen(gid, pen)
        if pen.getCommands():
            inked.append((gid, gx + moved, adv, _ink(pen.getCommands(), 8.0)))
        elif space is not None:                                    # a word space: its own width, not the font's
            moved += (space - 2 * ls) * upm - adv
    mid = (inked[0][1] + inked[0][3].bounds[0] + inked[-1][1] + inked[-1][3].bounds[2]) / 2
    for _ in range(8):
        mats = []
        for _, gx, adv, _ in inked:
            t = (gx + adv / 2 - mid) * k / r                       # how far round the circle the letter's middle is
            c, sn = math.cos(t), math.sin(t)
            mats.append((k * c, k * sn, k * sn, -k * c, cx + r * sn - adv * k * c / 2, cy - r * c - adv * k * sn / 2))
        letters = [affinity.affine_transform(g, m) for (_, _, _, g), m in zip(inked, mats)]
        off = (min(g.bounds[0] for g in letters) + max(g.bounds[2] for g in letters)) / 2 - cx
        if abs(off) < 0.002:
            break
        mid += off / k
    pen = SVGPathPen(None, ntos=lambda v: n(v, 2))
    for (gid, _, _, _), (xx, yx, xy, yy, dx, dy) in zip(inked, mats):
        f.draw_glyph_with_pen(gid, TransformPen(pen, (xx, xy, yx, yy, dx, dy)))
    fl = f' fill="{fill}"' if fill else ''
    return f'<path d="{pen.getCommands()}"{fl}{extra}/>', letters


CAP = {'grot': 1490 / 2048, 'mono': 0.668, 'wide': 0.688}   # cap height, in em
XH = {'grot': 1118 / 2048, 'mono': 0.496}    # x-height, in em
MONO_ADV = 0.632                             # the mono's advance, in em
