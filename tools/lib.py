"""CXC W27 stickers: shared drawing kit.

Units: every sticker is drawn in tenths of a millimetre (10 user units = 1 mm), so a
line weight of 2.5 is a quarter of a millimetre on the printed sticker.

Type is set with HarfBuzz and written out as outlines, the way artwork goes to a printer:
the stickers look the same in every browser and need no fonts once exported. text() gives a
line as a path; text_shape() gives it as a shape, to bend (warp) or build on, and fit_path()
turns any dense shape back into a few clean curves.
"""
import math
import os
import re
import tempfile

import numpy as np
import shapely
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


def _cr_closed(pts, p=1):
    """Closed Catmull-Rom spline through the points, as cubic Béziers."""
    k = len(pts)
    out = [f'M{n(pts[0][0], p)} {n(pts[0][1], p)}']
    for i in range(k):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % k], pts[(i + 2) % k]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        out.append(f'C{n(c1[0], p)} {n(c1[1], p)} {n(c2[0], p)} {n(c2[1], p)} {n(p2[0], p)} {n(p2[1], p)}')
    return ''.join(out) + 'Z'


def smooth_ring(pts, gap=6.0, sigma=1.2, tol=0.5, p=1):
    """A closed run of points → a smooth closed curve (resample, relax, thin, spline)."""
    q = _gauss_closed(_resample(pts, gap), sigma)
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


def warp(g, fn, gap=2.0):
    """Bend a shape: every point (x, y) moves to fn(x, y), which takes arrays and gives arrays.
    Edges are first cut into runs no longer than `gap`, so that straight edges can bend too."""
    out = shapely.transform(shapely.segmentize(g, gap), lambda a: np.column_stack(fn(a[:, 0], a[:, 1])))
    return out if out.is_valid else out.buffer(0)


# ── shapes → curves: cubic Béziers fitted to a dense outline, corners kept ────────────────
def _bez(b, t):
    u = 1 - t
    return ((u ** 3)[:, None] * b[0] + (3 * u * u * t)[:, None] * b[1]
            + (3 * u * t * t)[:, None] * b[2] + (t ** 3)[:, None] * b[3])


def _unit(v):
    k = math.hypot(v[0], v[1])
    return v / k if k > 1e-12 else np.array([1.0, 0.0])


def _fit_run(pts, t1, t2, tol):
    """Schneider's fit: the fewest cubics that stay within tol of a run of points.
    t1 and t2 are the unit tangents at its two ends, each pointing into the run."""
    p0, p3 = pts[0], pts[-1]
    chord = math.hypot(*(p3 - p0))
    if len(pts) == 2:
        return [np.array([p0, p0 + t1 * chord / 3, p3 + t2 * chord / 3, p3])]
    u = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    u /= u[-1]
    i = len(pts) // 2
    for go in range(5):
        v = 1 - u
        b1, b2 = 3 * u * v * v, 3 * u * u * v
        a1, a2 = t1 * b1[:, None], t2 * b2[:, None]
        rest = pts - (p0 * (v ** 3 + b1)[:, None] + p3 * (b2 + u ** 3)[:, None])
        c00, c01, c11 = (a1 * a1).sum(), (a1 * a2).sum(), (a2 * a2).sum()
        x0, x1 = (a1 * rest).sum(), (a2 * rest).sum()
        det = c00 * c11 - c01 * c01
        al1, al2 = ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det) if abs(det) > 1e-12 else (0.0, 0.0)
        if al1 < 1e-6 * chord or al2 < 1e-6 * chord:
            al1 = al2 = chord / 3
        bz = np.array([p0, p0 + t1 * al1, p3 + t2 * al2, p3])
        off = _bez(bz, u) - pts
        err = (off * off).sum(1)
        i = int(err.argmax())
        if err[i] <= tol * tol:
            return [bz]
        if err[i] > 25 * tol * tol or go == 4:
            break
        d1 = (3 * (v * v)[:, None] * (bz[1] - bz[0]) + 6 * (v * u)[:, None] * (bz[2] - bz[1])
              + 3 * (u * u)[:, None] * (bz[3] - bz[2]))
        d2 = 6 * v[:, None] * (bz[2] - 2 * bz[1] + bz[0]) + 6 * u[:, None] * (bz[3] - 2 * bz[2] + bz[1])
        den = (d1 * d1).sum(1) + (off * d2).sum(1)
        u = np.clip(u - np.where(np.abs(den) > 1e-12, (off * d1).sum(1) / np.where(den == 0, 1, den), 0), 0, 1)
        u[0], u[-1] = 0.0, 1.0
    i = min(max(i, 1), len(pts) - 2)
    tc = _unit(pts[i - 1] - pts[i + 1])
    return _fit_run(pts[:i + 1], t1, tc, tol) + _fit_run(pts[i:], -tc, t2, tol)


def _fit_pts(pts, closed, tol, corner):
    """A dense run of points → a list of pieces: ('L', end) or ('C', c1, c2, end), and the start point."""
    pts = np.asarray(pts, float)
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-6])
    pts = pts[keep]
    if closed and len(pts) > 1 and math.hypot(*(pts[0] - pts[-1])) < 1e-6:
        pts = pts[:-1]
    k = len(pts)
    if k < (3 if closed else 2):
        return None, []
    cosmin = math.cos(math.radians(corner))
    if closed:
        d = np.roll(pts, -1, 0) - pts
        d /= np.maximum(np.hypot(*d.T), 1e-12)[:, None]
        turn = (d * np.roll(d, 1, 0)).sum(1)                  # cosine of the turn at each point
        cs = [int(v) for v in np.nonzero(turn < cosmin)[0]]
        if not cs:
            t = _unit(pts[1] - pts[-1])
            runs = [(np.vstack([pts, pts[:1]]), t, -t)]
        else:
            runs = []
            for a, b in zip(cs, cs[1:] + [cs[0] + k]):
                run = pts[np.arange(a, b + 1) % k]
                runs.append((run, _unit(run[1] - run[0]), _unit(run[-2] - run[-1])))
        start = runs[0][0][0]
    else:
        d = np.diff(pts, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-12)[:, None]
        turn = (d[1:] * d[:-1]).sum(1)
        cs = [0] + [int(v) + 1 for v in np.nonzero(turn < cosmin)[0]] + [k - 1]
        runs = [(pts[a:b + 1], _unit(pts[a + 1] - pts[a]), _unit(pts[b - 1] - pts[b])) for a, b in zip(cs, cs[1:]) if b > a]
        start = pts[0]
    out = []
    for run, t1, t2 in runs:
        for bz in _fit_run(run, t1, t2, tol):
            ch = bz[3] - bz[0]
            ln = math.hypot(*ch)
            flat = ln < 1e-9 or max(abs(ch[0] * (q[1] - bz[0][1]) - ch[1] * (q[0] - bz[0][0])) for q in bz[1:3]) / max(ln, 1e-9) < tol / 3
            out.append(('L', bz[3]) if flat else ('C', bz[1], bz[2], bz[3]))
    return start, out


def _num(vals, p):
    """Numbers for a path command, packed the way SVG lets them be."""
    s = ''
    for v in vals:
        t = n(v, p)
        if t.startswith('0.'):
            t = t[1:]
        elif t.startswith('-0.'):
            t = '-' + t[2:]
        s += t if (not s or t[0] == '-') else ' ' + t
    return s


def _fit_d(pts, closed, tol, corner, p):
    start, pieces = _fit_pts(pts, closed, tol, corner)
    if start is None:
        return ''
    q = 10 ** p
    cx, cy = round(start[0] * q) / q, round(start[1] * q) / q
    o, last = [f'M{n(cx, p)} {n(cy, p)}'], ''
    for pc in pieces:
        ab = [(round(v[0] * q) / q, round(v[1] * q) / q) for v in pc[1:]]
        rel = [w for x, y in ab for w in (x - cx, y - cy)]
        cmd = pc[0].lower()
        body = _num(rel, p)
        o.append((cmd if cmd != last else ('' if body[0] == '-' else ' ')) + body)
        last = cmd
        cx, cy = ab[-1]
    return ''.join(o) + ('z' if closed else '')


def fit_path(g, tol=0.3, corner=30.0, p=1, gap=None):
    """A shapely shape → compact path data: cubic Béziers within `tol` of the outline, with every corner
    sharper than `corner` degrees kept as a corner. For outlines that are already dense (flattened
    type, warped or buffered shapes, contours). Lines are accepted too, and come back as open paths.
    The crumbs that shape arithmetic leaves behind (rings of no length, stray points) are dropped."""
    gap = gap or max(1.5, 6 * tol)
    if g is None or g.is_empty:
        return ''

    def run(r, closed):
        if r.length < 4 * tol:
            return ''
        try:
            r = shapely.segmentize(r, gap)
        except shapely.errors.GEOSException:
            pass
        return _fit_d(r.coords, closed, tol, corner, p)

    out = []
    for part in getattr(g, 'geoms', [g]):
        if part.geom_type == 'Polygon':
            out += [run(r, True) for r in [part.exterior, *part.interiors]]
        elif part.geom_type in ('LineString', 'LinearRing'):
            out.append(run(part, part.geom_type == 'LinearRing'))
        elif hasattr(part, 'geoms'):
            out.append(fit_path(part, tol, corner, p, gap))
    return ''.join(out)


def fit_open(pts, tol=0.3, corner=30.0, p=1):
    """An open run of points → compact path data (see fit_path)."""
    return _fit_d(pts, False, tol, corner, p)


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


# ── type, set and outlined ────────────────────────────────────────────────────────────────
# grot and mono are the faces of the CXC stickers and of the page. The others are faces that single
# stickers borrow; those files are kept exactly as their designers released them (licences in fonts/).
_FILES = {
    'grot': 'InterTight-latin.woff2', 'mono': 'AtkinsonHyperlegibleMono-latin.woff2',
    'pirata': 'PirataOne-Regular.ttf', 'rocker': 'NewRocker-Regular.ttf', 'grenze': 'GrenzeGotisch[wght].ttf',
    'fraktur': 'UnifrakturCook-Bold.ttf', 'capra': 'Caprasimo-Regular.ttf', 'shrik': 'Shrikhand-Regular.ttf',
    'chango': 'Chango-Regular.ttf', 'pacifico': 'Pacifico-Regular.ttf', 'yellowtail': 'Yellowtail-Regular.ttf',
    'marker': 'PermanentMarker-Regular.ttf', 'caveat': 'Caveat[wght].ttf', 'unbounded': 'Unbounded[wght].ttf',
    'archivo': 'Archivo-Italic[wdth,wght].ttf', 'kanit': 'Kanit-BlackItalic.ttf', 'anton': 'Anton-Regular.ttf',
    'michroma': 'Michroma-Regular.ttf', 'vt323': 'VT323-Regular.ttf', 'silk': 'Silkscreen-Regular.ttf',
    'sharetech': 'ShareTechMono-Regular.ttf', 'iserif': 'InstrumentSerif-Regular.ttf', 'iserif_i': 'InstrumentSerif-Italic.ttf',
}
_AXES = {'archivo': {'wdth': 125.0}}          # where a variable face sits on its other axes
_faces = {}


def _face(key):
    if key not in _faces:
        src = os.path.join(FONT_DIR, _FILES[key])
        if src.endswith('.woff2'):             # HarfBuzz wants the plain font: unpack it once
            ttf = os.path.join(tempfile.gettempdir(), 'cxc-' + _FILES[key].replace('.woff2', '.ttf'))
            if not os.path.exists(ttf) or os.path.getmtime(ttf) < os.path.getmtime(src):
                f = TTFont(src)
                f.flavor = None
                f.save(ttf)
            src = ttf
        _faces[key] = hb.Face(hb.Blob.from_file_path(src))
    return _faces[key]


def _shape(s, font, wght, ls, feats):
    face = _face(font)
    f = hb.Font(face)
    f.set_variations({**_AXES.get(font, {}), 'wght': wght})
    buf = hb.Buffer()
    buf.add_str(s)
    buf.guess_segment_properties()
    hb.shape(f, buf, feats or {})
    upm = face.upem
    x, glyphs = 0.0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs.append((info.codepoint, x + pos.x_offset, pos.y_offset))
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
    for gid, gx, gy in glyphs:
        f.draw_glyph_with_pen(gid, TransformPen(pen, (1, 0, 0, 1, gx, gy)))
    d = pen.getCommands()
    fl = f' fill="{fill}"' if fill else ''
    return f'<path transform="translate({n(x0, 2)} {n(y, 2)}) scale({k:.5f} {-k:.5f})" d="{d}"{fl}{extra}/>'


_glyphs = {}


def _glyph(f, key, gid, step):
    """One glyph as a shape, in font units with y up, filled the way type is filled (non-zero)."""
    key = (*key, gid, round(step, 2))
    if key not in _glyphs:
        pen = SVGPathPen(None)
        f.draw_glyph_with_pen(gid, pen)
        rings = []
        for r in flatten(pen.getCommands(), step):
            if len(r) < 3:
                continue
            area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1])) / 2
            pg = Polygon(r).buffer(0)
            if not pg.is_empty:
                rings.append((abs(area), area > 0, pg))
        rings.sort(key=lambda t: -t[0])
        g = None
        for _, turn, pg in rings:                  # the largest ring says which way round ink runs
            g = pg if g is None else g.union(pg) if turn == rings[0][1] else g.difference(pg)
        _glyphs[key] = g
    return _glyphs[key]


def text_shape(s, x, y, size, font='grot', wght=800, ls=0.0, anchor='start', feats=None, step=0.5, each=False):
    """A line of type as a shapely shape, for when the letters are material: to bend, thicken, cut or cast.
    Arguments as for text(); step is how finely the curves are cut, in sticker units.
    each=True gives the glyphs one by one in reading order, as (shape or None, left, right):
    the shape, and where its advance starts and ends."""
    f, glyphs, w, upm = _shape(s, font, wght, ls, feats)
    k = size / upm
    x0 = x - (w * k if anchor == 'end' else w * k / 2 if anchor == 'middle' else 0)
    ends = [g[1] for g in glyphs[1:]] + [w + ls * upm]
    out = []
    for (gid, gx, gy), nx in zip(glyphs, ends):
        g = _glyph(f, (font, wght), gid, step / k)
        if g is not None:
            g = affinity.affine_transform(g, [k, 0, 0, -k, x0 + gx * k, y - gy * k])
        out.append((g, x0 + gx * k, x0 + (nx - ls * upm) * k))
    if each:
        return out
    return unary_union([g for g, _, _ in out if g is not None])


CAP = {'grot': 1490 / 2048, 'mono': 0.668}   # cap height, in em
XH = {'grot': 1118 / 2048, 'mono': 0.496}    # x-height, in em
MONO_ADV = 0.632                             # the mono's advance, in em
