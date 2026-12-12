"""09 · SEED 42: the seed in every notebook, as a chrome emblem.

random_state=42 is the line everybody types and nobody thinks about. Here the number gets the
whole Y2K treatment: liquid chrome with a horizon in it, a chiselled bevel, glints, and a ring
in orbit, because 42 is also the answer.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from lib import MONO_ADV, _polys, fit_path, n, sweep, text, text_shape

SIZE = 400.0                 # the numerals: units per em
TRACK = -0.045               # tight enough that the 4 leans on the 2
TILT = -5.0                  # the lock-up climbs to the right
RIM = 11.0                   # the bevel is 1.1 mm deep
KEY = 7.0                    # the keyline round every part
DROP = (8.0, 12.0)           # how far the numerals stand off the sticker
CAST = (8.0, 11.0)           # and the hard pink shadow they throw on it
BORDER = 25.0                # white between the art and the cut
CLOSE = 70.0                 # hollows in the cut are opened to this radius
TONES = 96                   # how finely the bevel is turned
MITRE = 6.0                  # how long a mitre may run before it is cropped, in rim widths
TOL = 0.25
NAVY = '#0B0A2E'
PINK, BLUE, CYAN = '#FF3EB5', '#2D5BFF', '#5FE3FF'

# what a bevel face shows, by the way it looks: 0 right, 90 down, 180 left, 270 up (degrees, on the sheet)
BEVEL = [(0, '#3A3FD6'), (40, '#150D4F'), (70, '#0B0733'), (100, '#2A167F'), (135, '#5E54E6'),
         (180, '#A6DCFF'), (225, '#FFFFFF'), (270, '#EAF7FF'), (315, '#8FC8FF'), (360, '#3A3FD6')]
SKY = [(0, '#1630C9'), (.2, '#2F6BFF'), (.36, '#8AD4FF'), (.5, '#FFFFFF')]
GROUND = [(.5, '#070520'), (.57, '#2A1588'), (.68, '#7A2BE2'), (.82, '#FF5ACB'), (.94, '#FFC8EE'), (1, '#FFF3FB')]


def _rgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def _ramp(keys, t):
    """A colour from a list of (position, colour) stops."""
    for (a, ca), (b, cb) in zip(keys, keys[1:]):
        if t <= b:
            f = 0 if b == a else min(1, max(0, (t - a) / (b - a)))
            v = _rgb(ca) * (1 - f) + _rgb(cb) * f
            return '#%02X%02X%02X' % tuple(int(round(x)) for x in v)
    return keys[-1][1]


def _stops(keys):
    return ''.join(f'<stop offset="{n(p, 3)}" stop-color="{c}"/>' for p, c in keys)


def _rot(g, deg=TILT):
    return affinity.rotate(g, deg, origin=(0, 0))


def _rp(x, y, deg=TILT):
    a = math.radians(deg)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


def _half_disc(c, bis, toward, r):
    """Half of a disc round c: the half on the far side, from `toward`, of the line through c along bis."""
    perp = np.array([-bis[1], bis[0]])
    if perp @ toward > 0:
        perp = -perp
    a, b = c - bis * 2 * r, c + bis * 2 * r
    return Polygon([a, b, b + perp * 2 * r, a + perp * 2 * r]).intersection(Point(c).buffer(r))


def bevel(shape, width, tones=TONES, corner=24.0):
    """The rim of a shape, `width` deep, cut into faces by the way each stretch of the edge looks.
    Faces meet in mitres at every corner, as they do on a chiselled letter.
    Gives {tone: shape}; tone t looks toward 360° · t / tones."""
    rim = shape.difference(shape.buffer(-width, join_style='mitre', mitre_limit=MITRE))
    cosc = math.cos(math.radians(corner))
    faces = {}
    for pg in _polys(shape):
        for hole, ring in [(False, pg.exterior)] + [(True, r) for r in pg.interiors]:
            P = np.asarray(ring.coords)[:-1]
            P = P[np.hypot(*(np.roll(P, -1, 0) - P).T) > 1e-6]
            k = len(P)
            if k < 3:
                continue
            D = np.roll(P, -1, 0) - P
            T = D / np.hypot(*D.T)[:, None]                       # along each edge
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
            s = (1 if area > 0 else -1) * (-1 if hole else 1)
            M = s * np.column_stack([-T[:, 1], T[:, 0]])          # into the metal, from each edge
            turn = (T * np.roll(T, 1, 0)).sum(1)                  # cosine of the turn at each point
            cs = [int(v) for v in np.nonzero(turn < cosc)[0]]
            runs = [(a, b) for a, b in zip(cs, cs[1:] + [cs[0] + k])] if cs else [(0, k)]
            for a, b in runs:
                vi, ei = np.arange(a, b + 1) % k, np.arange(a, b) % k
                V, Te, Me = P[vi].copy(), T[ei], M[ei]
                VN = np.empty_like(V)
                mid = Me[:-1] + Me[1:]
                mid /= np.maximum(np.hypot(*mid.T), 1e-9)[:, None]
                VN[1:-1] = mid
                reach = np.ones(len(V))
                reach[1:-1] = 1 / np.maximum((mid * Me[1:]).sum(1), 0.5)
                cuts = []
                if cs:
                    VN[0], VN[-1] = Me[0], Me[-1]
                    for end, v, e_in, e_out, away in ((0, a % k, (a - 1) % k, a % k, T[a % k]),
                                                      (-1, b % k, (b - 1) % k, b % k, -T[(b - 1) % k])):
                        bis = M[e_in] + M[e_out]
                        ln = math.hypot(*bis)
                        half = math.acos(max(-1.0, min(1.0, float(turn[v])))) / 2
                        ext = min(MITRE * width, width * math.tan(half)) + 1.5
                        V[end] = V[end] - away * ext                   # past the corner, to be trimmed on the mitre
                        if ln > 1e-6:
                            cuts.append(_half_disc(P[v], bis / ln, away, ext + 2 * width))
                else:
                    wrap = Me[-1] + Me[0]
                    wrap /= max(math.hypot(*wrap), 1e-9)
                    VN[0] = VN[-1] = wrap
                    reach[0] = reach[-1] = 1 / max(float(wrap @ Me[0]), 0.5)
                Q = V + VN * (width * reach)[:, None]
                ang = np.degrees(np.arctan2(-Me[:, 1], -Me[:, 0])) % 360
                tone = np.round(ang / 360 * tones).astype(int) % tones
                i = 0
                while i < len(tone):
                    j = i
                    while j + 1 < len(tone) and tone[j + 1] == tone[i]:
                        j += 1
                    strip = Polygon(np.vstack([V[i:j + 2], Q[i:j + 2][::-1]]))
                    if not strip.is_valid:
                        strip = strip.buffer(0)
                    for c in cuts:
                        if strip.intersects(c):
                            strip = strip.difference(c)
                    if not strip.is_empty:
                        faces.setdefault(int(tone[i]), []).append(strip)
                    i = j + 1
    out = {}
    for t, parts in faces.items():
        g = unary_union(parts).buffer(0.25).intersection(rim)
        if not g.is_empty:
            out[t] = g
    return rim, out


def star(cx, cy, r, waist=0.16, turn=0.0):
    """A four-point sparkle."""
    pts = []
    for i in range(8):
        a = math.radians(turn + i * 45 - 90)
        rr = r if i % 2 == 0 else r * waist
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d = f'M{n(pts[0][0])} {n(pts[0][1])}'
    for i in range(0, 8, 2):
        w, e = pts[i + 1], pts[(i + 2) % 8]
        d += f'Q{n(w[0])} {n(w[1])} {n(e[0])} {n(e[1])}'
    return d + 'Z'


def star_shape(cx, cy, r, waist=0.16):
    pts = []
    for i in range(8):
        a = math.radians(i * 45 - 90)
        rr = r if i % 2 == 0 else r * waist
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return Polygon(pts)


def build():
    # ── the numerals, set flat, then everything is tilted together ─────────────────────────
    glyphs = [g for g, _, _ in text_shape('42', 0, 0, SIZE, 'archivo', 900, ls=TRACK, each=True, step=0.5)]
    x0, y0, x1, y1 = unary_union(glyphs).bounds
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    two, four = _rot(glyphs[1]), _rot(glyphs[0])

    # the horizon the chrome reflects: a long low line of hills, level with the numerals
    us = np.arange(x0 - 60, x1 + 61, 4.0)
    hz = y0 + (y1 - y0) * 0.52 + 9 * np.sin(us / 61 + 0.6) + 5 * np.sin(us / 23 + 2.1) + 3 * np.sin(us / 11)
    sky = _rot(Polygon([(us[0], y0 - 80), (us[-1], y0 - 80)] + list(zip(us[::-1], hz[::-1]))))

    # a few stars, high in that sky
    rng = np.random.default_rng(42)
    night = []
    for _ in range(400):
        u, v, r = rng.uniform(x0, x1), y0 + (y1 - y0) * rng.uniform(0.03, 0.22), float(rng.choice([1.4, 1.4, 1.9, 2.4]))
        if all(math.hypot(u - a, v - b) > 20 for a, b, _ in night):
            night.append((u, v, r))
    night = [(*_rp(u, v), r) for u, v, r in night]

    # ── the ring in orbit, and the small moon on it ────────────────────────────────────────
    RX, RY, RT, RW, RK = (x1 - x0) / 2 + 60, 104, -9.0, 9.5, 4.5
    ocx, ocy = mx, my + 14

    def on_orbit(t):
        a = math.radians(RT)
        ex, ey = RX * math.cos(t), RY * math.sin(t)
        return _rp(ocx + ex * math.cos(a) - ey * math.sin(a), ocy + ex * math.sin(a) + ey * math.cos(a))

    def tube(grow=0.0):
        """The ring as a band: heavier where it comes toward you."""
        out, inn = [], []
        for t in np.linspace(0, 2 * math.pi, 240, endpoint=False):
            (cx, cy), (ax, ay), (bx, by) = on_orbit(t), on_orbit(t - 0.01), on_orbit(t + 0.01)
            ln = math.hypot(bx - ax, by - ay)
            nx, ny = -(by - ay) / ln, (bx - ax) / ln
            w = RW * (1 + 0.42 * math.sin(t)) / 2 + grow
            out.append((cx + nx * w, cy + ny * w))
            inn.append((cx - nx * w, cy - ny * w))
        return Polygon(out).symmetric_difference(Polygon(inn))

    band, band_key = tube(), tube(RK)
    near = _rot(affinity.translate(affinity.rotate(Polygon([(-2 * RX, 0), (2 * RX, 0), (2 * RX, 3 * RY), (-2 * RX, 3 * RY)]), RT, origin=(0, 0)), ocx, ocy))
    ball_c, ball_r = on_orbit(math.radians(168)), 14.0
    ball = Point(ball_c).buffer(ball_r, quad_segs=16)

    # ── the label: a glossy capsule ────────────────────────────────────────────────────────
    FS, PH, PX = 37.0, 58.0, 21.0
    label = 'random_state='
    tw = len(label) * MONO_ADV * FS
    px0, py1 = x0 - 6, y0 - 22
    pw = tw + 2 * PX

    def capsule(xa, ya, w, h):
        c = Point(0, 0).buffer(h / 2, quad_segs=16)
        return _rot(unary_union([affinity.translate(c, xa + h / 2, ya + h / 2), affinity.translate(c, xa + w - h / 2, ya + h / 2)]).convex_hull)

    pill = capsule(px0, py1 - PH, pw, PH)
    inner = capsule(px0 + 5, py1 - PH + 5, pw - 10, PH - 10)
    gloss = inner.difference(affinity.translate(inner, *_rp(0, 6)))          # the light along its top edge

    # ── the cut: everything, grown by the border, hollows opened out ───────────────────────
    parts = {}
    for name, g in (('two', two), ('four', four)):
        body = sweep(g, *DROP)
        parts[name] = (g, body, body.buffer(KEY, quad_segs=6))
    cast = affinity.translate(unary_union([parts['two'][2], parts['four'][2]]), *CAST)
    lockup = unary_union([parts['two'][2], parts['four'][2], cast, band_key, ball.buffer(RK), pill])
    cut = lockup.buffer(BORDER, quad_segs=12).buffer(CLOSE, quad_segs=12).buffer(-CLOSE, quad_segs=12).simplify(0.2)

    # ── stars in the white: each takes the roomiest pocket left, but never between the numerals ──
    stars, taken = [], lockup
    hull = unary_union([two, four]).convex_hull.buffer(4)
    bx0, by0, bx1, by1 = cut.bounds
    gx, gy = np.meshgrid(np.arange(bx0, bx1, 4.0), np.arange(by0, by1, 4.0))
    grid = [Point(x, y) for x, y in zip(gx.ravel(), gy.ravel())]
    grid = [q for q in grid if cut.contains(q) and not hull.contains(q)]
    edge = np.array([cut.exterior.distance(q) for q in grid]) - 21
    for want, col in ((28, PINK), (18, BLUE), (12, BLUE), (9, PINK)):
        room = np.minimum(edge, np.array([taken.distance(q) for q in grid]) - 7)
        i = int(room.argmax())
        r = min(want, room[i] * 0.8)
        if r < 7:
            break
        stars.append(((grid[i].x, grid[i].y), r, col))
        taken = taken.union(grid[i].buffer(r + 12))

    cx0, cy0, cx1, cy1 = cut.bounds
    tx, ty = -cx0, -cy0
    W, H = cx1 - cx0, cy1 - cy0

    def d(g, tol=TOL):
        return fit_path(affinity.translate(g, tx, ty), tol)

    cut = affinity.translate(cut, tx, ty)
    art = []

    def chrome(name):
        g, body, key = parts[name]
        o = [f'<path d="{d(key)}" fill="{NAVY}"/>',
             f'<path d="{d(body)}" fill="url(#seed-wall)"/>',
             f'<path d="{d(g)}" fill="#4A3FD0"/>']
        _, faces = bevel(g, RIM)
        for t in sorted(faces):
            o.append(f'<path d="{d(faces[t])}" fill="{_ramp(BEVEL, 360 * t / TONES)}"/>')
        face = g.buffer(-RIM, join_style='mitre', mitre_limit=MITRE).buffer(0.3)
        o.append(f'<path d="{d(face.difference(sky))}" fill="url(#seed-ground)"/>')
        o.append(f'<path d="{d(face.intersection(sky))}" fill="url(#seed-sky)"/>')
        dots = [q for q in night if face.contains(Point(q[0], q[1]).buffer(q[2] + 3))]
        o.append('<path d="' + ''.join(f'M{n(x + tx - r)} {n(y + ty)}a{n(r)} {n(r)} 0 1 0 {n(2 * r)} 0a{n(r)} {n(r)} 0 1 0 {n(-2 * r)} 0z'
                                       for x, y, r in dots) + '" fill="#FFFFFF" fill-opacity=".9"/>')
        return ''.join(o)

    lit = band.difference(affinity.translate(band, 0, 2.6))        # the side of the tube that looks up
    under = band.difference(affinity.translate(band, 0, -3.4))     # and the side that looks down

    def ring(side):
        part = (lambda g: g.intersection(near)) if side == 'near' else (lambda g: g.difference(near.buffer(-1.5)))
        return (f'<path d="{d(part(band_key))}" fill="{NAVY}"/><path d="{d(part(band))}" fill="url(#seed-ring)"/>'
                f'<path d="{d(part(under))}" fill="#3A2BC4" fill-opacity=".5"/><path d="{d(part(lit))}" fill="#FFFFFF" fill-opacity=".85"/>')

    art.append(f'<path d="{d(cast)}" fill="{PINK}"/>')
    art.append(ring('far'))
    art.append(chrome('two'))
    art.append(chrome('four'))
    art.append(ring('near'))
    bxc, byc = ball_c[0] + tx, ball_c[1] + ty
    art.append(f'<circle cx="{n(bxc)}" cy="{n(byc)}" r="{n(ball_r + RK)}" fill="{NAVY}"/>'
               f'<circle cx="{n(bxc)}" cy="{n(byc)}" r="{n(ball_r)}" fill="url(#seed-ball)"/>'
               f'<path d="{star(bxc - 4, byc - 5, 7, 0.14)}" fill="#FFFFFF"/>')

    # the label
    lx, ly = px0 + PX, py1 - PH / 2 + FS * 0.668 / 2 - 1
    art.append(f'<path d="{d(pill)}" fill="url(#seed-pill)"/><path d="{d(gloss)}" fill="#FFFFFF" fill-opacity=".3"/>')
    art.append(f'<g transform="translate({n(tx, 2)} {n(ty, 2)}) rotate({n(TILT, 2)})">'
               + text(label[:-1], lx, ly, FS, 'mono', 700, fill='#FFFFFF')
               + text('=', lx + (len(label) - 1) * MONO_ADV * FS, ly, FS, 'mono', 700, fill=PINK) + '</g>')

    for (sx, sy), r, col in stars:
        art.append(f'<path d="{star(sx + tx, sy + ty, r)}" fill="{col}"/>')

    # glints, where the light catches. They stay on the metal, inside the keyline
    gl = []
    def horizon(u):
        return float(np.interp(u, us, hz))

    for (gx_, gy_), r in ((_rp(x1 - 70, y0 + 30), 46), (_rp(x0 + 152, y0 + 27), 26), (_rp(x0 + 494, horizon(x0 + 494) + 15), 15)):
        gx_, gy_ = gx_ + tx, gy_ + ty
        gl.append(f'<circle cx="{n(gx_)}" cy="{n(gy_)}" r="{n(r * 0.62)}" fill="url(#seed-glow)"/>'
                  f'<path d="{star(gx_, gy_, r, 0.1)}{star(gx_, gy_, r * 0.42, 0.2, 45)}" fill="#FFFFFF"/>')
    art.append(f'<g clip-path="url(#seed-metal)">{"".join(gl)}</g>')

    # ── the gradients ──────────────────────────────────────────────────────────────────────
    def grad(name, a, b, stops):
        (ax, ay), (bx, by) = _rp(*a), _rp(*b)
        return (f'<linearGradient id="seed-{name}" gradientUnits="userSpaceOnUse" x1="{n(ax + tx)}" y1="{n(ay + ty)}" '
                f'x2="{n(bx + tx)}" y2="{n(by + ty)}">{_stops(stops)}</linearGradient>')

    cut_d = fit_path(cut, 0.3)
    defs = (grad('sky', (mx, y0), (mx, y1), SKY) + grad('ground', (mx, y0), (mx, y1), GROUND)
            + grad('wall', (mx, y0), (mx, y1), [(0, '#5B35E0'), (1, '#2A1380')])
            + grad('ring', (x0 - 60, my), (x1 + 60, my), [(0, '#8FF0FF'), (.3, '#5FA8FF'), (.55, '#A48BFF'), (.8, '#FF7AD6'), (1, '#FFB8EA')])
            + grad('pill', (mx, py1 - PH), (mx, py1), [(0, '#221C78'), (.55, NAVY), (1, NAVY)])
            + '<radialGradient id="seed-ball" cx=".36" cy=".32" r=".75"><stop offset="0" stop-color="#FFFFFF"/><stop offset=".3" stop-color="#BDF3FF"/>'
            '<stop offset=".7" stop-color="#4B6BFF"/><stop offset="1" stop-color="#1B1570"/></radialGradient>'
            '<radialGradient id="seed-glow"><stop offset="0" stop-color="#FFFFFF" stop-opacity=".95"/>'
            '<stop offset=".4" stop-color="#FFFFFF" stop-opacity=".4"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>'
            f'<clipPath id="seed-metal"><path d="{d(two)}{d(four)}"/></clipPath>')

    return dict(
        id='seed', anchor='seed-42', no='09', name='Seed 42', w=W, h=H,
        art=''.join(art), defs=defs, cut=cut_d, cut_shape=cut,
        kind='Chrome numerals', alt='Sticker 09: a giant 42 in liquid chrome with a ring in orbit round it, labelled random_state=.',
    )
