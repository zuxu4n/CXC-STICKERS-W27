"""03 · SUMMIT: the badge, a standard hex.

A trail map of the weekend: trailhead IDEA, camp MVP, summit DEMO. Tinted by height the way
survey sheets are, in the CXC blues, with snow at the top. It is cut to the hex that data
people already collect (1.73 × 2 in, point up), so it tiles with the rest of a laptop lid.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon
from skimage import measure

from lib import C, logo, n, pixel_goat, smooth_open, smooth_path, text, text_w

R = 254.0                              # 2 in point to point
W, H = 2 * R * math.cos(math.radians(30)), 2 * R
CX, CY = W / 2, H / 2
STEP = 2.0
SEED = 27
BLEED = 20                             # 2 mm of terrain past the cut
FRAME = 22                             # the neatline sits 2.2 mm inside the cut
TINTS = ['#082B71', '#0A3791', '#0C42AD', '#0E4DC8', '#145AE4', '#1B66FF', '#4A85FF', '#7EA7FF', '#B6CCFF', '#F7F7F7']


def hexagon(r=R, cx=CX, cy=CY):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in (-90, -30, 30, 90, 150, 210)]


def hex_d(r=R):
    p = hexagon(r)
    return 'M' + 'L'.join(f'{n(x, 2)} {n(y, 2)}' for x, y in p) + 'Z'


def _field():
    m = 40
    xs = np.arange(-m, W + m + STEP, STEP)
    ys = np.arange(-m, H + m + STEP, STEP)
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(SEED)

    def noise(sig):
        v = gaussian_filter(rng.standard_normal(X.shape), sig / STEP, mode='wrap')
        return v / np.abs(v).max()

    def hill(cx, cy, sx, sy, rot):
        a = math.radians(rot)
        u = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
        v = -(X - cx) * math.sin(a) + (Y - cy) * math.cos(a)
        return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    h = (1.00 * hill(236, 196, 66, 52, -24)          # the summit
         + 0.50 * hill(150, 296, 84, 44, 38)         # the south-west ridge, where the trail climbs
         + 0.34 * hill(338, 300, 46, 70, -8)         # an east shoulder
         + 0.20 * hill(110, 150, 50, 40, 20)         # a north-west spur
         + 0.15 * noise(46) + 0.055 * noise(15))
    return xs, ys, h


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


def _edge_text(s, a, b, inset, size, align, font='grot', wght=800, ls=0.0, fill='#FFFFFF', gap=0.0, top_out=True):
    """Set a line parallel to the hex edge a→b (a is to the left as you read it), `inset` in from the edge.
    align: 'start' hugs a, 'end' hugs b, 'middle' centres. top_out: letter tops face the edge (upper edges)."""
    (ax, ay), (bx, by) = a, b
    ln = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / ln, (by - ay) / ln
    nx, ny = (-uy, ux) if top_out else (uy, -ux)        # from the edge toward the centre
    ang = math.degrees(math.atan2(uy, ux))
    w = text_w(s, size, font, wght, ls)
    t = gap if align == 'start' else ln - gap - w if align == 'end' else (ln - w) / 2
    from lib import CAP
    off = inset + (CAP[font] * size if top_out else 0)
    x, y = ax + ux * t + nx * off, ay + uy * t + ny * off
    return f'<g transform="translate({n(x, 2)} {n(y, 2)}) rotate({n(ang, 3)})">' + text(s, 0, 0, size, font, wght, ls, fill=fill) + '</g>'


def build():
    xs, ys, h = _field()
    lo, hi = float(np.quantile(h, 0.30)), float(h.max())
    fr = (0.0, 0.11, 0.22, 0.33, 0.45, 0.57, 0.69, 0.80, 0.905)
    cuts = [lo + (hi - lo) * t for t in fr]
    lines = []
    art = ['<g clip-path="url(#summit-hex)">',
           f'<rect x="-40" y="-40" width="{n(W + 80)}" height="{n(H + 80)}" fill="{TINTS[0]}"/>']
    for i, lv in enumerate(cuts):
        g = _above(xs, ys, h, lv)
        if g is None:
            continue
        d = smooth_path(g, gap=5, sigma=1.1, tol=0.3)
        art.append(f'<path d="{d}" fill="{TINTS[i + 1]}"/>')
        if i == len(cuts) - 1:                             # the snow cap is bare foil
            art.append(f'<path d="{d}" fill="url(#holo)" fill-opacity=".62"/>')
        nxt = cuts[i + 1] if i + 1 < len(cuts) else hi
        if i < len(cuts) - 1:                              # two form lines inside every tint, bare foil too
            for f in (1 / 3, 2 / 3):
                gg = _above(xs, ys, h, lv + (nxt - lv) * f)
                if gg is not None:
                    lines.append(smooth_path(gg, gap=5, sigma=1.1, tol=0.3))
    art.append(f'<path d="{"".join(lines)}" fill="none" stroke="url(#holo)" stroke-opacity=".5" stroke-width="1.15"/>')
    art.append('</g>')

    # where the summit is
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    sx, sy = float(xs[ix]), float(ys[iy])
    WHT = '#FFFFFF'

    # ── the trail: IDEA → MVP → DEMO ──────────────────────────────────────────────────────
    trail = [(90, 350), (116, 327), (152, 316), (136, 289), (170, 271), (199, 254), (184, 231), (208, 219)]
    art.append(f'<path d="{smooth_open(trail)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7.4"/>')

    def waypoint(x, y):
        return f'<rect x="{n(x - 6.5)}" y="{n(y - 6.5)}" width="13" height="13" fill="{C["navy"]}" stroke="{WHT}" stroke-width="2.6"/>'

    art.append(waypoint(*trail[0]))
    art.append(waypoint(*trail[4]))
    art.append(text('IDEA', trail[0][0] + 14, trail[0][1] + 21, 17, 'mono', 700, 0.08, fill=WHT))
    art.append(text('MVP', trail[4][0] + 15, trail[4][1] + 19, 17, 'mono', 700, 0.08, fill=WHT))

    # the summit: the goat got there first
    cell = 2.7
    art.append(pixel_goat(sx - 7.5 * cell - 2, sy + 9, cell, C['navy']))
    lx, ly = sx + 58, sy - 46
    art.append(f'<path d="M{n(sx + 22)} {n(sy - 12)}L{n(lx - 4)} {n(ly + 7)}" stroke="{WHT}" stroke-width="1.6" fill="none"/>')
    art.append(text('DEMO', lx, ly + 6, 17, 'mono', 700, 0.08, fill=WHT))
    art.append(text('2027 M', lx, ly + 27, 15.5, 'mono', 600, 0.06, fill=WHT, extra=' fill-opacity=".85"'))

    # north, on the quiet side of the sheet
    ax, ay = 356, 300
    art.append(f'<path d="M{ax} {ay - 30}L{ax + 9} {ay - 6}L{ax} {ay - 11}L{ax - 9} {ay - 6}Z" fill="{WHT}"/>')
    art.append(f'<path d="M{ax} {ay - 10}V{ay + 6}" stroke="{WHT}" stroke-width="1.8"/>')
    art.append(text('N', ax, ay + 25, 16, 'mono', 700, 0, 'middle', fill=WHT))

    # ── the frame ─────────────────────────────────────────────────────────────────────────
    P = hexagon()
    art.append(f'<path d="{hex_d(R - FRAME / math.cos(math.radians(30)))}" fill="none" stroke="url(#holo)" stroke-width="2"/>')
    art.append(_edge_text('Curious minds.', P[5], P[0], FRAME + 13, 20.5, 'end', gap=36))
    art.append(_edge_text('Uncharted territory.', P[0], P[1], FRAME + 13, 20.5, 'start', gap=36))
    art.append(_edge_text("43°28'N", P[4], P[3], FRAME + 12, 15.5, 'end', 'mono', 600, 0.08, gap=40, top_out=False))
    art.append(_edge_text("80°32'W", P[3], P[2], FRAME + 12, 15.5, 'start', 'mono', 600, 0.08, gap=40, top_out=False))

    # ── the mark ──────────────────────────────────────────────────────────────────────────
    lw = 132
    art.append(logo(CX - lw / 2, 366, lw, WHT))
    art.append(text('W27', CX, 366 + lw * 163 / 559 + 26, 19, 'mono', 700, 0.14, 'middle', fill=WHT))

    cut = Polygon(hexagon())
    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='summit', anchor='summit', no='03', name='Summit', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=f'<clipPath id="summit-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=cut,
        kind='The badge', alt='Sticker 03: a blue hexagon trail map with a dotted route from IDEA through MVP to DEMO at the snowy summit, where a pixel goat stands. Curious minds. Uncharted territory.',
        idea='A trail map of the weekend: trailhead IDEA, camp MVP, summit DEMO at 2027 m. It is cut to the standard hex, so it tiles with every other hex on a data person’s laptop.',
        spec=[('Cut', 'Hex, point up, the 1.73 × 2 in standard'), ('Stock', 'Holographic vinyl'), ('Finish', 'Gloss'), ('Inks', 'CMYK over white ink')],
        look=['The form lines, the neatline and the snow cap get no ink at all, so the mountain catches light the way the hacker badge does with HOLO on. Move your pointer.',
              'Tinted by height in the CXC blues, navy to snow.',
              'The terrain is generated. Seed 27.'],
        inks=[(TINTS[0], 'Navy'), (TINTS[3], 'Blue −'), (TINTS[5], 'CXC blue'), (TINTS[7], 'Blue +'), ('holo', 'Foil')],
    )
