"""02 · I DEMOED: the demo badge, a standard hex.

The sticker a hacker gets for getting up and showing what they built. The demo is the summit:
one mountain, tinted by height the way survey sheets are, in the CXC blues, with snow at the
top. A dotted trail climbs from the trailhead past camp to the top, where the goat stands
beside the flag it has just planted. Across the slopes runs a navy sash, and on it, in bare
holographic foil, the one thing the sticker says: I demoed. The mark sits below.

It says nothing about which year or which demo, so it is never out of date. It is cut to the
hex that data people already collect (1.73 × 2 in, point up), so it tiles with the rest of a
laptop lid.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon
from skimage import measure

from lib import CAP, C, logo, n, pixel_goat, smooth_open, smooth_path, text, text_w

R = 254.0                              # 2 in point to point
W, H = 2 * R * math.cos(math.radians(30)), 2 * R
CX, CY = W / 2, H / 2
STEP = 2.0
SEED = 27
BLEED = 20                             # 2 mm of terrain past the cut
FRAME = 22                             # the neatline sits 2.2 mm inside the cut
SASH = (300, 380)                      # the navy sash across the hex: 8 mm tall, low enough to keep both sides straight
WORDS, TRACK = 'I demoed.', -0.03      # in bare foil on the sash
WORDS_W = 288                          # 28.8 mm wide, which makes the capitals 4.8 mm tall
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


def build():
    xs, ys, h = _field()
    lo, hi = float(np.quantile(h, 0.30)), float(h.max())
    fr = (0.0, 0.11, 0.22, 0.33, 0.45, 0.57, 0.69, 0.80, 0.905)
    cuts = [lo + (hi - lo) * t for t in fr]
    lines = []
    art = ['<g clip-path="url(#demoed-hex)">',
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

    # ── the trail: from the trailhead, just above the sash, past camp, to the summit ──────
    trail = [(94, 284), (117, 292), (136, 289), (170, 271), (199, 254), (184, 231), (208, 219)]
    art.append(f'<path d="{smooth_open(trail)}" fill="none" stroke="{WHT}" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.1 7.4"/>')

    def waypoint(x, y):
        return f'<rect x="{n(x - 6.5)}" y="{n(y - 6.5)}" width="13" height="13" fill="{C["navy"]}" stroke="{WHT}" stroke-width="2.6"/>'

    art.append(waypoint(*trail[0]))
    art.append(waypoint(*trail[3]))

    # the summit: the goat got there first, and has planted the flag. A blue pennant on a navy pole, flying
    # away from the goat, the way the summit flags fly on the other CXC maps
    cell = 3.0
    gx, ground = sx - 7.5 * cell - 2, sy + 10
    px, top = gx - 9, ground - 50
    art.append(f'<path d="M{n(px)} {n(ground + 1)}V{n(top)}" stroke="{C["navy"]}" stroke-width="3" stroke-linecap="round"/>'
               f'<path d="M{n(px + 1)} {n(top + 1)}L{n(px - 27)} {n(top + 9.5)}L{n(px + 1)} {n(top + 18)}Z" fill="{C["blue"]}" '
               f'stroke="{C["navy"]}" stroke-width="2.2" stroke-linejoin="round"/>')
    art.append(pixel_goat(gx, ground, cell, C['navy']))

    # ── the frame ─────────────────────────────────────────────────────────────────────────
    art.append(f'<path d="{hex_d(R - FRAME / math.cos(math.radians(30)))}" fill="none" stroke="url(#holo)" stroke-width="2"/>')

    # ── the sash: navy from edge to edge, a foil rule along each side of it, and the words in bare foil ──
    y0, y1 = SASH
    art.append(f'<rect x="-40" y="{y0}" width="{n(W + 80)}" height="{y1 - y0}" fill="{C["navy"]}"/>'
               f'<path d="M-40 {n(y0 + 1)}H{n(W + 40)}M-40 {n(y1 - 1)}H{n(W + 40)}" stroke="url(#holo)" stroke-width="2"/>'
               f'<path d="M-40 {n(y0 + 6)}H{n(W + 40)}M-40 {n(y1 - 6)}H{n(W + 40)}" stroke="url(#holo)" stroke-width=".9" stroke-opacity=".75"/>')
    size = WORDS_W / text_w(WORDS, 1, ls=TRACK)
    base = (y0 + y1) / 2 + size * CAP['grot'] / 2
    art.append(text(WORDS, CX, base, size, ls=TRACK, anchor='middle', fill='url(#holo)'))
    # a four-point glint in foil at each end of the words
    def glint(x, y, r):
        k = r * .22
        return (f'M{n(x)} {n(y - r)}C{n(x + k * .4)} {n(y - k)} {n(x + k)} {n(y - k * .4)} {n(x + r)} {n(y)}'
                f'C{n(x + k)} {n(y + k * .4)} {n(x + k * .4)} {n(y + k)} {n(x)} {n(y + r)}'
                f'C{n(x - k * .4)} {n(y + k)} {n(x - k)} {n(y + k * .4)} {n(x - r)} {n(y)}'
                f'C{n(x - k)} {n(y - k * .4)} {n(x - k * .4)} {n(y - k)} {n(x)} {n(y - r)}Z')
    gy, gw = (y0 + y1) / 2, WORDS_W / 2 + 26
    art.append(f'<path d="{glint(CX - gw, gy, 11)}{glint(CX + gw, gy, 11)}" fill="url(#holo)"/>')

    # ── the mark, under the sash ──────────────────────────────────────────────────────────
    lw, ly = 124, 398
    art.append(logo(CX - lw / 2, ly, lw, WHT))

    cut = Polygon(hexagon())
    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='demoed', anchor='demoed', was='summit', no='02', name='I Demoed', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs=f'<clipPath id="demoed-hex"><path d="{hex_d(R + BLEED / math.cos(math.radians(30)))}"/></clipPath>' + holo,
        cut=hex_d(), cut_shape=cut,
        kind='The demo badge', alt='Sticker 02, the demo badge: a holographic hexagon with a blue contour map of one mountain. A dotted trail climbs past two waypoints to the snowy summit, where a pixel goat stands beside a blue flag. Across the hexagon runs a navy sash that reads I demoed. in rainbow foil, and under it sits the CXC logo.',
    )
