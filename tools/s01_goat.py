"""01 · LGTM: the mascot, die cut.

The plush goat as a kid: a big round head of white wool on a small round body, two horn nubs,
ears out to the sides and the blue ribbon tied under its chin. The face is small and sits low,
which is most of what makes it cute. Goats wear ear tags, and this one's reads LGTM (looks
goat to me). Stick it on whatever you approve of.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from lib import C, flatten, logo, n, path, smooth_path, text

W, H = 640, 590                  # 64 × 59 mm artboard
GX = 307                         # the goat's centre line
INK = C['black']
WOOL, WOOL_SH, WOOL_LINE = '#FFFFFF', '#EFE8DC', '#DDD0BA'
HORN, HORN_RIB = '#A85C33', '#74381B'
PINK = '#F7A9B0'
BLUE, BLUE_D = C['blue'], C['blue_d']
OUT = 8.5                        # outline weight


def bun(cx, cy, rx, ry, p=2.4, k=160):
    """A superellipse: fuller in the corners than an ellipse, like a bun."""
    pts = []
    for i in range(k):
        t = 2 * math.pi * i / k
        c, s = math.cos(t), math.sin(t)
        pts.append((cx + rx * math.copysign(abs(c) ** (2 / p), c), cy + ry * math.copysign(abs(s) ** (2 / p), s)))
    return Polygon(pts)


def ring(cx, cy, rx, ry, k, r, a0, a1, seed, vary=0.12):
    """k tufts, as (x, y, r), along an ellipse between two angles (degrees, clockwise from the right)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        a = math.radians(a0 + (a1 - a0) * (i + 0.5) / k)
        out.append((cx + rx * math.cos(a), cy + ry * math.sin(a), r * (1 + rng.uniform(-vary, vary))))
    return out


def wool(g, tufts, soften=10):
    """A shape with tufts of wool on its edge. The creases between the tufts are rounded off, so it stays soft."""
    g = unary_union([g] + [Point(x, y).buffer(r, quad_segs=20) for x, y, r in tufts])
    return g.buffer(soften, quad_segs=16).buffer(-soften, quad_segs=16)


def shape_d(g, tol=0.25):
    return path(g.simplify(tol), 1)


def outlined(g, fill, w=OUT, extra=''):
    return f'<path d="{shape_d(g)}" fill="{fill}" stroke="{INK}" stroke-width="{n(w)}" stroke-linejoin="round"{extra}/>'


def from_d(d, sx=1.0, rot=0.0, tx=0.0, ty=0.0):
    """Path data drawn about the origin → a placed shapely shape (mirror with sx = -1)."""
    g = None
    for s in flatten(d, 1.2):
        p = Polygon(s).buffer(0)
        g = p if g is None else g.union(p)
    g = affinity.scale(g, sx, 1, origin=(0, 0))
    g = affinity.rotate(g, rot * sx, origin=(0, 0))
    return affinity.translate(g, tx, ty)


def tag(bx, by, rot, k=0.85):
    """A livestock ear tag, pinned at (bx, by). Returns (shape, svg)."""
    d = 'M-20,0A20,20 0 0 1 20,0V26C20,46 88,40 88,70V160A18,18 0 0 1 70,178H-70A18,18 0 0 1 -88,160V70C-88,40 -20,46 -20,26Z'
    g = affinity.translate(affinity.rotate(affinity.scale(from_d(d), k, k, origin=(0, 0)), rot, origin=(0, 0)), bx, by)
    o = [f'<g transform="translate({n(bx)} {n(by)}) rotate({n(rot)}) scale({k})">',
         f'<path d="{d}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(OUT / k)}" stroke-linejoin="round"/>',
         logo(-36, 64, 72, '#FFFFFF'),
         text('LGTM', 0, 142, 53, 'grot', 800, -0.01, 'middle', fill='#FFFFFF'),
         f'<circle r="10.5" fill="{WOOL}" stroke="{INK}" stroke-width="5.5"/>',
         f'<circle r="2.6" fill="{INK}"/>',
         '</g>']
    return g, ''.join(o)


def bow(cx, cy, k=0.5):
    """The blue ribbon, tied at (cx, cy). Returns (shape, svg)."""
    loop = 'M8,-6C34,-58 118,-70 132,-30C140,-6 130,44 108,50C78,56 38,24 8,10Z'
    tail = 'M2,8L62,104L38,97L28,124L-12,22Z'
    knot = 'M-14,-26H14A12,12 0 0 1 26,-14V14A12,12 0 0 1 14,26H-14A12,12 0 0 1 -26,14V-14A12,12 0 0 1 -14,-26Z'
    g = unary_union([from_d(loop, 1), from_d(loop, -1), from_d(tail, 1), from_d(tail, -1), from_d(knot)])
    g = affinity.translate(affinity.scale(g, k, k, origin=(0, 0)), cx, cy)
    sw = OUT / k
    o = [f'<g transform="translate({n(cx)} {n(cy)}) scale({k})" stroke-linejoin="round">']
    for sx in (1, -1):
        o.append(f'<g transform="scale({sx} 1)">'
                 f'<path d="{tail}" fill="{BLUE_D}" stroke="{INK}" stroke-width="{n(sw)}"/>'
                 f'<path d="{loop}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(sw)}"/>'
                 f'<path d="M92,-40C114,-36 120,-12 116,10" fill="none" stroke="#5C92FF" stroke-width="{n(6 / k)}" stroke-linecap="round"/>'
                 '</g>')
    o.append(f'<path d="{knot}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(sw)}"/>')
    o.append('</g>')
    return g, ''.join(o)


def build():
    art = []
    HY, HRX, HRY = 225, 190, 148                # the head: its centre and half its size
    BY, BRX, BRY = 421, 136, 104                # the body

    # ── wool: a wide bun of a head with a tuft on top, and a dumpling of a body ───────────
    head = wool(bun(GX, HY, HRX, HRY, 2.5),
                [(GX - 54, HY - HRY + 12, 40), (GX - 2, HY - HRY - 4, 46), (GX + 52, HY - HRY + 14, 38)]
                + ring(GX, HY, HRX - 8, HRY - 8, 4, 40, 22, 70, 3) + ring(GX, HY, HRX - 8, HRY - 8, 4, 40, 110, 158, 4))
    body = wool(bun(GX, BY, BRX, BRY, 2.3), ring(GX, BY, BRX - 6, BRY - 6, 9, 36, -20, 200, 7))

    # ── ears: out to the sides, drooping a little ─────────────────────────────────────────
    ear_d = 'M0,-34C33,-52 85,-50 116,-22C130,-10 131,8 120,18C89,42 36,44 0,34Z'
    inner_d = 'M21,-14C44,-26 79,-24 98,-8C105,-2 105,6 98,10C79,22 44,24 21,16Z'
    ears = [(from_d(ear_d, side, 14, GX + side * (HRX - 34), HY + 8), from_d(inner_d, side, 14, GX + side * (HRX - 34), HY + 8))
            for side in (1, -1)]

    # ── horns: two nubs that lean out, each with two ridges ───────────────────────────────
    horn_d = 'M-28,12C-30,-18 -22,-52 -2,-66C12,-76 30,-70 32,-54C34,-34 28,-12 28,12Z'
    rib_d = 'M-24,-22Q0,-34 28,-24M-14,-46Q6,-56 30,-46'
    horns = [from_d(horn_d, side, 20, GX + side * 106, HY - HRY + 26) for side in (1, -1)]

    # ── hooves: only their tips show under the wool ───────────────────────────────────────
    hoof_d = 'M-33,-44H33V-10A20,20 0 0 1 13,10H-13A20,20 0 0 1 -33,-10Z'
    hooves = [from_d(hoof_d, 1, 0, GX + sx * 56, BY + BRY + 28) for sx in (-1, 1)]

    bg, bsvg = bow(GX, HY + HRY - 6)
    tg, tsvg = tag(GX + HRX + 32, HY + 46, -4)       # pinned through the ear, hanging in front of the cheek and shoulder

    def shade(on, by, dx, dy):
        """Where `by` throws a soft shadow onto `on`: a flat darker wool, kept inside the outline."""
        g = affinity.translate(by, dx, dy).intersection(on.buffer(-OUT / 2)).difference(by)
        return f'<path d="{shape_d(g)}" fill="{WOOL_SH}"/>' if not g.is_empty else ''

    # from the back: hooves, horns, ears, then the body and the head over it
    for hf in hooves:
        art.append(outlined(hf, HORN))
    for hb, side in zip(horns, (1, -1)):                   # the ridges run under the outline
        art.append(f'<path d="{shape_d(hb)}" fill="{HORN}"/>')
        art.append(f'<path d="{rib_d}" transform="translate({n(GX + side * 106)} {n(HY - HRY + 26)}) rotate({20 * side}) scale({side} 1)" '
                   f'fill="none" stroke="{HORN_RIB}" stroke-width="5" stroke-linecap="round"/>')
        art.append(f'<path d="{shape_d(hb)}" fill="none" stroke="{INK}" stroke-width="{OUT}" stroke-linejoin="round"/>')
    for e, i in ears:
        art.append(outlined(e, WOOL))
        art.append(f'<path d="{shape_d(i)}" fill="{PINK}"/>')
    art.append(outlined(body, WOOL))
    art.append(shade(body, unary_union([head, bg]), 0, 13))
    art.append(outlined(head, WOOL))

    # three curls in the wool of the body
    curls = []
    for dx, dy, r, a in [(-96, 30, 15, 200), (88, 54, 15, -10), (-20, 96, 14, 100)]:
        x, y = GX + dx, BY + dy
        a0, a1 = math.radians(a), math.radians(a + 215)
        curls.append(f'M{n(x + r * math.cos(a0))} {n(y + r * math.sin(a0))}A{r} {r} 0 1 1 {n(x + r * math.cos(a1))} {n(y + r * math.sin(a1))}')
    art.append(f'<path d="{"".join(curls)}" fill="none" stroke="{WOOL_LINE}" stroke-width="5" stroke-linecap="round"/>')

    # ── the face: small, wide apart and low on the head ───────────────────────────────────
    ey = HY + 34
    for side in (1, -1):
        ex = GX + side * 78
        art.append(f'<ellipse cx="{ex}" cy="{ey}" rx="16.5" ry="18.5" fill="{INK}"/>')
        art.append(f'<circle cx="{n(ex + 5.4)}" cy="{n(ey - 7)}" r="5.8" fill="#FFFFFF"/>')
        art.append(f'<ellipse cx="{GX + side * 124}" cy="{ey + 35}" rx="28" ry="17.5" fill="{PINK}" fill-opacity=".8"/>')
    my = ey + 10
    art.append(f'<path d="M{GX - 19} {my}Q{GX - 17} {my + 13} {GX - 8} {my + 13}Q{GX} {my + 13} {GX} {my + 2}Q{GX} {my + 13} {GX + 8} {my + 13}Q{GX + 17} {my + 13} {GX + 19} {my}" '
               f'fill="none" stroke="{INK}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>')

    # ── the ribbon and the ear tag ────────────────────────────────────────────────────────
    art.append(bsvg)
    art.append(tsvg)

    solid = [head, body, bg, tg, *hooves, *horns, *[e for e, _ in ears]]
    cut = unary_union(solid).buffer(26, quad_segs=24).buffer(34, quad_segs=24).buffer(-34, quad_segs=24)
    return dict(
        id='goat', anchor='lgtm', no='01', name='LGTM', w=W, h=H,
        art=''.join(art), defs='', cut=smooth_path(cut, gap=9, sigma=1.8, tol=0.5), cut_shape=cut,
        kind='The mascot', alt='Sticker 01: a small round white goat with two brown horn nubs, pink cheeks and a blue bow, wearing a blue ear tag that reads LGTM.',
    )
