"""01 · LGTM: the mascot, die cut.

The plush goat, drawn: cream fleece, ribbed brown horns, the blue ribbon. Goats wear ear tags,
and this one's reads LGTM: looks goat to me. Stick it on whatever you approve of.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from lib import C, CAP, flatten, logo, n, path, rrect, smooth_open, smooth_path, text, text_w

W, H = 740, 810                  # 74 × 81 mm artboard
GX = 338                         # the goat's centre line
INK = C['black']
FLEECE, FLEECE_SH, FLEECE_LINE = '#FBF4E6', '#EFE3CD', '#DCCBAC'
HORN, HORN_HI, HORN_RIB = '#A85C33', '#C98253', '#74381B'
PINK = '#F7A9B0'
BLUE, BLUE_D, NAVY = C['blue'], C['blue_d'], C['navy']
OUT = 7.5                        # outline weight


def ellipse(cx, cy, rx, ry, rot=0):
    e = affinity.scale(Point(0, 0).buffer(1, quad_segs=32), rx, ry)
    return affinity.translate(affinity.rotate(e, rot, origin=(0, 0)), cx, cy)


def fluff(cx, cy, rx, ry, k, r, seed=1, a0=0.0, vary=0.14):
    """A woolly blob: an ellipse with k curls round its edge."""
    rng = np.random.default_rng(seed)
    parts = [ellipse(cx, cy, rx, ry)]
    for i in range(k):
        a = a0 + 2 * math.pi * (i + rng.uniform(-0.18, 0.18)) / k
        rr = r * (1 + rng.uniform(-vary, vary))
        parts.append(Point(cx + rx * math.cos(a), cy + ry * math.sin(a)).buffer(rr, quad_segs=14))
    return unary_union(parts)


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


# ── horns ─────────────────────────────────────────────────────────────────────────────────
def horn(side):
    """One ram's horn: a tapering spiral. side = +1 on the right of the picture, -1 on the left."""
    cx, cy = GX + side * 150, 288
    r0, r1 = 122, 60            # the spiral closes in
    w0, w1 = 54, 12             # and the horn thins
    a0, sweep = 207, 262        # degrees, clockwise on the right-hand horn

    def at(t):
        a = math.radians(a0 + sweep * t)
        r = r0 * (r1 / r0) ** t
        x, y = r * math.cos(a), r * math.sin(a)
        return cx + side * x, cy + y, w0 + (w1 - w0) * t ** 0.9, a

    discs = [Point(x, y).buffer(w, quad_segs=10) for x, y, w, _ in (at(t) for t in np.linspace(0, 1, 90))]
    body = unary_union(discs)
    # ridges across the horn, bowed toward the tip
    ribs = []
    for t in np.linspace(0.10, 0.93, 11):
        x, y, w, a = at(t)
        nx, ny = side * math.cos(a), math.sin(a)                     # outward from the coil's centre
        tx, ty = -side * math.sin(a), math.cos(a)                    # along the horn, toward the tip
        p0 = (x - nx * w * 0.86, y - ny * w * 0.86)
        p1 = (x + nx * w * 0.86, y + ny * w * 0.86)
        pc = (x + tx * w * 0.42, y + ty * w * 0.42)
        ribs.append(f'M{n(p0[0])} {n(p0[1])}Q{n(pc[0])} {n(pc[1])} {n(p1[0])} {n(p1[1])}')
    # a lighter band along the outside of the curl
    hi = []
    ts = np.linspace(0.04, 0.9, 40)
    outer = [(at(t)[0] + side * math.cos(at(t)[3]) * at(t)[2] * 0.62, at(t)[1] + math.sin(at(t)[3]) * at(t)[2] * 0.62) for t in ts]
    inner = [(at(t)[0] + side * math.cos(at(t)[3]) * at(t)[2] * 0.30, at(t)[1] + math.sin(at(t)[3]) * at(t)[2] * 0.30) for t in ts]
    hi = Polygon(outer + inner[::-1]).buffer(0)
    return body, ribs, hi


def tag(bx, by, rot):
    """A livestock ear tag, pinned at (bx, by). Returns (shape, svg)."""
    d = 'M-20,0A20,20 0 0 1 20,0V26C20,46 88,40 88,70V198A18,18 0 0 1 70,216H-70A18,18 0 0 1 -88,198V70C-88,40 -20,46 -20,26Z'
    g = affinity.translate(affinity.rotate(from_d(d), rot, origin=(0, 0)), bx, by)
    o = [f'<g transform="translate({n(bx)} {n(by)}) rotate({n(rot)})">',
         f'<path d="{d}" fill="{BLUE}" stroke="{INK}" stroke-width="{OUT}" stroke-linejoin="round"/>',
         logo(-30, 72, 60, '#FFFFFF'),
         text('LGTM', 0, 143, 51, 'grot', 800, -0.01, 'middle', fill='#FFFFFF'),
         text('LOOKS GOAT', 0, 170, 17.5, 'mono', 700, 0.05, 'middle', fill='#FFFFFF'),
         text('TO ME', 0, 193, 17.5, 'mono', 700, 0.05, 'middle', fill='#FFFFFF'),
         f'<circle r="10.5" fill="{FLEECE}" stroke="{INK}" stroke-width="5.5"/>',
         f'<circle r="2.6" fill="{INK}"/>',
         '</g>']
    return g, ''.join(o)


def bow(cx, cy, k=0.8):
    """The blue ribbon, tied at (cx, cy). Returns (shape, svg)."""
    loop = 'M10,-6C40,-60 128,-76 144,-34C152,-8 142,48 118,54C84,60 42,26 10,10Z'
    tail = 'M4,10L74,122L46,114L36,142L-12,24Z'
    knot = 'M-12,-28H12A10,10 0 0 1 22,-18V18A10,10 0 0 1 12,28H-12A10,10 0 0 1 -22,18V-18A10,10 0 0 1 -12,-28Z'
    g = unary_union([from_d(loop, 1), from_d(loop, -1), from_d(tail, 1), from_d(tail, -1), from_d(knot)])
    g = affinity.translate(affinity.scale(g, k, k, origin=(0, 0)), cx, cy)
    sw = OUT / k
    o = [f'<g transform="translate({n(cx)} {n(cy)}) scale({k})" stroke-linejoin="round">']
    for sx in (1, -1):
        o.append(f'<g transform="scale({sx} 1)">'
                 f'<path d="{tail}" fill="{BLUE_D}" stroke="{INK}" stroke-width="{n(sw)}"/>'
                 f'<path d="{loop}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(sw)}"/>'
                 f'<path d="M98,-44C122,-40 130,-14 126,12" fill="none" stroke="#5C92FF" stroke-width="{n(6 / k)}" stroke-linecap="round"/>'
                 f'<path d="M20,-6Q54,-24 86,-22M20,8Q50,12 74,26" fill="none" stroke="{NAVY}" stroke-width="{n(4.6 / k)}" stroke-linecap="round"/>'
                 '</g>')
    o.append(f'<path d="{knot}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(sw)}"/>')
    o.append(f'<path d="M-9,-14V14" stroke="#5C92FF" stroke-width="{n(5 / k)}" stroke-linecap="round" fill="none"/>')
    o.append('</g>')
    return g, ''.join(o)


def build():
    art, solid = [], []
    HY = 384                                    # the head's centre

    # ── ears: behind the head, under the horns ────────────────────────────────────────────
    ear_d = 'M0,-30C46,-56 120,-50 162,-10C170,-2 168,10 158,14C112,34 44,42 0,30Z'
    inner_d = 'M22,-12C56,-30 108,-26 136,-4C140,0 138,5 132,7C100,19 56,24 22,16Z'
    ears = []
    for side in (1, -1):
        e = from_d(ear_d, side, 16, GX + side * 138, HY + 12)
        i = from_d(inner_d, side, 16, GX + side * 138, HY + 12)
        ears.append((e, i))
        solid.append(e)

    # ── wool ──────────────────────────────────────────────────────────────────────────────
    body = fluff(GX, 652, 98, 70, 13, 35, seed=5, a0=0.25)
    head = unary_union([fluff(GX, HY, 156, 128, 19, 43, seed=11, a0=0.1),
                        Point(GX - 128, HY - 86).buffer(74), Point(GX + 128, HY - 86).buffer(74)])
    neck = Polygon([(GX - 132, 496), (GX + 132, 496), (GX + 132, 610), (GX - 132, 610)])
    head = head.union(head.buffer(16).buffer(-16).intersection(neck))      # smooth where the bow sits
    tuft = unary_union([Point(GX - 46, HY - 146).buffer(38), Point(GX + 4, HY - 164).buffer(46), Point(GX + 52, HY - 144).buffer(36)])
    legs = [rrect(GX + sx * 52 - 34, 716, 68, 74, 30) for sx in (-1, 1)]
    solid += [body, head, tuft, *legs]
    horns = {side: horn(side) for side in (1, -1)}
    bg, bsvg = bow(GX, 574)
    tg, tsvg = tag(GX + 232, HY + 40, -6)

    def shade(on, by, dx, dy):
        """Where `by` throws a soft shadow onto `on`: a flat darker fleece, kept inside the outline."""
        g = affinity.translate(by, dx, dy).intersection(on.buffer(-OUT / 2)).difference(by)
        return f'<path d="{shape_d(g)}" fill="{FLEECE_SH}"/>' if not g.is_empty else ''

    # legs first, then the body over them
    for lg in legs:
        art.append(outlined(lg, FLEECE))
        hoof = lg.intersection(Polygon([(0, 766), (W, 766), (W, H), (0, H)]))
        art.append(shade(lg.difference(hoof.buffer(OUT / 2)), body, 0, 14))
        art.append(f'<path d="{shape_d(hoof)}" fill="{HORN}" stroke="{INK}" stroke-width="{OUT}" stroke-linejoin="round"/>')
    art.append(outlined(body, FLEECE))
    art.append(shade(body, unary_union([head, bg]), 0, 15))
    art.append(shade(body, tg, -9, 6))
    for e, i in ears:
        art.append(outlined(e, FLEECE))
        art.append(f'<path d="{shape_d(i)}" fill="{PINK}"/>')
    art.append(outlined(head, FLEECE))
    art.append(shade(head, unary_union([horns[1][0], horns[-1][0], tuft]), 0, 13))

    # curls in the wool, kept clear of the face
    curls = []
    spots = [(-152, 26, 16, 230), (152, 30, 16, -50), (-146, 96, 17, 200), (140, 104, 17, -20), (-90, 134, 17, 150),
             (84, 134, 17, 20), (-26, 146, 15, 110), (30, 148, 15, 60), (-70, 266, 15, 180), (64, 270, 15, 0),
             (-6, 290, 14, 80), (-40, 318, 13, 140), (44, 316, 13, 40)]
    for dx, dy, r, a in spots:
        x, y = GX + dx, HY + dy
        a0, a1 = math.radians(a), math.radians(a + 215)
        curls.append(f'M{n(x + r * math.cos(a0))} {n(y + r * math.sin(a0))}A{r} {r} 0 1 1 {n(x + r * math.cos(a1))} {n(y + r * math.sin(a1))}')
    art.append(f'<path d="{"".join(curls)}" fill="none" stroke="{FLEECE_LINE}" stroke-width="5" stroke-linecap="round"/>')

    # ── horns, in front of the head ───────────────────────────────────────────────────────
    for side in (1, -1):
        hb, ribs, hi = horns[side]
        solid.append(hb)
        art.append(f'<path d="{shape_d(hb)}" fill="{HORN}"/>')
        art.append(f'<path d="{shape_d(hi.intersection(hb.buffer(-5)))}" fill="{HORN_HI}"/>')
        art.append(f'<path d="{"".join(ribs)}" fill="none" stroke="{HORN_RIB}" stroke-width="5" stroke-linecap="round" '
                   f'clip-path="url(#goat-horn{"R" if side > 0 else "L"})"/>')
        art.append(f'<path d="{shape_d(hb)}" fill="none" stroke="{INK}" stroke-width="{OUT}" stroke-linejoin="round"/>')
    art.append(outlined(tuft, FLEECE))
    art.append(f'<path d="M{GX - 22} {HY - 130}a16 16 0 1 1 30 -8M{GX + 30} {HY - 134}a13 13 0 1 1 24 -5" fill="none" stroke="{FLEECE_LINE}" stroke-width="5" stroke-linecap="round"/>')

    # ── the face ──────────────────────────────────────────────────────────────────────────
    ey = HY + 16
    for side in (1, -1):
        ex = GX + side * 72
        art.append(f'<ellipse cx="{ex}" cy="{ey}" rx="16" ry="20.5" fill="{INK}"/>')
        art.append(f'<circle cx="{ex + 5.5}" cy="{ey - 7.5}" r="6" fill="#FFFFFF"/>')
        art.append(f'<circle cx="{ex - 5}" cy="{ey + 8}" r="2.6" fill="#FFFFFF" fill-opacity=".85"/>')
        art.append(f'<ellipse cx="{GX + side * 114}" cy="{ey + 44}" rx="25" ry="15" fill="{PINK}" fill-opacity=".85"/>')
    ny = ey + 36
    art.append(f'<path d="M{GX - 17} {ny - 9}Q{GX} {ny - 15} {GX + 17} {ny - 9}Q{GX + 19} {ny - 2} {GX + 6} {ny + 8}Q{GX} {ny + 12} {GX - 6} {ny + 8}Q{GX - 19} {ny - 2} {GX - 17} {ny - 9}Z" fill="{INK}"/>')
    art.append(f'<path d="M{GX} {ny + 9}V{ny + 22}M{GX - 24} {ny + 20}Q{GX - 13} {ny + 34} {GX} {ny + 22}Q{GX + 13} {ny + 34} {GX + 24} {ny + 20}" fill="none" stroke="{INK}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>')

    # ── the ribbon and the ear tag ────────────────────────────────────────────────────────
    art.append(bsvg)
    art.append(tsvg)
    solid += [bg, tg]

    cut = unary_union(solid).buffer(26, quad_segs=24).buffer(34, quad_segs=24).buffer(-34, quad_segs=24)
    defs = ''.join(f'<clipPath id="goat-horn{k}"><path d="{shape_d(horn(sd)[0].buffer(-3))}"/></clipPath>' for k, sd in (('R', 1), ('L', -1)))
    return dict(
        id='goat', anchor='lgtm', no='01', name='LGTM', w=W, h=H,
        art=''.join(art), defs=defs, cut=smooth_path(cut, gap=9, sigma=1.8, tol=0.5), cut_shape=cut,
        kind='The mascot', alt='Sticker 01: the CXC plush goat with brown ribbed horns and a blue ribbon, wearing a blue ear tag that reads LGTM, looks goat to me.',
        idea='The plush, drawn. Goats wear ear tags, and this one’s reads <b>LGTM</b>: looks goat to me. Stick it on whatever you approve of.',
        spec=[('Cut', 'Die cut, 2.6 mm white border'), ('Stock', 'White vinyl'), ('Finish', 'Matte laminate'), ('Inks', 'CMYK')],
        look=['Horns ribbed like the corduroy on the plush.',
              'The ribbon is the goat ribbon. The tag is a livestock ear tag, in CXC blue.',
              'Smallest type: 5 pt, on the tag.'],
        inks=[(FLEECE, 'Fleece'), (HORN, 'Horn'), (PINK, 'Ear'), (BLUE, 'CXC blue'), (INK, 'Black')],
    )
