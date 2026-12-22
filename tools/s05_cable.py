"""05 · LIVE DEMO: "I demoed", written in one display cable.

Everybody who has stood up to demo knows the thirty seconds before it, when nothing matters but the cable. So the
cable is the lettering. The I is the plug, standing on its tail with its shell in bare foil and the mark on its
housing. The cable leaves the bottom of it and writes demoed. The stem of the last d goes on over the top and back
along the word to the goat, which stands on the m with a pair of feet on each hump and is eating it: the end is coming
off in bits. The demo went ahead anyway.

The cable is laid down in the order it is written, so wherever it crosses itself the later pass lies on top, as it
would on a table. Every curve goes from knot to knot by Hobby's rule, the one METAFONT draws letters with. The light
comes from the top left all the way along it.
"""
import math

from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from lib import C, GOAT_PX, GOAT_ROWS, LOGO_H, LOGO_W, logo, n, pixel_goat, rrect, rrect_d, smooth_path

K = 0.76                         # the drawing against the sticker
EDGE = 25                        # the white border round the artwork: 2.5 mm
WIRE = 25.0                      # the cable, in the drawing's units
LINE = 2.8                       # the dark line round it
CELL = 12.0                      # one pixel of the goat: its two pairs of legs are then as far apart as two humps of the m
INK, NAVY, BLUE, SHADE, LIGHT = '#101010', C['navy'], C['blue'], '#0E4DC8', '#A9C6FF'

# ── the letters: knots of (x, y, heading), y down from the baseline, heading in degrees with 90 straight down ──
# x-height 130, ascender 262. A bowl starts under the stem or the loop that closes it, so its end never shows.
D = [(116, -112, 212), (72, -130, 180), (14, -64, 90), (66, 0, 0), (128, -84, -80), (156, -214, -88), (133, -262, 180),
     (110, -214, 90), (114, -58, 90), (154, 0, 0)]
LAST_D = [(126, -106, 214), (72, -130, 180), (14, -64, 90), (68, 0, 0), (130, -78, -89)]     # its stem is the end of the cable
E = [(90, -92, -80), (62, -130, 180), (16, -62, 90), (74, 0, 0)]
M = [(0, -96, -84), (28, -130, 0), (56, -96, 90), (56, -18, 90), (70, 0, 0), (84, -18, -90), (84, -96, -90), (112, -130, 0),
     (140, -96, 90), (140, -18, 90), (154, 0, 0), (168, -18, -90), (168, -96, -90), (196, -130, 0), (224, -96, 90), (224, -50, 90), (264, 0, 0)]
O = [(72, -130, 180), (14, -65, 90), (72, 0, 0), (130, -65, -90), (72, -130, 180)]


def _at(x, knots):
    return [(x + a, b, c) for a, b, c in knots]


def runs():
    """The cable in the order it is laid, as a list of runs of knots, then where the goat stands, and the foot of the last d."""
    bowl = 14                                              # how far in a bowl's left side is
    x = 96
    out = [[(0, 0, 90), (44, 44, 0), (x + bowl, -58, -88)]]                      # out of the plug, up to the first d
    a = _at(x, D)
    x += 154 + 22
    a += _at(x, E)
    x += 74 + 52
    a += _at(x, M)
    gx = x + 196 - 10.5 * CELL                             # front feet on the last hump of the m, back feet on the one before
    x += 264 + 34
    a.append((x + bowl, -58, -88))
    out.append(a)
    # the o is closed, and what leaves it for the e runs along under its shoulder first, so that is laid before it
    e = x + 118 + 42
    sx, sy, turn = _along(curves(O)[3], 0.42)
    out.append([(x + sx, sy, turn + 180), (e + 30, -62, 0)])
    out.append(_at(x, O))
    x = e + 74 + 46
    out.append([(e + 30, -62, 0)] + _at(e, E) + [(x + bowl, -58, -88)])
    # the last d: its stem goes on up, over the top and back along the word, slack, to the goat's mouth
    feet = -130 - WIRE / 2 - LINE + 2.5
    mouth = feet - (GOAT_ROWS - 6) * CELL
    out.append(_at(x, LAST_D) + [(x + 133, -186, -91), (x + 78, -258, 184), (x - 122, -188, 178), (gx + 17 * CELL, mouth, 180)])
    return out, gx, feet, x + 68


def _reach(t, p):
    """Hobby's velocity: how long the handle is, for the angles the curve leaves and arrives at."""
    st, ct, sp, cp = math.sin(t), math.cos(t), math.sin(p), math.cos(p)
    r = (2 + math.sqrt(2) * (st - sp / 16) * (sp - st / 16) * (ct - cp)) / (3 * (1 + 0.5 * (math.sqrt(5) - 1) * ct + 0.5 * (3 - math.sqrt(5)) * cp))
    return max(0.2, min(r, 1.1))


def curves(knots):
    out = []
    for (x0, y0, a0), (x1, y1, a1) in zip(knots, knots[1:]):
        d, chord = math.hypot(x1 - x0, y1 - y0), math.atan2(y1 - y0, x1 - x0)
        a, b = math.radians(a0), math.radians(a1)
        t, p = ((v + math.pi) % (2 * math.pi) - math.pi for v in (a - chord, chord - b))
        ra, rb = _reach(t, p) * d, _reach(p, t) * d
        out.append(((x0, y0), (x0 + math.cos(a) * ra, y0 + math.sin(a) * ra), (x1 - math.cos(b) * rb, y1 - math.sin(b) * rb), (x1, y1)))
    return out


def _point(c, t):
    s = 1 - t
    return tuple(s ** 3 * c[0][i] + 3 * s * s * t * c[1][i] + 3 * s * t * t * c[2][i] + t ** 3 * c[3][i] for i in (0, 1))


def _along(c, t):
    """A point on a curve, and its heading there."""
    (x0, y0), (x1, y1) = _point(c, t - 0.01), _point(c, t + 0.01)
    return (*_point(c, t), math.degrees(math.atan2(y1 - y0, x1 - x0)))


def _tail(c, t):
    """The last bit of a curve, from t on."""
    m = lambda p, q: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)      # noqa: E731
    p01, p12, p23 = m(c[0], c[1]), m(c[1], c[2]), m(c[2], c[3])
    p012, p123 = m(p01, p12), m(p12, p23)
    return (m(p012, p123), p123, p23, c[3])


def _d(cs):
    ring = 'Z' if math.dist(cs[0][0], cs[-1][3]) < 0.1 else ''
    return f'M{n(cs[0][0][0])} {n(cs[0][0][1])}' + ''.join('C' + ' '.join(f'{n(x)} {n(y)}' for x, y in c[1:]) for c in cs) + ring


def _line(c):
    return LineString([_point(c, t / 14) for t in range(15)])


def pieces(cs):
    """Cut a run into pieces that do not touch themselves: a new one begins where the cable comes back over itself."""
    out = [[cs[0]]]
    for c in cs[1:]:
        if any(_line(c).distance(_line(o)) < WIRE * .9 for o in out[-1][:-1]):
            out.append([])
        out[-1].append(c)
    return out


def wire(cs):
    """A run of cable, laid a piece at a time so that it passes over what is already there. Each layer of a piece
    begins a little before the layer under it, over the end of the last piece, so the joins do not show."""
    out, last = [], None
    for piece in [cs] if math.dist(cs[0][0], cs[-1][3]) < 0.1 else pieces(cs):
        def back(u, last=last, piece=piece):
            return _d(([_tail(last, 1 - min(0.5, u / math.dist(last[0], last[3])))] if last else []) + piece)
        out.append(f'<path d="{back(2)}" stroke="{NAVY}" stroke-width="{n(WIRE + 2 * LINE)}"/>'
                   f'<path d="{back(6)}" stroke="{SHADE}" stroke-width="{n(WIRE)}"/>'
                   f'<path d="{back(11)}" stroke="{BLUE}" stroke-width="{n(WIRE * .74)}" transform="translate(-1.9 -2.3)"/>'
                   f'<path d="{back(16)}" stroke="{LIGHT}" stroke-width="{n(WIRE * .13)}" transform="translate(-4.6 -5.4)"/>')
        last = piece[-1]
    return f'<g fill="none">{"".join(out)}</g>'


def plug():
    """The plug, standing on its tail with its middle on x = 0: (svg, shape)."""
    shell = 'M-37 -174V-252L-31 -262H31L37 -252V-174Z'
    o = [f'<path d="{shell}" fill="#EAF1FF"/><path d="{shell}" fill="url(#holo)" fill-opacity=".85"/>',
         f'<path d="{shell}" fill="none" stroke="{NAVY}" stroke-width="{LINE}" stroke-linejoin="round"/>',
         f'<path d="M-37 -246H37" stroke="{NAVY}" stroke-width="2" stroke-opacity=".4"/>']
    for x in (-26, 17):                                    # the two springs in the shell, and the seam down its back
        o.append(f'<path d="{rrect_d(x, -226, 9, 26, 2)}" fill="{NAVY}"/>')
    o.append(f'<path d="M0 -246V-222M0 -206V-184M-6 -222H6V-206H-6Z" fill="none" stroke="{NAVY}" stroke-width="2" stroke-opacity=".55"/>')
    # the housing, with a lit left edge, then the ribbed sleeve the cable leaves by
    o.append(f'<path d="{rrect_d(-19, -40, 38, 50, 6)}" fill="{INK}"/>')
    for y in (-18, -9, 0):
        o.append(f'<path d="M-19 {y}H19" stroke="#6A6A6A" stroke-width="2.4"/>')
    house = 'M-40 -186H40L49 -172V-44A14 14 0 0 1 35 -30H-35A14 14 0 0 1 -49 -44V-172Z'
    o.append(f'<path d="{house}" fill="{INK}" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>'
             f'<path d="M-41 -166V-48" stroke="#6A6A6A" stroke-width="3.2" stroke-linecap="round"/>')
    w = 68
    o.append(logo(-w / 2, -108 - LOGO_H * w / LOGO_W / 2, w, '#FFFFFF'))
    shape = unary_union([rrect(-38, -264, 76, 96, 4), rrect(-50, -188, 100, 160, 12), rrect(-19, -40, 38, 50, 6)])
    return ''.join(o), shape


def build():
    laid, gx, feet, end = runs()
    cs = [curves(r) for r in laid]

    # what is left of the end of it: bits, as (column, row, size, colour) on the goat's own grid
    bits = [(14, 5, 1, BLUE), (15, 5, 1, BLUE), (16, 5, 1, BLUE), (16, 6, 1, SHADE), (17, 6.6, .45, SHADE), (14.2, 7.3, .8, BLUE), (15.6, 7.7, .7, SHADE),
            (14.9, 9.1, .7, BLUE), (16.4, 9.7, .55, BLUE), (14.1, 10.6, .55, SHADE), (15.6, 11.5, .5, BLUE)]
    crumbs = [(gx + c * CELL, feet - (GOAT_ROWS - r) * CELL, k * CELL, f) for c, r, k, f in bits]

    pg, pshape = plug()
    art = ''.join(wire(c) for c in cs) + pg
    art += ''.join(f'<path d="M{n(x)} {n(y)}h{n(s)}v{n(s)}h{n(-s)}z" fill="{f}"/>' for x, y, s, f in crumbs)
    art += pixel_goat(gx, feet, CELL, INK)

    line = unary_union([unary_union([_line(c) for c in run]).buffer(WIRE / 2 + LINE) for run in cs])
    goat = unary_union([box(gx + c * CELL, feet - (GOAT_ROWS - r) * CELL, gx + (c + k) * CELL, feet - (GOAT_ROWS - r - 1) * CELL) for c, r, k in GOAT_PX])
    # under the word the cut runs straight, not in and out of the letters
    base = box(96 + 66, -65, end, WIRE / 2 + LINE)
    body = unary_union([line, pshape, goat, base] + [box(x, y, x + s, y + s) for x, y, s, _ in crumbs])
    body = affinity.scale(body, K, K, origin=(0, 0))
    cut = body.buffer(EDGE, quad_segs=24).buffer(300, quad_segs=48).buffer(-300, quad_segs=48)
    cut = Polygon(cut.exterior)                            # one piece, with no holes in it
    x0, y0, x1, y1 = cut.bounds
    cut = affinity.translate(cut, -x0, -y0)
    holo = ('<linearGradient id="holo" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="230" y2="150" spreadMethod="repeat">'
            '<stop offset="0" stop-color="#8FE3FF"/><stop offset=".17" stop-color="#C4B5FF"/><stop offset=".34" stop-color="#FFB3E4"/>'
            '<stop offset=".5" stop-color="#FFE9A6"/><stop offset=".67" stop-color="#B0FFD6"/><stop offset=".84" stop-color="#8FE3FF"/>'
            '<stop offset="1" stop-color="#8FE3FF"/></linearGradient>')
    return dict(
        id='cable', anchor='cable', no='05', name='Live Demo', w=round(x1 - x0), h=round(y1 - y0), holo=True,
        art=f'<g transform="translate({n(-x0, 2)} {n(-y0, 2)}) scale({K})">{art}</g>', defs=holo,
        cut=smooth_path(cut, gap=6, sigma=1.0, tol=None), cut_shape=cut,
        kind='I demoed, in one cable', alt='Sticker 05: the words I demoed written in one blue display cable. The I is a black plug with a foil tip and the CXC logo on it, standing upright. The cable leaves the bottom of it, loops through the letters of demoed, and curls back from the last d into the mouth of a black pixel goat, which stands on the m and is chewing the cable into blue bits.',
    )
