"""06 · GRADIENT DESCENT: the name is the picture.

A soft aura of colour that literally descends, from pale gold through apricot, rose and violet
into deep indigo. Over it, in white hairlines, the contours of a loss surface, and a real
gradient-descent run stepping down the valley to the minimum. The contours are drawn at the loss
of the steps themselves, so each of the first dots sits on a line of its own and leaves it square on.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LinearRing, LineString
from skimage import measure

from lib import fit_path, n, rrect, rrect_d, text, text_shape

W, H = 440, 720                     # 44 × 72 mm, an upright capsule
BLEED = 20
WHITE = '#FFFFFF'

# ── the aura: one long fall of colour, with soft glows laid over it so that it looks airbrushed ──
FALL = [(0.00, '#FFE9A0'), (0.10, '#FFCB80'), (0.20, '#FFA574'), (0.31, '#FF8C84'), (0.43, '#FF739C'), (0.55, '#E45BB6'),
        (0.66, '#A84CD4'), (0.77, '#6638C6'), (0.88, '#2F1C82'), (1.00, '#140C48')]
GLOWS = [            # centre, reach, colour, strength
    ((260, -10), 260, '#FFF7D6', 0.60),         # the light at the top
    ((400, 300), 300, '#FF6A9A', 0.32),         # rose, out to the right
    ((0, 260), 220, '#FFA066', 0.42),           # apricot, in from the left
    ((40, 590), 230, '#A64BE8', 0.22),          # violet, low on the left
    ((300, 630), 280, '#4A45E6', 0.35),         # blue, behind the type
]
SOFT = [(0.0, 1.0), (0.2, 0.86), (0.4, 0.56), (0.6, 0.27), (0.8, 0.08), (1.0, 0.0)]     # how a glow dies away

# ── the loss surface: a long valley, tilted and a little bent, steep across and shallow along, ──
#    with a second, smaller basin sunk into its right-hand wall
S = 100.0                           # one unit of the surface is a centimetre of sticker
MAIN = (226.0, 450.0)               # where the valley bottoms out
TILT = math.radians(16)             # how far it leans off the vertical
STEEP = 6.2                         # how much steeper it is across than along
BEND = 0.02                         # how much its floor curves
WALL = 0.8                          # how far off the floor the walls stop getting steeper
SQUAT = 1.9                         # how much faster it climbs below the minimum than above it
SIDE = (350.0, 240.0, 6.25, 0.40)   # the side basin: where it is, how deep it is cut, how wide

# ── the run ──
RATE = 0.27                         # the learning rate
START = (-3.6, -0.26)               # where it begins: how far up the valley, how far off its floor
ON = 6                              # the start and the five steps after it each get the contour they stand on,
OUTER = (-1, 1, 2, 3)               # and the same rhythm carries on in half steps: one between the first two, three above

# ── how it is drawn ──
LINE, TRAIL = 2.5, 3.0              # the contours, and the path over them
FADE = [(0, 1), (465, 1), (515, 0.8), (552, 0.45), (576, 0.15), (593, 0.0), (720, 0.0)]        # the contours let go above the type
HALO = (130, 0.42, 0.7)             # the light where the run comes to rest: its reach, its strength, how narrow across the valley
DOT, TAPER = 4.6, 0.33              # a step's dot; where the steps crowd together it shrinks to this share of the step ahead
GRADE = 0.3                         # the title is thickened by this much all round, so its hairlines hold reversed out of ink


def place(u, w):
    """Valley coordinates (down the floor, off the floor) → sticker coordinates."""
    v = w + BEND * u * u
    return (MAIN[0] + (u * math.sin(TILT) + v * math.cos(TILT)) * S, MAIN[1] + (u * math.cos(TILT) - v * math.sin(TILT)) * S)


def valley(x, y):
    """Sticker coordinates → valley coordinates."""
    dx, dy = (x - MAIN[0]) / S, (y - MAIN[1]) / S
    u = dx * math.sin(TILT) + dy * math.cos(TILT)
    return u, dx * math.cos(TILT) - dy * math.sin(TILT) - BEND * u * u


def loss(x, y):
    u, w = valley(x, y)
    floor = 0.5 * u * u * (1 + SQUAT * 0.5 * (1 + np.tanh(u / 0.35)))
    wall = WALL * WALL * np.log(np.cosh(w / WALL))          # a parabola near the floor, a straight slope higher up
    bx, by, depth, size = SIDE
    return floor + STEEP * wall - depth * np.exp(-0.5 * (((x - bx) / S) ** 2 + ((y - by) / S) ** 2) / size ** 2)


def slope(x, y, h=0.05):
    return (float(loss(x + h, y) - loss(x - h, y)) / (2 * h), float(loss(x, y + h) - loss(x, y - h)) / (2 * h))


def descend(start, rate, steps):
    """Plain gradient descent, nothing added: each step is the rate times the slope, in the surface's own units."""
    pts = [start]
    for _ in range(steps):
        x, y = pts[-1]
        gx, gy = slope(x, y)
        pts.append((x - rate * S * S * gx, y - rate * S * S * gy))
    return pts


def contours(levels):
    """Each level as path data: closed rings where they close, open runs where they leave the sticker."""
    step, m = 2.0, 40
    xs = np.arange(-m, W + m + step, step)
    ys = np.arange(-m, H + m + step, step)
    X, Y = np.meshgrid(xs, ys)
    F = loss(X, Y)
    out = []
    for lv in levels:
        d = []
        for c in measure.find_contours(F, lv):
            pts = [(xs[0] + q[1] * step, ys[0] + q[0] * step) for q in c]
            if len(pts) < 6:
                continue
            closed = math.dist(pts[0], pts[-1]) < 1e-6
            d.append(fit_path(LinearRing(pts[:-1]) if closed else LineString(pts), tol=0.2, corner=75))
        out.append(''.join(d))
    return out


def stops(pairs, colour=WHITE, k=1.0):
    return ''.join(f'<stop offset="{n(o, 3)}" stop-color="{colour}" stop-opacity="{n(a * k, 3)}"/>' for o, a in pairs)


def aura():
    whole = f'x="{-BLEED}" y="{-BLEED}" width="{W + 2 * BLEED}" height="{H + 2 * BLEED}"'
    defs = [f'<linearGradient id="descent-fall" gradientUnits="userSpaceOnUse" x1="0" y1="{-BLEED}" x2="0" y2="{H + BLEED}">'
            + ''.join(f'<stop offset="{n(o, 3)}" stop-color="{c}"/>' for o, c in FALL) + '</linearGradient>']
    art = [f'<rect {whole} fill="url(#descent-fall)"/>']
    for key, ((cx, cy), r, colour, k) in zip('abcde', GLOWS):
        defs.append(f'<radialGradient id="descent-glow-{key}" gradientUnits="userSpaceOnUse" cx="{cx}" cy="{cy}" r="{r}">{stops(SOFT, colour, k)}</radialGradient>')
        art.append(f'<rect {whole} fill="url(#descent-glow-{key})"/>')
    return ''.join(defs), ''.join(art)


def centred(g):
    """A line of type moved so that its ink, not its advance, sits on the centre line."""
    return affinity.translate(g, W / 2 - (g.bounds[0] + g.bounds[2]) / 2)


def build():
    defs, art = aura()
    art = [art]

    # the run: every step of it, and where it comes to rest
    run = descend(place(*START), RATE, 80)
    rest = run[-1]

    # the contours: the loss at each of the first steps, and a few more above them in the same rhythm
    at = [float(loss(*p)) for p in run[:ON]]
    per = at[0] / at[1]                                     # what one step is worth, up at the start
    levels = sorted(at + [at[0] * per ** (k / 2) for k in OUTER])
    defs += f'<linearGradient id="descent-line" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="{H}">{stops([(y / H, a) for y, a in FADE])}</linearGradient>'
    for i, d in enumerate(contours(levels)):                # brightest at the minimum, fainter with every level
        art.append(f'<path d="{d}" fill="none" stroke="url(#descent-line)" stroke-opacity="{n(0.84 - 0.58 * i / (len(levels) - 1), 2)}" stroke-width="{LINE}" stroke-linecap="round"/>')

    # a little light pooled in the valley where the run ends
    reach, k, narrow = HALO
    lie = f'translate({n(rest[0])} {n(rest[1])}) rotate({n(-math.degrees(TILT))}) scale({narrow} 1)'
    defs += f'<radialGradient id="descent-rest" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="{reach}" gradientTransform="{lie}">{stops(SOFT, WHITE, k)}</radialGradient>'
    art.append(f'<circle cx="{n(rest[0])}" cy="{n(rest[1])}" r="{reach}" fill="url(#descent-rest)"/>')

    # the path: a fine line through every step, a dot on each while they stay apart, a ringed dot at the minimum
    trail = [p for p in run if math.dist(p, rest) > 0.5] + [rest]
    art.append('<path d="M' + 'L'.join(f'{n(x)} {n(y)}' for x, y in trail) + f'" fill="none" stroke="{WHITE}" stroke-width="{TRAIL}" stroke-linejoin="round" stroke-linecap="round"/>')
    for a, b in zip(run, run[1:]):
        r = min(DOT, TAPER * math.dist(a, b))
        if r < 2:
            break
        art.append(f'<circle cx="{n(a[0])}" cy="{n(a[1])}" r="{n(r, 2)}" fill="{WHITE}"/>')
    art.append(f'<circle cx="{n(rest[0])}" cy="{n(rest[1])}" r="6.6" fill="{WHITE}"/>')
    art.append(f'<circle cx="{n(rest[0])}" cy="{n(rest[1])}" r="15" fill="none" stroke="{WHITE}" stroke-width="2.6"/>')

    # the type, in the dark at the bottom
    title = text_shape('gradient descent', 0, 624, 46, 'iserif_i', 400, step=0.25).buffer(GRADE)
    art.append(f'<path d="{fit_path(centred(title), tol=0.08, corner=40, p=2)}" fill="{WHITE}"/>')
    small = text_shape('CXC W27', 0, 0, 16, 'mono', 600, 0.34)
    art.append(text('CXC W27', W / 2 - (small.bounds[0] + small.bounds[2]) / 2, 664, 16, 'mono', 600, 0.34, fill=WHITE, extra=' fill-opacity="0.74"'))

    r = W / 2
    defs += f'<clipPath id="descent-bleed"><path d="{rrect_d(-BLEED, -BLEED, W + 2 * BLEED, H + 2 * BLEED, r + BLEED)}"/></clipPath>'
    return dict(
        id='descent', anchor='gradient-descent', no='06', name='Gradient Descent', w=W, h=H, bleed=BLEED,
        art=f'<g clip-path="url(#descent-bleed)">{"".join(art)}</g>', defs=defs,
        cut=rrect_d(0, 0, W, H, r), cut_shape=rrect(0, 0, W, H, r),
        kind='Aura gradient', alt='Sticker 06: a capsule of soft colour falling from pale gold through rose and violet to deep indigo, with the white contour lines of a loss surface and a dotted gradient-descent path stepping down them to the minimum, above the words gradient descent.',
    )
