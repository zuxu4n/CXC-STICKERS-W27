"""08 · SIGNAL: the ridgeline plot.

Fifty-four traces, stacked, the nearer ones hiding the farther ones. Each on its own is flat ground
and a little noise. Where they agree, three letters stand up like a mountain range: CXC, as signal.
"""
import re

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from lib import fit_open, logo_shape, n, rrect, rrect_d, text, text_shape

W, H = 560, 700                     # 56 × 70 mm
R = 30
BLEED = 20
GROUND, LINE = '#0E3B2E', '#F3EEDD'
SEED = 27

MX = 46                             # the margin round the plot, and under the caption
ROWS = 54
TOP, BOTTOM = 48, 606               # the first and the last baseline
TAIL = 12                           # every trace starts and ends dead flat for this long
STROKE = 2.7

# The logo lies on the ground like a road marking: stretched away from the eye, and with its thin parts
# (the slots, the notches, the gaps between the letters) opened up so that they survive the view.
# LOGO_XS and LOGO_YS cut the logo as drawn (559 × 163) into runs; ROOM_XS and ROOM_YS give each run its ground.
LOGO_XS = (0, 36, 173, 193, 243, 265, 295, 316, 366, 386, 422, 559)
ROOM_XS = (40, 62, 32, 28, 13, 26, 13, 28, 32, 40, 62)
LOGO_YS = (0, 46, 68, 95, 117, 163)
ROOM_YS = (76, 34, 80, 34, 76)
FAR = 194                           # the baseline under the far edge of the letters

LIFT = 44                           # how far the letters stand up
SOFT = (8.0, 9.4)                   # how soft their edges are, in depth and across: slopes, not walls
WANDER = (1.5, 1.1)                 # how far those edges stray from the ruler, in depth and across
DOME = 0.4                          # how much lower the rim of a broad part is than its middle
RELIEF = 0.15                       # how uneven the tops are
NOISE = ((12.0, 0.3), (4.5, 0.45), (1.9, 0.6))   # what each trace adds of its own: grain and size, coarse to fine
HUSH = (0.04, 0.9, 0.6)             # how loud that is on open ground, what nearness to the letters adds, and the letters

TYPE, TRACK = 16.5, 0.2             # the caption


def _knots(first, runs):
    k = first + np.concatenate([[0.0], np.cumsum(runs)])
    return np.concatenate([[k[0] - 500], k, [k[-1] + 500]])


def _unit(a):
    return a / a.std()


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _caption(s, x, y, anchor):
    """A piece of the caption, with its ink (not its spacing) flush with the ends of the traces."""
    b = text_shape(s, x, y, TYPE, 'mono', 600, TRACK, anchor).bounds
    x += x - (b[0] if anchor == 'start' else b[2])
    return text(s, x, y, TYPE, 'mono', 600, TRACK, anchor, fill=LINE, extra=' fill-opacity=".74"')


def build():
    rng = np.random.default_rng(SEED)
    xs = np.arange(MX, W - MX + 0.5, 1.0)
    vs = np.arange(TOP - 60, BOTTOM + 61, 1.0)
    X, V = np.meshgrid(xs, vs)                                  # the ground: across, and away from the eye

    def field(sv, sx):
        return _unit(gaussian_filter(rng.standard_normal(X.shape), (sv, sx)))

    # where the letters lie: every point of the ground, found on the logo as drawn
    U = np.interp(X + WANDER[1] * field(24, 20), _knots((W - sum(ROOM_XS)) / 2, ROOM_XS), _knots(0, np.diff(LOGO_XS)))
    T = np.interp(V + WANDER[0] * field(24, 20), _knots(FAR, ROOM_YS), _knots(0, np.diff(LOGO_YS)))
    mask = shapely.contains_xy(logo_shape(0, 0, step=0.4), U, T).astype(float)

    land = gaussian_filter(mask, SOFT)                          # the letters, with slopes you could walk up
    land *= 1 - DOME + DOME * gaussian_filter(mask, (18.0, 20.0))
    roll = 0.8 * field(26, 30) + 0.3 * field(18, 16)            # the same hills under neighbouring traces
    land *= 1 + RELIEF * roll / np.abs(roll).max()
    top = gaussian_filter(mask, (9.0, 8.0))
    near = gaussian_filter(mask, (30.0, 26.0))                  # how close the signal is
    near /= near.max()

    edge = np.minimum(xs - MX, W - MX - xs) - TAIL
    gate = _step(edge / 14.0)                                   # flat tails, then the land
    fade = _step(edge / 70.0)                                   # and the noise comes in slower still

    art = [f'<path d="{rrect_d(-BLEED, -BLEED, W + 2 * BLEED, H + 2 * BLEED, R + BLEED)}" fill="{GROUND}"/>',
           f'<g fill="{GROUND}" stroke="{LINE}" stroke-width="{STROKE}" stroke-linejoin="round">']
    # From the back to the front. A trace is one open path, filled with the ground and stroked with the line:
    # the fill closes it along its own baseline, so it hides what stands behind it and only its top is drawn.
    for v in np.linspace(TOP, BOTTOM, ROWS):
        k = int(round(v - vs[0]))
        own = sum(size * _unit(gaussian_filter1d(rng.standard_normal(len(xs)), grain)) for grain, size in NOISE)
        d = gate * LIFT * land[k] + fade * (HUSH[0] + HUSH[1] * near[k] + HUSH[2] * top[k]) * own
        mid = fit_open(np.column_stack([xs, v - d])[TAIL:-TAIL], 0.22, 70)
        art.append(f'<path d="M{MX} {n(v)}h{TAIL}{mid[re.search("[a-z]", mid).start():]}h{TAIL}"/>')    # the tails, ruled
    art.append('</g>')

    # one quiet line under the plot
    art.append(_caption('CXC W27', MX, H - MX, 'start'))
    art.append(_caption('SIGNAL / NOISE', W - MX, H - MX, 'end'))

    return dict(
        id='signal', anchor='signal', no='08', name='Signal', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs='', cut=rrect_d(0, 0, W, H, R), cut_shape=rrect(0, 0, W, H, R),
        kind='Ridgeline plot',
        alt='Sticker 08: a ridgeline plot in cream lines on deep green, where the letters CXC rise out of the noise like a mountain range.',
    )
