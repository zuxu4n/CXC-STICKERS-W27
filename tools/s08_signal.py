"""08 · SIGNAL: the ridgeline plot.

Fifty-odd traces, stacked, the nearer ones hiding the farther ones. Most of each is noise. Where
they agree, three letters stand up out of it like a mountain range: CXC, as signal.
"""
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely import affinity

from lib import LOGO_H, LOGO_W, fit_open, logo_shape, n, rrect, rrect_d, text

W, H = 560, 700                     # 56 × 70 mm
R = 30
BLEED = 20
GROUND, LINE = '#0E3B2E', '#F3EEDD'
SEED = 27

MX = 46                             # the margin left and right of the traces
ROWS = 52
TOP, BOTTOM = 104, 596              # the first and the last baseline
TAIL = 40                           # every trace starts and ends dead flat for this long
STROKE = 2.7

LOGO_X, LOGO_WIDE = 118, 324        # where the letters lie on the ground, left to right
LOGO_FAR, LOGO_NEAR = 236, 520      # and from the far side to the near side: stretched, as road markings are
LIFT = 34                           # how far the letters stand up


def _ground():
    """The height of the land under every trace: rows are baselines, columns are x."""
    xs = np.arange(MX, W - MX + 0.5, 1.0)
    vs = np.arange(TOP - 60, BOTTOM + 61, 1.0)
    X, V = np.meshgrid(xs, vs)
    g = logo_shape(0, 0, LOGO_WIDE, step=0.4)
    g = affinity.scale(g, 1, (LOGO_NEAR - LOGO_FAR) / (LOGO_WIDE * LOGO_H / LOGO_W), origin=(0, 0))
    g = affinity.translate(g, LOGO_X, LOGO_FAR)
    mask = shapely.contains_xy(g, X, V).astype(float)
    return xs, vs, mask


def build():
    rng = np.random.default_rng(SEED)
    xs, vs, mask = _ground()
    land = gaussian_filter(mask, (7.0, 4.6))                    # the letters, with slopes you could walk up
    near = gaussian_filter(mask, (30.0, 26.0))                  # how close the signal is
    near /= near.max()
    roll = gaussian_filter(rng.standard_normal(mask.shape), (16.0, 22.0))
    roll /= np.abs(roll).max()

    # flat tails, then a soft start
    t = np.clip((np.minimum(xs - MX, W - MX - xs) - TAIL) / 70.0, 0, 1)
    win = t * t * (3 - 2 * t)

    rows = np.linspace(TOP, BOTTOM, ROWS)
    art = [f'<path d="{rrect_d(-BLEED, -BLEED, W + 2 * BLEED, H + 2 * BLEED, R + BLEED)}" fill="{GROUND}"/>',
           f'<g fill="{GROUND}" stroke="{LINE}" stroke-width="{STROKE}" stroke-linejoin="round">']
    for v in rows:
        k = int(round(v - vs[0]))
        fine = gaussian_filter1d(rng.standard_normal(len(xs)), 2.4)
        fine /= np.abs(fine).max()
        slow = gaussian_filter1d(rng.standard_normal(len(xs)), 9.0)
        slow /= np.abs(slow).max()
        d = win * (LIFT * land[k] * (1 + 0.16 * roll[k])
                   + (0.9 + 5.2 * near[k]) * fine + (0.6 + 2.2 * near[k]) * slow)
        pts = np.column_stack([xs, v - d])
        art.append(f'<path d="{fit_open(pts, 0.22, 70)}"/>')
    art.append('</g>')

    # one quiet line under the plot
    y = H - 46
    art.append(text('CXC W27', MX, y, 16.5, 'mono', 600, 0.2, fill=LINE, extra=' fill-opacity=".74"'))
    art.append(text('SIGNAL / NOISE', W - MX, y, 16.5, 'mono', 600, 0.2, 'end', fill=LINE, extra=' fill-opacity=".74"'))

    return dict(
        id='signal', anchor='signal', no='08', name='Signal', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs='', cut=rrect_d(0, 0, W, H, R), cut_shape=rrect(0, 0, W, H, R),
        kind='Ridgeline plot',
        alt='Sticker 08: a ridgeline plot in cream lines on deep green, where the letters CXC rise out of the noise like a mountain range.',
    )
