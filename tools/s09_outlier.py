"""09 · OUTLIER: the dot plot.

A few dozen observations stacked into a bell, the way a dot plot draws a distribution, and one
more, far out along the axis, in red. Everything else is left off.
"""
from lib import n, rrect, rrect_d, text, text_w

W, H = 580, 404                      # 58 × 40 mm
BLEED = 20
CORNER = 26                          # the radius of the cut's corners
GROUND, INK, RED = '#EEE9DF', '#161514', '#FF4A1C'
COUNTS = [1, 2, 4, 6, 8, 7, 5, 3, 1]  # how many observations fell in each bin
GAP = 3                              # empty bins between the bell and the one that got away
R = 12.6                             # one observation
STEP_X, STEP_Y = 34.0, 27.2          # bin to bin, and dot to dot up a stack
X0, Y0 = 84.0, 292.0                 # the first bin, and the axis


def dot(x, y, fill):
    return f'<circle cx="{n(x, 2)}" cy="{n(y, 2)}" r="{n(R, 2)}" fill="{fill}"/>'


def build():
    art = [f'<rect x="{-BLEED}" y="{-BLEED}" width="{W + 2 * BLEED}" height="{H + 2 * BLEED}" rx="{CORNER + BLEED}" fill="{GROUND}"/>']
    base = Y0 - 9 - R                                    # the lowest dot rides a little above the axis
    for i, k in enumerate(COUNTS):
        for j in range(k):
            art.append(dot(X0 + i * STEP_X, base - j * STEP_Y, INK))
    last = len(COUNTS) - 1 + GAP + 1
    ox = X0 + last * STEP_X
    art.append(dot(ox, base, RED))

    # the axis: a hairline with a tick for every bin, the empty ones too
    ax0, ax1 = X0 - R - 14, ox + R + 14
    ticks = ''.join(f'M{n(X0 + i * STEP_X, 2)} {n(Y0, 2)}v7' for i in range(last + 1))
    art.append(f'<path d="M{n(ax0, 2)} {n(Y0, 2)}H{n(ax1, 2)}{ticks}" fill="none" stroke="{INK}" stroke-width="2.6"/>')

    # the note: set like an annotation on a chart
    fs = 47
    wd = text_w('outlier', fs, 'iserif_i', 400)
    ty = base - R - 40
    art.append(f'<path d="M{n(ox, 2)} {n(base - R - 9, 2)}V{n(ty + 9, 2)}" fill="none" stroke="{INK}" stroke-width="2.6"/>')
    art.append(text('outlier', ox + R + 2 - wd, ty - 2, fs, 'iserif_i', 400, fill=INK))

    # the small print
    art.append(text('CXC W27', ax0, Y0 + 52, 16, 'mono', 600, 0.16, fill=INK))
    count = f'n = {sum(COUNTS) + 1}'
    art.append(text(count, ax1, Y0 + 52, 16, 'mono', 600, 0.16, 'end', fill=INK))

    return dict(
        id='outlier', anchor='outlier', no='09', name='Outlier', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs='', cut=rrect_d(0, 0, W, H, CORNER), cut_shape=rrect(0, 0, W, H, CORNER),
        kind='Dot plot', alt='Sticker 09: a dot plot on warm white, black dots stacked into a bell and a single red dot far along the axis, marked outlier.',
    )
