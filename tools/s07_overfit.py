"""07 · OVERFIT: the band logo, bare foil on black.

A model that has learned its training set by heart, drawn the way extreme metal draws a name:
every stroke grown into thorns, roots and horns until the word almost disappears. The logo is
its own subject. Black ink on holographic vinyl; the logo is where there is no ink.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from lib import fit_path, n, text, text_shape, text_w

W, H = 840.0, 520.0                 # 84 × 52 mm artboard; the cut is found from the logo
CX, CY = W / 2, 232.0               # the logo's axis, and the centre line of its letters
BLEED = 20
SEED = 27
WORD = 'OVERFIT'
FACE, SIZE = 'pirata', 205.0
SCALES = (1.5, 1.24, 1.07, 1.0, 1.07, 1.24, 1.5)      # the letters swell toward both ends
GAP = 5.0                           # air between letters, before the balance is struck
BLACK = '#09090C'


def _row():
    """OVERFIT as seven shapes on a centre line, with the stem of the R standing on x = 0."""
    cap = -text_shape('I', 0, 0, SIZE, FACE, 400)[0 if False else slice(None)].bounds[1] if False else None
    gl = text_shape(WORD, 0, 0, SIZE, FACE, 400, each=True, step=0.4)
    capb = text_shape('E', 0, 0, SIZE, FACE, 400).bounds
    cap = -capb[1]
    shapes = []
    for (g, a, b), s in zip(gl, SCALES):
        x0, _, x1, _ = g.bounds
        g = affinity.translate(g, -(x0 + x1) / 2, cap / 2)            # the middle of its cap height on the origin
        shapes.append(affinity.scale(g, s, s, origin=(0, 0)))
    return shapes


def build():
    shapes = _row()
    x = 0.0
    placed = []
    for g in shapes:
        x0, _, x1, _ = g.bounds
        placed.append(affinity.translate(g, x - x0, 0))
        x += x1 - x0 + GAP
    L = unary_union(placed)
    x0, y0, x1, y1 = L.bounds
    L = affinity.translate(L, CX - (x0 + x1) / 2, CY)
    cut = box(0, 0, W, H).buffer(-30).buffer(30)
    art = [f'<path d="{fit_path(cut.buffer(BLEED), 0.3)}" fill="{BLACK}"/>',
           f'<path d="{fit_path(L, 0.2)}" fill="#DDD"/>']
    return dict(
        id='overfit', anchor='overfit', no='07', name='Overfit', w=W, h=H, bleed=BLEED, holo=True,
        art=''.join(art), defs='', cut=fit_path(cut, 0.3), cut_shape=cut,
        kind='Metal logo', alt='Sticker 07: the word OVERFIT as an extreme-metal band logo.',
    )
