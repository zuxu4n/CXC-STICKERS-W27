"""05 · FOIL HEADER: the demo badge again, with MLH on bare foil.

The badge of 02, with a header across its top corner: bare holographic film, out to the cut, ending in an arc that
the lettering follows. MLH stands on it in navy, and I DEMOED arches under it in white, on the map. The mountain,
the trail, the goat on the summit and the logo are where they are on 02.
"""
from shapely.geometry import Polygon

from s02_demoed import BLEED, H, W, draw, hex_d, hexagon

MLH_H = 26.272                         # how tall MLH is on the header: a little taller than on the map


def build():
    art, defs = draw('foil', MLH_H, header=True)
    return dict(
        id='foil', anchor='foil', no='05', name='Foil Header', w=W, h=H, bleed=BLEED, holo=True,
        art=art, defs=defs, cut=hex_d(), cut_shape=Polygon(hexagon()),
        kind='The headed badge', alt='Sticker 05: the blue hexagon contour map of sticker 02, with a header of bare holographic foil across its '
                                     'top corner. The letters MLH stand on the header in navy, and I DEMOED arches under it in white. The '
                                     'dotted trail, the pixel goat on the snowy summit and the CXC logo are the same.',
    )
