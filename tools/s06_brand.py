"""06 · ON BRAND: the mascot on the mark, die cut.

The goat from 01 again, exactly as it is drawn there, with no ear tag and nothing written on it. It shows the
logo by standing on it: a hoof on each shoulder of the X, over the notch, the way the pixel goat stands on the
mark on the merch pages.
"""
from shapely import affinity
from shapely.ops import unary_union

from lib import C, LOGO_H, LOGO_W, logo, logo_shape, n, smooth_path
from s01_goat import EDGE, drawing

K = 0.8                          # the goat here against the goat on 01: smaller, so the sticker is no wider than 01
MARK = 1.46                      # the mark against the goat: just wide enough for both hooves to stand on its X
STAND = 7.0                      # how far the hooves' outline comes down over the top edge of the mark
HOOVES = 289.5                   # midway between the two hooves, in the goat's own box
BLUE = C['blue']


def build():
    solid, goat, defs = drawing('brand-blush')
    foot = solid.bounds[3]
    # in the goat's own units: the mark lies along the bottom, and the goat is moved over the middle of its X
    lw, lh = LOGO_W * MARK, LOGO_H * MARK
    ly = foot - STAND
    gx = (193.0 + 173.0 / 2) * MARK - HOOVES
    art = (f'<g transform="translate({EDGE} {EDGE}) scale({K})">{logo(0, ly, lw, BLUE)}'
           f'<g transform="translate({n(gx)} 0)">{goat}</g></g>')

    # the cut runs round the mark as one block: followed letter by letter, it would dip at each gap between them
    both = unary_union([affinity.translate(solid, gx, 0), logo_shape(0, ly, lw).convex_hull])
    both = affinity.translate(affinity.scale(both, K, K, origin=(0, 0)), EDGE, EDGE)
    cut = both.buffer(EDGE, quad_segs=24).buffer(34, quad_segs=24).buffer(-34, quad_segs=24)
    return dict(
        id='brand', anchor='brand', no='06', name='On Brand', w=round(lw * K + 2 * EDGE), h=round((ly + lh) * K + 2 * EDGE),
        art=art, defs=defs, cut=smooth_path(cut, gap=6, sigma=1.0, tol=None), cut_shape=cut,
        kind='The lockup', alt='Sticker 06: the small round white goat from sticker 01, with no ear tag, standing on a large blue CXC logo '
                               'with a hoof on each side of the notch in the X.',
        # on a page without sticker 01, such as the merch page
        alt_alone='Sticker 06: a small round white goat with droopy ears, two brown horn stubs, pink cheeks and brown hooves, '
                  'standing on a large blue CXC logo with a hoof on each side of the notch in the X.',
    )
