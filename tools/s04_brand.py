"""04 · ON BRAND: the mascot on the mark, die cut.

The goat as a kid, after the reference drawing: one round ball of white wool with no neck, ears that hang out to the
sides, two brown horn stubs, a tuft of hair, dot eyes, a small mouth, pink cheeks and two brown hooves, all in one
thick dark brown line. The drawing is kept as path data in goat_lines.py. Nothing is written on the sticker. It shows
the logo by standing on it: a hoof on each shoulder of the X, over the notch, the way the pixel goat stands on the
mark on the merch pages.
"""
from shapely import affinity
from shapely.ops import unary_union

import goat_lines as G
from lib import C, LOGO_H, LOGO_W, logo, logo_shape, n, poly, smooth_path

EDGE = 26                        # the white border round the artwork
INK = '#1A0A05'                  # the drawing's own line: a brown that is nearly black
HORN, HOOF = '#8C6554', '#5F3F31'
BLUSH, BELLY = '#FEE2D5', '#FEF6EF'
K = 0.8                          # the goat here against its drawing: four fifths, so the sticker is 70 mm wide
MARK = 1.46                      # the mark against the goat: just wide enough for both hooves to stand on its X
STAND = 7.0                      # how far the hooves' outline comes down over the top edge of the mark
HOOVES = 289.5                   # midway between the two hooves, in the goat's own box
BLUE = C['blue']


def drawing(blush):
    """The goat in its own box, with nothing on it, and the gradient its cheeks need: (shape, svg, defs)."""
    solid = poly(G.SOLID, 1.0)
    # from the back: the wool, the brown of the horns and hooves, the cheeks and the belly, then the lines over all
    # of it. The white of the wool ends under the outline, so none of it shows past the line.
    goat = [f'<path d="{smooth_path(solid.buffer(-3), gap=5, sigma=1.2, tol=0.4)}" fill="#FFFFFF"/>',
            f'<path d="{G.HORNS}" fill="{HORN}"/>',
            f'<path d="{G.HOOVES}" fill="{HOOF}"/>']
    goat += [f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="url(#{blush})"/>' for cx, cy, rx, ry in G.BLUSH]
    goat.append(f'<path d="{G.BELLY}" fill="{BELLY}"/>')
    goat.append(f'<path d="{G.INK}" fill="{INK}" fill-rule="evenodd"/>')
    # the cheeks fade out into the white of the wool
    defs = (f'<radialGradient id="{blush}"><stop offset=".68" stop-color="{BLUSH}"/>'
            '<stop offset="1" stop-color="#FFFFFF"/></radialGradient>')
    return solid, ''.join(goat), defs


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
        id='brand', anchor='brand', no='04', name='On Brand', w=round(lw * K + 2 * EDGE), h=round((ly + lh) * K + 2 * EDGE),
        art=art, defs=defs, cut=smooth_path(cut, gap=6, sigma=1.0, tol=None), cut_shape=cut,
        kind='The lockup', alt='Sticker 04: a small round white goat with droopy ears, two brown horn stubs, pink cheeks and brown hooves, '
                               'standing on a large blue CXC logo with a hoof on each side of the notch in the X.',
    )
