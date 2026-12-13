"""01 · TAGGED: the mascot, die cut.

The goat as a kid, after the reference drawing: one round ball of white wool with no neck, ears that
hang out to the sides, two brown horn stubs, a tuft of hair, dot eyes, a small mouth, pink cheeks and
two brown hooves, all in one thick dark brown line. The drawing is kept as path data in goat_lines.py.
Goats wear ear tags, and this one's carries the logo and nothing else: there is no lettering on the sticker.
"""
from shapely import affinity
from shapely.ops import unary_union

import goat_lines as G
from lib import C, LOGO_H, LOGO_W, logo, n, poly, smooth_path

EDGE = 26                        # the white border round the artwork
W, H = 698, 585                  # 70 × 58 mm artboard
INK = '#1A0A05'                  # the drawing's own line: a brown that is nearly black
HORN, HOOF = '#8C6554', '#5F3F31'
BLUSH, BELLY = '#FEE2D5', '#FEF6EF'
BLUE = C['blue']

# the ear tag, drawn about its pin: a neck, shoulders and a rounded plate, just deep enough for the logo
TAG_D = 'M-20,0A20,20 0 0 1 20,0V26C20,46 88,40 88,70V132A18,18 0 0 1 70,150H-70A18,18 0 0 1 -88,132V70C-88,40 -20,46 -20,26Z'
TAG_LOGO = (128, 103)            # the logo on it: how wide, and how far below the pin its middle lies
TAG_AT = (555, 187)              # where it is pinned, in the goat's own box: the low end of the right ear
TAG_TURN, TAG_K = -20, 0.66      # it swings out, clear of the body, at two thirds of the size it is drawn at
TAG_LINE = 12.5                  # its outline: lighter than the goat's own line, as the tag is small


def tag(x, y):
    """The ear tag, pinned at (x, y). Returns (shape, svg)."""
    k = TAG_K
    lw, ly = TAG_LOGO
    g = affinity.translate(affinity.rotate(affinity.scale(poly(TAG_D, 1.2), k, k, origin=(0, 0)), TAG_TURN, origin=(0, 0)), x, y)
    o = [f'<g transform="translate({n(x)} {n(y)}) rotate({TAG_TURN}) scale({k})">',
         f'<path d="{TAG_D}" fill="{BLUE}" stroke="{INK}" stroke-width="{n(TAG_LINE / k)}" stroke-linejoin="round"/>',
         logo(-lw / 2, ly - lw * LOGO_H / LOGO_W / 2, lw, '#FFFFFF'),
         f'<circle r="{n(6.6 / k)}" fill="#FFFFFF" stroke="{INK}" stroke-width="{n(7.6 / k)}"/>',     # the pin
         '</g>']
    return g.buffer(TAG_LINE / 2), ''.join(o)


def drawing(blush='goat-blush'):
    """The goat in its own box, with nothing on it, and the gradient its cheeks need: (shape, svg, defs).
    Any sticker that carries the goat draws it with this, under a gradient name of its own."""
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
    solid, goat, defs = drawing()

    # the tag goes on last: it is pinned through the end of the ear and hangs clear of the body, so the drawing stays whole
    tg, tsvg = tag(EDGE + TAG_AT[0], EDGE + TAG_AT[1])
    art = f'<g transform="translate({EDGE} {EDGE})">{goat}</g>' + tsvg

    cut = unary_union([affinity.translate(solid, EDGE, EDGE), tg]).buffer(EDGE, quad_segs=24).buffer(34, quad_segs=24).buffer(-34, quad_segs=24)
    return dict(
        id='goat', anchor='tagged', no='01', name='Tagged', w=W, h=H,
        art=art, defs=defs, cut=smooth_path(cut, gap=9, sigma=1.8, tol=None), cut_shape=cut,
        kind='The mascot', alt='Sticker 01: a small round white goat with droopy ears, two brown horn stubs, pink cheeks and brown hooves, '
                               'wearing a blue ear tag with the CXC logo on it.',
    )
