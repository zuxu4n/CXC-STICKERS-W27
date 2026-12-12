"""04 · 0.51: the detector, on clear vinyl.

The oldest joke in software, scored by a model: feature 0.51, bug 0.49. The middle of the
sticker is empty and the vinyl is clear, so whatever it is stuck over is what got detected.
"""
from lib import C, MONO_ADV, logo, n, rrect, rrect_d, text, text_w

W, H = 760, 560                 # 76 × 56 mm
X0, Y0, X1, Y1 = 34, 96, 726, 484
BLUE, WHITE = C['blue'], '#FFFFFF'


def build():
    art = []
    bw, bh = X1 - X0, Y1 - Y0
    # the box: a tint, a dashed edge, four locked corners
    L, T = 60, 9
    art.append(f'<rect x="{X0}" y="{Y0}" width="{bw}" height="{bh}" fill="{BLUE}" fill-opacity=".07"/>')
    g = L + 10
    dashes = (f'M{X0 + g} {Y0}H{X1 - g}M{X0 + g} {Y1}H{X1 - g}M{X0} {Y0 + g}V{Y1 - g}M{X1} {Y0 + g}V{Y1 - g}')
    art.append(f'<path d="{dashes}" fill="none" stroke="{BLUE}" stroke-width="2.6" stroke-dasharray="9 7"/>')
    corners = (f'M{X0} {Y0 + L}V{Y0}H{X0 + L}M{X1 - L} {Y0}H{X1}V{Y0 + L}'
               f'M{X1} {Y1 - L}V{Y1}H{X1 - L}M{X0 + L} {Y1}H{X0}V{Y1 - L}')
    art.append(f'<path d="{corners}" fill="none" stroke="{BLUE}" stroke-width="{T}" stroke-linejoin="miter"/>')
    # the aim point
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    art.append(f'<path d="M{cx - 13} {cy}H{cx + 13}M{cx} {cy - 13}V{cy + 13}" stroke="{BLUE}" stroke-width="2.6" fill="none"/>')

    # the labels: the winner filled, the runner-up outlined
    fs, lh, pad = 28, 52, 15
    ly = Y0 - T / 2 - lh
    base = ly + lh / 2 + fs * 0.668 / 2
    x = X0 - T / 2
    w1a = text_w('feature ', fs, 'mono', 700)
    w1 = w1a + text_w('0.51', fs, 'mono', 500) + 2 * pad
    art.append(f'<rect x="{n(x)}" y="{n(ly)}" width="{n(w1)}" height="{lh}" fill="{BLUE}"/>')
    art.append(text('feature', x + pad, base, fs, 'mono', 700, fill=WHITE))
    art.append(text('0.51', x + pad + w1a, base, fs, 'mono', 500, fill='#C9DAFF'))
    x2 = x + w1 + 7
    w2a = text_w('bug ', fs, 'mono', 700)
    w2 = w2a + text_w('0.49', fs, 'mono', 500) + 2 * pad
    art.append(f'<rect x="{n(x2 + 1.3)}" y="{n(ly + 1.3)}" width="{n(w2 - 2.6)}" height="{n(lh - 2.6)}" fill="{WHITE}" stroke="{BLUE}" stroke-width="2.6" stroke-dasharray="6 4"/>')
    art.append(text('bug', x2 + pad, base, fs, 'mono', 700, fill=C['mid']))
    art.append(text('0.49', x2 + pad + w2a, base, fs, 'mono', 500, fill=C['mid']))

    # the run, under the box
    fy = Y1 + T / 2 + 36
    art.append(text('CXC-DET-W27 · THRESH 0.50 · 1 OBJECT', X0 - T / 2, fy, 17.5, 'mono', 600, 0.06, fill=BLUE))
    lw = 96
    art.append(logo(X1 + T / 2 - lw, fy - lw * 163 / 559 + 1, lw, BLUE))

    cut = rrect(0, 0, W, H, 34)
    return dict(
        id='detect', anchor='detect', no='04', name='0.51', w=W, h=H, backing='clear', aim=(cx, cy),
        art=''.join(art), defs='', cut=rrect_d(0, 0, W, H, 34), cut_shape=cut,
        kind='The detector', alt='Sticker 04: an empty object-detection box on clear vinyl, labelled feature 0.51 and bug 0.49.',
        idea='The oldest joke in software, scored by a model: <b>feature 0.51, bug 0.49</b>. The vinyl is clear and the box is empty, so whatever you stick it over is what got detected.',
        spec=[('Cut', 'Kiss cut, 3.4 mm corners'), ('Stock', 'Clear vinyl'), ('Finish', 'Gloss'), ('Inks', 'CMYK over white ink')],
        look=['Threshold 0.50. It only just made it.',
              'White ink under the lines and labels, so they hold on a dark lid. The tint inside the box prints without it and stays see-through.',
              'Works on laptops, water bottles, monitors and teammates.',
              'Try it: drag it over the other stickers at the top of this page.'],
        inks=[(BLUE, 'CXC blue'), ('#C9DAFF', 'Score'), (WHITE, 'White ink'), (C['mid'], 'Runner-up'), ('clear', 'Clear')],
    )
