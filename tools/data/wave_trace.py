"""Trace the great wave out of a scan of Hokusai's print, into great_wave.json beside this file.

    python tools/data/wave_trace.py PRINT     PRINT is a scan of Under the Wave off Kanagawa (Kanagawa oki nami ura,
                                              about 1831), 2000 × 1344, the whole sheet with its border trimmed

The print is in the public domain. Only the big wave is kept: its white back, the claws of foam, the pale blue of
the foam's shading, the two blues of its bands and every line of its drawing. The boat it carries is painted out as
foam, and the sea in front of it is left behind (07 stands its planet there). The specks of spray falling past its
lip, over the far sea, come too.

The sky and the paper of the wave are the same cream, so the wave is found as what the sky cannot reach: a flood
fill from the sky, stopped by the drawn lines, closed where the lines leave a gap. Inside, each pixel goes to the
white of the paper, the pale blue, the bright blue or the deep blue, and each is traced as rings (x, y in the
print's pixels), to be filled even-odd one over the other in that order.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import measure

W, H = 2000, 1344
SKY_SEEDS = [(1500, 150), (1300, 500), (1050, 860), (300, 60), (1200, 650), (950, 600), (100, 300)]
# where the outline over the top of the wave meets the foam it leaves a gap the sky would run through
CLOSE = [[(760, 118), (800, 128), (818, 140), (828, 149), (845, 151), (880, 161), (910, 180), (940, 199),
          (962, 208), (978, 222), (987, 240)]]
ROI = [(0, 60), (1300, 60), (1300, 700), (1000, 1000), (0, 1000)]          # the big wave, down past its trough
BOAT = [(40, 625), (100, 640), (160, 735), (175, 780), (480, 985), (480, 1010), (150, 1010), (40, 700)]
SPRAY = [(860, 420), (1290, 420), (1290, 960), (1000, 960), (860, 760)]    # where the spray falls clear of the wave


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def poly_mask(pts):
    m = Image.new('L', (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.asarray(m) > 0


def rings(mask, sigma=1.0, tol=0.7, min_area=8.0, level=0.5):
    """A mask → closed rings, smoothed to the pixel and thinned to tol; a lower level draws them a little fuller."""
    f = ndi.gaussian_filter(np.pad(mask, 3).astype(float), sigma)
    out = []
    for c in measure.find_contours(f, level):
        c = measure.approximate_polygon(c, tol)
        if len(c) < 4:
            continue
        y, x = c[:, 0] - 3, c[:, 1] - 3
        if abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2 < min_area:
            continue
        out.append([v for p in zip(x, y) for v in (round(float(p[0]), 1), round(float(p[1]), 1))])
    return out


def main(path):
    im = np.asarray(Image.open(path).convert('RGB').resize((W, H), Image.LANCZOS)).astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    # the blues, the grey-blue of the drawn lines, and wherever a line is darker than the paper round it
    ink = ((b - r > 18) & (lum < 175)) | ((np.maximum(g - r, b - r) > 8) & (lum < 160))
    ink |= lum < ndi.gaussian_filter(lum, 8) - 42
    pale = ((g + b) / 2 - r > 6) & (lum > 140) & ~ink
    # the wave: what a flood from the sky cannot reach
    R = 5
    wall = np.pad(ink | pale, R + 2)
    wall = ndi.binary_closing(wall, structure=disk(R))[R + 2:-R - 2, R + 2:-R - 2]
    cl = Image.new('L', (W, H), 0)
    for pl in CLOSE:
        ImageDraw.Draw(cl).line(pl, fill=255, width=7)
    wall |= np.asarray(cl) > 0
    roi = poly_mask(ROI)
    lab, _ = ndi.label(~wall | ~roi)
    sky = np.isin(lab, [lab[y, x] for x, y in SKY_SEEDS])
    sky = (ndi.binary_dilation(sky, iterations=R // 2) & ~(ink | pale)) | ~roi
    lab, n = ndi.label(~sky)
    size = ndi.sum(~sky, lab, range(1, n + 1))
    wave = np.isin(lab, 1 + np.flatnonzero(size > 40000))
    # inside it: the bright blue is far bluer than the deep blue and the lines, which share one ink here
    mid = ndi.binary_opening((b - r > 72) & (lum > 66) & (lum < 150), structure=disk(2)) & wave
    # the pale blue the printer wiped into the foam: the clear patches, and the fainter wash round them where it is
    # broad enough not to be the soft edge of a line
    wash = ((g + b) / 2 - r > 3.5) & (lum > 140) & ~ink
    pale = (ndi.binary_opening(pale, structure=disk(1)) | ndi.binary_opening(wash, structure=disk(3))) & wave
    navy = ink & wave & ~mid
    boat = poly_mask(BOAT)
    pale &= ~boat
    mid &= ~boat
    navy &= ~boat
    # the spray: small bright specks against the sky below the lip
    L = ndi.gaussian_filter(lum, 1.0)
    bg = ndi.median_filter(lum, size=15)
    spk = (L - bg > 9) & poly_mask(SPRAY) & ~wave
    lab, n = ndi.label(spk)
    spray = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        a = int((lab[sl] == i + 1).sum())
        if 3 <= a <= 120:
            cy, cx = ndi.center_of_mass(lab[sl] == i + 1)
            spray.append([round(sl[1].start + cx, 1), round(sl[0].start + cy, 1), round(float(np.sqrt(a / np.pi)), 2)])
    out = dict(
        source='Katsushika Hokusai, Under the Wave off Kanagawa, about 1831 (public domain)',
        size=[W, H],
        body=rings(ndi.binary_fill_holes(wave), 1.2, 1.0, 200.0),
        white=rings(wave),
        pale=rings(pale),
        mid=rings(mid),
        navy=rings(navy, level=0.42),           # the scan softens the lines: give them back their weight
        spray=spray,
    )
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'great_wave.json')
    with open(dst, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    print(dst, os.path.getsize(dst) // 1024, 'KB', {k: len(v) for k, v in out.items() if isinstance(v, list)})


if __name__ == '__main__':
    main(sys.argv[1])
