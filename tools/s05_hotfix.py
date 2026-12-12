"""05 · HOTFIX: the goat, through a thermal camera.

Friday, 16:59, and something is going out to production. The camera sees what the status page
does not: a hot brow, hotter eyes, a cold nose. The picture is a temperature field cut into
bands, so it is a heat map and a contour drawing at once, and the horns have left the frame.
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from skimage import measure

from lib import fit_path, n, rrect, rrect_d, text, text_shape, text_w

W, H = 560.0, 720.0
CX = W / 2
FT = 186.0                  # the top edge of the camera's frame; the horns go past it
BAR = 644.0                 # the status bar under the picture
EY = 358.0                  # the goat's eye line
HS = 1.06                   # the size of the head
RAD = 36.0                  # the frame's corners
BLEED = 20
STEP = 2.0                  # the field is sampled every 0.2 mm
M = 30.0
SEED = 8
INK = '#05030A'             # outside the frame
WHITE = '#FFFFFF'

# an ironbow, coldest first: one colour per band
HEAT = ['#0E0728', '#1A0E45', '#2A1464', '#3F1380', '#5C1490', '#82179A', '#AB1C90', '#D32671',
        '#EE4444', '#F96D25', '#FC9B1C', '#FDC92E', '#FDEE78', '#FFFFEA']
LEVELS = [0.08 + 0.072 * i for i in range(13)]
T_COLD, T_HOT = 19.2, 41.8  # what the ends of the scale read, in °C

# the goat, as strokes with a varying radius: (x from the centre line, y from the eye line, radius)
SKULL = [(0, -34, 72), (0, 0, 90), (0, 46, 72), (0, 92, 55), (0, 132, 47.5), (0, 160, 47), (0, 172, 44)]
NECK = [(0, 150, 80), (0, 222, 90), (0, 262, 114), (0, 300, 160)]
BEARD = [(0, 208, 17), (0, 230, 15.5), (0, 250, 9.5), (0, 265, 3)]
EAR = [(76, -14, 13), (128, -22, 27), (176, -14, 22), (216, 3, 4)]
HORN = [(38, -50, 31), (45, -110, 29), (60, -176, 26), (88, -240, 22.5), (130, -290, 19), (180, -310, 16),
        (222, -290, 13.5), (236, -246, 11.5), (214, -206, 9.5), (176, -204, 8), (156, -234, 6.5),
        (170, -262, 5), (194, -258, 3.6)]
HEADS = (SKULL, NECK, BEARD, EAR)           # these grow with the head; the horns keep their sweep


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _spine(ctrl, side=1, gap=1.3):
    """Control points → samples along a smooth spine: positions, radii, and the distance run so far."""
    c = np.asarray(ctrl, float)
    if ctrl in HEADS:
        c = c * HS
    xy = np.column_stack([CX + side * c[:, 0], EY + c[:, 1]])
    t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    tt = np.linspace(0, t[-1], max(2, int(t[-1] / gap)))
    if len(c) == 2:
        return np.column_stack([np.interp(tt, t, xy[:, 0]), np.interp(tt, t, xy[:, 1])]), np.interp(tt, t, c[:, 2]), tt
    return CubicSpline(t, xy, bc_type='natural')(tt), PchipInterpolator(t, c[:, 2])(tt), tt


def _stroke(xs, ys, xy, r, pad=24.0, chunk=32):
    """For every cell: its distance from a stroke (negative inside) and the sample it is nearest to."""
    d = np.full((len(ys), len(xs)), 1e3)
    j = np.zeros(d.shape, int)
    ix = np.nonzero((xs >= xy[:, 0].min() - r.max() - pad) & (xs <= xy[:, 0].max() + r.max() + pad))[0]
    iy = np.nonzero((ys >= xy[:, 1].min() - r.max() - pad) & (ys <= xy[:, 1].max() + r.max() + pad))[0]
    sx, sy = np.meshgrid(xs[ix], ys[iy])
    best = np.full(sx.shape, 1e9)
    bj = np.zeros(sx.shape, int)
    for i in range(0, len(xy), chunk):
        dd = np.hypot(sx[None] - xy[i:i + chunk, 0, None, None], sy[None] - xy[i:i + chunk, 1, None, None]) - r[i:i + chunk, None, None]
        k = dd.argmin(0)
        m = np.take_along_axis(dd, k[None], 0)[0]
        up = m < best
        best[up], bj[up] = m[up], k[up] + i
    d[np.ix_(iy, ix)] = best
    j[np.ix_(iy, ix)] = bj
    return d, j


def _field():
    """The temperature everywhere, 0 (cold) to 1 (hot): once with the room in it, once the goat alone."""
    xs = np.arange(-M, W + M + STEP, STEP)
    ys = np.arange(-M, H + M + STEP, STEP)
    X, Y = np.meshgrid(xs, ys)
    dx, dy = (X - CX) / HS, (Y - EY) / HS           # the head's own coordinates
    goat = np.zeros(X.shape)            # the goat's own heat, already weighted by how much goat there is
    cover = np.zeros(X.shape)           # how much goat there is

    def spot(cx, cy, sx, sy, turn=0.0):
        a = math.radians(turn)
        u = (dx - cx) * math.cos(a) + (dy - cy) * math.sin(a)
        v = -(dx - cx) * math.sin(a) + (dy - cy) * math.cos(a)
        return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    def both(cx, cy, sx, sy, turn=0.0):
        return spot(cx, cy, sx, sy, turn) + spot(-cx, cy, sx, sy, -turn)

    def lay(d, temp, edge=3.0):
        m = _ease(0.5 - d / edge)
        goat[:] = goat * (1 - m) + temp * m
        cover[:] = 1 - (1 - cover) * (1 - m)

    def part(ctrl, side=1, pad=24.0):
        xy, r, s = _spine(ctrl, side)
        d, j = _stroke(xs, ys, xy, r, pad)
        return d, np.clip(-d / r[j], 0, 1), s[j], r[j]      # distance, depth (0 rim … 1 spine), run, radius

    skull = part(SKULL, pad=260.0)
    rng = np.random.default_rng(SEED)

    def noise(sigma):
        v = gaussian_filter(rng.standard_normal(X.shape), sigma, mode='reflect')
        return v / np.abs(v).max()

    # neck and shoulders: a long coat, so cooler than the face, and coolest right under the jaw
    d, u, s, _ = part(NECK)
    lay(d, 0.414 - 0.14 * _ease(np.maximum(skull[0], 0) / 125) + 0.02 * u)
    # the beard hangs behind the chin: hair, well away from the skin
    d, u, s, _ = part(BEARD)
    lay(d, 0.285 - 0.06 * u)
    # ears: thin skin, hot down the middle
    for side in (1, -1):
        d, u, s, _ = part(EAR, side)
        lay(d, 0.44 + 0.36 * u ** 1.3)
    # the skull
    d, u, s, _ = skull
    t = 0.47 + 0.24 * u ** 0.9
    t += 0.15 * spot(0, -36, 44, 34)                        # the brow
    t += 0.50 * both(60, 2, 26, 15, -6)                     # the eyes, hottest of all
    t -= 0.075 * spot(0, 128, 32, 58)                       # the long bridge cools on its way down
    t -= 0.36 * both(7.5, 180.5, 9.5, 6.5) + 0.34 * spot(0, 187, 8.5, 6.5)     # a cold, wet nose
    lay(d, t)
    # the horns: warm where they leave the skull, cold by the curl, ringed all the way
    for side in (1, -1):
        d, u, s, r = part(HORN, side)
        run = s / s.max()
        core = np.interp(run, [0, 0.2, 0.5, 0.78, 1], [0.60, 0.56, 0.46, 0.38, 0.27])
        ring = np.tanh(1.5 * np.cos(2 * np.pi * (s - 0.55 * r * (1 - u) ** 2) / 23.0)) / np.tanh(1.5)
        lay(d, core - 0.12 * (1 - u) ** 1.5 + 0.05 * ring * _ease(1.3 - run))

    # the room: cold, a little warmer close to the animal, never quite even
    slow = noise(30)
    glow = gaussian_filter(cover, 15, mode='nearest') ** 0.75
    room = 0.085 + 0.19 * glow + 0.03 * slow
    full = goat + (1 - cover) * room
    return xs, ys, gaussian_filter(full, 0.7), gaussian_filter(goat, 0.7)


def _above(xs, ys, f, level, least=14.0):
    """Everywhere the field is at or above a level, as a shape."""
    pad = np.pad(f, 1, constant_values=-1.0)
    rings = []
    for c in measure.find_contours(pad, level):
        if len(c) < 8:
            continue
        p = Polygon(np.column_stack([xs[0] + (c[:, 1] - 1) * STEP, ys[0] + (c[:, 0] - 1) * STEP]))
        if not p.is_valid:
            p = p.buffer(0)
        if p.area >= least:
            rings.append(p)
    rings.sort(key=lambda p: -p.area)
    out = None
    for p in rings:
        out = p if out is None else out.symmetric_difference(p)
    return out


def _solid(g, least=5.0):
    """Only the areas of a shape: what is left of it after a cut can include stray lines and specks."""
    parts = [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area >= least]
    return unary_union(parts) if parts else None


def _keyed(d, w=2.6, extra=''):
    """An overlay line: white, with a dark keyline so it holds on any band."""
    return (f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="{n(w + 2.8)}" stroke-linecap="round"{extra}/>'
            f'<path d="{d}" fill="none" stroke="{WHITE}" stroke-width="{n(w)}"{extra}/>')


def _osd(s, x, y, size=28, anchor='start', fill=WHITE):
    return text(s, x, y, size, 'vt323', 400, 0.02, anchor, fill=fill)


def build():
    xs, ys, full, goat = _field()
    frame = rrect(0, FT, W, H - FT, RAD)
    lobes = _above(xs, ys, goat, LEVELS[0]).intersection(box(-M, -M, W + M, FT))      # the horns above the frame
    cut = unary_union([frame, lobes.buffer(30)]).buffer(44).buffer(-44).buffer(-12).buffer(12)
    cut = cut.simplify(0.05)
    sheet = cut.buffer(BLEED)                                   # everything that gets ink
    scene = frame.union(box(-BLEED, FT + RAD, W + BLEED, H + BLEED)).intersection(sheet)
    scene = scene.difference(box(-M, BAR, W + M, H + M))
    outside = sheet.intersection(box(-M, -M, W + M, FT))         # the two lobes above it

    art = [f'<path d="{fit_path(sheet, 0.2)}" fill="{INK}"/>',
           f'<path d="{fit_path(scene, 0.2)}" fill="{HEAT[0]}"/>']
    for i, lv in enumerate(LEVELS):
        g = _above(xs, ys, full, lv)
        g = _solid(g.intersection(scene)) if g is not None else None
        if g is not None:
            art.append(f'<path d="{fit_path(g, 0.3)}" fill="{HEAT[i + 1]}" fill-rule="evenodd"/>')
    lap = outside.union(box(-M, FT - 1, W + M, FT + 1.2))        # the two halves of a horn overlap by a hair
    for i, lv in enumerate(LEVELS):                              # the horns again, where they are out of the frame
        g = _above(xs, ys, goat, lv)
        g = _solid(g.intersection(lap if i > 3 else outside)) if g is not None else None
        if g is not None:
            art.append(f'<path d="{fit_path(g, 0.3)}" fill="{HEAT[i + 1]}" fill-rule="evenodd"/>')

    # ── the goat's own marks: slot pupils, nostrils, the line of the mouth ────────────────
    hx = lambda v: CX + v * HS
    hy = lambda v: EY + v * HS
    for side in (1, -1):
        ex, ey = hx(side * 60), hy(2.5)
        art.append(f'<path d="{rrect_d(ex - 16.5, ey - 5.6, 33, 11.2, 5.6)}" fill="{HEAT[5]}"/>')
        art.append(f'<path d="{rrect_d(ex - 13.2, ey - 2.5, 26.4, 5, 2.5)}" fill="{HEAT[1]}"/>')
        nx, ny = hx(side * 8.6), hy(180.5)
        art.append(f'<ellipse cx="{n(nx)}" cy="{n(ny)}" rx="5.4" ry="2.8" fill="{INK}" transform="rotate({side * 34} {n(nx)} {n(ny)})"/>')
    my = hy(200)
    art.append(f'<path d="M{n(CX)} {n(hy(193.5))}V{n(my)}M{n(hx(-20))} {n(my - 3.5)}Q{n(hx(-9.5))} {n(my + 3.6)} {n(CX)} {n(my)}Q{n(hx(9.5))} {n(my + 3.6)} {n(hx(20))} {n(my - 3.5)}" '
               f'fill="none" stroke="{HEAT[11]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

    # ── the camera's overlay ──────────────────────────────────────────────────────────────
    sx, sy, r, arm = CX, hy(-40), 9.5, 11.0
    cross = (f'M{n(sx - r - arm)} {n(sy)}H{n(sx - r)}M{n(sx + r)} {n(sy)}H{n(sx + r + arm)}M{n(sx)} {n(sy - r - arm)}V{n(sy - r)}M{n(sx)} {n(sy + r)}V{n(sy + r + arm)}'
             f'M{n(sx - r)} {n(sy)}a{n(r)} {n(r)} 0 1 0 {n(2 * r)} 0a{n(r)} {n(r)} 0 1 0 {n(-2 * r)} 0')
    art.append(_keyed(cross))
    # what the spot reads: the band it sits in, on the scale at the side
    spot = float(full[int(round((sy - ys[0]) / STEP)), int(round((sx - xs[0]) / STEP))])
    band = sum(spot >= lv for lv in LEVELS)
    reading = T_COLD + (T_HOT - T_COLD) * (band + 0.5) / len(HEAT)
    art.append(_osd(f'SPOT {reading:.1f}°C', 27, FT + 44))
    art.append(_osd('FRI 16:59', W - 27, FT + 44, anchor='end'))
    art.append(f'<circle cx="34" cy="{n(BAR - 19 - 7.8)}" r="6.5" fill="{HEAT[8]}"/>' + _osd('PROD', 48, BAR - 19))
    # the palette, hot at the top
    by, bw, cell = 444.4, 14.0, 11.0
    lx0, _, lx1, _ = text_shape(f'{T_HOT:.1f}', W - 27, 0, 28, 'vt323', 400, 0.02, 'end').bounds
    bx = (lx0 + lx1) / 2 - bw / 2                                # under the middle of its own figures
    for i, c in enumerate(reversed(HEAT)):                       # each cell tucks under the next, and under the rule
        up = 0.6 if i == 0 else 0.0
        art.append(f'<rect x="{n(bx - 0.6)}" y="{n(by + i * cell - up)}" width="{n(bw + 1.2)}" height="{n(cell + 0.6 + up)}" fill="{c}"/>')
    bh = cell * len(HEAT)
    art.append(f'<rect x="{n(bx - 1.3)}" y="{n(by - 1.3)}" width="{n(bw + 2.6)}" height="{n(bh + 2.6)}" fill="none" stroke="{WHITE}" stroke-width="2.6"/>')
    ty = by + bh * (T_HOT - reading) / (T_HOT - T_COLD)
    art.append(f'<path d="M{n(bx - 5)} {n(ty)}l-10 -6.5v13z" fill="{WHITE}"/>')
    art.append(_osd(f'{T_HOT:.1f}', W - 27, by - 11, anchor='end'))
    art.append(_osd(f'{T_COLD:.1f}', W - 27, BAR - 19, anchor='end'))            # on PROD's line

    # ── the status bar: the word, banded like everything else ─────────────────────────────
    size = 60.0
    base = BAR + (H - BAR) / 2 + 0.644 * size / 2 - 2.6
    word = text_shape('HOTFIX', 31, base, size, 'kanit', 900, 0.01)
    x0, y0, x1, y1 = word.bounds
    tones = [HEAT[9], HEAT[10], HEAT[11], HEAT[12], HEAT[13]]
    art.append(f'<path d="{fit_path(word, 0.2)}" fill="{tones[0]}"/>')
    for k in range(1, len(tones)):
        yk = y1 - (y1 - y0) * k / len(tones)
        px = np.linspace(x0 - 10, x1 + 10, 80)
        wave = yk + 2.4 * np.sin(px / 21.0 + k * 1.7) + 1.2 * np.sin(px / 8.3 + k)
        slab = Polygon([(x0 - 10, y0 - 10), *zip(px, wave), (x1 + 10, y0 - 10)])
        art.append(f'<path d="{fit_path(_solid(word.intersection(slab), 1.0), 0.2)}" fill="{tones[k]}"/>')
    mid = base - 0.644 * size / 2                                        # the small things sit on the word's middle
    art.append(_osd('CXC W27', W - 27, mid + 0.56 * 30 / 2, 30, 'end'))
    tx = W - 27 - text_w('CXC W27', 30, 'vt323', 400, 0.02) - 50          # a battery on its last bar
    art.append(f'<rect x="{n(tx)}" y="{n(mid - 8)}" width="30" height="16" fill="none" stroke="{WHITE}" stroke-width="2.6"/>'
               f'<rect x="{n(tx + 31.3)}" y="{n(mid - 4)}" width="3.4" height="8" fill="{WHITE}"/>'
               f'<rect x="{n(tx + 3.6)}" y="{n(mid - 4.4)}" width="5.6" height="8.8" fill="{HEAT[8]}"/>')

    return dict(
        id='hotfix', anchor='hotfix', no='05', name='Hotfix', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs='', cut=fit_path(cut, 0.15), cut_shape=cut,
        kind='Thermal goat', alt='Sticker 05: a goat seen head-on by a thermal camera, banded from cold violet to white-hot eyes, its ringed, curled horns breaking out of the top of the frame; the readout says Friday 16:59, PROD, HOTFIX.',
    )
