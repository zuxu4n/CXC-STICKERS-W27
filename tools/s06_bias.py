"""06 · HIGH BIAS: the mixtape.

A compact cassette, cut to the cassette. The tape type is the joke: HIGH BIAS, and in the small
print LOW VARIANCE, plus the noise no model gets rid of. The shell is see-through acid lime, so
the works show: the packs on their hubs, the rollers, the tape running along the front.
"""
import math

from shapely.geometry import LineString, Polygon, box

from lib import fit_path, logo, n, rrect, rrect_d, text, text_shape, text_w

W, H = 740, 470                     # 74 × 47 mm: a real cassette (100.4 × 63.8 mm) at about three quarters
BLEED = 20
R = 20                              # the corners of the shell
RIM = 12                            # its wall, seen through the face
CX = W / 2
HY = 217                            # the hubs sit a little above the middle
HL, HR = 213.4, 526.6               # 42.5 mm apart on the real thing
HOLE, CORE = 37.5, 81               # the drive hole, and the hub the tape winds on
PACK_L, PACK_R = 160, 93            # side A has only just started: most of the tape is on the left
ROLL = 17                           # the guide rollers in the front corners
ROLL_L, ROLL_R = (75, 435), (665, 435)

# the shell, light to dark, and what shows through it
L0, L1, L2, L3, L4, L5, L6 = '#F3FFB4', '#DEFF66', '#C5F32B', '#A9DA1A', '#83B30D', '#587D06', '#33480A'
INK = '#11130C'
TAPE, SHEEN, GROOVE = '#2C3F07', '#375008', '#22310A'      # wound tape, behind lime plastic
PAPER, WHITE, PEN, RED = '#F3F0E2', '#F7F6EC', '#17171A', '#F0325A'


def circ(cx, cy, r, fill, extra=''):
    return f'<circle cx="{n(cx, 2)}" cy="{n(cy, 2)}" r="{n(r, 2)}" fill="{fill}"{extra}/>'


def ring_d(cx, cy, r):
    return f'M{n(cx - r, 2)} {n(cy, 2)}a{n(r, 2)} {n(r, 2)} 0 1 0 {n(2 * r, 2)} 0a{n(r, 2)} {n(r, 2)} 0 1 0 {n(-2 * r, 2)} 0z'


def sector_d(cx, cy, r0, r1, a0, a1):
    """A piece of a ring between two angles, in degrees clockwise from east."""
    def at(r, a):
        return f'{n(cx + r * math.cos(math.radians(a)), 2)} {n(cy + r * math.sin(math.radians(a)), 2)}'
    return f'M{at(r1, a0)}A{r1} {r1} 0 0 1 {at(r1, a1)}L{at(r0, a1)}A{r0} {r0} 0 0 0 {at(r0, a0)}Z'


def tangent(c1, r1, c2, r2, side):
    """Where a taut tape touches two round things, passing them on one side (-1 their left, 1 their right)."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    d = math.hypot(dx, dy)
    ux, uy = dx / d, dy / d
    k = (r1 - r2) / d
    q = math.sqrt(1 - k * k)
    nx, ny = max(((-k * ux - s * q * uy, -k * uy + s * q * ux) for s in (1, -1)), key=lambda v: -v[0] * side)
    return (c1[0] - r1 * nx, c1[1] - r1 * ny), (c2[0] - r2 * nx, c2[1] - r2 * ny)


def screw(x, y, turn):
    """A cross-head screw in its post: the post shows through the shell, the head sits on it."""
    o = [circ(x, y, 17.5, L4), circ(x, y, 12.5, '#D9DCCD'),
         f'<path d="{sector_d(x, y, 0, 12.5, 20, 160)}" fill="#B3B8A6"/>', circ(x, y, 9.2, '#CDD1C0')]
    for a in (turn, turn + 90):
        o.append(f'<rect x="{n(x - 8.2)}" y="{n(y - 1.9)}" width="16.4" height="3.8" rx="1.2" fill="#454A3D" transform="rotate({a} {n(x)} {n(y)})"/>')
    return ''.join(o)


def hub(cx, turn):
    """A hub in the window: the ring the tape winds on, its moulded slots, the drive hole and its six teeth."""
    o = [circ(cx, HY, CORE, L1), circ(cx, HY, CORE - 9, L0),
         f'<path d="{ring_d(cx, HY, HOLE + 9)}" fill="none" stroke="{L3}" stroke-width="2.5"/>',
         circ(cx, HY, HOLE, INK)]
    for i in range(3):
        a = turn + 30 + i * 120
        o.append(f'<path d="{sector_d(cx, HY, 55, 63, a - 13, a + 13)}" fill="{L3}"/>')
    for i in range(6):
        o.append(f'<rect x="{n(cx + HOLE - 11.5)}" y="{n(HY - 5)}" width="14" height="10" rx="2" fill="{L0}" transform="rotate({turn + i * 60} {n(cx)} {HY})"/>')
    return ''.join(o)


def pack(cx, r):
    """Tape wound on a hub: dark, with the sheen and the faint rings a wound pack has."""
    o = [f'<path d="{ring_d(cx, HY, r)}{ring_d(cx, HY, CORE)}" fill="{TAPE}" fill-rule="evenodd"/>']
    if r - CORE > 30:
        shine = ''.join(sector_d(cx, HY, CORE, r, a, b) for a, b in ((-20, -6), (160, 174), (62, 72), (242, 252)))
        o.append(f'<path d="{shine}" fill="{SHEEN}"/>')
        for rr in range(CORE + 20, int(r) - 8, 20):
            o.append(f'<path d="{ring_d(cx, HY, rr)}" fill="none" stroke="{GROOVE}" stroke-width="2.5"/>')
    return ''.join(o)


def works():
    """What the shell lets you see: the full pack, the tape's way round the front, the pressure pad."""
    o = []
    for hx in (HL, HR):                                        # the walls a full pack would run up to
        o.append(f'<path d="{sector_d(hx, HY, 173, 176, 25, 155)}" fill="{L4}"/>')
    o.append(pack(HL, PACK_L))                                 # it shows below the label
    a1, a2 = tangent((HL, HY), PACK_L, ROLL_L, ROLL, -1)
    b1, b2 = tangent((HR, HY), PACK_R, ROLL_R, ROLL, 1)
    for x, y in (ROLL_L, ROLL_R):
        o.append(circ(x, y, ROLL - 1.5, L1, f' stroke="{L4}" stroke-width="3"'))
        o.append(circ(x, y, 5, L5))
    run = (f'M{n(a1[0])} {n(a1[1])}L{n(a2[0])} {n(a2[1])}A{ROLL} {ROLL} 0 0 0 {ROLL_L[0]} {ROLL_L[1] + ROLL}H{ROLL_R[0]}'
           f'A{ROLL} {ROLL} 0 0 0 {n(b2[0])} {n(b2[1])}L{n(b1[0])} {n(b1[1])}')
    o.append(f'<path d="{run}" fill="none" stroke="{TAPE}" stroke-width="3.4" stroke-linejoin="round"/>')
    # the pressure pad: a shield, a spring, a felt, and a guide pin either side
    o.append(f'<rect x="{CX - 46}" y="400" width="92" height="30" rx="4" fill="#768C1F"/>')
    o.append(f'<path d="M{CX - 40} 406.5H{CX + 40}" stroke="#B4C56A" stroke-width="3" stroke-linecap="round"/>')
    o.append(f'<path d="M{CX - 104} 428L{CX - 28} 441H{CX + 28}L{CX + 104} 428" fill="none" stroke="#927A0E" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>')
    o.append(f'<rect x="{CX - 16}" y="440" width="32" height="11" rx="2" fill="#FCF7D6"/>')
    for gx in (CX - 66, CX + 66):
        o.append(circ(gx, 444.5, 6.5, L1, f' stroke="{L4}" stroke-width="2.5"'))
    return ''.join(o)


def build():
    art, defs = [], []
    shell = rrect(0, 0, W, H, R)
    out = shell.buffer(BLEED)                                  # everything is drawn inside this
    defs.append(f'<clipPath id="bias-bleed"><path d="{rrect_d(-BLEED, -BLEED, W + 2 * BLEED, H + 2 * BLEED, R + BLEED)}"/></clipPath>')
    defs.append(f'<linearGradient id="bias-body" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#D2FA44"/>'
                f'<stop offset=".55" stop-color="{L2}"/><stop offset="1" stop-color="#B4E61F"/></linearGradient>')
    art.append('<g clip-path="url(#bias-bleed)">')
    art.append(f'<rect x="{-BLEED}" y="{-BLEED}" width="{W + 2 * BLEED}" height="{H + 2 * BLEED}" fill="url(#bias-body)"/>')
    art.append(works())

    # ── the raised block at the front, with the holes the deck reaches through ────────────
    TY, TT, TB = 348, 225, 265                                 # its top edge, and half its width at the top and at the cut
    lean = (TB - TT) / (H - TY)
    block = Polygon([(CX - TT, TY), (CX + TT, TY), (CX + TB + lean * BLEED, H + BLEED), (CX - TB - lean * BLEED, H + BLEED)])
    block = block.buffer(-9).buffer(9, quad_segs=12)
    defs.append(f'<linearGradient id="bias-block" gradientUnits="userSpaceOnUse" x1="0" y1="{TY}" x2="0" y2="{H}">'
                f'<stop offset="0" stop-color="{L3}" stop-opacity=".34"/><stop offset="1" stop-color="{L3}" stop-opacity=".7"/></linearGradient>')
    art.append(f'<path d="{fit_path(block, 0.2)}" fill="url(#bias-block)"/>')
    art.append(f'<path d="M{n(CX - TT - lean * 100 + 2)} {TY + 100}L{CX - TT + 3} {TY + 7}Q{CX - TT + 5} {TY + 2.5} {CX - TT + 10} {TY + 2.5}H{CX + TT - 10}" '
               f'fill="none" stroke="{L0}" stroke-width="3" stroke-linecap="round"/>')              # light catches its top and left
    art.append(f'<path d="M{CX + TT - 4} {TY + 8}L{n(CX + TT + lean * 110 - 2)} {TY + 118}" fill="none" stroke="{L4}" stroke-width="3" stroke-linecap="round"/>')
    for dx, y, r in ((-210, 424, 24), (210, 424, 24), (-126, 401, 15.5), (126, 401, 15.5)):          # capstans, then guides
        art.append(circ(CX + dx, y, r + 3.5, L4))
        art.append(circ(CX + dx, y, r, INK))
        art.append(f'<path d="{sector_d(CX + dx, y, r - 4.5, r, 10, 100)}" fill="{L5}"/>')

    # ── the label: black paper with its top corners cut off, and the window through it ────
    LX0, LX1, LY0, LY1, CUT = 48, 692, 26, 340, 50
    label = Polygon([(LX0 + CUT, LY0), (LX1 - CUT, LY0), (LX1, LY0 + CUT), (LX1, LY1), (LX0, LY1), (LX0, LY0 + CUT)]).buffer(-6).buffer(6)
    window = LineString([(HL, HY), (HR, HY)]).buffer(60, quad_segs=32)
    art.append(f'<path d="{fit_path(label.buffer(6.5, join_style="mitre").exterior, 0.15)}" fill="none" stroke="{L3}" stroke-width="2.5"/>')    # its recess
    art.append(f'<path d="{fit_path(label.difference(window), 0.15)}" fill="{INK}"/>')
    # stripes that run into the window from both sides
    y = 178
    for th in (20, 13.5, 8.5, 5, 3):
        bar = box(LX0, y, LX1, y + th).intersection(label).difference(window.buffer(13))
        art.append(f'<path d="{fit_path(bar, 0.15)}" fill="{L2}"/>')
        y += th + 7
    # over the window, the one control this tape has: all the way over to bias
    ticks = ''.join(f'M{n(CX - 70 + i * 10)} 149v{-9 if i % 5 == 0 else -5}' for i in range(15))
    art.append(f'<path d="{ticks}" fill="none" stroke="{L2}" stroke-width="2.5"/>')
    art.append(f'<rect x="{n(CX - 63.8)}" y="136" width="7.6" height="15" rx="2" fill="{WHITE}"/>')
    art.append(text('BIAS', CX - 82, 149, 15.5, 'mono', 700, 0.1, 'end', fill=WHITE))
    art.append(text('VAR', CX + 82, 149, 15.5, 'mono', 700, 0.1, fill=WHITE))
    # side A
    art.append(circ(98, 73, 27, L2))
    art.append(text('A', 98, 73 + 0.7275 * 38 / 2, 38, 'grot', 800, 0, 'middle', fill=INK))
    art.append(text('SIDE', 98, 122.5, 15.5, 'mono', 700, 0.16, 'middle', fill=WHITE))
    # the name of the tape, with a little more weight than the face has, and the rest of the decomposition
    head = text_shape('HIGH BIAS', 144.4, 97, 59, 'michroma', 400, 0.012, step=0.25).buffer(1.25, join_style='mitre', mitre_limit=2.5)
    art.append(f'<path d="{fit_path(head, 0.12)}" fill="{WHITE}"/>')
    art.append(text('LOW VARIANCE · IRREDUCIBLE NOISE', 150, 122.5, 16, 'mono', 600, 0.1, fill=L2))
    # type II
    bx, by, bw, bh = 596, 44, 72, 92
    art.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="7" fill="{L2}"/>')
    art.append(text('TYPE', bx + bw / 2, by + 22, 15.5, 'mono', 700, 0.12, 'middle', fill=INK))
    art.append(text('II', bx + bw / 2, by + bh - 11, 62, 'anton', 400, 0.06, 'middle', fill=INK))
    # the strip to write on, and what somebody wrote: a title in marker and a heart in the red pen
    sx0, sx1, sy0, sy1 = 66, 538, 289, 331
    art.append(f'<rect x="{sx0}" y="{sy0}" width="{sx1 - sx0}" height="{sy1 - sy0}" rx="3" fill="{PAPER}"/>')
    art.append(f'<path d="M{sx0 + 10} {sy1 - 7.5}H{sx1 - 10}" stroke="#B9C2B0" stroke-width="2.5"/>')
    title, tx, base, size = 'lo-fi beats to debug to', sx0 + 13, sy1 - 8.5, 36
    hx, hy, hs = tx + text_w(title, size, 'marker', 400) + 19, base - 13, 11.5
    heart = (f'M{n(hx)} {n(hy + 0.95 * hs)}C{n(hx - 1.7 * hs)} {n(hy - 0.15 * hs)} {n(hx - 0.85 * hs)} {n(hy - 1.5 * hs)} {n(hx)} {n(hy - 0.5 * hs)}'
             f'C{n(hx + 0.95 * hs)} {n(hy - 1.55 * hs)} {n(hx + 1.75 * hs)} {n(hy - 0.1 * hs)} {n(hx)} {n(hy + 0.95 * hs)}Z')
    art.append(f'<g transform="rotate(-0.6 {tx} {base})">' + text(title, tx, base, size, 'marker', 400, fill=PEN)
               + f'<path d="{heart}" fill="{RED}" stroke="{RED}" stroke-width="3" stroke-linejoin="round" transform="rotate(9 {n(hx)} {n(hy)})"/></g>')
    # whose tape it is
    lw, ws = 60, 22.5
    wx = 668 - text_w('W27', ws, 'mono', 700, 0.02)
    art.append(text('W27', wx, 319, ws, 'mono', 700, 0.02, fill=WHITE))
    art.append(logo(wx - 9 - lw, 319 - lw * 163 / 559 + 0.3, lw, WHITE))

    # ── the window: two hubs and the tape on them, a little glare, the edge of the pane ───
    pane = fit_path(window, 0.1)
    defs.append(f'<clipPath id="bias-win"><path d="{pane}"/></clipPath>')
    art.append('<g clip-path="url(#bias-win)">')
    art.append(f'<rect x="140" y="150" width="460" height="134" fill="{L1}"/>')
    art.append(pack(HL, PACK_L) + pack(HR, PACK_R) + hub(HL, 12) + hub(HR, 41))
    art.append('<path d="M248 150h44l-58 134h-44zM312 150h14l-58 134h-14z" fill="#FFFFFF" fill-opacity=".2"/>')
    art.append(f'<path d="{pane}" fill="none" stroke="{L5}" stroke-opacity=".55" stroke-width="6"/>')
    art.append('</g>')

    # ── light on the shell, then what sits on its surface and at its edge ─────────────────
    streaks = [Polygon([(a, -30), (b, -30), (b - 220, 500), (a - 220, 500)]) for a, b in ((205, 275), (300, 318), (690, 716))]
    bare = out.difference(label.buffer(2))
    art.append(f'<path d="{"".join(fit_path(s.intersection(bare), 0.2) for s in streaks)}" fill="#FFFFFF" fill-opacity=".22"/>')
    for x, y, turn in ((33, 37, 18), (707, 37, 62), (33, 438, 40), (707, 438, 5), (CX, 368, 28)):
        art.append(screw(x, y, turn))
    rim = out.difference(shell.buffer(-RIM))                   # the wall, with gaps where the deck gets at the tape
    for x0, x1 in ((CX - 232, CX - 172), (CX - 42, CX + 42), (CX + 172, CX + 232)):
        rim = rim.difference(box(x0, H - RIM - 1, x1, H + BLEED + 1))
    art.append(f'<path d="{fit_path(rim, 0.15)}" fill="{L4}"/>')
    e = RIM + 1.5                                              # a bright line inside the wall, along the top and the left
    art.append(f'<path d="M{e} {H - 80}V{R}A{R - e} {R - e} 0 0 1 {R} {e}H{W - 80}" fill="none" stroke="{L0}" stroke-width="3" stroke-linecap="round"/>')
    # the two tabs on the back edge: the left one is broken out, so nobody tapes over this
    art.append(f'<rect x="62" y="{-BLEED}" width="40" height="{BLEED + RIM + 5}" rx="2.5" fill="{L6}"/>')
    art.append(f'<rect x="638" y="{-BLEED}" width="40" height="{BLEED + RIM + 5}" rx="2.5" fill="{L3}" stroke="{L5}" stroke-width="2.5"/>')
    art.append('</g>')

    return dict(
        id='bias', anchor='high-bias', no='06', name='High Bias', w=W, h=H, bleed=BLEED,
        art=''.join(art), defs=''.join(defs), cut=rrect_d(0, 0, W, H, R), cut_shape=shell,
        kind='Mixtape', alt='Sticker 06: a see-through lime cassette whose black label reads HIGH BIAS, low variance, with a handwritten title, lo-fi beats to debug to, and a heart.',
    )
