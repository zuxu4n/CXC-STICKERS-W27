"""CXC W27 stickers: draw the stickers and write ../index.html.

    python tools/build.py

Each sticker is a module, named in MODS, whose build() returns its artwork, its cut line
and its notes. This file lays them into the page template (page.html): once as a pile on the desk,
once each as a dimensioned proof, and once all together on a laptop lid.

Units everywhere are tenths of a millimetre: 10 units = 1 mm.
"""
import base64
import html
import importlib
import os
import re
import sys
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib  # noqa: E402
from lib import GOAT_COLS, GOAT_PX, GOAT_ROWS, LOGO_H, LOGO_W, logo_d, n, path, smooth_path  # noqa: E402

MODS = ['s01_goat', 's02_strata', 's03_summit', 's04_detect']
PAD = 14                 # air round the cut line inside each sticker's own viewBox
SAFE = 20                # the safe zone, 2 mm inside the cut
CUT_C, SAFE_C, BLEED_C = '#EA42A0', '#68B859', '#FF5A4B'     # three of the accent colours in the design system

# a pixel bug for the detector to look at. It lives on the desk, never on the sticker
BUG = ['...#.....#...', '....#...#....', '.....###.....', '.#..#####..#.', '..####.####..', '...###.###...',
       '######.######', '...###.###...', '..####.####..', '.#..#####..#.', '.....###.....']


def bug_d(cx, cy, cell):
    x0, y0 = cx - len(BUG[0]) * cell / 2, cy - len(BUG) * cell / 2
    return ''.join(f'M{n(x0 + c * cell, 2)} {n(y0 + r * cell, 2)}h{n(cell, 2)}v{n(cell, 2)}h{n(-cell, 2)}z'
                   for r, row in enumerate(BUG) for c, ch in enumerate(row) if ch == '#')


def goat_d(x, y, cell):
    """The pixel goat, its top-left cell at (x, y)."""
    return ''.join(f'M{n(x + c * cell, 2)} {n(y + r * cell, 2)}h{n(k * cell, 2)}v{n(cell, 2)}h{n(-k * cell, 2)}z' for c, r, k in GOAT_PX)


def esc(s):
    return html.escape(s, quote=True)


# the page counts its stickers out loud, so the words come from the list and not from the template
NUM = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']


def word(k):
    return NUM[k] if k < len(NUM) else str(k)


def listed(items):
    """a, b, c and d"""
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def a(kind):
    """'The mascot' as 'a mascot'."""
    noun = kind[4:] if kind.lower().startswith('the ') else kind
    return ('an ' if noun[0].lower() in 'aeiou' else 'a ') + noun.lower()


def draw(mod):
    """Build one sticker, and note the smallest type it sets."""
    lib.SIZES.clear()
    st = importlib.import_module(mod).build()
    st['min_type'] = min(lib.SIZES)
    return prepare(st)


def prepare(st):
    """Work out everything the page needs to know about a sticker."""
    cs = st['cut_shape']
    x0, y0, x1, y1 = cs.bounds
    bleed = st.get('bleed', 0)
    p = PAD + bleed
    st['vb'] = (x0 - p, y0 - p, x1 - x0 + 2 * p, y1 - y0 + 2 * p)
    st['box'] = (x0, y0, x1, y1)
    st['mm'] = ((x1 - x0) / 10, (y1 - y0) / 10)
    hexy = st['id'] == 'summit'
    organic = st['id'] in ('goat', 'strata')
    safe = cs.buffer(-SAFE, join_style='mitre' if hexy else 'round')
    st['safe'] = smooth_path(safe, gap=9, sigma=1.8, tol=0.5) if organic else path(safe.simplify(0.05), 2)
    st['bleed_d'] = path(cs.buffer(bleed, join_style='mitre').simplify(0.05), 2) if bleed else ''
    st['file'] = f'cxc-w27-sticker-{st["no"]}-{st["anchor"]}'
    return st


def mm(st, sep=' × '):
    return f'{st["mm"][0]:.0f}{sep}{st["mm"][1]:.0f} mm'


def inch(st, sep=' × '):
    return f'{st["mm"][0] / 25.4:.2f}{sep}{st["mm"][1] / 25.4:.2f} in'


def symbol(st):
    """The sticker as an object: its backing, then its artwork. Everything else on the page is a <use> of this."""
    sid = st['id']
    vx, vy, vw, vh = st['vb']
    clear = st.get('backing') == 'clear'
    o = [f'<symbol id="st-{sid}" viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}" data-cut="{st["cut"]}" '
         f'data-w="{n(vw / 10, 2)}" data-h="{n(vh / 10, 2)}" data-file="{st["file"]}">',
         f'<defs>{st.get("defs", "")}']
    if st.get('bleed'):
        o.append(f'<clipPath id="{sid}-cut"><path d="{st["cut"]}"/></clipPath>')
    if clear:
        o.append(f'<linearGradient id="{sid}-glare" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".42"/>'
                 '<stop offset=".28" stop-color="#fff" stop-opacity=".07"/><stop offset=".6" stop-color="#fff" stop-opacity=".2"/>'
                 '<stop offset="1" stop-color="#fff" stop-opacity=".04"/></linearGradient>')
    o.append('</defs>')
    if clear:      # clear vinyl: a little glare and an edge you can only just see
        o.append(f'<g class="film"><path d="{st["cut"]}" fill="url(#{sid}-glare)"/>'
                 f'<path d="{st["cut"]}" fill="none" stroke="#101010" stroke-opacity=".2" stroke-width="1.6"/>'
                 f'<path d="{st["cut"]}" fill="none" stroke="#fff" stroke-opacity=".85" stroke-width="1.6" transform="translate(0 -1.7)"/></g>')
    else:
        o.append(f'<path class="back" d="{st["cut"]}" fill="#FFFFFF"/>')
    clip = f' clip-path="url(#{sid}-cut)"' if st.get('bleed') else ''
    o.append(f'<g class="art"{clip}>{st["art"]}</g></symbol>')
    return ''.join(o)


def proof(st):
    """The sticker on a proof sheet: dimensioned, with its cut, safe and bleed lines ready to switch on."""
    x0, y0, x1, y1 = st['box']
    cw, ch = x1 - x0, y1 - y0
    A = 1.25                                    # every proof sheet has the same proportions
    m = 0.13 * max(cw, ch) + 34                 # room for the dimension lines
    vw = max(cw + 2 * m, (ch + 2 * m) * A)
    vh = vw / A
    vx, vy = (x0 + x1) / 2 - vw / 2, (y0 + y1) / 2 - vh / 2 + 0.1 * m
    u = vw / 1000.0                             # one thousandth of the sheet: about a pixel on a wide screen
    fs = 15 * u
    sx, sy, sw, sh = st['vb']
    sid = st['id']
    clear = st.get('backing') == 'clear'
    o = [f'<svg viewBox="{n(vx, 1)} {n(vy, 1)} {n(vw, 1)} {n(vh, 1)}" style="--u:{n(u, 3)}" role="img" aria-label="{esc(st["alt"])}"><g id="pf-{sid}">']
    if clear:      # something on the desk for the detector to find
        ax, ay = st['aim']
        o.append(f'<path d="{bug_d(ax, ay, 9)}" fill="#333130" transform="rotate(-14 {n(ax)} {n(ay)})"/>')
    shadow = '' if clear else ' filter="url(#lift)"'
    o.append(f'<g{shadow}><use href="#st-{sid}" x="{n(sx, 2)}" y="{n(sy, 2)}" width="{n(sw, 2)}" height="{n(sh, 2)}"/></g>')
    # the three lines a printer asks about
    lw = n(1.7 * u, 2)
    dash = f'{n(7 * u, 2)} {n(5 * u, 2)}'
    o.append(f'<g class="ov" fill="none" stroke-width="{lw}">')
    if st['bleed_d']:
        o.append(f'<path class="ov-bleed" d="{st["bleed_d"]}" stroke-dasharray="{dash}"/>')
    o.append(f'<path class="ov-safe" d="{st["safe"]}" stroke-dasharray="{dash}"/>'
             f'<path class="ov-cut" d="{st["cut"]}" pathLength="1"/></g>')
    # dimensions: width under, height on the outside edge
    t = 7 * u
    dy = y1 + 0.52 * m
    dx = x0 - 0.52 * m
    o.append(f'<g class="dim" font-size="{n(fs, 2)}">'
             f'<path stroke-width="{n(1.1 * u, 2)}" d="M{n(x0)} {n(dy)}H{n(x1)}M{n(x0)} {n(dy - t)}v{n(2 * t)}M{n(x1)} {n(dy - t)}v{n(2 * t)}'
             f'M{n(dx)} {n(y0)}V{n(y1)}M{n(dx - t)} {n(y0)}h{n(2 * t)}M{n(dx - t)} {n(y1)}h{n(2 * t)}"/>'
             f'<text x="{n((x0 + x1) / 2)}" y="{n(dy + fs * 1.8)}" text-anchor="middle">{st["mm"][0]:.0f} MM · {st["mm"][0] / 25.4:.2f} IN</text>'
             f'<text transform="translate({n(dx - fs * 0.95)} {n((y0 + y1) / 2)}) rotate(-90)" text-anchor="middle">{st["mm"][1]:.0f} MM · {st["mm"][1] / 25.4:.2f} IN</text>'
             '</g></g></svg>')
    return ''.join(o)


DL_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M8 1.5v9.5M3.5 6.8 8 11.2l4.5-4.4M2 14.5h12"/></svg>'
COPY_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M5.5 5.5h9v9h-9zM10.5 5.5v-4h-9v9h4"/></svg>'


def section(st, i, total):
    rows = [('Size', f'{mm(st)}<span>{inch(st)}</span>')] + list(st['spec'])
    spec = ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in rows)
    look = ''.join(f'<li>{t}</li>' for t in st['look'])
    inks = []
    for col, name in st['inks']:
        cls = ' class="foil"' if col == 'holo' else ' class="none"' if col == 'clear' else ''
        sty = '' if col in ('holo', 'clear') else f' style="background:{col}"'
        code = 'no ink' if col in ('holo', 'clear') else col.upper()
        inks.append(f'<span class="ink"><i{cls}{sty}></i><span>{name}<br><b>{code}</b></span></span>')
    legend = ('<span class="legend"><i class="l-cut"></i>Cut<i class="l-safe"></i>Safe 2 mm'
              + ('<i class="l-bleed"></i>Bleed 2 mm' if st['bleed_d'] else '') + '</span>')
    stock = dict(st['spec'])['Stock']
    return f'''
<section class="st wrap{" rev" if i % 2 else ""}" id="{st["anchor"]}">
  <header class="st-bar"><span class="st-no" aria-hidden="true">{st["no"]}</span><h2>{st["name"]}</h2><span class="st-meta"><span>{st["kind"]}</span><i></i><span>{stock}</span></span></header>
  <div class="st-grid">
    <figure class="proof">
      <div class="sheet"><i class="cm tl"></i><i class="cm tr"></i><i class="cm bl"></i><i class="cm br"></i>{proof(st)}</div>
      <figcaption><span>Proof {st["no"]} / {total:02d}</span>{legend}<span class="peek">Point to look closer</span></figcaption>
    </figure>
    <div class="notes">
      <p class="kick">{st["kind"]}</p>
      <p class="idea">{st["idea"]}</p>
      <dl class="spec">{spec}</dl>
      <ul class="look">{look}</ul>
      <div class="inks">{"".join(inks)}</div>
      <div class="dls">
        <button class="exp" type="button" data-dl="svg" data-id="{st["id"]}" aria-label="Download {esc(st["name"])} as SVG"><span class="lbl"><b>SVG</b><small>Vector</small></span>{DL_ICON}</button>
        <button class="exp" type="button" data-dl="png" data-id="{st["id"]}" aria-label="Download {esc(st["name"])} as PNG"><span class="lbl"><b>PNG</b><small>600 dpi</small></span>{DL_ICON}</button>
        <button class="exp ghost" type="button" data-dl="copy" data-id="{st["id"]}" aria-label="Copy {esc(st["name"])} as SVG"><span class="lbl"><b>Copy</b><small>SVG</small></span>{COPY_ICON}</button>
      </div>
    </div>
  </div>
</section>'''


# ── the pile at the top of the page: where each sticker lies on the desk ──────────────────
PILE_W, PILE_H = 1760, 1420
PILE = {            # centre x, centre y, turn, stacking order
    'strata': (1318, 930, 4, 1),
    'goat': (420, 410, -6, 2),
    'summit': (1190, 272, 9, 3),
    'detect': (638, 1095, -3, 4),
}


def pile(sts):
    by = {s['id']: s for s in sts}
    assert set(PILE) == set(by), 'PILE places exactly the stickers in MODS'
    o = []
    cx, cy, rot, _ = PILE['detect']            # the bug sits on the desk, where the detector is looking
    o.append(f'<svg class="bug" viewBox="-70 -60 140 120" style="left:{n((cx - 70) / PILE_W * 100, 3)}%;top:{n((cy - 60 + 10) / PILE_H * 100, 3)}%;'
             f'width:{n(140 / PILE_W * 100, 3)}%" aria-hidden="true"><path d="{bug_d(0, 0, 9)}"/></svg>')
    for i, (sid, (cx, cy, rot, z)) in enumerate(sorted(PILE.items(), key=lambda kv: kv[1][3])):
        st = by[sid]
        vx, vy, vw, vh = st['vb']
        cls = 'pk' + (' clear' if st.get('backing') == 'clear' else '')
        o.append(f'<a class="{cls}" href="#{st["anchor"]}" draggable="false" aria-label="{st["no"]} {esc(st["name"])}, {esc(st["kind"].lower())}" '
                 f'style="left:{n((cx - vw / 2) / PILE_W * 100, 3)}%;top:{n((cy - vh / 2) / PILE_H * 100, 3)}%;width:{n(vw / PILE_W * 100, 3)}%;'
                 f'aspect-ratio:{n(vw, 1)}/{n(vh, 1)};--r:{rot}deg;--i:{i};z-index:{z}">'
                 f'<svg viewBox="0 0 {n(vw, 2)} {n(vh, 2)}" aria-hidden="true" focusable="false"><use href="#st-{sid}" width="{n(vw, 2)}" height="{n(vh, 2)}"/></svg></a>')
    return ''.join(o)


# ── a 13-inch lid, to scale ───────────────────────────────────────────────────────────────
LID_W, LID_H = 3041, 2124
LID = {             # centre x, centre y, turn: measured from the lid's top-left corner
    'goat': (610, 670, -7),
    'summit': (740, 1545, 8),
    'strata': (1790, 1590, 4),
    'detect': (2290, 620, 2),
}


def lid(sts):
    by = {s['id']: s for s in sts}
    assert set(LID) == set(by), 'LID places exactly the stickers in MODS'
    ox, oy = 90, 60
    VW, VH = LID_W + 2 * ox, LID_H + oy + 300
    o = [f'<svg class="lid-svg" viewBox="0 0 {VW} {VH}" role="img" aria-label="All {word(len(sts))} stickers on the lid of a 13-inch laptop, at true scale.">',
         '<defs><linearGradient id="lid-al" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#DDDDDB"/><stop offset=".5" stop-color="#CFCFCD"/>'
         '<stop offset="1" stop-color="#BEBEBC"/></linearGradient>'
         '<filter id="lid-sh" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="26" stdDeviation="32" flood-color="#101010" flood-opacity=".28"/></filter>'
         '<filter id="stuck" x="-10%" y="-10%" width="120%" height="120%"><feDropShadow dx="0" dy="3" stdDeviation="3.5" flood-color="#101010" flood-opacity=".32"/></filter></defs>',
         f'<g transform="translate({ox} {oy})">',
         f'<rect width="{LID_W}" height="{LID_H}" rx="118" fill="url(#lid-al)" filter="url(#lid-sh)"/>',
         f'<rect x="6" y="6" width="{LID_W - 12}" height="{LID_H - 12}" rx="112" fill="none" stroke="#fff" stroke-opacity=".5" stroke-width="5"/>',
         f'<rect width="{LID_W}" height="{LID_H}" rx="118" fill="none" stroke="#101010" stroke-opacity=".28" stroke-width="3"/>']
    o.append(f'<circle cx="{LID_W / 2}" cy="{LID_H / 2}" r="92" fill="#D9D9D7" stroke="#101010" stroke-opacity=".1" stroke-width="3"/>'
             f'<circle cx="{LID_W / 2}" cy="{LID_H / 2 + 3}" r="90" fill="none" stroke="#fff" stroke-opacity=".5" stroke-width="3"/>')
    cx, cy, rot = LID['detect']                # a scuff, for the detector to have an opinion about
    o.append(f'<g transform="translate({cx} {cy}) rotate(-24)" fill="none" stroke-linecap="round">'
             '<path d="M-150 -18C-70 -30 60 -24 160 -6" stroke="#8A8A87" stroke-width="5"/><path d="M-148 -12C-70 -24 60 -18 158 0" stroke="#F1F1EF" stroke-width="3"/>'
             '<path d="M-90 28C-30 20 50 24 120 36" stroke="#939390" stroke-width="4"/><path d="M-88 33C-30 25 50 29 118 41" stroke="#F1F1EF" stroke-width="2.5"/>'
             '<path d="M-40 -54C-10 -58 40 -56 70 -48" stroke="#979794" stroke-width="3"/></g>')
    for sid, (cx, cy, rot) in LID.items():
        st = by[sid]
        vx, vy, vw, vh = st['vb']
        f = '' if st.get('backing') == 'clear' else ' filter="url(#stuck)"'
        o.append(f'<g transform="translate({cx} {cy}) rotate({rot})"{f}><use href="#st-{sid}" x="{n(-vw / 2, 1)}" y="{n(-vh / 2, 1)}" width="{n(vw, 1)}" height="{n(vh, 1)}"/></g>')
    o.append('</g>')
    # a scale bar, the way a survey sheet has one
    o.append(f'<g class="scale" transform="translate({ox + 8} {oy + LID_H + 150})">'
             '<rect width="250" height="16" fill="#101010"/><rect x="250" width="250" height="16" fill="none" stroke="#101010" stroke-width="3"/>'
             '<rect x="500" width="500" height="16" fill="#101010"/>'
             '<path d="M0 -16V16M500 -16V16M1000 -16V16" stroke="#101010" stroke-width="3"/>'
             '<text x="0" y="66">0</text><text x="500" y="66" text-anchor="middle">50</text><text x="1000" y="66" text-anchor="middle">100 MM</text>'
             f'<text x="{LID_W - 16}" y="22" text-anchor="end">STICKERS AND LID AT THE SAME SCALE</text></g>')
    o.append('</svg>')
    return ''.join(o)


def foot_mark():
    """The logo with the goat standing on it, as on the merch pages."""
    cell = 4.0
    gx = 30
    top = GOAT_ROWS * cell
    return (f'<svg class="foot-mark" viewBox="0 {-top:.0f} {LOGO_W} {LOGO_H + top:.0f}" role="img" aria-label="CXC">'
            f'<path class="gt" d="{goat_d(gx, -top, cell)}"/><path class="lg" d="{logo_d(0, 0, LOGO_W)}"/></svg>')


def favicon():
    d = goat_d((16 - GOAT_COLS) / 2, (16 - GOAT_ROWS) / 2, 1.0)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="3" fill="#1B66FF"/><path fill="#fff" d="{d}"/></svg>'
    return 'data:image/svg+xml,' + quote(svg, safe="/:=' ")


def order(sts):
    rows = []
    for s in sts:
        sp = dict(s['spec'])
        vx, vy, vw, vh = s['vb']
        thumb = (f'<svg viewBox="0 0 {n(vw, 1)} {n(vh, 1)}" aria-hidden="true" focusable="false"><use href="#st-{s["id"]}" width="{n(vw, 1)}" height="{n(vh, 1)}"/></svg>')
        rows.append(f'<tr><td><a href="#{s["anchor"]}" tabindex="-1" aria-hidden="true">{thumb}</a></td><td>{s["no"]}</td><td><a href="#{s["anchor"]}">{s["name"]}</a></td>'
                    f'<td>{sp["Cut"]}</td><td>{sp["Stock"]}</td><td>{sp["Finish"]}</td><td>{mm(s)}</td></tr>')
    return ''.join(rows)


def b64(name):
    with open(os.path.join(HERE, 'fonts', name), 'rb') as f:
        return base64.b64encode(f.read()).decode()


def main():
    sts = [draw(m) for m in MODS]
    by = {s['id']: s for s in sts}
    total = len(sts)
    stocks = len({(dict(s['spec'])['Stock'], dict(s['spec'])['Finish']) for s in sts})
    small = min(s['min_type'] for s in sts)        # in units of font size: 10 units = 1 mm
    rep = {
        'FONT_GROT': b64('InterTight-latin.woff2'),
        'FONT_MONO': b64('AtkinsonHyperlegibleMono-latin.woff2'),
        'FAVICON': favicon(),
        'LOGO_D': logo_d(0, 0, LOGO_W),
        'SYMBOLS': ''.join(symbol(s) for s in sts),
        'NAV': ''.join(f'<a href="#{s["anchor"]}"><i>{s["no"]}</i><span>{s["name"]}</span></a>' for s in sts),
        'ROLL': ''.join(f'<li><a href="#{s["anchor"]}"><i>{s["no"]}</i><b>{s["name"]}</b><span>{s["kind"]}</span><em>{mm(s)}</em></a></li>' for s in sts),
        'PILE': pile(sts),
        'PILE_RATIO': f'{PILE_W}/{PILE_H}',
        'PILE_FIT': f'{int((PILE_W / PILE_H - 0.01) * 100) / 100:.2f}',      # width per height, a hair under
        'SECTIONS': ''.join(section(s, i, total) for i, s in enumerate(sts)),
        'LID': lid(sts),
        'ORDER': order(sts),
        'FOOT_MARK': foot_mark(),
        'W_STRATA': f'{by["strata"]["mm"][0]:.0f}',
        'W_SUMMIT': f'{by["summit"]["mm"][0]:.0f}',
        'MIN_PT': f'{small / 10 * 72 / 25.4:.1f}',
        'MIN_ON': listed(s['no'] for s in sts if s['min_type'] == small),
        'COUNT': word(total).capitalize(), 'COUNT_L': word(total), 'N': str(total),
        'STOCKS': word(stocks), 'N_STOCKS': str(stocks),
        'KINDS': listed(a(s['kind']) for s in sts),
        'MOD_FIRST': MODS[0] + '.py', 'MOD_LAST': MODS[-1] + '.py',
        'CUT_C': CUT_C, 'SAFE_C': SAFE_C, 'BLEED_C': BLEED_C,
    }
    with open(os.path.join(HERE, 'page.html'), encoding='utf-8') as f:
        page = f.read()
    for k, v in rep.items():
        page = page.replace('{{' + k + '}}', v)
    left = re.findall(r'\{\{[A-Z_]+\}\}', page)
    assert not left, left
    out = os.path.join(os.path.dirname(HERE), 'index.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'wrote {out}  {len(page.encode()) / 1024:.0f} KB')
    for s in sts:
        print(f'  {s["no"]} {s["name"]:8} {mm(s):>12}   {inch(s)}')


if __name__ == '__main__':
    main()
