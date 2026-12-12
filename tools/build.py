"""CXC W27 stickers: draw the stickers and write ../index.html.

    python tools/build.py

Each sticker is a module, named in MODS, whose build() returns its artwork and its cut line.
This file lays them into the page template (page.html): once together as a pile on the desk,
then each one large, with its download buttons.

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

from lib import GOAT_COLS, GOAT_PX, GOAT_ROWS, n  # noqa: E402

MODS = ['s01_goat', 's02_strata', 's03_summit', 's04_detect', 's05_hotfix', 's06_descent', 's07_overfit', 's08_signal', 's09_outlier']
PAD = 14                 # air round the cut line inside each sticker's own viewBox
NUM = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']

# a pixel bug for the detector to look at. It lives on the desk, never on the sticker
BUG = ['...#.....#...', '....#...#....', '.....###.....', '.#..#####..#.', '..####.####..', '...###.###...',
       '######.######', '...###.###...', '..####.####..', '.#..#####..#.', '.....###.....']


def bug_d(cx, cy, cell):
    x0, y0 = cx - len(BUG[0]) * cell / 2, cy - len(BUG) * cell / 2
    return ''.join(f'M{n(x0 + c * cell, 2)} {n(y0 + r * cell, 2)}h{n(cell, 2)}v{n(cell, 2)}h{n(-cell, 2)}z'
                   for r, row in enumerate(BUG) for c, ch in enumerate(row) if ch == '#')


def esc(s):
    return html.escape(s, quote=True)


def prepare(st):
    """Work out everything the page needs to know about a sticker."""
    x0, y0, x1, y1 = st['cut_shape'].bounds
    p = PAD + st.get('bleed', 0)
    st['vb'] = (x0 - p, y0 - p, x1 - x0 + 2 * p, y1 - y0 + 2 * p)
    st['mm'] = ((x1 - x0) / 10, (y1 - y0) / 10)
    st['file'] = f'cxc-w27-sticker-{st["no"]}-{st["anchor"]}'
    return st


def symbol(st):
    """The sticker as an object: its backing, then its artwork. Everything else on the page is a <use> of this."""
    sid = st['id']
    vx, vy, vw, vh = st['vb']
    clear = st.get('backing') == 'clear'
    o = [f'<symbol id="st-{sid}" viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}" '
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


DL_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M8 1.5v9.5M3.5 6.8 8 11.2l4.5-4.4M2 14.5h12"/></svg>'
COPY_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M5.5 5.5h9v9h-9zM10.5 5.5v-4h-9v9h4"/></svg>'


def section(st):
    """One sticker, large, and its download buttons."""
    sid, name = st['id'], esc(st['name'])
    vx, vy, vw, vh = st['vb']
    clear = st.get('backing') == 'clear'
    under = ''
    if clear:      # something on the desk for the detector to find
        ax, ay = st['aim']
        under = f'<path d="{bug_d(ax, ay, 9)}" fill="#333130" transform="rotate(-14 {n(ax)} {n(ay)})"/>'
    shadow = '' if clear else ' filter="url(#lift)"'
    return f'''
<section class="st" id="{st["anchor"]}" style="--ar:{vw / vh:.4f}">
  <div class="big"><svg viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}" role="img" aria-label="{esc(st["alt"])}">{under}<g{shadow}><use href="#st-{sid}" x="{n(vx, 2)}" y="{n(vy, 2)}" width="{n(vw, 2)}" height="{n(vh, 2)}"/></g></svg></div>
  <div class="tag">
    <h2><i>{st["no"]}</i>{name}</h2>
    <div class="dls">
      <button class="exp" type="button" data-dl="svg" data-id="{sid}" aria-label="Download {name} as SVG"><span class="lbl"><b>SVG</b><small>Vector</small></span>{DL_ICON}</button>
      <button class="exp" type="button" data-dl="png" data-id="{sid}" aria-label="Download {name} as PNG"><span class="lbl"><b>PNG</b><small>600 dpi</small></span>{DL_ICON}</button>
      <button class="exp ghost" type="button" data-dl="copy" data-id="{sid}" aria-label="Copy {name} as SVG"><span class="lbl"><b>Copy</b><small>SVG</small></span>{COPY_ICON}</button>
    </div>
  </div>
</section>'''


# ── the pile at the top of the page: where each sticker lies on the desk ──────────────────
# Two desks, one wide and one for upright screens: (width, height, {sticker: centre x, centre y, turn, stacking order})
WIDE = (3240, 1720, {
    'goat': (430, 440, -6, 3),
    'summit': (1040, 330, 9, 4),
    'overfit': (1690, 430, -3, 6),
    'descent': (2340, 440, 5, 7),
    'hotfix': (2870, 560, -4, 5),
    'detect': (480, 1320, -3, 1),
    'strata': (1260, 1160, 4, 2),
    'signal': (2000, 1270, -7, 8),
    'outlier': (2690, 1360, 5, 9),
})
TALL = (1800, 3100, {
    'goat': (450, 420, -6, 3),
    'summit': (1330, 340, 9, 4),
    'overfit': (1180, 900, -3, 6),
    'hotfix': (420, 1240, -5, 5),
    'descent': (1380, 1560, 5, 7),
    'strata': (640, 1900, 4, 2),
    'signal': (430, 2560, -7, 8),
    'outlier': (1300, 2230, 5, 9),
    'detect': (1280, 2760, -3, 1),
})


def pile(sts):
    by = {s['id']: s for s in sts}
    desks = (('', WIDE), ('t', TALL))
    for _, (_, _, places) in desks:
        assert set(by) <= set(places), 'each desk has a place for every sticker'

    def across(cx, w, desk, k):
        return f'--{k}x:{n((cx - w / 2) / desk[0] * 100, 3)}%;--{k}w:{n(w / desk[0] * 100, 3)}%;'

    o = []
    spot = ''                                  # the bug sits on the desk, where the detector is looking
    for k, desk in desks:
        cx, cy, _, _ = desk[2]['detect']
        spot += across(cx, 140, desk, k) + f'--{k}y:{n((cy - 60 + 10) / desk[1] * 100, 3)}%;'
    o.append(f'<svg class="bug" viewBox="-70 -60 140 120" style="{spot}" aria-hidden="true"><path d="{bug_d(0, 0, 9)}"/></svg>')
    for i, sid in enumerate(sorted(by, key=lambda sid: WIDE[2][sid][3])):
        st = by[sid]
        vx, vy, vw, vh = st['vb']
        css = ''
        for k, desk in desks:
            cx, cy, rot, z = desk[2][sid]
            css += across(cx, vw, desk, k) + f'--{k}y:{n((cy - vh / 2) / desk[1] * 100, 3)}%;--{k}r:{rot}deg;--{k}z:{z};'
        cls = 'pk' + (' clear' if st.get('backing') == 'clear' else '')
        o.append(f'<a class="{cls}" href="#{st["anchor"]}" draggable="false" aria-label="{st["no"]} {esc(st["name"])}, {esc(st["kind"].lower())}" '
                 f'style="{css}aspect-ratio:{n(vw, 1)}/{n(vh, 1)};--i:{i}">'
                 f'<svg viewBox="0 0 {n(vw, 2)} {n(vh, 2)}" aria-hidden="true" focusable="false"><use href="#st-{sid}" width="{n(vw, 2)}" height="{n(vh, 2)}"/></svg></a>')
    return ''.join(o)


def fit(desk):
    """Width per height of a desk, a hair under."""
    return f'{int((desk[0] / desk[1] - 0.01) * 100) / 100:.2f}'


def favicon():
    """The pixel goat on CXC blue."""
    x, y = (16 - GOAT_COLS) / 2, (16 - GOAT_ROWS) / 2
    d = ''.join(f'M{n(x + c, 2)} {n(y + r, 2)}h{k}v1h{-k}z' for c, r, k in GOAT_PX)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="3" fill="#1B66FF"/><path fill="#fff" d="{d}"/></svg>'
    return 'data:image/svg+xml,' + quote(svg, safe="/:=' ")


def b64(name):
    with open(os.path.join(HERE, 'fonts', name), 'rb') as f:
        return base64.b64encode(f.read()).decode()


def render(sts):
    """The page, from stickers that prepare() has seen."""
    count = NUM[len(sts)] if len(sts) < len(NUM) else str(len(sts))
    rep = {
        'FONT_GROT': b64('InterTight-latin.woff2'),
        'FONT_MONO': b64('AtkinsonHyperlegibleMono-latin.woff2'),
        'FAVICON': favicon(),
        'COUNT': count.capitalize(),
        'SYMBOLS': ''.join(symbol(s) for s in sts),
        'PILE': pile(sts),
        'PILE_RATIO': f'{WIDE[0]}/{WIDE[1]}',
        'PILE_FIT': fit(WIDE),
        'TALL_RATIO': f'{TALL[0]}/{TALL[1]}',
        'TALL_FIT': fit(TALL),
        'SECTIONS': ''.join(section(s) for s in sts),
    }
    with open(os.path.join(HERE, 'page.html'), encoding='utf-8') as f:
        page = f.read()
    for k, v in rep.items():
        page = page.replace('{{' + k + '}}', v)
    left = re.findall(r'\{\{[A-Z_]+\}\}', page)
    assert not left, left
    return page


def main():
    here = [m for m in MODS if os.path.exists(os.path.join(HERE, m + '.py'))]
    for m in MODS:
        if m not in here:
            print(f'  {m}: not drawn yet, left out')
    sts = [prepare(importlib.import_module(m).build()) for m in here]
    page = render(sts)
    out = os.path.join(os.path.dirname(HERE), 'index.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'wrote {out}  {len(page.encode()) / 1024:.0f} KB')
    for s in sts:
        print(f'  {s["no"]} {s["name"]:10} {s["mm"][0]:.0f} × {s["mm"][1]:.0f} mm  {len(s["art"]) / 1024:.0f} KB')


if __name__ == '__main__':
    main()
