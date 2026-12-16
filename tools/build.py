"""CXC W27 stickers: draw the stickers and write their page.

    python tools/build.py                   the page on its own: ../index.html, and a live view of each foil sticker
    python tools/build.py --merch FOLDER    the page as one of the merch pages: FOLDER/cxc-stickers.html, with only
                                            the stickers in MERCH, and a picture of each for the main page there

Each sticker is a module, named in MODS, whose build() returns its artwork and its cut line.
This file lays them into the page template (page.html): once together as a pile on the desk,
then each one with its name, size and download buttons beside it. A sticker printed in foils also returns what its
live view needs, and gets a page of its own from live.html, where the foils move with the light.

Units everywhere are tenths of a millimetre: 10 units = 1 mm.
"""
import base64
import html
import importlib
import io
import os
import re
import sys
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lib import GOAT_COLS, GOAT_PX, GOAT_ROWS, n  # noqa: E402

MODS = ['s01_goat', 's02_strata', 's03_summit', 's04_detect', 's05_ticket', 's06_brand', 's07_night', 's08_fair']
# the merch portfolio shows only these, in this order, and numbers them afresh from 01 (see renumber)
MERCH = ['s02_strata', 's03_summit', 's04_detect', 's06_brand']
PAD = 14                 # air round the cut line inside each sticker's own viewBox
NUM = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']

# in the merch folder: the page's file, its name on the buttons there, and the pictures of the stickers
MERCH_FILE, MERCH_TITLE = 'cxc-stickers.html', 'Stickers'
CARD_DIR, CARD_PPU, CARD_PAD = 'assets/index', 0.8, 4      # 8 pixels to the millimetre, and a little air round the cut

# a pixel bug for the detector to look at. It lives on the desk, never on the sticker
BUG = ['...#.....#...', '....#...#....', '.....###.....', '.#..#####..#.', '..####.####..', '...###.###...',
       '######.######', '...###.###...', '..####.####..', '.#..#####..#.', '.....###.....']


def bug_d(cx, cy, cell):
    x0, y0 = cx - len(BUG[0]) * cell / 2, cy - len(BUG) * cell / 2
    return ''.join(f'M{n(x0 + c * cell, 2)} {n(y0 + r * cell, 2)}h{n(cell, 2)}v{n(cell, 2)}h{n(-cell, 2)}z'
                   for r, row in enumerate(BUG) for c, ch in enumerate(row) if ch == '#')


def esc(s):
    return html.escape(s, quote=True)


def renumber(sts):
    """Number the stickers on a page that shows only some of them 01, 02, … in their order there. A description that
    names a sticker by its number names it by its new one. If it names one the page leaves out, the sticker's
    alt_alone is used instead: its description naming no other sticker."""
    new = {st['no']: f'{i:02d}' for i, st in enumerate(sts, 1)}
    for st in sts:
        alt = st['alt']
        if any(no not in new for no in re.findall(r'[Ss]ticker (\d\d)', alt)):
            assert 'alt_alone' in st, f'{st["id"]} names a sticker the page leaves out, and has no alt_alone'
            alt = st['alt_alone']
        st['alt'] = re.sub(r'([Ss]ticker )(\d\d)', lambda m: m.group(1) + new[m.group(2)], alt)
        st['no'] = new[st['no']]
    return sts


def prepare(st):
    """Work out everything the page needs to know about a sticker."""
    x0, y0, x1, y1 = st['cut_shape'].bounds
    p = PAD + st.get('bleed', 0)
    st['vb'] = (x0 - p, y0 - p, x1 - x0 + 2 * p, y1 - y0 + 2 * p)
    st['mm'] = ((x1 - x0) / 10, (y1 - y0) / 10)
    st['file'] = f'cxc-w27-sticker-{st["no"]}-{st["anchor"]}'
    return st


def inside(st):
    """What a sticker is made of: its backing, then its artwork."""
    sid = st['id']
    clear = st.get('backing') == 'clear'
    o = [f'<defs>{st.get("defs", "")}']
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
    o.append(f'<g class="art"{clip}>{st["art"]}</g>')
    return ''.join(o)


def symbol(st):
    """The sticker as an object. Everything else on the page is a <use> of this."""
    vx, vy, vw, vh = st['vb']
    return (f'<symbol id="st-{st["id"]}" viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}" '
            f'data-w="{n(vw / 10, 2)}" data-h="{n(vh / 10, 2)}" data-file="{st["file"]}">{inside(st)}</symbol>')


def under(st):
    """What lies on the desk beneath a sticker that is looking for something: a bug, where the detector aims."""
    if 'aim' not in st:
        return ''
    ax, ay = st['aim']
    return f'<path d="{bug_d(ax, ay, 9)}" fill="#333130" transform="rotate(-14 {n(ax)} {n(ay)})"/>'


def spot(st, merch):
    """The id of a sticker's large view. A merch page keeps the sticker's own name free: a link from the main page
    uses it (cxc-stickers.html#strata), and no element may answer to it, or the browser would scroll down to it."""
    return f's{st["no"]}' if merch else st['anchor']


DL_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M8 1.5v9.5M3.5 6.8 8 11.2l4.5-4.4M2 14.5h12"/></svg>'
COPY_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M5.5 5.5h9v9h-9zM10.5 5.5v-4h-9v9h4"/></svg>'
GO_ICON = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M1.5 8h11.5M8.6 3.5 13.1 8l-4.5 4.5"/></svg>'


def live_file(st):
    return f'{st["anchor"]}.html'


def section(st, merch=False):
    """One sticker, with its name, size and download buttons beside it."""
    sid, name = st['id'], esc(st['name'])
    vx, vy, vw, vh = st['vb']
    shadow = '' if st.get('backing') == 'clear' else ' filter="url(#lift)"'
    key = f' data-key="{st["anchor"]}"' if merch else ''
    # the live view is a page of its own beside index.html, so only the page on its own links to it
    go = (f'\n      <a class="exp go" href="{live_file(st)}" aria-label="See {name} in its foils, moving with the light">'
          f'<span class="lbl"><b>Foil</b><small>Live view</small></span>{GO_ICON}</a>') if 'live' in st and not merch else ''
    # the sheen that follows the pointer is cut to the sticker's own outline
    cut = quote(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}">'
                f'<path d="{st["cut"]}"/></svg>', safe='')
    return f'''
<section class="st" id="{spot(st, merch)}"{key} style="--ar:{vw / vh:.4f}">
  <div class="big"><div class="tilt"><svg viewBox="{n(vx, 2)} {n(vy, 2)} {n(vw, 2)} {n(vh, 2)}" role="img" aria-label="{esc(st["alt"])}">{under(st)}<g{shadow}><use href="#st-{sid}" x="{n(vx, 2)}" y="{n(vy, 2)}" width="{n(vw, 2)}" height="{n(vh, 2)}"/></g></svg><div class="sheen" style="--cut:url('data:image/svg+xml,{cut}')"></div></div></div>
  <div class="tag">
    <h2><i>{st["no"]}</i>{name}</h2>
    <p>{esc(st.get("kind", ""))} · {st["mm"][0]:.0f} × {st["mm"][1]:.0f} mm</p>
    <div class="dls">
      <button class="exp" type="button" data-dl="svg" data-id="{sid}" aria-label="Download {name} as SVG"><span class="lbl"><b>SVG</b><small>Vector</small></span>{DL_ICON}</button>
      <button class="exp" type="button" data-dl="png" data-id="{sid}" aria-label="Download {name} as PNG"><span class="lbl"><b>PNG</b><small>600 dpi</small></span>{DL_ICON}</button>
      <button class="exp ghost" type="button" data-dl="copy" data-id="{sid}" aria-label="Copy {name} as SVG"><span class="lbl"><b>Copy</b><small>SVG</small></span>{COPY_ICON}</button>{go}
    </div>
  </div>
</section>'''


# ── the pile at the top of the page: where each sticker lies on the desk ──────────────────
PILE_W, PILE_H = 2270, 1830
PILE = {            # centre x, centre y, turn, stacking order
    'strata': (1537, 1519, 4, 1),
    'goat': (1843, 1004, -6, 2),
    'summit': (341, 782, 9, 3),
    'detect': (1784, 382, -3, 4),
    'ticket': (811, 277, -3, 5),
    'brand': (458, 1394, 5, 6),
    'night': (1043, 897, 0, 7),        # square to the page, so the sky stands upright
    'fair': (1010, 1650, 3, 0),        # the first ticket, at the bottom of the pile
}
# the merch page's four lie on a smaller desk, as close together as the eight lie on theirs
MERCH_PILE_W, MERCH_PILE_H = 1560, 1300
MERCH_PILE = {
    'strata': (1078, 917, 4, 0),
    'summit': (308, 407, 9, 1),
    'detect': (1038, 337, -3, 2),
    'brand': (418, 912, -4, 3),        # on top, its logo over the end of the island
}


def desk(merch):
    return (MERCH_PILE_W, MERCH_PILE_H, MERCH_PILE) if merch else (PILE_W, PILE_H, PILE)


def pile(sts, merch=False):
    W, H, at = desk(merch)
    by = {s['id']: s for s in sts}
    assert set(at) == set(by), 'the pile places exactly the stickers on the page (MODS, or MERCH on the merch page)'
    o = []
    if 'detect' in at:                         # the bug sits on the desk, where the detector is looking
        cx, cy, rot, _ = at['detect']
        o.append(f'<svg class="bug" viewBox="-70 -60 140 120" style="left:{n((cx - 70) / W * 100, 3)}%;top:{n((cy - 60 + 10) / H * 100, 3)}%;'
                 f'width:{n(140 / W * 100, 3)}%" aria-hidden="true"><path d="{bug_d(0, 0, 9)}"/></svg>')
    for i, (sid, (cx, cy, rot, z)) in enumerate(sorted(at.items(), key=lambda kv: kv[1][3])):
        st = by[sid]
        vx, vy, vw, vh = st['vb']
        cls = 'pk' + (' clear' if st.get('backing') == 'clear' else '')
        o.append(f'<a class="{cls}" href="#{spot(st, merch)}" draggable="false" aria-label="{st["no"]} {esc(st["name"])}, {esc(st["kind"].lower())}" '
                 f'style="left:{n((cx - vw / 2) / W * 100, 3)}%;top:{n((cy - vh / 2) / H * 100, 3)}%;width:{n(vw / W * 100, 3)}%;'
                 f'aspect-ratio:{n(vw, 1)}/{n(vh, 1)};--r:{rot}deg;--i:{i};z-index:{z}">'
                 f'<svg viewBox="0 0 {n(vw, 2)} {n(vh, 2)}" aria-hidden="true" focusable="false"><use href="#st-{sid}" width="{n(vw, 2)}" height="{n(vh, 2)}"/></svg></a>')
    return ''.join(o)


def favicon():
    """The pixel goat on CXC blue."""
    x, y = (16 - GOAT_COLS) / 2, (16 - GOAT_ROWS) / 2
    d = ''.join(f'M{n(x + c, 2)} {n(y + r, 2)}h{k}v1h{-k}z' for c, r, k in GOAT_PX)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="3" fill="#1B66FF"/><path fill="#fff" d="{d}"/></svg>'
    return 'data:image/svg+xml,' + quote(svg, safe="/:=' ")


def b64(name):
    with open(os.path.join(HERE, 'fonts', name), 'rb') as f:
        return base64.b64encode(f.read()).decode()


def shared_head(folder, text):
    """The part of a merch page's head that follows the main page there: who made it, where the pages live, and the
    picture that link previews show. It is read from the main page, so this page never falls out of step with it."""
    with open(os.path.join(folder, 'index.html'), encoding='utf-8') as f:
        head = f.read().split('</head>')[0]
    o = re.findall(r'<meta name="author"[^>]*>', head)[:1]
    o += re.findall(r'<!-- link previews[^>]*-->', head)[:1]
    o += ['<meta property="og:type" content="website">', '<meta property="og:title" content="CXC Stickers">',
          f'<meta property="og:description" content="{text}">']
    home = re.search(r'<meta property="og:url" content="([^"]+)"', head)
    if home:
        o.append(f'<meta property="og:url" content="{home.group(1).rstrip("/")}/{MERCH_FILE}">')
    o += re.findall(r'<meta property="og:image[^"]*"[^>]*>', head)
    o += re.findall(r'<meta name="twitter:card"[^>]*>', head)[:1]
    return '\n'.join(o)


def render(sts, folder=None):
    """The page: on its own, or, given the merch folder, as one of the pages there."""
    merch = folder is not None
    W, H, _ = desk(merch)
    count = (NUM[len(sts)] if len(sts) < len(NUM) else str(len(sts))).capitalize()
    rep = {
        'COUNT': count,
        'SYMBOLS': ''.join(symbol(s) for s in sts),
        'PILE': pile(sts, merch),
        'PILE_RATIO': f'{W}/{H}',
        'PILE_FIT': f'{int((W / H - 0.01) * 100) / 100:.2f}',      # width per height, a hair under
        'SECTIONS': ''.join(section(s, merch) for s in sts),
    }
    if merch:
        text = f'{count} sticker drafts for CXC W27, each as an SVG and a 600 dpi PNG.'
        rep.update({'MERCH_FILE': MERCH_FILE, 'MERCH_TEXT': text, 'SHARED_HEAD': shared_head(folder, text)})
    else:
        rep.update({'FONT_GROT': b64('InterTight-latin.woff2'), 'FONT_MONO': b64('AtkinsonHyperlegibleMono-latin.woff2'), 'FAVICON': favicon()})
    with open(os.path.join(HERE, 'page.html'), encoding='utf-8') as f:
        page = f.read()
    # {{#ALONE}} … {{/ALONE}} is kept only in the page on its own, {{#MERCH}} … {{/MERCH}} only in the merch page
    keep = 'MERCH' if merch else 'ALONE'
    page = re.sub(r'\{\{#(ALONE|MERCH)\}\}\n?(.*?)\{\{/\1\}\}\n?', lambda m: m.group(2) if m.group(1) == keep else '', page, flags=re.S)
    for k, v in rep.items():
        page = page.replace('{{' + k + '}}', v)
    left = re.findall(r'\{\{[#/]?[A-Z_]+\}\}', page)
    assert not left, left
    return page


# ── the fan on the main merch page: its button for this page deals one picture a sticker, like a hand of cards ──
# It deals the stickers on the merch page (MERCH), left to right as the fan lies. Of four cards the third lies on top,
# the second under it, then the fourth, and the first at the bottom. So the goat on the logo goes third, where nothing
# covers it, and the two widest go outside, where their ends show: the clear detector on the left and the black island
# on the right. The first number is where a sticker sits in the height of its picture: 0 at the head, 1 on the foot.
# The hexagon stands at the head, behind the goat. The second is empty room at one side of its picture, which moves
# the sticker half as far the other way in the fan: above zero the room is at the right, below zero at the left. The
# hexagon leans out to the left and the black island to the right, so that more of each shows and answers the
# pointer. A foil sticker such as 07 would stay out of the hand: at 80 mm across it is taller than FAN_TALL, and would
# set the height of every picture.
FAN = [('detect', 1, 0), ('summit', 0, 240), ('brand', 1, 0), ('strata', 1, -80)]
# How tall a sticker may be in its picture: the tallest of them, and the room the hexagon needs to rise clear of the
# goats. It is 1.34 times the goat on 01, which the pictures were first sized by, kept to the hundredth so that a
# picture of a sticker that has not changed comes out as the same file.
FAN_TALL = 782.99


def card(st, height, seat, room=0):
    """One sticker alone on a transparent ground, trimmed to its cut at the sides, with `room` left empty at the right
    (or, below zero, at the left): the picture of it that the main merch page deals in a fan. Every picture is `height`
    tall, so the stickers stay to scale with each other."""
    x0, y0, x1, y1 = st['cut_shape'].bounds
    w = x1 - x0 + 2 * CARD_PAD + abs(room)
    left = x0 - CARD_PAD + min(room, 0)
    top = y0 - CARD_PAD - (height - 2 * CARD_PAD - (y1 - y0)) * seat
    px = (round(w * CARD_PPU), round(height * CARD_PPU))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{n(left, 2)} {n(top, 2)} {n(w, 2)} {n(height, 2)}" '
           f'width="{px[0]}" height="{px[1]}">{under(st)}{inside(st)}</svg>')
    return svg, px


def cards(sts, folder):
    """Write the pictures for the main merch page, and say what its list of pages (pages.js) should hold."""
    try:
        import resvg_py
        from PIL import Image
    except ImportError as e:
        raise SystemExit(f'the pictures for the main page need two more packages ({e.name} is missing):  pip install resvg-py pillow')
    by = {s['id']: s for s in sts}
    assert len(FAN) == len({f[0] for f in FAN}) and {f[0] for f in FAN} <= set(by), 'FAN deals stickers in MODS, each once'
    sts = [by[f[0]] for f in FAN]
    assert max(s['cut_shape'].bounds[3] - s['cut_shape'].bounds[1] for s in sts) <= FAN_TALL, 'FAN_TALL is as tall as the tallest sticker'
    height = FAN_TALL + 2 * CARD_PAD
    os.makedirs(os.path.join(folder, CARD_DIR), exist_ok=True)
    rows = []
    wn, wa = max(len(s['name']) for s in sts) + 3, max(len(s['anchor']) for s in sts) + 4      # so the columns line up
    for st, seat, room in ((by[i], seat, room) for i, seat, room in FAN):
        svg, px = card(st, height, seat, room)
        png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=px[0], height=px[1]))
        img = f'{CARD_DIR}/sticker-{st["anchor"]}.webp'
        Image.open(io.BytesIO(png)).convert('RGBA').save(os.path.join(folder, img), 'WEBP', quality=88, method=6)
        name, href = f"'{st['name']}',", f"'#{st['anchor']}',"
        rows.append(f"      {{ name: {name:{wn}} href: {href:{wa}} img: '{img}' }}")
        print(f'wrote {os.path.join(folder, img)}  {px[0]} × {px[1]} px')
    print(f"\nthe entry for {os.path.join(folder, 'pages.js')}:\n  {{\n    href: '{MERCH_FILE}',\n    title: '{MERCH_TITLE}',\n    designs: [\n"
          + ',\n'.join(rows) + '\n    ]\n  }')


def live(st):
    """A sticker's live view: its artwork, the raised lines of its emboss, and the silhouettes each foil is lit through."""
    art = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {st["w"]} {st["h"]}" class="art" aria-hidden="true">'
           f'<defs>{st["defs"]}<clipPath id="{st["id"]}-cut"><path d="{st["cut"]}"/></clipPath></defs>'
           f'<g clip-path="url(#{st["id"]}-cut)">{st["art"]}</g></svg>')
    rep = {'ART': art, 'EMB': st['live']['emb'], 'SIL': st['live']['sil'], 'NO': st['no'], 'NAME': esc(st['name']),
           'ALT': esc(st['alt']), 'ANCHOR': st['anchor'], 'FAVICON': favicon(), 'FONT_MONO': b64('AtkinsonHyperlegibleMono-latin.woff2')}
    with open(os.path.join(HERE, 'live.html'), encoding='utf-8') as f:
        page = f.read()
    for k, v in rep.items():
        page = page.replace('{{' + k + '}}', v)
    left = re.findall(r'\{\{[#/]?[A-Z_]+\}\}', page)
    assert not left, left
    return page


def main():
    args = sys.argv[1:]
    folder = None
    if args:
        if len(args) != 2 or args[0] != '--merch':
            raise SystemExit(__doc__)
        folder = os.path.abspath(args[1])
        for need in ('index.html', 'pages.js', 'nav.js', 'nav.css'):
            if not os.path.exists(os.path.join(folder, need)):
                raise SystemExit(f'{folder} does not look like the merch folder: it has no {need}')
    sts = [importlib.import_module(m).build() for m in (MERCH if folder else MODS)]
    sts = [prepare(st) for st in (renumber(sts) if folder else sts)]
    page = render(sts, folder)
    out = os.path.join(folder, MERCH_FILE) if folder else os.path.join(os.path.dirname(HERE), 'index.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'wrote {out}  {len(page.encode()) / 1024:.0f} KB')
    for st in sts if not folder else []:
        if 'live' in st:
            out = os.path.join(os.path.dirname(HERE), live_file(st))
            with open(out, 'w', encoding='utf-8') as f:
                f.write(live(st))
            print(f'wrote {out}  {os.path.getsize(out) / 1024:.0f} KB')
    wide = max(len(s['name']) for s in sts)
    for s in sts:
        print(f'  {s["no"]} {s["name"]:{wide}} {s["mm"][0]:.0f} × {s["mm"][1]:.0f} mm')
    if folder:
        cards(sts, folder)


if __name__ == '__main__':
    main()
