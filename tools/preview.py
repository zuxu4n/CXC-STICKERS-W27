"""Write one sticker (or all) as a stand-alone SVG for a quick look: python preview.py strata out/ [scale] [--cut] [--raw]

--cut draws the cut line; --raw shows the artwork as it is exported, bleed and all, not trimmed to the cut."""
import importlib
import os
import sys

MODS = {'goat': 's01_goat', 'strata': 's02_strata', 'summit': 's03_summit', 'detect': 's04_detect', 'hotfix': 's05_hotfix',
        'bias': 's06_bias', 'overfit': 's07_overfit', 'wrong': 's08_wrong', 'seed': 's09_seed',
        'descent': 's06_descent', 'signal': 's08_signal', 'outlier': 's09_outlier'}


def svg(st, pad=40, bg='#E8E8E8', scale=1.0, cutline=False, backing=True, raw=False):
    w, h = st['w'], st['h']
    vb = f'{-pad} {-pad} {w + 2 * pad} {h + 2 * pad}'
    back = st.get('backing', '#FFFFFF')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{(w + 2 * pad) * scale}" height="{(h + 2 * pad) * scale}">',
           f'<defs>{st.get("defs", "")}<filter id="sh" x="-20%" y="-20%" width="140%" height="150%">'
           '<feDropShadow dx="0" dy="5" stdDeviation="7" flood-color="#101010" flood-opacity=".28"/></filter></defs>',
           f'<rect x="{-pad}" y="{-pad}" width="{w + 2 * pad}" height="{h + 2 * pad}" fill="{bg}"/>']
    if back == 'clear':
        out.append(f'<path d="{st["cut"]}" fill="#FFFFFF" fill-opacity=".28" stroke="#FFFFFF" stroke-opacity=".7" stroke-width="1.5"/>')
    elif backing:
        out.append(f'<path d="{st["cut"]}" fill="{back}" filter="url(#sh)"/>')
    if raw:
        out.append(st['art'])
    else:
        out.append(f'<clipPath id="pv-cut"><path d="{st["cut"]}"/></clipPath><g clip-path="url(#pv-cut)">{st["art"]}</g>')
    if cutline:
        out.append(f'<path d="{st["cut"]}" fill="none" stroke="#FF2BD6" stroke-width="1.5" stroke-dasharray="8 5"/>')
    out.append('</svg>')
    return ''.join(out)


if __name__ == '__main__':
    which = sys.argv[1]
    outdir = sys.argv[2]
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    names = list(MODS) if which == 'all' else which.split(',')
    for name in names:
        st = importlib.import_module(MODS[name]).build()
        p = os.path.join(outdir, f'{name}.html')
        with open(p, 'w') as f:
            f.write('<!doctype html><meta charset="utf-8"><style>html,body{margin:0;background:#E8E8E8}svg{display:block}</style>' + svg(st, scale=scale, cutline='--cut' in sys.argv, raw='--raw' in sys.argv, bg=st.get('preview_bg', '#E8E8E8')))
        print(p, len(st['art']) // 1024, 'KB art')
