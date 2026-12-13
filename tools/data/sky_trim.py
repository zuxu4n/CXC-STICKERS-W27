"""Cut the sky that 06 needs out of d3-celestial's data, into sky.json beside this file.

    python tools/data/sky_trim.py FOLDER     FOLDER holds constellations.lines.json, constellations.json,
                                             stars.6.json and mw.json from d3-celestial's data folder

Kept: every star to magnitude 4.6, every star a constellation figure touches, the figures, where each
constellation's name can go, and the three outer steps of the Milky Way. Positions are J2000 right ascension
and declination in degrees, as d3-celestial gives them (right ascension from −180 to 180).
d3-celestial is © 2015 Olaf Frohn, under the BSD 3-clause licence in LICENSE-d3-celestial.txt.
"""
import json
import os
import sys

import numpy as np


def main(src):
    load = lambda name: json.load(open(os.path.join(src, name)))  # noqa: E731
    lines = {}
    for f in load('constellations.lines.json')['features']:
        lines.setdefault(f['id'], []).extend(f['geometry']['coordinates'])
    verts = np.array([p for strands in lines.values() for s in strands for p in s])
    stars = []
    for f in load('stars.6.json')['features']:
        ra, dec = f['geometry']['coordinates']
        mag = f['properties']['mag']
        near = np.hypot((verts[:, 0] - ra + 180) % 360 - 180, verts[:, 1] - dec).min() < 0.1
        if mag <= 4.6 or near:
            stars.append([ra, dec, mag])
    names = {}                       # Serpens comes in two halves, so it has two places for its name
    for f in load('constellations.json')['features']:
        names.setdefault(f['properties']['desig'], []).append(f['geometry']['coordinates'])
    mw = [f['geometry']['coordinates'] for f in load('mw.json')['features'][:3]]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sky.json')
    with open(out, 'w') as fh:
        json.dump({'stars': stars, 'lines': lines, 'names': names, 'milky_way': mw}, fh, separators=(',', ':'))
    print(f'wrote {out}  {os.path.getsize(out) / 1024:.0f} KB  {len(stars)} stars')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
