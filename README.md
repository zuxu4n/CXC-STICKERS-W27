# CXC W27 stickers

Four sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | LGTM | The mascot | Die cut | Matte white vinyl | 69 × 70 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | Summit | The badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear one is clear.
- Below the pile, each sticker is shown large.
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.

## Print notes

- CXC blue, `#1B66FF`, is brighter than CMYK reaches. Ask for a printed proof before the run.
- Every letter is outlined, so the files need no fonts. The smallest type is 4.4 pt, on 03.
- Live type stays 2 mm inside every cut. The die cuts carry their own white border. The files for the hex include 2 mm of bleed past its cut.
- On 03, the pastel gradient stands in for bare holographic film: those shapes get no ink and no white.
- On 04, white ink goes under everything printed except the tint inside the box.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s04_detect.py`: one module per sticker
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, outlined text, die lines)
- `tools/build.py` and `tools/page.html`: the page
- `tools/preview.py`: one sticker on its own, for working on it

Units are tenths of a millimetre, so 10 units is 1 mm. All type on the stickers is outlined.

## Fonts

Atkinson Hyperlegible Mono, and Inter Tight standing in for Alte Haas Grotesk the way the merch pages do. Both are under the SIL Open Font License; the licences are in `tools/fonts/`.
