# CXC W27 stickers

Five sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | LGTM | The mascot | Die cut | Matte white vinyl | 69 × 70 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | Summit | The badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 05 | Notice | The sign | Kiss cut | Matte white vinyl | 76 × 55 mm |

## The page

- Drag the stickers in the pile at the top. The clear one is clear.
- `CUT LINES` (or the C key) shows the die line, the 2 mm safe zone and the bleed on every proof.
- Point at a proof to look closer.
- Every sticker downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors. With `CUT LINES` on, the die line comes along as its own layer.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s05_notice.py`: one module per sticker, artwork and notes together
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, outlined text, die lines)
- `tools/build.py` and `tools/page.html`: the page
- `tools/preview.py`: one sticker on its own, for working on it

Units are tenths of a millimetre, so 10 units is 1 mm. All type on the stickers is outlined.

## Fonts

Atkinson Hyperlegible Mono, and Inter Tight standing in for Alte Haas Grotesk the way the merch pages do. Both are under the SIL Open Font License; the licences are in `tools/fonts/`.
