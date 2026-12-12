# CXC W27 stickers

Nine sticker drafts for CXC W27, on one page. Open `index.html`.

01 to 04 are drawn in CXC's own design language. 05 to 09 are free of it: quieter, design-led pieces.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | LGTM | The mascot | Die cut | Matte white vinyl | 69 × 70 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | Summit | The badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 05 | Hotfix | Thermal print | Rounded rectangle | Matte white vinyl | 56 × 72 mm |
| 06 | Gradient Descent | Aura gradient | Capsule | Gloss white vinyl | 44 × 72 mm |
| 07 | Overfit | Metal logo | Die cut | Holographic vinyl | 82 × 52 mm |
| 08 | Signal | Ridgeline plot | Rounded rectangle | Matte white vinyl | 56 × 70 mm |
| 09 | Outlier | Dot plot | Rounded rectangle | Matte white vinyl | 58 × 40 mm |

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear one is clear.
- Below the pile, each sticker is shown large.
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.

## Print notes

For all of them:

- Every letter is outlined, so the files need no fonts. The smallest type is 4.4 pt.
- Live type stays 2 mm inside every cut. The die cuts of 01 and 02 carry their own white border. On 03 and 05 to 09 the colour runs to the cut, and their files include 2 mm of bleed past it.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.
- Ask for a printed proof before the run. The notes below say where to look.

Sticker by sticker:

- **01, 02, 03, 04.** CXC blue, `#1B66FF`, is brighter than CMYK reaches.
- **03 and 07.** The pale shimmer stands in for bare holographic film: those shapes get no ink and no white.
- **04.** White ink goes under everything printed except the tint inside the box.
- **05.** The blue-black ground, `#060616`, covers most of the sheet: build it as a rich black and watch the total ink. Its three darkest steps are close. If they merge on press, the faint body goes and the goat stays. The white captions have stems of about 0.22 mm.
- **06.** The colour is RGB with transparency, and its pinks and violets will dull in CMYK. The thin strokes of the title are about 0.15 mm.
- **07.** Black ink on holographic vinyl. The lettering and the caption are the film itself, and the facets are black at 12% and 18% over it. The thorns run finer than 0.25 mm for their last few millimetres, and the caption strokes are about 0.18 mm.
- **08.** Two flat colours. The cream lines are 0.27 mm, reversed out of solid green, and where one passes behind another the two are meant to merge. Each trace is an open path that is both filled and stroked: do not close the paths, and keep the paint order if the strokes are expanded.
- **09.** Three flat colours.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
```

```bash
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s09_outlier.py`: one module per sticker
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, outlined text, curve fitting, die lines)
- `tools/build.py` and `tools/page.html`: the page, and where each sticker lies in the pile
- `tools/preview.py`: one sticker on its own, for working on it

Units are tenths of a millimetre, so 10 units is 1 mm. All type on the stickers is outlined.

## Fonts

Atkinson Hyperlegible Mono, and Inter Tight standing in for Alte Haas Grotesk the way the merch pages do. The titles of 06 and 09 are set in Instrument Serif Italic. All three are under the SIL Open Font License; the licences are in `tools/fonts/`.
