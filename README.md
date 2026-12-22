# CXC W27 stickers

Seven sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | Tagged | The mascot | Die cut | Matte white vinyl | 70 × 58 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | I Demoed | The demo badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 05 | Admit One | The ticket | Kiss cut | Clear vinyl | 92 × 35 mm |
| 06 | On Brand | The lockup | Die cut | Matte white vinyl | 70 × 66 mm |
| 07 | Foil Header | The demo badge, with a header | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |

No sticker carries a date or the name of a term, such as W27, so none of them goes out of date.

03 and 07 are one badge, for whoever demoed, drawn two ways. Both say MLH and I DEMOED over the same trail map. On 03 both are printed on the map. On 07, MLH stands on a header of bare foil across the top corner.

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear ones are clear.
- Below the pile, each sticker is shown large.
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.

## Print notes

- CXC blue, `#1B66FF`, is brighter than CMYK reaches. Ask for a printed proof before the run.
- Every letter is outlined, so the files need no fonts. The smallest type is 5 pt, on 02, 04 and 05. On 03 and 07, I DEMOED is in capitals 3.1 mm high. 01 and 06 carry no lettering, only the logo: on 01 it is on the ear tag.
- Live type stays 2 mm inside every cut. The die cuts carry their own white border. The files for the two hexes and the ticket include 2 mm of bleed past their cuts.
- On 01 and 06, the goat's line is a brown that is nearly black, `#1A0A05`, not the black of the other stickers, and its cheeks are a soft gradient.
- 06 is the goat from 01 at four fifths of its size, with no ear tag, standing on the logo in CXC blue. Its cut runs round the logo as one block, straight along each side.
- On 03 and 07, the pastel gradient stands in for bare holographic film: those shapes get no ink and no white. They are the snow, the neatline, the thin lines of the map and, on 07, the header behind MLH, which runs past the cut into the bleed.
- On 03 and 07, the letters MLH are a stand-in, drawn from the Simple Icons set. Before printing, put Major League Hacking's own artwork for their mark in its place, and follow their brand guidelines.
- On 03 and 07, the thin lines of the map stop about 0.45 mm short of the lettering, MLH and the logo. They are cut there as paths, with no mask.
- On 04, white ink goes under everything printed except the tint inside the box.
- On 05, white ink goes under the houses, the water, the boat and the whole stub, and the word WATERLOO is white ink alone. The sky is blue ink with no white under it, so whatever the ticket is stuck on shows through it, and the margin round the sky stays clear. No line is thinner than 0.12 mm.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s07_foil.py`: one module per sticker. 06 uses the goat of 01, and 07 the whole badge of 03.
- `tools/goat_lines.py`: the goat on 01 and 06 as path data, traced from the reference drawing
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, the MLH letters, outlined text, die lines)
- `tools/build.py` and `tools/page.html`: the page, on its own and as a merch page
- `tools/preview.py`: one sticker on its own, for working on it

Units are tenths of a millimetre, so 10 units is 1 mm. All type on the stickers is outlined.

### The page in the merch portfolio

The same build writes the sticker page of the merch portfolio, given a checkout of CXC-MERCH-PORTFOLIO:

```bash
pip install resvg-py pillow
python tools/build.py --merch ../CXC-MERCH-PORTFOLIO
```

- It writes `cxc-stickers.html` there: this page with the portfolio's top bar, its web fonts, and the author and link preview tags read from its `index.html`.
- It writes one picture per sticker to `assets/index/`, for the fan on the portfolio's main page, and prints the entry its `pages.js` should hold.
- A link from the main page such as `cxc-stickers.html#strata` opens the page with that sticker first.

Change a sticker here, then run both commands, so the two pages stay the same.

## Fonts

Atkinson Hyperlegible Mono, Inter Tight standing in for Alte Haas Grotesk the way the merch pages do, Cinzel for the two words in capitals on 05, and Archivo, at its widest and blackest, for I DEMOED on 03 and 07. All four are under the SIL Open Font License; the licences are in `tools/fonts/`.
