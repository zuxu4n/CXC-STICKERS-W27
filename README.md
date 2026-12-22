# CXC W27 stickers

Five sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 02 | I Demoed | The demo badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 03 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 04 | On Brand | The lockup | Die cut | Matte white vinyl | 70 × 66 mm |
| 05 | Live Demo | I demoed, in one cable | Die cut | Holographic vinyl | 94 × 32 mm |

No sticker carries a date or the name of a term, such as W27, so none of them goes out of date.

02 is the demo badge: one for every hacker who gets up and demos, handed over at the demo table as they step off. It is a trail map of one mountain with the goat already at the summit, and it borrows two things from MLH's own *I Demoed* hexes so it sits with the ones hackers collect: MLH in a curved cap at the top, and *I DEMOED* on an arch. Since it names no year, a roll left over keeps for the next one.

**Before 02 is printed:** MLH is a trademark of Major League Hacking. The MLH lettering here is redrawn to match their badge, so get their go-ahead for the run and swap in the logo file they supply (`mlh()` in `tools/s02_demoed.py`).

05 says *I demoed* too, but it stands on its own: no hexagon, no MLH, nothing that needs anybody's approval. The words are one display cable. The plug is the I, the cable writes *demoed*, and the goat stands on the m eating the end of it.

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear ones are clear.
- Below the pile, each sticker is shown with its name, its size and its download buttons beside it (under it on a phone).
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.

## Print notes

- CXC blue, `#1B66FF`, is brighter than CMYK reaches. Ask for a printed proof before the run.
- Every letter is outlined, so the files need no fonts. The smallest type is 5 pt, on 01 and 03. On 02 the letters of *I DEMOED* are 4.2 mm tall and drawn as shapes, not set in a font. 04 carries no lettering, only the logo.
- Live type stays 2 mm inside every cut. The die cuts carry their own white border. The file for the hex includes 2 mm of bleed past its cut.
- On 04, the goat's line is a brown that is nearly black, `#1A0A05`, not the black of the other stickers, and its cheeks are a soft gradient.
- 04 is the goat drawn after the reference, with nothing written on it, standing on the logo in CXC blue. Its cut runs round the logo as one block, straight along each side.
- On 02, the pastel gradient stands in for bare holographic film: those shapes get no ink and no white. Those are the frame, the curve under MLH, the contour lines and the snow cap, so they flash as the sticker turns.
- On 05, only the shell of the plug is bare film. Everything else, the white border included, needs white ink underneath. If the run is on plain white vinyl instead, the shell prints as a pastel gradient. The cable is 1.9 mm thick with a 0.2 mm dark line round it.
- On 03, white ink goes under everything printed except the tint inside the box.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_strata.py` to `tools/s04_brand.py`: one module per sticker
- `tools/goat_lines.py`: the goat on 04 as path data, traced from the reference drawing
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, outlined text, die lines)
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
- It writes one picture per sticker to `assets/index/`, for the fan on the portfolio's main page, and prints the entry its `pages.js` should hold. The fan (`FAN`) deals all four.
- A link from the main page such as `cxc-stickers.html#strata` opens the page with that sticker first.

Change a sticker here, then run both commands, so the two pages stay the same.

## Fonts

Atkinson Hyperlegible Mono, and Inter Tight standing in for Alte Haas Grotesk the way the merch pages do. Both are under the SIL Open Font License; the licences are in `tools/fonts/`.
