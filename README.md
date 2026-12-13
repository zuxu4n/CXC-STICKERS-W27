# CXC W27 stickers

Seven sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | Tagged | The mascot | Die cut | Matte white vinyl | 70 × 58 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | I Demoed | The badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 05 | Admit One | The ticket | Kiss cut | Clear vinyl | 92 × 35 mm |
| 06 | On Brand | The lockup | Die cut | Matte white vinyl | 70 × 66 mm |
| 07 | Night Shift | The foil | Die cut circle | Silver foil, with holographic, gold and pearl foil | 80 × 80 mm |

No sticker carries a date or the name of a term, such as W27, so none of them goes out of date.

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear ones are clear.
- Below the pile, each sticker is shown large.
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.
- 07 also opens in `night.html`, a live view of its foils: they catch the light as the pointer moves, the embossed stars rise and fall, and a close-up follows. Left alone, the light drifts by itself.

## Print notes

- CXC blue, `#1B66FF`, is brighter than CMYK reaches. Ask for a printed proof before the run.
- Every letter is outlined, so the files need no fonts. The smallest type is 5 pt, on 02, 04 and 05. 01 and 06 carry no lettering, only the logo: on 01 it is on the ear tag. The words on 03 are not set in a font at all: they are drawn, cut from the same block as the logo, with its corners and its slots.
- Live type stays 2 mm inside every cut. The die cuts carry their own white border. The files for the hex, the ticket and the foil sticker include 2 mm of bleed past their cuts.
- On 01 and 06, the goat's line is a brown that is nearly black, `#1A0A05`, not the black of the other stickers, and its cheeks are a soft gradient.
- 06 is the goat from 01 at four fifths of its size, with no ear tag, standing on the logo in CXC blue. Its cut runs round the logo as one block, straight along each side.
- On 03, the pastel gradient stands in for bare holographic film: those shapes get no ink and no white. They are the spotlight's lens, its beam and the pool it makes on the stage, the tops of the letters where the beam falls on them, and the screens of the two phones. The beam and the pool are a halftone at 0.65 mm, set at 45°: the dots are bare film in the ink of the back wall, and they run together into open film where the light is strong. No dot is under 0.2 mm across. A keyline of the wall's ink, 0.26 mm, keeps the dots off the letters, the goat and the microphone. White ink goes under the letters, the goat and the microphone, the logo, the stage's lip and the record buttons on the phones.
- On 04, white ink goes under everything printed except the tint inside the box.
- On 05, white ink goes under the houses, the water, the boat and the whole stub, and the word WATERLOO is white ink alone. The sky is blue ink with no white under it, so whatever the ticket is stuck on shows through it, and the margin round the sky stays clear. No line is thinner than 0.12 mm.
- On 07, the gradients stand in for the foils. The silver ground, the wheel and the second crescent are silver foil; the first crescent, the planet, the stars and their figures, the Milky Way's lines, the hour ring, the chain of craters on the moon, the pale blue of the waves' foam and the holographic sparkles are holographic foil, and the stars, figures and ring are embossed; the front cloud is a softer holographic film, which also shows faintly through the waves' bright blue; the crater rims and the central peak, the eight-pointed star at the young crater, the glints on the brightest stars, the gold sparkles, the edges and curls of the clouds, the limb of the white body and the words round the wheel are gold foil; the white body, the back cloud, and the waves' white backs, foam and spray are pearl. The moon is blue ink with its lines, rays and crater lips in white ink and its crater shadows in a deeper blue; the engraving on the planet and on the white body's limb, the waves' blues and every line of their drawing, the logo, the goat and the coordinates are ink over the foil. The fine brushing and turning lines on the silver stand in for the grain of a brushed foil stock: take them out of the print file and order the stock brushed. The engraved lines on the moon, the planet, the white body and the Milky Way come to a point at their ends, so their tips, and the finest lines on the waves, are well under 0.12 mm: they need a proof, or bolder setting, before a run.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s07_night.py`: one module per sticker
- `tools/data/sky.json`: the stars, constellation figures and Milky Way that 07 draws, cut from [d3-celestial](https://github.com/ofrohn/d3-celestial) by `tools/data/sky_trim.py`. d3-celestial is © 2015 Olaf Frohn, under the BSD 3-clause licence in `tools/data/LICENSE-d3-celestial.txt`.
- `tools/data/great_wave.json`: the great wave that 07 draws three times, traced by `tools/data/wave_trace.py` from a scan of Katsushika Hokusai's *Under the Wave off Kanagawa* (about 1831), which is in the public domain. The scan is not kept here; the tracer takes its path.
- `tools/goat_lines.py`: the goat on 01 and 06 as path data, traced from the reference drawing
- `tools/lib.py`: the shared kit (palette, the exact logo paths, the pixel goat, outlined text, die lines)
- `tools/build.py` and `tools/page.html`: the page, on its own and as a merch page
- `tools/live.html`: the live view of a foil sticker, which the build writes as `night.html`
- `tools/preview.py`: one sticker on its own, for working on it

Units are tenths of a millimetre, so 10 units is 1 mm. All type on the stickers is outlined.

### The page in the merch portfolio

The same build writes the sticker page of the merch portfolio, given a checkout of CXC-MERCH-PORTFOLIO:

```bash
pip install resvg-py pillow
python tools/build.py --merch ../CXC-MERCH-PORTFOLIO
```

- It writes `cxc-stickers.html` there: this page with the portfolio's top bar, its web fonts, and the author and link preview tags read from its `index.html`.
- It writes one picture per sticker to `assets/index/`, for the fan on the portfolio's main page, and prints the entry its `pages.js` should hold. The fan deals 01 to 06; the foil sticker stays out of it, since at 80 mm it would set the height of every picture.
- The live view of the foil sticker is not written there, and the merch page does not link to it.
- A link from the main page such as `cxc-stickers.html#strata` opens the page with that sticker first.

Change a sticker here, then run both commands, so the two pages stay the same.

## Fonts

Atkinson Hyperlegible Mono, Inter Tight standing in for Alte Haas Grotesk the way the merch pages do, and Cinzel for the two words in capitals on 05. All three are under the SIL Open Font License; the licences are in `tools/fonts/`.
