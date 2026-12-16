# CXC W27 stickers

Eight sticker drafts for CXC W27, on one page. Open `index.html`.

| No. | Sticker | What it is | Cut | Stock | Size |
|---|---|---|---|---|---|
| 01 | Tagged | The mascot | Die cut | Matte white vinyl | 70 × 58 mm |
| 02 | Strata | The mark | Die cut | Gloss white vinyl | 82 × 49 mm |
| 03 | Summit | The badge | Standard 2 in hex | Holographic vinyl | 44 × 51 mm |
| 04 | 0.51 | The detector | Kiss cut | Clear vinyl | 76 × 56 mm |
| 05 | Admit One | The ticket | Kiss cut | Clear vinyl, with gold foil | 92 × 35 mm |
| 06 | On Brand | The lockup | Die cut | Matte white vinyl | 70 × 66 mm |
| 07 | Night Shift | The foil | Die cut circle | Silver foil, with holographic, gold and pearl foil | 80 × 80 mm |
| 08 | Fair Weather | The blue ticket | Kiss cut | Clear vinyl | 92 × 35 mm |

No sticker carries a date or the name of a term, such as W27, so none of them goes out of date.

## The page

Only the stickers and their files.

- The stickers lie in a pile at the top. Drag them around, or press one to jump to it. The clear ones are clear.
- Below the pile, each sticker is shown with its name, its size and its download buttons beside it (under it on a phone).
- Each one downloads as SVG (vector, in millimetres) or PNG (600 dpi, transparent), and Copy puts the SVG on the clipboard, which pastes into Figma as vectors.
- 07 also opens in `night.html`, a live view of its foils: they catch the light as the pointer moves, the embossed stars rise and fall, and a close-up follows. Left alone, the light drifts by itself.

## Print notes

- CXC blue, `#1B66FF`, is brighter than CMYK reaches. Ask for a printed proof before the run.
- Every letter is outlined, so the files need no fonts. The smallest type is 5 pt, on 02, 04, 05 and 08. 01, 03 and 06 carry no lettering, only the logo: on 01 it is on the ear tag.
- Live type stays 2 mm inside every cut. The die cuts carry their own white border. The files for the hex, the two tickets and the foil sticker include 2 mm of bleed past their cuts.
- On 01 and 06, the goat's line is a brown that is nearly black, `#1A0A05`, not the black of the other stickers, and its cheeks are a soft gradient.
- 06 is the goat from 01 at four fifths of its size, with no ear tag, standing on the logo in CXC blue. Its cut runs round the logo as one block, straight along each side.
- On 03, the pastel gradient stands in for bare holographic film: those shapes get no ink and no white.
- On 04, white ink goes under everything printed except the tint inside the box.
- On 05, white ink goes under the houses, the water, the boat and the whole stub. The rest of the body is a pale tint of pool blue with no white under it, so whatever the ticket is stuck on shows through it, and the word WATERLOO is a white outline over a thin white fill. The flecks of light on the body are white ink and their shadows deep blue ink alone; a raised clear varnish over the white flecks would give them the feel of the acrylic tickets this one follows. The canoe's hull is gold foil, with its brown line printed over it. No line is thinner than 0.12 mm.
- 08 is 05 in the blue it first had, drawn by the same code. Its inks and white go where 05's do: the body is a pale tint of sky blue with no white under it, the flecks on it are white ink and deep blue ink, and the word WATERLOO is a white outline. Its canoe is cedar printed in ink, so it needs no foil. No line is thinner than 0.12 mm.
- On 07, the gradients stand in for the foils. The silver ground, the wheel and the second crescent are silver foil. The sky and the wheel are a deep night blue printed over that foil, so its turning shows through; the ink is knocked out wherever a star, a figure, the hour ring, the Milky Way's lines or a faint star is, so those are bare foil, and the faint stars, the smallest of them 0.2 mm across, are bare silver. The glow under the Milky Way and the halos round the brightest stars are lighter tints of the same blue, and the second crescent the silver under a thin tint of it. The logo's shadow is a deeper blue. the first crescent, the planet, the stars and their figures, the Milky Way's lines, the hour ring, the chain of craters on the moon, the lines engraved in the logo, and the holographic sparkles are holographic foil, and the stars, figures and ring are embossed; the rainbow clouds are a softer holographic film; the weave round the blue edge is holographic foil, and the line inside it gold foil; the crater rims and the central peak, the eight-pointed star at the young crater, the glints on the brightest stars, the gold sparkles, the edges and curls of the clouds, the edge of the logo and the goat, the limb of the white body and the words round the wheel are gold foil; the white body and the paler clouds are pearl. The moon is blue ink with its lines, rays and crater lips in white ink and its crater shadows in a deeper blue; the engraving on the planet and on the white body's limb and the logo are ink over the foil. The fine brushing and turning lines on the silver stand in for the grain of a brushed foil stock: take them out of the print file and order the stock brushed. The engraved lines on the moon, the planet, the white body, the Milky Way and the logo come to a point at their ends, so their tips are well under 0.12 mm: they need a proof, or bolder setting, before a run.
- The files are artwork only, with no die line. `python tools/preview.py all out/ 1.5 --cut` draws each sticker with its cut line, into a folder that already exists.

## Rebuilding

`index.html` is generated: the stickers are drawn in Python and laid into `tools/page.html`.

```bash
pip install numpy scipy scikit-image shapely fonttools brotli uharfbuzz
python tools/build.py
```

- `tools/s01_goat.py` to `tools/s07_night.py`: one module per sticker
- `tools/data/sky.json`: the stars, constellation figures and Milky Way that 07 draws, cut from [d3-celestial](https://github.com/ofrohn/d3-celestial) by `tools/data/sky_trim.py`. d3-celestial is © 2015 Olaf Frohn, under the BSD 3-clause licence in `tools/data/LICENSE-d3-celestial.txt`.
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
- That page shows only the stickers named in `MERCH` in `tools/build.py`: now Strata, Summit, 0.51 and On Brand. They are numbered 01 to 04 there, in that order, and their downloads carry those numbers, such as `cxc-w27-sticker-01-strata`. They lie on a desk of their own, `MERCH_PILE`. A sticker whose description names one the page leaves out gives another, `alt_alone`, as 06 does for 01.
- It writes one picture per sticker to `assets/index/`, for the fan on the portfolio's main page, and prints the entry its `pages.js` should hold. The fan (`FAN`) deals the four on that page.
- The live view of the foil sticker is not written there, and the merch page does not link to it.
- A link from the main page such as `cxc-stickers.html#strata` opens the page with that sticker first.

Change a sticker here, then run both commands, so the two pages stay the same.

## Fonts

Atkinson Hyperlegible Mono, Inter Tight standing in for Alte Haas Grotesk the way the merch pages do, and Cinzel for the two words in capitals on 05. All three are under the SIL Open Font License; the licences are in `tools/fonts/`.
