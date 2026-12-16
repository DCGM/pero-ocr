# Input and output: page images, PAGE XML, ALTO, logits

For whoever gives pages to pero-ocr or uses what it writes: which files pero-ocr reads, which it writes, and what is in
them. The `parse-folder` options that choose the inputs and outputs are in `pero_ocr/README.md`; how the page object
that every format is read into and written from is built is in `docs/architecture.md`.

## Overview

pero-ocr holds a page in one object, `PageLayout`: its regions, lines, text and logits. Every input is read into it and
every output is written from it, so the formats can be combined freely: read the lines from PAGE XML, recognize them,
and write ALTO.

| format | read | written | with `parse-folder` | from Python |
|---|---|---|---|---|
| page image | yes | | `-i` | `cv2.imread(path, 1)` |
| PAGE XML (2019, 2013) | yes | yes | `-x`, `--output-xml-path` | `PageLayout(file=...)`, `to_pagexml()` |
| ALTO (v2, v4.4) | yes | yes | `--output-alto-path` (writing only) | `from_altoxml()`, `to_altoxml()` |
| logits | yes | yes | `--input-logit-path`, `--output-logit-path` | `load_logits()`, `save_logits()` |
| rendered page | | yes | `--output-render-path` | `render_to_image()` |
| line images | | yes | `--output-line-path` | `line.crop` |
| text of all lines | | yes | `--output-transcriptions-file-path` | |
| two-layer PDF | | yes | `user_scripts/produce_2layer_pdf.py` | `pero_ocr/document_ocr/pdf_production.py` |
| music (MusicXML, MIDI) | | yes | `--output-musicxml-path`, `--output-midi-path`; `user_scripts/export_music.py` | `pero_ocr/music/` |

Coordinates are in pixels of the page image, `x` to the right and `y` down. Every page has an ID: with `parse-folder`
the file name without its extension (`page_001` for `page_001.jpg`), which also names its output files. Regions and
lines have IDs too (`r001`, `r001-l002`) that stay the same in every output of a page.

## Page images

- Anything OpenCV reads, loaded as an 8-bit colour image. `parse-folder -i` takes every file in the folder whose
  extension is not `.xml` or `.logits`, so other files in the folder become failed pages (issue #96).
- **EXIF orientation is applied** (OpenCV does it), so a photo is processed the way a viewer shows it. Not every tool
  reading the same image does, which matters when its coordinates are compared with the image elsewhere (#105).
- **With an input PAGE XML, the image must be the one the XML describes**, at the same size; nothing checks it.

## PAGE XML

The [PAGE format](https://github.com/PRImA-Research-Lab/PAGE-XML) of the PRImA lab, versions 2019-07-15 (the default
for writing) and 2013-07-15. pero-ocr reads PAGE XML written by itself and by other tools (Transkribus, eScriptorium,
...), which is how a layout made elsewhere is recognized.

### What pero-ocr writes

```xml
<Page imageFilename="page_001" imageWidth="2480" imageHeight="3508">
  <TextRegion id="r001" custom='{"category": "text"}'>
    <Coords points="102,240 1180,240 1180,610 102,610"/>
    <TextLine id="r001-l001" index="0" custom='{"heights": [31.5, 9.0], "category": "text"}'>
      <Coords points="..."/>
      <Baseline points="110,281 1172,286"/>
      <TextEquiv conf="0.987"><Unicode>The text of the line</Unicode></TextEquiv>
    </TextLine>
  </TextRegion>
</Page>
```

- `imageFilename` is the page ID, not necessarily the image's file name.
- **Every region is a `TextRegion`**, also pictures, tables and other non-text regions; their kind is the `category`
  in `custom`, which also holds a region detector's `detection_confidence`.
- **A line's `custom` holds its `heights`**: how far the text reaches above and below the baseline, in pixels. With
  the baseline they describe the line more precisely than its polygon, and pero-ocr uses them when it reads the file
  back.
- `TextEquiv conf` is the line's confidence (0 to 1, from the OCR's logits).
- Coordinates are rounded to whole pixels and clamped to 0; `heights` have one decimal, `conf` three.
- The 2019 version has `Metadata` with the creator and the time of writing; the 2013 version none.
- When a page has a `ReadingOrder`, the exported regions follow it. If IDs are prefixed with `validate_id=True`,
  the region references receive the same prefix.
- A region sorter updates an existing `ReadingOrder` to match its result, so the region sequence and indexes agree
  on export. The smart sorter preserves the original region and line coordinates.

### What pero-ocr reads

- **`TextRegion` only.** Other region elements (`ImageRegion`, `TableRegion`, ...) are ignored.
- A region without `Coords` gets a polygon around its lines; without lines it is skipped.
- **A line needs a `Baseline`**; a line without one is skipped with a warning.
- **Heights** come from `custom` (`{"heights": [...]}`, also the older pero formats); otherwise they are estimated from
  the line's polygon. A line without a polygon gets one from the baseline and heights. For a single-point baseline,
  this is a narrow rectangle centered horizontally on the point. The baseline itself retains that one point.
- Points may be given as a `points` attribute or as `Point` elements (2013).
- `TextEquiv` gives the text and its `conf`.
- Regions referenced by `RegionRefIndexed` in a `ReadingOrder` are sorted by index. Unreferenced regions follow
  them in their original file order.

What a round trip keeps: regions, lines, baselines, heights, polygons (rounded), categories, text and confidences. The
logits are not in PAGE XML; they are kept in their own file (below).

## ALTO

The [ALTO format](https://www.loc.gov/standards/alto/) of the Library of Congress, versions 2.x (the default) and 4.4.
ALTO is what libraries and digitization systems take; unlike PAGE XML it has words.

### What pero-ocr writes

- `Page` with `PrintSpace` (the box around all regions) and the margins around it.
- **Every region is a `TextBlock`** (`ID="block_<region id>"`), every line a `TextLine` (`ID="line_<line id>"`), both
  as boxes (`HPOS`, `VPOS`, `WIDTH`, `HEIGHT`). The line's `BASELINE` is one number (its mean `y`) in ALTO 2.x and the
  list of its points in ALTO 4.4.
- **Words are `String` elements with their own boxes**, separated by `SP`. Their positions are found by aligning the
  line's text to the line's logits (`pero_ocr/core/force_alignment.py`): the logits say where along the line each
  character was seen. `WC` is the word's confidence.
- **Words need logits tied to positions in the line**, as a CTC model gives. A transformer's logits belong to its
  decoding steps instead: aligned the same way, its rows are spread over the line, so a word is placed by its
  position in the text, not in the image (#103). Placing the words of a transformer's text in the image needs the
  logits of a CTC model with the same characters, which pero-ocr does not combine yet (#108). When the text cannot be
  aligned (no logits, or text the logits cannot explain), the words are spread evenly over the line with a warning.
- `parse-folder` exports ALTO when the pipeline has an OCR stage or reads input logits (`--input-logit-path`).
- **Hyphenation.** A word broken at the end of a line (ending with a character from `word_splitters`, `-` by default)
  gets the whole word in `SUBS_CONTENT` on both parts (`SUBS_TYPE` `HypPart1` and `HypPart2`). `parse-folder` does
  this only with `--word-splitters` (#96).
- A line of a non-text category (a title, say) is one `String` with the line's text.
- Lines without text are left out.

Known flaws, pinned by tests and listed in #96: coordinates can be negative (unlike PAGE XML), evenly spread words can
run past the end of the line, and a TAB surrounded by spaces breaks the export (#91).

### What pero-ocr reads

`from_altoxml()` reads `TextBlock`s as rectangular regions and `TextLine`s as lines with their baseline (a straight
line in ALTO 2.x) and heights from the box; the text is the line's `String`s joined by spaces. The IDs are taken as
they are, so a page written and read back has `block_r001` and `line_r001-l001` instead of `r001` and `r001-l001`, and
its logits (keyed by the old IDs) no longer match. Confidences, categories and word boxes are not read. `parse-folder`
does not read ALTO yet (#96).

## Logits

What the OCR saw, character by character: for every line, a matrix with one row per position along the line (CTC) or
per decoding step (transformer) and one column per character or special symbol. `parse-folder` can export logits
from either OCR method. Stored CTC logits can be reused for [decoding](../pero_ocr/decoding/README.md) or
ALTO word alignment without rerunning OCR, using `parse-folder -x pages/ --input-logit-path logits/`.

A `.logits` file is a Python pickle of a dictionary:

| key | value |
|---|---|
| `<line id>` | the line's logits: a `scipy.sparse.csc_matrix`, positions × characters; values whose probability is below 1e-4 are dropped (stored as 0) |
| `"line_characters"` | line ID → the characters of the columns, in order (special symbols such as the CTC blank last) |
| `"logit_coords"` | line ID → `[start, end]`: the rows that cover the line; the rows outside are the padding around the crop |

- **Loading** fills the logits of the lines of the page that the file has; other lines are left without. Files from
  older versions without `line_characters` or `logit_coords` load too.
- **Saving** requires logits, characters and logit coordinates for every line by default.
  With `missing_line_logits_ok=True`, `save_logits()` and `save_logits_bytes()` keep incomplete line IDs and
  store `None` for their logits, characters and logit coordinates.
- **A pickle depends on the numpy and scipy that wrote it**: logits written under numpy 2 or scipy 1.8 and later
  cannot be loaded under older versions (`docs/dependencies.md`, "Changes that are not about results").
- Load logits only from sources you trust: unpickling can run code.

## Other outputs

- **Rendered page** (`--output-render-path`, `<page>.jpg`): the image with the regions (blue), line polygons (green)
  and baselines (red) drawn on it; optionally the region numbers in reading order (`--output-render-order`) and the
  categories of non-text regions (`--output-render-category`).
- **Line images** (`--output-line-path`): every line crop, the straightened strip the OCR read, as
  `<page>-<line id>.jpg`. The export skips lines without a crop, for example when the cropper is limited to certain
  categories. If the path contains `lmdb`, the crops go into an LMDB database under the same keys. Both formats
  include crops from lines without a transcription.
- **Text of all lines** (`--output-transcriptions-file-path`): one file for the whole run, a line `<page>-<line id>.jpg
  <text>` for every line with text, which pairs with the line images.
- **Two-layer PDF** (`user_scripts/produce_2layer_pdf.py`): the page image with the recognized text as an invisible,
  searchable layer, made from the image and its PAGE XML.
- **Music** (`--output-musicxml-path`, `--output-midi-path`, or `user_scripts/export_music.py` from PAGE XML;
  `pero_ocr/music/`): pages recognized by a music model, exported to MusicXML and MIDI; `parse-folder` writes each
  format into its own folder, and a page without music gives no file. Staves read one by one (category `Notový zápis`)
  give `<page>.musicxml` and `<page>.mid`, plus a MIDI file per line. Piano systems read as LMX (category `pianoform`,
  from `PIANOFORM_MERGER`) give one piano score, `<page>.pianoform.musicxml` and `<page>.pianoform.mid`: the measures of
  the systems one after another in the order of the regions; a system whose LMX cannot be converted is left out with a
  warning.

### Resuming `parse-folder`

Rerun the same command with `-s` to retry incomplete pages. PAGE XML, ALTO, logits and rendered pages are written
individually and checked by their expected filenames. A page may have some outputs even if a later output failed.
When line crops, music or a combined transcription list are requested, every selected page is processed again.
Existing crops may cover only part of a page, a page without music has no music file to look for, and the
transcription list is rebuilt from the successful pages.

## Stability

The output files are pero-ocr's interface: services, digitization systems and scripts parse them. Every exporter is
therefore checked against committed golden files (`test/io/consistency/`), so any change to what is written shows up
in review, and a change of format is announced to the consumers (`docs/CONTRIBUTING.md`, "When a check fails").
