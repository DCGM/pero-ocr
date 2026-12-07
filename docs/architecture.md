# How pero-ocr works

For whoever wants to understand pero-ocr, use it from code, or change or extend it. The document goes from the general
to the detailed: the first two sections are enough to grasp the main point; the rest explains the parts and, at the
end, how to add an engine, an output format or a stage. How to install and run pero-ocr is in the top `README.md`;
the rules every change follows are in `docs/CONTRIBUTING.md`.

## The main point

pero-ocr turns the image of a document page into its text, with where every region, line and word lies on the page.
It is built for documents that are hard to read: historic prints, newspapers digitized from microfilm, handwriting.
It does it in a fixed sequence of steps:

1. **Layout**: find the text regions on the page and the text lines in them, and put the regions in reading order.
2. **Line cropping**: cut every line out of the page as a straight strip of fixed height, even when the line on the
   page is curved or tilted.
3. **OCR**: read every strip with a neural network, which gives the text of the line and, for every position in the
   strip, how likely each character is (the **logits**).
4. **Decoding** (optional): correct the uncertain lines from their logits with a language model.

The result is exported as PAGE XML, ALTO XML, the logits, line images or a rendered image.

What does the work is set by an **engine**: a configuration file (`config.ini`) and the model files it names. The same
code runs any engine; changing the documents to be read (print or handwriting, another script or language) means
changing the engine, not the code.

## The design in five ideas

- **One page object, passed through every step.** A `PageLayout` holds everything known about a page: regions, lines,
  crops, text, logits, confidences. Every step takes it, adds what it computes and hands it on; the steps know nothing
  about each other, only about the page. So processing can start at any step: from a PAGE XML that already has the
  lines (no layout needed), or from stored logits (decoding only), and the exporters only read the page object.
- **A line is a baseline with heights**, not a box: a polyline under the text plus how far the text reaches above and
  below it. That is what lets the cropper straighten curved and tilted lines, and what PAGE XML and ALTO store.
- **The configuration builds the pipeline.** Every section of `config.ini` is one step (a **stage**), and an option in
  it chooses the **engine** that does the work: `[LAYOUT_PARSER] METHOD = LAYOUT_CNN` builds the CNN layout engine.
  Several layout sections run one after the other (detection, then reading order, then post-processing).
- **Logits are kept, not only the text.** Confidences, language-model decoding and the positions of words in ALTO are
  all computed from the logits, and the logits can be saved and decoded again later without the image.
- **Models are TorchScript files.** pero-ocr loads every network as an exported TorchScript module and calls it through
  a fixed interface, so it needs no training code and any network with that interface can be used.

## The pipeline

```mermaid
flowchart LR
    image[page image] --> page
    xml[PAGE XML or ALTO] -.-> page
    logits[logits] -.-> page
    page([PageLayout]) --> layout

    subgraph parser ["PageParser.process_page()"]
        direction LR
        layout["[LAYOUT_PARSER_1..n]<br/>regions, lines,<br/>reading order"] --> cropper["[LINE_CROPPER]<br/>line crops"]
        cropper --> ocr["[OCR]<br/>text, logits"]
        ocr --> decoder["[DECODER]<br/>corrected text"]
        decoder --> conf["confidences<br/>of lines and page"]
    end

    conf --> out([PageLayout])
    out --> exporters["PAGE XML, ALTO, logits,<br/>render, line images"]
```

`PageParser` (`pero_ocr/document_ocr/page_parser.py`) is the pipeline. It is built from the whole configuration and
processes one page at a time: `page_layout = page_parser.process_page(image, page_layout)`.

- **`[PAGE_PARSER]`** switches the stages on: `RUN_LAYOUT_PARSER`, `RUN_LINE_CROPPER`, `RUN_OCR`, `RUN_DECODER`. A stage
  that is off is not even built.
- **Numbered sections.** `[LAYOUT_PARSER_1]`, `[LAYOUT_PARSER_2]`, ... run in the order of their numbers (as strings, so
  `_10` runs before `_2`, issue #96). Numbered `[LINE_CROPPER_<n>]` and `[OCR_<n>]` run in pairs, the cropper and then
  the OCR of each number, so that different line categories can be cropped and read by different engines.
- **After the stages** `PageParser` recomputes line confidences from available logits and clears both confidence fields
  on lines without logits. It warns about missing logits when OCR or decoding is enabled. It then applies
  `FILTER_CONFIDENT_LINES_THRESHOLD` if set and computes the page confidence.
- **Paths** in the configuration (models, the OCR json, the language model) are relative to the folder of
  `config.ini`, given to `PageParser` as `config_path`.
- **Every option** of every section, with its default, and the keys of the OCR model's json are listed in
  `pero_ocr/README.md`.

A typical engine:

```ini
[PAGE_PARSER]
RUN_LAYOUT_PARSER = yes
RUN_LINE_CROPPER = yes
RUN_OCR = yes
RUN_DECODER = no

# regions and lines
[LAYOUT_PARSER_1]
METHOD = LAYOUT_CNN
MODEL_PATH = layout/ParseNet.pt
# and the options of LAYOUT_CNN (below)

# reading order of the regions
[LAYOUT_PARSER_2]
METHOD = REGION_SORTER_SMART

[LINE_CROPPER]
INTERP = 2
LINE_SCALE = 1
LINE_HEIGHT = 40

[OCR]
OCR_JSON = ocr/engine.json
```

## The page: PageLayout, RegionLayout, TextLine

The data model is in `pero_ocr/core/layout.py`. Coordinates are in pixels of the page image, `(x, y)`.

| object | holds | filled by |
|---|---|---|
| `PageLayout` | `id`, `page_size` (height, width), `regions` in reading order, `confidence` | created by the caller (empty, or read from PAGE XML or ALTO); `confidence` by `PageParser` |
| `RegionLayout` | `id`, `polygon`, `category` (`text`, or another class such as a picture or a table), `lines` | layout |
| `TextLine` | `id`, `baseline`, `heights` (above, below the baseline), `polygon`, `category` | layout |
| | `crop` (the straightened line image) | line cropper |
| | `transcription`, `logits` (sparse, positions × characters), `characters` (what each logit column means), `logit_coords` (where in the logits the line lies) | OCR |
| | `transcription` corrected | decoder |
| | `character_confidences`, `transcription_confidence` | OCR, recomputed by `PageParser` |

- **Categories.** A region or line has a category; most stages take a `CATEGORIES` option and work only on lines of
  those categories (`PageLayout.lines_iterator(categories)`). Layout engines that detect text keep the non-text
  regions of the page as they are and the other way round (`layout_helpers.split_page_layout`), so a text detector and
  a detector of pictures and tables can run one after the other.
- **IDs.** Regions and lines get IDs (`r001`, `r001-l002`) that stay the same through every step and every export;
  the logits file is keyed by line ID.

## The stages

Every stage is a class in `page_parser.py` built by a factory from its config section. It reads its options there,
builds the engine that does the work, and runs it on the page: `process_page(image, page_layout) -> page_layout` (the
decoder works on the logits only: `process_page(page_layout)`).

### Layout: `[LAYOUT_PARSER]`

`METHOD` chooses the engine (`layout_parser_factory`); several sections run in a row. The engines are in
`pero_ocr/layout_engines/`.

| `METHOD` | what it does |
|---|---|
| `LAYOUT_CNN` | the main layout engine: a fully convolutional network (ParseNet) predicts maps of baselines, text heights and region borders; the engine turns them into lines and regions. Options: what to detect (`DETECT_REGIONS`, `DETECT_LINES`), resolution (`DOWNSAMPLE`, `ADAPTIVE_DOWNSAMPLE`, `MAX_MEGAPIXELS`), and refinements (`MERGE_LINES`, `ADJUST_HEIGHTS`, `ADJUST_BASELINES`, `MULTI_ORIENTATION`, ...) |
| `LAYOUT_YOLO` | regions as boxes from a YOLO detector (ultralytics), typically non-text classes; `LINE_CATEGORIES` makes one line of a box |
| `PIANOFORM_MERGER` | piano systems for a music OCR: replaces each pair of staff regions joined by a brace, which a YOLO detector finds, with one `pianoform` region with one line across it (`pianoform_systems.py`) |
| `REGION_SORTER_SMART`, `REGION_SORTER_NAIVE`, `REGION_SORTER_TRANSFORMER` | put the regions in reading order: by their geometry (columns, rows), or with a transformer network |
| `LINE_POSTPROCESSING` | adjusts the lines in their regions: stretches them to the region border, resamples them, takes heights from the region |
| `LAYOUT_POSTPROCESSING` | adjusts the regions: retraces them around their lines |
| `REGION_WHOLE_PAGE` | one region covering the whole page |
| `REGION_SIMPLE_THRESHOLD`, `LINES_SIMPLE_THRESHOLD` | model-free regions and lines from thresholding the page: one region around each blob of text, straight lines across a region at the bottom of each band of ink; older engines, kept as they are (#101) |
| `LINE_FILTER` | removes probably wrong lines after line detection: against the text direction an OrientationNet predicts, slivers of the neighbouring page at the page edges, all lines of a page whose longest line is short (#102) |

### Line cropper: `[LINE_CROPPER]`

`EngineLineCropper` (`pero_ocr/core/crop_engine.py`) samples the page along each line's baseline and maps the band
between its heights to a straight strip `LINE_HEIGHT` pixels high (`INTERP`: the order of the polynomial fitted to the
baseline, 0 for a cubic interpolation through its points; `LINE_SCALE`: scales the heights, so how much of the
surroundings the strip covers). The OCR network was trained on such strips, so the cropper's
settings belong to the OCR model, and a change of the crops changes what the model reads.

### OCR: `[OCR]`

`PageOCR` reads the OCR model's json (`OCR_JSON`): the TorchScript checkpoint, the crop height the network expects, its
characters, and optional settings (an embedding of the writing style, an output substitution table). It builds one of
two engines (`pero_ocr/ocr_engine/`):

- **CTC** (`PytorchEngineLineOCR`, the default): the network outputs, for every position along the line, the
  logits of every character plus a blank; the text is their best path. These logits are tied to positions in the line
  image, which is what ALTO word positions and the language model need.
- **Transformer** (`METHOD = pytorch_ocr-transformer`, `TransformerEngineLineOCR`): an encoder-decoder that writes the
  text character by character; long lines are read in overlapping parts and joined. Its logits belong to the decoding
  steps, not to positions in the image. A model whose symbols are tokens of several characters (music in LMX) has the
  json's `token_separator`, which joins them in the text; such lines get no confidence.

Both share `BaseEngineLineOCR` (`line_ocr_engine.py`), which pads and batches the crops by length, calls the network
and keeps the logits sparse (values with negligible probability are dropped). Line confidences are computed from the
logits (`pero_ocr/core/confidence_estimation.py`).

### Decoder: `[DECODER]`

`PageDecoder` (`page_parser.py`, decoders in `pero_ocr/decoding/`) decodes the logits of the lines again:

- `TYPE = GREEDY`: the best character at every position (what the OCR already gives);
- `TYPE = FAST-LOG-RAW`: a CTC prefix beam search (`BEAM_SIZE`), optionally with a character language model (`LM`,
  a TorchScript brnolm model). The beam search and final choice both weight the language model score by `LM_SCALE`.

`CONFIDENCE_THRESHOLD` decodes only the lines the OCR was unsure about; `CARRY_H_OVER` starts each line's language
model state from the line before. The decoder takes the characters from `[OCR] OCR_JSON`; it needs CTC logits, and since
it reads only the logits it can run on logits stored earlier, without the image.

## Output formats

Every format is read into and written from the `PageLayout` alone, by methods of the data model (`to_pagexml`,
`to_altoxml`, `save_logits`, `render_to_image` and their readers): PAGE XML, ALTO, logits, a rendered image, line
images, a two-layer PDF and music. What each holds, what is read back and the known flaws:
`docs/input-and-output.md`. The output files are pero-ocr's interface to the services and tools that use it, so the
exporters are guarded by golden files (`docs/testing.md`, "Consistency checks").

## Running it

- **`user_scripts/parse_folder.py`** (installed as `parse-folder`) processes a folder: for each page it reads the image
  and optionally its PAGE XML and logits, runs `PageParser`, and writes the outputs asked for. The options can also be
  set in the `[PARSE_FOLDER]` section of the configuration.
- **From Python**: build a `PageParser` from the configuration and call `process_page` with an image and a
  `PageLayout`; the top `README.md` has an example.
- **Other scripts** in `user_scripts/`: comparing the texts of PAGE XML files, merging OCR results, choosing the style
  embedding of a model.

The package:

| folder | holds |
|---|---|
| `pero_ocr/core/` | the data model and its IO (`layout.py`), the line cropper, confidences, force alignment |
| `pero_ocr/document_ocr/` | `PageParser` and the stage classes (`page_parser.py`), PDF production |
| `pero_ocr/layout_engines/` | the layout engines and their helpers |
| `pero_ocr/ocr_engine/` | the OCR engines |
| `pero_ocr/decoding/` | the decoders and the language model wrapper |
| `pero_ocr/utils/device.py` | how the torch device is chosen: the official choices `DeviceChoice` (auto, cpu, cuda; `DeviceSpec` adds the GPU number), `PageParser`'s default, the scripts' `--device` and the benchmark's GPUs (`benchmark/infer/infer.py`); claiming a free GPU with safe-gpu (`--claim-gpu`) is an extra outside them |
| `pero_ocr/utils/paths.py` | where pero-ocr finds the files its configs name: `compose_path` resolves a configured path against the config's folder (the OCR checkpoint against its json's), `model_path` then picks the version for the device: the GPU version (the configured name) on a GPU, the CPU version (the name + `.cpu`) on the CPU, never the other; every loader but YOLO's uses them |
| `pero_ocr/utils/config.py`, `pero_ocr/utils/jit.py` | `config_get_list` (a JSON list option of a config section); numba's `jit`, or a stand-in when numba is missing |
| `pero_ocr/music/` | the music export |
| `user_scripts/` | the command line tools |

## The networks: what a model must provide

pero-ocr loads its networks as TorchScript modules (the YOLO detector aside, which ultralytics loads) and calls only
the methods below, so any model exported to TorchScript with them works without a change of code. Images reach the networks with the channels in the order OpenCV
reads them (BGR) and, unless said otherwise, as float values from 0 to 1.

Every model is loaded in the version for the device it runs on (`pero_ocr/utils/paths.py`, `model_path`): on a GPU the file
the config or json names (its GPU version), on the CPU that name with `.cpu` appended (its CPU version). A model has
the versions its author delivered; the other device's file is never tried, and a missing version fails with an error
that says so. A name that itself ends with `.cpu` is refused. An export that runs on both devices is delivered under
both names (a copy or a hard link). The exception is the YOLO detector (`LAYOUT_YOLO`, `PIANOFORM_MERGER`): an
ultralytics `.pt` checkpoint holds no code and is always loaded on the CPU in float32 and then moved, so it is one file
for both devices.

| engine | called as | input | output |
|---|---|---|---|
| CTC OCR | `model(x)`, or `model(x, embed_ids)` | `docs/custom-models.md`, "A CTC model" | logits `[lines, characters + 1, width / 4]`, the blank last |
| transformer OCR (`exported: true`) | `encode(x)`, `adapt(encoded)`, then `decode_step(encoded, prefix)` once per character | `docs/custom-models.md`, "A transformer model" | logits of the next character `[lines, characters + 2]` |
| ParseNet (`LAYOUT_CNN`) | `model(x)` | `x`: `[1, 3, height, width]`, the page scaled down, padded to multiples of 64 | a pair whose first item is the maps `[1, 5, height, width]`: text height above and below the baseline (in map pixels), baseline probability, baseline end points, region borders |
| region sorter (`REGION_SORTER_TRANSFORMER`) | `model(boxes, query_types, image)` | `boxes`: `[1, MAX_BBOX_COUNT, 4]` float, each region's `left, top, right, bottom` relative to the page size (0 to 1), zero padded; `query_types`: `[1, MAX_BBOX_COUNT]` int64, region or padding; `image`: `[1, 3, h, w]` uint8, the page resized to the configured size | `[MAX_BBOX_COUNT, MAX_BBOX_COUNT]` scores of which region follows which; the order is the most likely path through them |
| language model (`[DECODER] LM`) | a brnolm model exported to TorchScript (brnolm's `torchscript_export`; pero-ocr loads its parts straight onto the device, `decoding_itf.torchscript_import`): `model.init_hidden(batch)`, `model(x, h)`, `decoder(h)`, and its `vocab` | `x`: `[batch, 1]` int64, the next character as an index of `vocab` (characters, with `</s>` and the line start); `h`: the state | `model` returns the new state, `decoder` the log-probabilities of the next character over `vocab` |

What an OCR model gets as input, how it must be trained, exported and described, and how to check it
(`check-ocr-model`): `docs/custom-models.md`. The tiny models of the tests (`test/tiny_models.py`) implement each of these
interfaces in a few lines; they are the smallest working examples.

## Extending pero-ocr

Every extension follows the rules in `docs/CONTRIBUTING.md`; above all, a new engine gets engine tests and a
consistency check, its outputs must not depend on the pages processed before it, and the documents that describe what
it changes are updated with it: a new option in `pero_ocr/README.md`, a new engine or network here, a new format in
`docs/input-and-output.md`.

### A new model for an existing engine

Needs no code. A new CTC or transformer network is trained on pero-ocr's line crops, exported to TorchScript with the
interface the engine calls and described by its json: `docs/custom-models.md`, which also says how to check it. A new
ParseNet or region sorter is exported with the interface in "The networks", above, and named by `MODEL_PATH`. The
engine configuration then points to it.

### A new layout engine

1. The engine itself in `pero_ocr/layout_engines/`: it works on the image and the layout and knows nothing about
   configuration.
2. A stage class in `page_parser.py` with `__init__(self, config, [device,] config_path='')`, which reads the options
   from its section (model paths through `compose_path(..., config_path)`), and `process_page(self, img, page_layout)`,
   which returns the page. It respects `CATEGORIES` and leaves the regions it does not handle as they are
   (`split_page_layout` and `merge_page_layouts`).
3. Its `METHOD` in `layout_parser_factory`.
4. Tests: the engine in `test/engines/`, the `METHOD` in `test/stages/`, a consistency check with a tiny stand-in of its
   model, and its row in `test/engines/README.md`.

### A new OCR engine

For a network that cannot be called like the existing ones: a subclass of `BaseEngineLineOCR` in
`pero_ocr/ocr_engine/` that loads the network and implements `run_ocr(batch)`, returning the texts and the logits of a
padded batch of crops (and `net_subsampling`, the crop pixels per logit position). `PageOCR` chooses it by `METHOD`. If
its logits are not tied to positions in the line, as with the transformer, ALTO words and the language model decoder
cannot use them. Tests as for a layout engine, with a tiny TorchScript model in `test/tiny_models.py`.

### A new decoder

A class in `pero_ocr/decoding/decoders.py` that takes the log-probabilities of a line and returns hypotheses
(`best_hyp()`), and its `TYPE` in `decoder_factory` (`decoding_itf.py`).

### A new output format

1. Methods of the data model in `layout.py`: `PageLayout.to_<format>()` (and `from_<format>()` if it can be read
   back), built only from what the page object holds.
2. An option in `parse_folder.py` (`--output-<format>-path` and its `[PARSE_FOLDER]` key) and its writing in
   `Computator`.
3. Tests in `test/io/` (export, import, round trip) and a golden file in `test/io/consistency/`.

### A new stage

Rarely needed: anything that works on the layout fits a layout engine, and anything on the text or logits after OCR
fits the decoder. A genuinely new kind of step needs its `RUN_<STAGE>` switch and its section in `PageParser`, a
factory, its place in `PageParser.process_page`, and tests in `test/stages/` and `test/page_parser/`.
