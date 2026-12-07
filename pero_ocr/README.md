# Configuration reference

Every option pero-ocr reads from an engine's `config.ini` and from an OCR model's json, with its default: first what
is needed to process pages with an engine that is already set up, then the sections that make up the engine. What the
stages and engines do and how they fit together is in `docs/architecture.md`; this file is the list to look things up
in.

## Processing pages: `parse-folder` and `[PARSE_FOLDER]`

With an engine ready, this is all that is needed: `parse-folder -c <engine>/config.ini -i <images> --output-xml-path
<output>` (`user_scripts/parse_folder.py`) processes every page of a folder with the engine. The inputs and outputs are
set on the command line or in the `[PARSE_FOLDER]` section of the configuration; the command line takes precedence.
The paths are relative to the working directory.

| option | command line | meaning |
|---|---|---|
| `INPUT_IMAGE_PATH` | `-i` | the folder of page images; every file with an extension other than `.xml` and `.logits` is read |
| `INPUT_XML_PATH` | `-x` | the folder of input PAGE XML, `<page>.xml`; without images, the pages to process are listed from here |
| `INPUT_LOGIT_PATH` | `--input-logit-path` | the folder of input logits, `<page>.logits` (only with `INPUT_XML_PATH`) |
| `OUTPUT_XML_PATH` | `--output-xml-path` | write PAGE XML |
| `OUTPUT_ALTO_PATH` | `--output-alto-path` | write ALTO XML |
| `OUTPUT_LOGIT_PATH` | `--output-logit-path` | write logits |
| `OUTPUT_RENDER_PATH` | `--output-render-path` | write the page with its layout drawn on it |
| `OUTPUT_RENDER_ORDER` | `--output-render-order` | number the regions in reading order in the render; the flag enables this, and omitting it uses the config (default `no`) |
| `OUTPUT_RENDER_CATEGORY` | `--output-render-category` | label non-text regions with their categories in the render; the flag enables this, and omitting it uses the config (default `no`) |
| `OUTPUT_LINE_PATH` | `--output-line-path` | [export available line crops](../docs/input-and-output.md#other-outputs) as JPEGs, or into an LMDB if the path contains `lmdb` |
| `LOGGING_LEVEL` | | `WARNING` by default |

Only on the command line:

| option | meaning |
|---|---|
| `-c`, `--config` | the engine's `config.ini` (required) |
| `-s`, `--skip-processed` | skip the pages already written to every output folder asked for (PAGE XML, logits, render). If no pages remain, exit successfully and leave existing outputs in place |
| `--skipp-missing-xml` | with `-x`, skip the images that have no PAGE XML |
| `--output-transcriptions-file-path` | write the text of every line to one file: `<page>-<line id>.jpg <text>` per line |
| `--word-splitters` | the characters that mark a word hyphenated at a line end, as one string (e.g. `-`); ALTO then gives both parts the whole word (`SUBS_CONTENT`). Not set: no word is joined (`PageLayout.to_altoxml` itself defaults to `-`) |
| `--device` | `auto` (default: the first visible GPU, otherwise the CPU), `cpu`, `cuda` (the first visible GPU) or `cuda:N` (GPU N, numbered as `CUDA_VISIBLE_DEVICES` shows them); an explicit choice that cannot be met fails. With `auto` on the CPU, a model that has a GPU version is run on the CPU with a warning. **A service should run with `--device cuda`** (or `cuda:N`): if the machine loses its GPU, it then fails instead of going on, unnoticed, on the CPU. The same in `select_embed_id.py` (`pero_ocr/utils/device.py`) |
| `--claim-gpu` | claim a GPU that no process uses and run on it, for machines shared with other jobs: needs safe-gpu (`pip install "pero-ocr[safe-gpu]"`); not together with `--device`. The same in `select_embed_id.py` |
| `--process-count` | pages processed in parallel processes; works mostly for line cropping only |

## Checking an OCR model: `check-ocr-model`

`check-ocr-model <ocr_engine.json>` (`user_scripts/check_ocr_model.py`) checks whether pero-ocr can run an OCR model:
its json, its files, what the network returns, and the engine on test crops; with line images, also the CER. It prints
`PASS`, `WARN` or `FAIL` per check and exits with 1 if a check fails. What it checks and why: `docs/custom-models.md`,
"Checking a model".

| option | meaning |
|---|---|
| `--method` | `ctc` (default) or `transformer`: the engine that runs the model (`[OCR] METHOD`) |
| `--lines` | line images to read: a file with `<image> <text>` per line, as `--output-transcriptions-file-path` of `parse-folder` writes it; reports the CER and the worst lines |
| `--line-images` | the folder of the line images (default: the folder of `--lines`), as `--output-line-path` of `parse-folder` writes it |
| `--device` | the devices to check the model on, comma-separated, each as `--device` of `parse_folder.py` (`auto`, `cpu`, `cuda`, `cuda:N`), e.g. `cpu,cuda:1`; a device that is not there fails the check. Default: the CPU, and the first GPU if one is visible. With `--lines`, every device's reading is compared with the first one's |
| `--claim-gpu` | check on the CPU and on a GPU that no process uses, claimed with safe-gpu (`pip install "pero-ocr[safe-gpu]"`), as `--claim-gpu` of `parse_folder.py`; not together with `--device` |
| `--max-cer` | fail if the CER on `--lines` is above this, in percent |

## How the configuration is read

The configuration is read with Python's `configparser`:

- **Booleans** are `yes` / `no` (also `true` / `false`, `on` / `off`, `1` / `0`). A boolean that is not set counts as
  `no` unless a default is given below.
- **Lists** are JSON: `CATEGORIES = ["text", "logo"]`.
- **Paths** (`MODEL_PATH`, `OCR_JSON`, `LM`) are relative to the folder of `config.ini` (the `config_path` given to
  `PageParser`); absolute paths are used as they are. The paths in `[PARSE_FOLDER]` are relative to the working
  directory (above).
- **Required** options have no default: an engine without them fails to build or to run.
- **`USE_CPU = yes`** runs that section's network on the CPU whatever device `PageParser` was given.
- **Model files**: a model runs on a GPU from the file `MODEL_PATH`, `LM` or the OCR json's `checkpoint` names (its GPU
  version), on the CPU from that name with `.cpu` appended (its CPU version), and from nothing else: a model without the
  version for its device fails with an error that says so, a name ending with `.cpu` is refused. An export that runs on
  both devices is delivered under both names (a copy or a hard link). The YOLO detectors of `LAYOUT_YOLO` and
  `PIANOFORM_MERGER` are the exception: one file for both devices (`pero_ocr/utils/paths.py`).
- **`CATEGORIES`** limits a section to the lines (or regions) of those categories; not set, or empty, means all. A line
  without a category passes every filter (issue #96).

## `[PAGE_PARSER]`

Required: `PageParser` fails on a configuration without it.

| option | default | meaning |
|---|---|---|
| `RUN_LAYOUT_PARSER` | `no` | run the `[LAYOUT_PARSER]` sections |
| `RUN_LINE_CROPPER` | `no` | run the `[LINE_CROPPER]` sections |
| `RUN_OCR` | `no` | run the `[OCR]` sections |
| `RUN_DECODER` | `no` | run `[DECODER]` |
| `FILTER_CONFIDENT_LINES_THRESHOLD` | `-1` (off) | after all stages, drop the lines whose transcription confidence is not above this value (lines without a confidence stay) |
| `TORCHSCRIPT_FUSER` | not set (torch's default, on) | `no` turns off TorchScript's tensor-expression fuser for the whole process, so that a model's output on the GPU does not depend on the inputs processed before it (#96) |

**Numbered sections.** `[LAYOUT_PARSER]`, `[LINE_CROPPER]` and `[OCR]` can also be given as `[LAYOUT_PARSER_1]`,
`[LAYOUT_PARSER_2]`, ...; an unnumbered section runs first, then the numbered ones in the order of their numbers taken
as strings (`_10` before `_2`, #96). If both the unnumbered section and its `_0` section are present, both run and
the parser logs a warning. `[LINE_CROPPER_<n>]` and `[OCR_<n>]` run in pairs by number. `[DECODER]` is a single
section.

## `[LAYOUT_PARSER]`

`METHOD` (required) chooses the engine; the other options depend on it.

### `METHOD = LAYOUT_CNN`

Regions and lines from ParseNet (`pero_ocr/layout_engines/cnn_layout_engine.py`).

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the ParseNet TorchScript model |
| `DOWNSAMPLE` | required | the factor the page is scaled down by before the network |
| `ADAPTIVE_DOWNSAMPLE` | `yes` | measure the text height on the first pass and run again at a downsample that suits it; the downsample found is kept for the next page (#96) |
| `MAX_MEGAPIXELS` | required | the page is scaled down further if the network input would be larger |
| `DETECTION_THRESHOLD` | required | the value of the baseline map (after subtracting line ends) above which a pixel counts as a baseline; also used by `ADJUST_BASELINES` |
| `DETECT_REGIONS` | `no` | replace the page's regions by detected ones |
| `DETECT_LINES` | `no` | replace the lines of the regions by detected ones |
| `MULTI_ORIENTATION` | `no` | also detect on the page rotated by 90 and 270 degrees |
| `MERGE_LINES` | `no` | merge lines of a region that continue each other |
| `DETECT_STRAIGHT_LINES_IN_REGIONS` | `no` | replace the lines of each region by straight lines detected in it |
| `ADJUST_HEIGHTS` | `no` | recompute every line's heights from the network's height maps |
| `ADJUST_BASELINES` | `no` | refine every baseline on the network's maps |
| `CATEGORIES` | all | the lines `ADJUST_HEIGHTS` and `ADJUST_BASELINES` apply to |
| `LINE_END_WEIGHT` | `1.0` | how much the line-end map is subtracted from the baseline map, which splits lines that touch end to end |
| `VERTICAL_LINE_CONNECTION_RANGE` | `5` | baseline pixels this close vertically (in map pixels) are joined into one line |
| `SMOOTH_LINE_PREDICTIONS` | `yes` | smooth the baseline map (3×3 mean) before lines are traced |
| `PARAGRAPH_LINE_THRESHOLD` | `0.3` | neighbouring lines whose penalty (distance, region separators between them) is below this value fall into one region |
| `USE_CPU` | `no` | |

### `METHOD = LAYOUT_YOLO`

Regions as boxes from a YOLO detector (ultralytics, which has to be installed).

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the YOLO model |
| `DETECTION_THRESHOLD` | required | the detection confidence boxes must reach |
| `IMAGE_SIZE` | the model's | the input size: an integer, or a list `[height, width]` |
| `CATEGORIES` | all | the classes kept as regions |
| `LINE_CATEGORIES` | none | the classes whose box also becomes one line of its region |
| `USE_CPU` | `no` | |

The page's text regions keep their IDs, including IDs from imported PAGE XML. The detected regions replace the other
regions and receive IDs starting after the largest `r<number>` prefix among the retained text regions, or at `r000` if
none has that prefix.

### `METHOD = PIANOFORM_MERGER`

Piano systems for a music OCR (`pero_ocr/layout_engines/pianoform_systems.py`): every pair of staff regions joined by a
brace, which a YOLO detector finds (ultralytics, which has to be installed), is replaced by one region of category
`pianoform` with one line across it. A staff belongs to a brace when its centre lies within the brace box extended by
30 % of its height up and down. A brace with another number of staves than two is skipped, and so is a staff already
joined by a more confident brace. The system takes the place of its upper staff among the page's regions.

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the YOLO model of the braces |
| `DETECTION_THRESHOLD` | required | the detection confidence braces must reach |
| `IMAGE_SIZE` | the model's | the input size: an integer, or a list `[height, width]` |
| `STAFF_CATEGORY` | `Notový zápis` | the category of the staff regions |
| `USE_CPU` | `no` | |

The staves come from an earlier section, e.g. `LAYOUT_YOLO`. The music export (`user_scripts/export_music.py`) joins the
systems of a page in the order of the regions, so sort the staves before this section (`REGION_SORTER_SMART` with
`CATEGORIES = ["Notový zápis"]`): the systems overlap a little, and a sorter after it puts them in the wrong order.
Known limit: staves are paired by their vertical position only, so systems in two columns side by side are not joined.

### `METHOD = REGION_SORTER_SMART`, `REGION_SORTER_NAIVE`, `REGION_SORTER_TRANSFORMER`

Put the regions in reading order.

| method | option | default | meaning |
|---|---|---|---|
| `REGION_SORTER_SMART` | `CATEGORIES` | all | the regions to order; the others are left as they are |
| | `FakeIntersectionParameter` | `0.1` | an overlap counts only when it exceeds this fraction of both regions' widths (for columns) or heights (for rows) |
| `REGION_SORTER_NAIVE` | `CATEGORIES` | all | as above |
| | `ImageWidthDenominator` | `10` | cluster regions by their left edges with a distance threshold of page width / this value |
| `REGION_SORTER_TRANSFORMER` | `MODEL_PATH` | required | the reading-order TorchScript model |
| | `MAX_BBOX_COUNT` | required | how many regions the model sees; the others follow in their order |
| | `IMAGE_WIDTH`, `IMAGE_HEIGHT` | required | the size of the page image given to the model |
| | `USE_CPU` | `no` | only the exact value `yes` counts |

### `METHOD = LINE_POSTPROCESSING`

| option | default | meaning |
|---|---|---|
| `STRETCH_LINES` | required | extend each baseline at both ends by this many pixels (`0`: not at all), or `max`: to the region border |
| `RESAMPLE_LINES` | `no` | resample the baselines to evenly spaced points |
| `HEIGHTS_FROM_REGIONS` | `no` | keep one line per nonempty region and take its heights from the region |

### `METHOD = LAYOUT_POSTPROCESSING`

| option | default | meaning |
|---|---|---|
| `RETRACE_REGIONS` | `no` | redraw each region's polygon around its lines and keep the polygon of a region without lines |

### Other methods

| method | options |
|---|---|
| `REGION_WHOLE_PAGE` | none: one region covering the page |
| `REGION_SIMPLE_THRESHOLD` | none |
| `LINES_SIMPLE_THRESHOLD` | `ADAPTIVE_THRESHOLD`, `BLOCK_SIZE`, `MINIMUM_LENGTH` (in effect a minimum region width: every line spans its region), `IGNORED_BORDER_PIXELS`, no defaults |
| `LINE_FILTER` | `FILTER_DIRECTIONS` (with `MODEL_PATH`), `FILTER_INCOMPLETE_PAGES`, `FILTER_PAGES_WITH_SHORT_LINES` (with `LENGTH_THRESHOLD`), `CATEGORIES`, `USE_CPU`; a filter left out is off |

The last three are older engines (#101, #102).

## `[LINE_CROPPER]`

| option | default | meaning |
|---|---|---|
| `LINE_HEIGHT` | required | the height of the crops in pixels; must be what the OCR model expects (`line_px_height` in its json) |
| `LINE_SCALE` | required | scales the line heights: how much of the surroundings above and below the text the crop covers |
| `INTERP` | `0` | the order of the polynomial fitted to the baseline; `0`: a cubic interpolation through its points |
| `CATEGORIES` | all | the lines to crop |

A line that cannot be cropped gets a black crop and a warning.

## `[OCR]`

| option | default | meaning |
|---|---|---|
| `OCR_JSON` | required | the OCR model's json (below) |
| `METHOD` | `pytorch_ocr` | `pytorch_ocr` for a CTC model or `pytorch_ocr-transformer` for a transformer model. Other values raise a configuration error. |
| `CATEGORIES` | all | the lines to read |
| `SUBSTITUTE_OUTPUT` | `yes` | apply the model's `output_substitution_table` to the text |
| `SUBSTITUTE_OUTPUT_ATOMIC` | `yes` | if a line cannot be substituted, keep the text of all lines unsubstituted (`no`: only that line's) |
| `UPDATE_TRANSCRIPTION_BY_CONFIDENCE` | `no` | replace a line's text only if the new one is more confident; for running several OCR sections on the same lines |
| `BEAM_SIZE` | `1` | transformer only: beam search width |
| `BEAM_MERGING` | `best` | transformer only: how the beams are merged, `best` or `cn` (a confusion network) |
| `USE_CPU` | `no` | |

### The OCR model's json

| key | required | meaning |
|---|---|---|
| `checkpoint` | yes | the model's GPU version, relative to the json's folder; its CPU version is that name with `.cpu` appended ("Model files", above); must not end with `.cpu` itself |
| `characters` | yes | the model's characters, in the order of its outputs (without the CTC blank) |
| `line_px_height` | yes | the crop height the model was trained on |
| `line_vertical_scale` | yes | read, not used |
| `net_name` | yes | the network's name; for a transformer that is not exported, its definition as JSON (`dim_model`, `dim_ff`, `heads`, `encoder_layers`, `decoder_layers`, `conv_subsampling`, ...) |
| `exported` | no | transformer: `true` if `checkpoint` is a TorchScript export, otherwise a state dict built from `net_name` |
| `embed_id` | no | the writing-style embedding to use: its index, or `mean` (the last one) |
| `embed_num` | no | the number of embeddings; read, not used |
| `max_line_width` | no | transformer: longer crops are read in overlapping parts of this width (pixels) |
| `max_decoded_seq_length` | no | transformer: the most symbols decoded for a line, `210` if not given |
| `token_separator` | no | transformer: the decoded symbols are joined with it, for models whose symbols are tokens of several characters (music in LMX); it must not be empty then, as the empty default stands for a model of single characters. Such lines get no confidence, which is computed per character; the separator is not stored in PAGE XML |
| `prefix_tokens` | no | exported transformer: symbols of `characters` fed to the decoder before the start token, such as the dataset or direction tokens the model was trained with |
| `output_substitution_table` | no | a dictionary of substitutions applied to the text (see `SUBSTITUTE_OUTPUT`) |

## `[DECODER]`

| option | default | meaning |
|---|---|---|
| `TYPE` | required | `GREEDY` or `FAST-LOG-RAW` (CTC prefix beam search) |
| `BEAM_SIZE` | required for `FAST-LOG-RAW` | beam width |
| `LM_SCALE` | required for `FAST-LOG-RAW` | weight of the language model |
| `LM` | none | `FAST-LOG-RAW`: the language model (brnolm, TorchScript) |
| `INSERTION_BONUS` | `0.0` | `FAST-LOG-RAW`: bonus per character, against too short outputs |
| `CONFIDENCE_THRESHOLD` | decode every line | decode only the lines whose least likely character is not above this probability; the others keep the OCR text |
| `CARRY_H_OVER` | `no` | start each line's language model state from the line before (across pages too, #96) |
| `CATEGORIES` | all | the lines to decode |
| `USE_CPU` | `no` | |

The decoder takes the characters from `[OCR] OCR_JSON` (so a configuration with numbered OCR sections cannot use it,
#96) and needs CTC logits.
