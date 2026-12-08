# Configuration reference

Find the options for `config.ini` and the OCR model's JSON here. Each engine's README documents its own
parameters. For how the stages fit together, see the [architecture guide](../docs/architecture.md).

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
| `-s`, `--skip-processed` | skip pages with all requested PAGE XML, ALTO, logits and renders present. Runs exporting crops or a combined transcription list process every page |
| `--skipp-missing-xml` | with `-x`, skip the images that have no PAGE XML |
| `--output-transcriptions-file-path` | write the text of every line to one file: `<page>-<line id>.jpg <text>` per line |
| `--word-splitters` | the characters that mark a word hyphenated at a line end, as one string (e.g. `-`); ALTO then gives both parts the whole word (`SUBS_CONTENT`). Not set: no word is joined (`PageLayout.to_altoxml` itself defaults to `-`) |
| `--device` | `auto` (default: the first visible GPU, otherwise the CPU), `cpu`, `cuda` (the first visible GPU) or `cuda:N` (GPU N, numbered as `CUDA_VISIBLE_DEVICES` shows them); an explicit choice that cannot be met fails. With `auto` on the CPU, a model that has a GPU version is run on the CPU with a warning. **A service should run with `--device cuda`** (or `cuda:N`): if the machine loses its GPU, it then fails instead of going on, unnoticed, on the CPU. The same in `select_embed_id.py` (`pero_ocr/utils/device.py`) |
| `--claim-gpu` | claim a GPU that no process uses and run on it, for machines shared with other jobs: needs safe-gpu (`pip install "pero-ocr[safe-gpu]"`); not together with `--device`. The same in `select_embed_id.py` |
| `--process-count` | pages processed in parallel processes; works mostly for line cropping only |

A page failure is reported and the batch continues. The command exits with status 1 if any attempted page fails and
with status 0 when all attempted pages succeed or no pages need processing.
The [output documentation](../docs/input-and-output.md#resuming-parse-folder) explains how to resume partial batches.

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
  both devices is delivered under both names (a copy or a hard link). `LAYOUT_YOLO` is the exception: one file for both
  devices (`pero_ocr/utils/paths.py`).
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

See the [layout engine reference](layout_engines/README.md) for each `METHOD` and its options.

## `[LINE_CROPPER]`

| option | default | meaning |
|---|---|---|
| `LINE_HEIGHT` | required | the height of the crops in pixels; must be what the OCR model expects (`line_px_height` in its json) |
| `LINE_SCALE` | required | scales the line heights: how much of the surroundings above and below the text the crop covers |
| `INTERP` | `0` | the order of the polynomial fitted to the baseline; `0`: a cubic interpolation through its points |
| `CATEGORIES` | all | the lines to crop |

A line that cannot be cropped gets a black crop and a warning.

## `[OCR]`

See the [OCR engine reference](ocr_engine/README.md) for CTC and transformer methods and shared settings.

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
| `output_substitution_table` | no | a dictionary of substitutions applied to the text (see `SUBSTITUTE_OUTPUT`) |

## `[DECODER]`

See the [decoder reference](decoding/README.md) for each `TYPE` and its options.
