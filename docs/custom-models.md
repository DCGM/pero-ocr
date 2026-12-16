# Your own OCR model

For whoever trains an OCR model and wants pero-ocr to run it: what the model gets as input, how pero-ocr calls it and
reads its output, how to export and describe it, and how to check that pero-ocr can run it. pero-ocr is the inference
package only; it has no training code, and any framework can train the model as long as the result follows this
page. A public training repository that does it is planned (#142).

The page covers the OCR models, CTC and transformer. Layout models and language models will follow (#138); until then
their interface is in `docs/architecture.md`, "The networks: what a model must provide".

Some requirements below are fixed choices of pero-ocr's code rather than properties a model needs; #141 collects them,
to make each general. Until then, a model has to follow them.

## What a model is

An OCR model is three things:

- **The network**, exported to TorchScript: one file for the GPU and one for the CPU ("Exporting", below).
- **Its json**, which names the file and says what the network was trained on: the crop height and the characters
  ("The json", below).
- **The engine configuration** (`config.ini`) that runs it: a layout model finds the lines, `[LINE_CROPPER]` cuts them
  out, `[OCR]` names the json ("Running it", below).

pero-ocr has two OCR engines, and a model is written for one of them:

- **CTC** (the default): the network reads the whole line at once and gives, for every position along the line, a
  score for each character and for a blank. pero-ocr takes the best character at every position, merges repeats and
  drops the blanks. Because every output belongs to a place in the line, pero-ocr can place the words of ALTO
  exactly and rescore the line with a language model.
- **Transformer** (`[OCR] METHOD = pytorch_ocr-transformer`): an encoder reads the line, a decoder then writes the text
  one character at a time. Its outputs belong to the decoding steps, not to places in the line, so ALTO word positions
  are only estimated (#103) and the language model decoder cannot use them.

A model has to read well what pero-ocr gives it at inference. Most models that load and still read badly were trained
on something else, so the input comes first.

## The input: line crops

pero-ocr never gives the network the page. The line cropper (`[LINE_CROPPER]`) cuts every text line out of the page as
a straight strip of fixed height, and the OCR engine reads the strips.

### Train on pero-ocr's crops

Let pero-ocr crop the training lines: then the model learns on exactly what it will read. From page images with PAGE
XML that holds the lines and their text (from pero-ocr, or from another tool):

```ini
# crop.ini: only the line cropper, with the settings of your model
[PAGE_PARSER]
RUN_LAYOUT_PARSER = no
RUN_LINE_CROPPER = yes
RUN_OCR = no
RUN_DECODER = no

[LINE_CROPPER]
INTERP = 2
LINE_SCALE = 1.0
LINE_HEIGHT = 40
```

```
parse-folder -c crop.ini -i images/ -x page_xml/ --output-line-path lines/ --output-transcriptions-file-path lines.txt
```

`lines/` then holds every line crop as `<page>-<line id>.jpg`, and `lines.txt` one row `<page>-<line id>.jpg <text>`
for every line with text. With a path containing `lmdb`, the crops of the lines with text go into an LMDB database
instead (`docs/input-and-output.md`, "Other outputs"). From Python, `EngineLineCropper(line_height=..., poly=...,
scale=...).crop(image, baseline, heights)` (`pero_ocr/core/crop_engine.py`) crops one line.

The crops are 8-bit images with three channels in OpenCV's order, **BGR**, also for a grayscale page.
The OCR engines reject crops whose array shape is different from `(line_px_height, width, 3)`.

- **Heights from the same source as at inference.** A line is cropped around its baseline, as high as its heights say
  (how far the text reaches above and below the baseline). pero-ocr's layout model gives every line its heights;
  lines drawn by hand or by another tool get heights estimated from their polygon, which can differ systematically. If
  the model will run after pero-ocr's layout model, take the lines of the training pages from it too, and put the text
  into them.
- **Augmentation** is up to the training, and heavy augmentation usually helps: the crop keeps its height, and its
  content is distorted in any way (geometry, proportions, colour, noise, blur). The model must read the plain crops
  well, since those are what it gets, so they stay part of the training data.

### The cropper settings belong to the model

The three settings of `[LINE_CROPPER]` decide what the model sees, so the values used for the training crops go into
every engine configuration that runs the model:

- `LINE_HEIGHT`: the height of the crop in pixels; the model's `line_px_height` (json) must be the same.
- `LINE_SCALE`: how much of the surroundings above and below the text the crop takes in: the line's heights are
  multiplied by it before the band around the baseline is scaled to `LINE_HEIGHT`. The width is scaled by the same
  factor, so the letters keep their proportions.
- `INTERP`: how the crop follows a curved baseline: the order of a polynomial fitted to its points, or 0 for a cubic
  interpolation through them.

See the [line cropper reference](../pero_ocr/core/README.md#line-cropper) for all parameters and defaults.

### What the engine does with the crops

This happens in the OCR engine, after the cropper, so cropping with pero-ocr does not include it; the training has to
do the same:

- The crops are sorted by width and read in batches of up to 32 lines.
- Every crop of a batch is put 32 px from the left edge of a black canvas. The canvas is as wide as the widest crop of
  the batch, rounded up to a multiple of 32, plus 32 px on each side; everything around the crop is black (0) (fixed
  in the code, #141).
  The network therefore sees a black margin of 32 px on the left and a black margin of 32 px or more on the right,
  which depends on the other lines of the batch.
- The values are divided by 255: the network gets floats from 0 to 1.
- CTC: a batch wider than 3840 px is cut to 3840 px (the engine prints a warning), so the end of a very long line is
  lost (#141).
- Transformer: a batch narrower than 1088 px is padded with black to 1088 px, with the content in the middle (#141).
  Lines wider than `max_line_width` (json) are split into parts of that width, overlapping by a quarter of it, the
  parts are read separately and their texts are joined where they overlap best. If no text overlap is found,
  both parts are kept in full along with their corresponding logit rows.

A model that reads a line differently depending on the black margin on its right reads it differently depending on the
other lines of the page. Train with a black margin of varying width on the right (and 32 px on the left), so the
margin does not matter; `check-ocr-model` shows whether it does ("Checking a model", below).

## The output: characters and logits

The `characters` of the json are the model's output classes in order: output `i` is `characters[i]`. Usually every
entry is one character; an entry can be a longer string, which is then written as a whole. The text is whatever the
model was trained to write: pero-ocr does not normalise it, so the Unicode form of the training texts (composed, NFC,
or decomposed, NFKD) is the form of the output. The optional `output_substitution_table` of the json maps the text
afterwards. See the [OCR model JSON reference](../pero_ocr/ocr_engine/README.md#ocr-model-json).

- No entry may be U+200B (zero-width space): pero-ocr uses it for the CTC blank, and the decoder rejects a model that
  has it among its characters (#141).
- The network returns **logits**: raw scores, before any softmax. pero-ocr turns them into probabilities itself
  (softmax), for the line confidence and the decoder. Returning log-probabilities works the same, with one catch: the
  logits are stored sparse, values whose probability is below 1e-4 are dropped, and a value of exactly 0.0 counts as
  dropped and is read back as -80 (#141). A log-probability of a certain character is exactly 0.0, so return the raw
  scores.
- The line confidence is computed from the logits (`pero_ocr/core/confidence_estimation.py`), so a model whose scores
  are well calibrated gives useful confidences. It is a quantile of the confidences of the line's characters, `0.33`
  unless the json sets `confidence_quantile`; a lower one follows the least certain characters.

## A CTC model

pero-ocr calls the network as `model(x)`, or as `model(x, embed_ids)` when the json has an `embed_id`.

| | |
|---|---|
| `x` | `float32`, `[lines, 3, line_px_height, width]`, BGR from 0 to 1; `width` is a multiple of 32, the crops padded as above |
| `embed_ids` | `int64`, `[lines]`: the same embedding index for every line (the json's `embed_id`) |
| returns | logits, `[lines, len(characters) + 1, width / 4]`; the last class is the blank |

- **Four pixels per output position.** Position `t` covers the columns `4t` to `4t + 3` of `x`, the padding included.
  pero-ocr relies on this to place ALTO words and to cut the padding off the stored logits; a network with another
  subsampling reads text, but every word position is wrong (#110, #141). Make the network's horizontal subsampling
  exactly 4 and its output length exactly `width / 4`.
- **The blank is the last class**, after all characters.
- **The input is always `float32`**, also on the GPU: a network exported in half precision must convert it itself
  (the transformer engine follows the model's dtype instead; #141).
- **Embeddings** (optional): a network trained on many writers or collections can learn an embedding per source,
  chosen by `embed_ids`. `embed_id` in the json is the index to use for every line; `"mean"` takes the last
  embedding of the network's `embeddings_layer` (an `nn.Embedding`), so a network that offers it keeps a general
  embedding there. `select-embed-id` is meant to choose the index that reads a document best (broken at the moment,
  #96).

## A transformer model

The json has `"exported": true`, and the TorchScript module has three exported methods (`@torch.jit.export`), which
pero-ocr calls in this order:

| call | input | returns |
|---|---|---|
| `encode(x)` | `x`: `[lines, 3, line_px_height, width]`, BGR from 0 to 1, `width` at least 1088, in the dtype of the module's first parameter or buffer (so a half-precision export gets half-precision input) | the encoded lines, any tensor |
| `adapt(encoded)` | what `encode` returned | what `decode_step` takes; `[positions, lines, features]` for beam search (`BEAM_SIZE` above 1 repeats it along the second axis, #141) |
| `decode_step(encoded, prefix)` | `prefix`: `int64`, `[lines, steps]`, the json's `prefix_tokens` if any, then the sentence boundary, then the symbols so far | logits of the next symbol, `[lines, len(characters) + 2]` |

The output classes after the characters:

- `len(characters)`: the **sentence boundary**. Every prefix starts with it (after the `prefix_tokens`, if the json has
  them), and a line ends when the model writes it.
- `len(characters) + 1`: an **ignored symbol**, dropped from the text.

pero-ocr writes the best symbol at every step (or keeps several hypotheses with `BEAM_SIZE`). It stops when every
line of the batch has ended, or after `max_decoded_seq_length` steps (json, 210 if not given): the text of one line,
or of one part of a split line, is cut after that many symbols, so set `max_line_width` so that a part never holds
more. A part is also what the model should have been trained on: lines up to `max_line_width` pixels wide.

Two more keys of the json serve models trained differently from pero-ocr's own:

- `prefix_tokens`: symbols of `characters` fed to the decoder before the sentence boundary, such as the dataset or
  direction tokens the model was trained with; exported models only.
- `token_separator`: for a model whose symbols are tokens of several characters (music in LMX), the text joins them
  with this separator, so that the tokens can be told apart; it must not be empty and must not occur in any symbol of
  `characters`, or the text cannot be split back into its tokens. The confidences are then computed per token. Such
  a model cannot set `max_line_width`: the parts of a split line are joined where their texts overlap character by
  character, which can cut a token apart.

The module must have at least one parameter or buffer, from which pero-ocr takes the dtype.

Without `"exported": true`, the checkpoint is a state dict of pero-ocr's own transformer
(`pero_ocr/ocr_engine/transformer.py`), built from the description in `net_name`; an exported module is the
recommended way.

## Exporting

- **TorchScript.** Export with `torch.jit.script(model.eval())` and `.save(path)`. Scripting keeps the control flow
  and works for any width; tracing (`torch.jit.trace`) records one run and can fix shapes or branches of it, so use it
  only for a network without control flow that depends on the input, and check the result at several widths.
  Export in `eval()` mode, so that dropout and batch normalisation behave as at inference.
- **No fixed device.** The network must create every tensor it makes itself on the device of its input
  (`device=x.device`, `torch.zeros_like(x)`), and never move tensors to a fixed device (`device="cuda"`,
  `.to("cuda:0")`, `.cuda()`, `.cpu()`). pero-ocr loads the file onto the chosen device, but a device written into the
  code stays: a model fixed to `cuda:0` fails on any other GPU (`--device cuda:1`), one fixed to `cpu` on every GPU.
  Tracing writes the device of the traced run into the code wherever that run created a tensor (e.g. the initial
  states of an `nn.LSTM`), even if the Python code did not name a device; scripting keeps what the code says.
  `check-ocr-model` finds a fixed device.
- **A version per device.** The `checkpoint` of the json is the GPU version (`model.pt`), the same name with `.cpu`
  appended the CPU version (`model.pt.cpu`); pero-ocr loads only the version for the device it runs on and never tries
  the other. Deliver the versions for the devices the model should run on: GPU only, CPU only, or both; on a device
  without its version, pero-ocr fails with an error that says so. For both devices from one export that runs on either
  (no fixed device, above; `float32`), deliver it under both names, as a copy or a hard link; a device-specific export
  (e.g. half precision for the GPU) needs a separate CPU export.
- **The torch version.** A TorchScript file loads in the torch that exported it and in newer ones, not in older ones,
  so the torch you export with decides which pero-ocr releases can run the model. Exporting with the torch of the
  current release's lock (`requirements/lock.txt`) is fine. A model that should also run on the legacy release 0.8.0
  (torch 2.4.1, `docs/dependencies.md`) has to be exported with torch 2.4.1. TorchScript is the format pero-ocr loads
  its models in; a change of it would come only with a future release, and this page would say how.
- **No state between calls.** The text of a line must depend only on that line: the network keeps nothing from one
  call to the next, and the padding does not change what it reads ("What the engine does with the crops", above).

`test/tiny_models.py` has the smallest working examples: `TinyCTC` and `TinyTransformer` follow this interface in a
few lines (with no learned weights), and `write_ctc()` and `write_transformer()` export them with their json.

## The json

```json
{
  "checkpoint": "./model.pt",
  "characters": [" ", "a", "b", "c"],
  "line_px_height": 40,
  "line_vertical_scale": 1.0,
  "net_name": "my_ctc_model"
}
```

- `checkpoint`: the GPU version, relative to the json's folder; the CPU version is the same name with `.cpu`
  appended (the checkpoint itself must not end with `.cpu`).
- `characters`, `line_px_height`: as above. `line_vertical_scale` must be there but is not used; `net_name` must be
  there and is only a name for an exported model (both could become optional, #141).
- A transformer adds `"exported": true` (a JSON boolean: a string such as `"false"` counts as true, #141) and usually
  `max_line_width`; a model of tokens adds `token_separator`; a CTC model with embeddings adds `embed_id`.

See the [OCR model JSON reference](../pero_ocr/ocr_engine/README.md#ocr-model-json) for the full list of keys.

## Running it

The model runs in an engine configuration with a layout model, for example the layout model of an engine that can be
downloaded (top `README.md`, "Available models") with the OCR sections replaced:

```ini
[LINE_CROPPER]
INTERP = 2
LINE_SCALE = 1.0
# the model's line_px_height
LINE_HEIGHT = 40

[OCR]
OCR_JSON = my_model/ocr_engine.json
# for a transformer:
# METHOD = pytorch_ocr-transformer
```

```
parse-folder -c config.ini -i images/ --output-xml-path page_xml/
```

How an engine configuration is built: `docs/architecture.md`, "The pipeline"; every option:
`pero_ocr/README.md`.

## Checking a model

`check-ocr-model` (`user_scripts/check_ocr_model.py`) tells whether pero-ocr can run a model, before it is put into an
engine:

```
check-ocr-model my_model/ocr_engine.json [--method transformer]
check-ocr-model my_model/ocr_engine.json --lines lines.txt --line-images lines/ --max-cer 2
```

It prints one line per check, `PASS`, `WARN` or `FAIL`, and exits with 1 if a check fails:

- **The json**: the required keys, the characters (no U+200B, no duplicates), the values; keys pero-ocr does not
  read, which are usually typos.
- **The files**: which versions the model has (a missing one is a warning: the model then runs only on the other
  device; neither is a failure); each version loads on its device: the CPU and, if there is one, the GPU (or the
  devices given with `--device`, e.g. `cpu,cuda:1`, where a missing version fails, or a free GPU claimed with
  `--claim-gpu`), through the same code as in an engine; their code fixes no device (the CPU version may fix `cpu`).
- **The network**: CTC, the shape of `model(x)` (characters + 1 classes, four pixels per position) at several widths;
  transformer, `encode`, `adapt` and `decode_step` and the shape of their result; the values are finite.
- **The engine** runs on crops of several widths, alone and in batches.
- **With line images** (`--lines`, in the format `parse-folder` writes, see "Train on pero-ocr's crops"): the CER of the
  model on them and the worst lines; whether every line reads the same alone as in a batch (otherwise the model
  depends on the padding); whether the CPU and the GPU read the lines the same. `--max-cer` makes a CER above it a
  failure.

Line images for the check are made the same way as training data, from pages the model was not trained on. Its
options: `pero_ocr/README.md`, "`check-ocr-model`".
