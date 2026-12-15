# OCR engines

The `[OCR]` stage reads line crops and adds transcriptions, logits and confidence scores to the lines. Both engines
expect crops at the model's training height. Set the [cropper's `LINE_HEIGHT`](../core/README.md#line-cropper)
to match `line_px_height` in the [model JSON](#ocr-model-json). For model inputs, outputs and export, see
[Your own OCR model](../../docs/custom-models.md).

## Shared settings

| option | default | meaning |
|---|---|---|
| `METHOD` | `pytorch_ocr` | choose [CTC](#pytorch_ocr) or [transformer OCR](#pytorch_ocr-transformer) |
| `OCR_JSON` | required | path to the model's JSON |
| `CATEGORIES` | all | line categories to read |
| `USE_CPU` | `no` | run the model on the CPU |
| `SUBSTITUTE_OUTPUT` | `yes` | apply the model JSON's `output_substitution_table` to the transcriptions |
| `SUBSTITUTE_OUTPUT_ATOMIC` | `yes` | if any selected line cannot be substituted, keep all selected lines' unsubstituted text. With `no`, keep only that line's unsubstituted text |
| `UPDATE_TRANSCRIPTION_BY_CONFIDENCE` | `no` | when several OCR sections read the same line, replace its recognition result only if the new confidence is higher or the previous confidence is missing or zero |

## `pytorch_ocr`

The CTC engine reads each crop with a TorchScript model. It takes the highest-scoring label at each position,
collapses consecutive repeats and removes CTC blanks to form the text. Its logits are tied to positions in the
line image, so they can be used for word placement in ALTO and for CTC decoding.

This method uses the shared settings above. The padded input has a fixed width limit, so an exceptionally long
crop can be truncated. See [crop preprocessing](../../docs/custom-models.md#what-the-engine-does-with-the-crops).

## `pytorch_ocr-transformer`

Encodes the crop and writes the transcription one token at a time. When the model JSON sets `max_line_width`,
the engine reads longer crops in overlapping parts and joins the texts. The logits describe decoding steps,
so CTC decoding and ALTO word alignment cannot use them as position scores.

Beam search settings apply to exported TorchScript transformer models.

| option | default | meaning |
|---|---|---|
| `BEAM_SIZE` | `1` | number of candidate sequences kept during transformer decoding. A width of one uses greedy decoding |
| `BEAM_MERGING` | `best` | how to turn the beam into one transcription. `best` uses the top hypothesis, and `cn` (also `confusion_network`) combines hypotheses in a confusion network |

## OCR model JSON

`OCR_JSON` points to a file with these keys.

| key | required | meaning |
|---|---|---|
| `checkpoint` | yes | the model's GPU version, relative to the json's folder; its CPU version is that name with `.cpu` appended (see [model file conventions](../README.md#how-the-configuration-is-read)); must not end with `.cpu` itself |
| `characters` | yes | the model's characters, in the order of its outputs (without the CTC blank) |
| `line_px_height` | yes | the crop height the model was trained on |
| `line_vertical_scale` | yes | read, not used |
| `net_name` | yes | the network's name; for a transformer that is not exported, its definition as JSON (`dim_model`, `dim_ff`, `heads`, `encoder_layers`, `decoder_layers`, `conv_subsampling`, ...) |
| `exported` | no | transformer: `true` if `checkpoint` is a TorchScript export, otherwise a state dict built from `net_name` |
| `embed_id` | no | the writing-style embedding to use: its index, or `mean` (the last one) |
| `embed_num` | no | the number of embeddings; read, not used |
| `max_line_width` | no | transformer: longer crops are read in overlapping parts of this width (pixels) |
| `max_decoded_seq_length` | no | transformer: the most symbols decoded for a line, `210` if not given |
| `token_separator` | no | transformer: the decoded symbols are joined with it, for models whose symbols are tokens of several characters (music in LMX); it must not be empty then, as the empty default stands for a model of single characters, and must not occur in any symbol of `characters`. The confidences of such lines are computed per token; the separator is not stored in PAGE XML. Not together with `max_line_width`, whose parts are joined character by character |
| `prefix_tokens` | no | exported transformer: symbols of `characters` fed to the decoder before the start token, such as the dataset or direction tokens the model was trained with |
| `confidence_quantile` | no | the line confidence is this quantile of the confidences of its characters (or tokens), `0.33` if not given; a lower one follows the least certain of them |
| `output_substitution_table` | no | a dictionary of substitutions applied to the text (see [shared settings](#shared-settings)) |
