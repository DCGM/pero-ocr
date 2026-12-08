# OCR engines

The `[OCR]` stage reads line crops and adds transcriptions, logits and confidence scores to the lines. Both engines
expect crops at the model's training height. Set `[LINE_CROPPER] LINE_HEIGHT` to match `line_px_height` in the
[model JSON](../README.md#the-ocr-models-json). For model inputs, outputs and export, see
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
