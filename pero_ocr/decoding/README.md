# Decoders

The `[DECODER]` stage uses CTC logits to replace line transcriptions. It can run after CTC OCR or on
[stored logits](../../docs/input-and-output.md#logits). Each line's character list identifies its logit columns,
so different OCR sections can supply different alphabets. Decoder-only runs with per-line character metadata need no
OCR section.

The decoder cannot tell transformer logits from CTC logits (#141). A config is refused when the decoder's
`CATEGORIES` overlap those of a transformer OCR section, or when a transformer section reads all categories. A line
without a category passes every filter, so the transformer and the decoder both reach it: in a pipeline with a
transformer section, give every line a category. Do not decode stored transformer logits.

For legacy logits without character metadata, provide a matching CTC `OCR_JSON` in `[OCR]` or in a sole numbered
CTC OCR section. If several CTC OCR sections are configured, `[OCR]` supplies the legacy alphabet.

## Shared settings

| option | default | meaning |
|---|---|---|
| `TYPE` | required | [`GREEDY`](#greedy) or [`FAST-LOG-RAW`](#fast-log-raw) |
| `CATEGORIES` | `["text"]` | line categories to decode. An empty list also defaults to text, and lines without a category pass the filter |
| `CONFIDENCE_THRESHOLD` | decode every selected line | keep the existing transcription if every frame's highest character probability is above this threshold |

## `GREEDY`

Selects the highest-scoring label at each CTC frame, collapses consecutive repeats and removes blanks. Use it to
recover text directly from CTC logits. It has no additional settings.

## `FAST-LOG-RAW`

Uses CTC prefix beam search to keep several possible transcriptions at each step. An optional character language
model can rank those candidates alongside the OCR scores. The decoder maps each OCR alphabet to the same LM
vocabulary by character. Existing model pairs with aligned alphabets retain their spare LM slots for unsupported
OCR characters.

| option | default | meaning |
|---|---|---|
| `BEAM_SIZE` | required | maximum number of prefixes kept at each decoding step |
| `LM` | none | path to a brnolm character language model |
| `LM_SCALE` | required | weight of the language model score during beam search and final hypothesis selection. With no `LM`, the value has no effect |
| `INSERTION_BONUS` | `0.0` | bonus per added character in the language model score. A positive value favours longer hypotheses |
| `CARRY_H_OVER` | `no` | with an LM, use the preceding line as context. This context can carry across pages |
| `USE_CPU` | `no` | run the language model on the CPU |

Use the [model interface](../../docs/architecture.md#the-networks-what-a-model-must-provide) when exporting a language
model.
