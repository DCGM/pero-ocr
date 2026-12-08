# Decoders

The `[DECODER]` stage uses CTC logits to replace line transcriptions. It can run after CTC OCR or on
[stored logits](../../docs/input-and-output.md#logits). The decoder reads its character list from `OCR_JSON`
in the unnumbered `[OCR]` section, so that section is required even when OCR is disabled. The character list
must match the logits.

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
model can rank those candidates alongside the OCR scores.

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
