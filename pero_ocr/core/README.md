# Core

This package contains the page layout data model, its input and output formats, and the line cropper. See the
[architecture guide](../../docs/architecture.md) and [input and output reference](../../docs/input-and-output.md).

## Line cropper

The `[LINE_CROPPER]` stage takes the page image, each selected line's baseline, and its heights above and below
the baseline. It samples pixels across the baseline to produce a straight strip of fixed height and stores it in
`line.crop` for OCR or export. If cropping fails, it reports the failure and supplies a black crop.

| option | default | meaning |
|---|---|---|
| `LINE_HEIGHT` | required | output crop height in pixels. Match the OCR model's [`line_px_height`](../ocr_engine/README.md#ocr-model-json) |
| `LINE_SCALE` | required | multiply both line heights by this factor before cropping. Higher values include more of the area around the text |
| `INTERP` | `0` | degree of the polynomial fitted to the baseline. With `0`, use cubic interpolation through the baseline points, falling back to a straight fit if cubic interpolation fails |
| `CATEGORIES` | all | line categories to crop |

Use the same crop settings as in the OCR model's training. See [training with line crops](../../docs/custom-models.md#the-input-line-crops).
