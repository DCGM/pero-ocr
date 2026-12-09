# Layout engines

Set `METHOD` in a `[LAYOUT_PARSER]` section to choose an engine. Use numbered sections to run several engines in
sequence. See the [layout stage overview](../../docs/architecture.md#layout-layout_parser) and
[configuration conventions](../README.md#how-the-configuration-is-read).

## `LAYOUT_CNN`

ParseNet predicts baselines, text heights and region borders from a page image. It can replace text regions, fill
regions already on the page with newly detected lines, or refine existing lines. It preserves non-text regions.
Enable `DETECT_REGIONS` and `DETECT_LINES` together to produce regions with lines in one pass.

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the ParseNet TorchScript model |
| `DOWNSAMPLE` | required | the factor the page is scaled down by before the network |
| `ADAPTIVE_DOWNSAMPLE` | `yes` | measure the text height on the first pass and run again at a downsample that suits it; the downsample found is kept for the next page (#96) |
| `MAX_MEGAPIXELS` | required | the page is scaled down further if the network input would be larger |
| `DETECTION_THRESHOLD` | required | the value of the baseline map (after subtracting line ends) above which a pixel counts as a baseline; also used by `ADJUST_BASELINES` |
| `DETECT_REGIONS` | `no` | replace the page's text regions with detected ones |
| `DETECT_LINES` | `no` | replace the lines in text regions with detected lines |
| `MULTI_ORIENTATION` | `no` | also detect on the page rotated by 90 and 270 degrees |
| `MERGE_LINES` | `no` | merge lines of a region that continue each other |
| `DETECT_STRAIGHT_LINES_IN_REGIONS` | `no` | replace the lines in each text region with straight lines detected in it |
| `ADJUST_HEIGHTS` | `no` | recompute selected lines' heights from the network's height maps |
| `ADJUST_BASELINES` | `no` | refine selected baselines on the network's maps |
| `CATEGORIES` | all | the lines `ADJUST_HEIGHTS` and `ADJUST_BASELINES` apply to |
| `LINE_END_WEIGHT` | `1.0` | how much the line-end map is subtracted from the baseline map, which splits lines that touch end to end |
| `VERTICAL_LINE_CONNECTION_RANGE` | `5` | height of the dilation window, in map pixels, used to join vertically separated baseline fragments |
| `SMOOTH_LINE_PREDICTIONS` | `yes` | smooth the baseline map (3×3 mean) before lines are traced |
| `PARAGRAPH_LINE_THRESHOLD` | `0.3` | neighbouring lines whose penalty (distance, region separators between them) is below this value fall into one region |
| `USE_CPU` | `no` | run the network on the CPU |

## `LAYOUT_YOLO`

Detects objects in the page image and turns their bounding boxes into categorized regions with detection confidence.
It preserves existing text regions and their IDs and replaces the other regions. Generated IDs start after the
largest `r<number>` prefix among retained text regions, or at `r000` if none have that prefix. Requires `ultralytics`.

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the YOLO model |
| `DETECTION_THRESHOLD` | required | the detection confidence boxes must reach |
| `IMAGE_SIZE` | the model's | the input size: an integer, or a list `[height, width]` |
| `CATEGORIES` | all | the classes kept as regions |
| `LINE_CATEGORIES` | none | the classes that also receive a line spanning the box, with a horizontal baseline through its center |
| `USE_CPU` | `no` | run the model on the CPU |

## `PIANOFORM_MERGER`

Piano systems for a music OCR (`pianoform_systems.py`): every pair of staff regions joined by a brace, which a YOLO
detector finds, is replaced by one region of category `pianoform` with one line across it. A staff belongs to a brace
when its centre lies within the brace box extended by 30 % of its height up and down. A brace with another number of
staves than two is skipped, and so is a staff already joined by a more confident brace. The system takes the place of
its upper staff among the page's regions. Requires `ultralytics`.

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | the YOLO model of the braces |
| `DETECTION_THRESHOLD` | required | the detection confidence braces must reach |
| `IMAGE_SIZE` | the model's | the input size: an integer, or a list `[height, width]` |
| `STAFF_CATEGORY` | `Notový zápis` | the category of the staff regions |
| `USE_CPU` | `no` | run the model on the CPU |

The staves come from an earlier section, e.g. `LAYOUT_YOLO`. The music export (`user_scripts/export_music.py`) joins the
systems of a page in the order of the regions, so sort the staves before this section (`REGION_SORTER_SMART` with
`CATEGORIES = ["Notový zápis"]`): the systems overlap a little, and a sorter after it puts them in the wrong order.
Known limit: staves are paired by their vertical position only, so systems in two columns side by side are not joined.

## `REGION_SORTER_SMART`

Orders existing regions from their geometry. It groups overlapping bounding boxes into rows or columns and orders
the groups top to bottom or left to right. When there is no clear split, it sorts along the axis where the boxes'
top or left edges are spread furthest apart. It preserves the region and line coordinates.

Smart needs line baselines to compensate for page tilt. It estimates the angle from the region with the most lines
among the regions being sorted and needs at least two baselines with two or more points in that region.

Without enough baselines, Smart sorts using bounding boxes in the original image coordinates. On a tilted page,
this can change the reading order. To enable tilt correction, run Smart after line detection or load PAGE XML that
already contains baselines.

| option | default | meaning |
|---|---|---|
| `CATEGORIES` | all | region categories to sort. Regions outside the filter go first in their original order. Uncategorised regions count as `text` |
| `FakeIntersectionParameter` | `0.1` | an overlap counts only when it exceeds this fraction of both bounding boxes' widths (when grouping columns) or heights (when grouping rows). A higher value makes small overlaps less likely to group regions |

## `REGION_SORTER_NAIVE`

Clusters regions whose left edges are close together, reads columns from left to right, then reads each column
from top to bottom. This works best when regions in a column share roughly the same left edge.

| option | default | meaning |
|---|---|---|
| `CATEGORIES` | all | same region filter and treatment of excluded categories as [Smart](#region_sorter_smart) |
| `ImageWidthDenominator` | `10` | maximum gap between neighbouring left edges in a cluster, in pixels, computed as the image width divided by this value and rounded down |

## `REGION_SORTER_TRANSFORMER`

Uses the page image and the bounding boxes of existing regions to predict which region follows which. It finds an
order from those scores. Regions beyond the model's limit follow the sorted regions in their original order.

| option | default | meaning |
|---|---|---|
| `MODEL_PATH` | required | TorchScript reading-order model |
| `MAX_BBOX_COUNT` | required | maximum number of regions sent to the model |
| `IMAGE_WIDTH` | required | width in pixels of the page image given to the model |
| `IMAGE_HEIGHT` | required | height in pixels of the page image given to the model |
| `USE_CPU` | `no` | set to the exact value `yes` to run the model on the CPU |

See the [model interface](../../docs/architecture.md#the-networks-what-a-model-must-provide) for its inputs and outputs.

## `REGION_WHOLE_PAGE`

Replaces the current regions with one rectangular region covering the page. Use it before line detection when the
whole image should be treated as one region. It has no additional options.

## `REGION_SIMPLE_THRESHOLD`

Uses adaptive thresholding and connected components to find text blocks without a model. It replaces existing
regions with polygons around the detected blocks and leaves them empty for a line detector. It has no additional
configuration options.

## `LINES_SIMPLE_THRESHOLD`

Finds horizontal bands of ink inside existing region polygons and appends straight baselines, heights and line
polygons. Use empty regions to avoid adding lines to regions that already have a layout.

| option | default | meaning |
|---|---|---|
| `ADAPTIVE_THRESHOLD` | required | constant subtracted from the local mean when thresholding the image |
| `BLOCK_SIZE` | required | odd width of the local thresholding window in pixels, greater than 1 |
| `MINIMUM_LENGTH` | required | minimum width in pixels of the region's bounding box for a baseline candidate |
| `IGNORED_BORDER_PIXELS` | required | pixels to ignore at the left and right edges of the region mask when finding ink |

## `LINE_FILTER`

Filters existing lines by direction or page-edge position, and can clear a page when it has no sufficiently long
line. Regions with no lines are removed.

| option | default | meaning |
|---|---|---|
| `FILTER_DIRECTIONS` | `no` | remove lines whose direction disagrees with the model's prediction |
| `MODEL_PATH` | required with `FILTER_DIRECTIONS` | TorchScript orientation model |
| `FILTER_INCOMPLETE_PAGES` | `no` | remove short lines near the left or right edge that may belong to a partially scanned neighbouring page |
| `FILTER_PAGES_WITH_SHORT_LINES` | `no` | clear the layout if the longest selected line falls below `LENGTH_THRESHOLD` |
| `LENGTH_THRESHOLD` | required for the length filter | minimum horizontal span in pixels between a baseline's endpoints |
| `CATEGORIES` | all | categories used by the whole-page length check. The direction and edge filters run on all lines |
| `USE_CPU` | `no` | run the orientation model on the CPU |

## `LINE_POSTPROCESSING`

Works on existing lines. Stretching or resampling changes their baselines. When any option changes the geometry,
the engine rebuilds the line polygons from the baselines and heights.

| option | default | meaning |
|---|---|---|
| `STRETCH_LINES` | required | extend each baseline by this many pixels at each end (`0` disables stretching), or use `max` to extend to the region border along a straight fit |
| `RESAMPLE_LINES` | `no` | resample the baselines to evenly spaced points |
| `HEIGHTS_FROM_REGIONS` | `no` | keep the line with the highest score (horizontal span plus height above the baseline) in each nonempty region and take its heights from the region bounds |

## `LAYOUT_POSTPROCESSING`

Can redraw region polygons to follow the lines they contain.

| option | default | meaning |
|---|---|---|
| `RETRACE_REGIONS` | `no` | redraw each region's polygon around its lines and keep the polygon of a region without lines |
