# Layout engines

See the [layout stage overview](../../docs/architecture.md#layout-layout_parser) and the
[configuration reference](../README.md#method--region_sorter_smart-region_sorter_naive-region_sorter_transformer).

## `REGION_SORTER_SMART`

Smart needs line baselines to compensate for page tilt. It estimates the angle from the region with the most lines
among the regions being sorted and needs at least two baselines with two or more points in that region.

Without enough baselines, Smart sorts using bounding boxes in the original image coordinates. On a tilted page,
this can change the reading order. To enable tilt correction, run Smart after line detection or load PAGE XML that
already contains baselines.
