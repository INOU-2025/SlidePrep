# Reticle registration pilot

Does removing counting-chamber reticle lines from brightfield tiles change
ASHLAR's registration outcome, in a way consistent with a single line
flattening the phase-correlation peak into a ridge? This is a pilot to decide
whether a full study is worth building — not the full study itself.

Full design rationale, the four-plus-three review-round fixes, and every
decision's reasoning live in the plan this was built from:
`~/.claude/plans/implement-export-of-a-cuddly-star.md` (on this machine — not
committed to the repo). The summary below is just the run order.

This lives on its own branch (`experiment/reticle-registration-pilot`), never
on `main`. It imports `src/`/`main.py` directly (read-only) and never the
other way around — nothing under `src/` references this directory. No
pipeline code is modified.

## Prerequisites

- The full acquisition's raw tiles, on disk.
- One prior full-pipeline (non-`--no-grid`) run over that *whole* acquisition,
  producing `inpaint_masks/` sidecars for every grid-cleaned tile — Stage 0
  reads these; it does not generate them.
- Run everything from the repo root (or let the scripts do it — every stage
  script `chdir`s to repo root itself after resolving CLI paths, matching how
  `main.py`/`AppConfigManager` are used in production, where config file
  paths like `classifier.model_path` are relative to repo root).

## Run order

### Stage 0 — screen the whole acquisition (no registration)

```bash
python experiments/reticle_registration_pilot/stage0_screen_acquisition.py \
    --raw-dir /path/to/raw_686_tiles \
    --cleaned-dir /path/to/cleaned_686_tiles \
    --config config/production.json \
    --reticle-pitch-um 1000 \
    --out experiments/reticle_registration_pilot/data/stage0_classification.json
```

`--reticle-pitch-um` is optional (the chamber's known real-world line spacing, from external metadata/specs, e.g. 1000 for a 1mm grid) — if given, it's converted to pixels via the config's `pixel_size` and compared against the pitch *measured* from real detections; a mismatch beyond 5% is flagged for review before proceeding.

Classification is **not** derived from mask pixel shape. Each tile's real
per-line detection data — orientation, geometry, thickness — is obtained by
re-running the production `binarization -> grid_detection -> grid_refinement`
chain in-process, per raw tile, via `common/detection_source.py`'s
`DetectionSource` (a `PipelineService` built with a truncated
`pipeline_factory`, stopping before `MaskCreationStep`/`InpaintingStep` — the
same extension point `--no-grid` uses; no `src/` code is modified or
persisted-to). `common/edge_classification.py`'s `classify_overlap()` then
tests real polygon-vs-polygon intersection (`cv2.intersectConvexConvex`)
between each contour's `expanded_rect` (original detected thickness) and the
overlap rectangle, and between the two contours themselves when both
orientations reach the overlap — not proximity, not a pixel-shape heuristic.

Reports category counts across every geometrically-adjacent tile pair in the
whole acquisition — `none` / `horizontal_line` / `vertical_line`, plus
`both_present_separate` (an H contour and a V contour both reach the overlap,
but their real detected geometries don't intersect) and `both_present_merged`
(same, but they do intersect — positive geometric evidence of a real
touching crossing). These two "both present" categories are exactly what
tests the manuscript's "overlap holds at most one line, never an
intersection" assumption (reported together as `num_multi_line_edges`).
`GridRefinementStep._filter_out_border_detections` keeps at most one
accepted contour per orientation per tile by construction — the classifier
asserts this rather than reporting a separate "duplicate family" count.

Also reports the raw tiles'
actual file format (tests whether the JPEG-vs-TIFF confound applies at all),
and a **mask-consistency spot-check**: a sample of grid-cleaned tiles' freshly
re-computed detections are re-rasterized (`item["contour"]`, the
`target_thickness`-adjusted box — the exact geometry `MaskCreationStep`
itself fills, not `expanded_rect`) and compared pixel-for-pixel against
`--cleaned-dir`'s real, already-persisted `inpaint_masks/*.png` from the
prior full-pipeline run. A mismatch means detection isn't reproducing what
actually produced those masks — resolve that before trusting anything else
here.

Also reports (under `geometry` in the JSON, and printed): the overlap width
in pixels for both strip orientations, derived from config
(`stitching.overlap x tile_size`) — not just declared, since these are the
numbers that end up in a manuscript — and the reticle's real pitch, measured
directly from real detected line centroids (grouped by nominal grid
row/column, since the pitch exceeds a tile's own dimensions so every tile in
the same row/column sees the same physical line), independent of any
external metadata or mask re-fitting.

**Stop here and read the report before doing anything else.**

### Block selection — write the criteria down first

Before running Stage 1, using Stage 0's report, write down here the rule used
to pick the block — *before* looking at any registration output:

> _Fill in after Stage 0's report exists, before Stage 1 runs:_
> - Contiguity requirement: ___
> - Minimum block size: ___ (target ~5×5 or larger)
> - Target ratio between line/no-line groups: ___
> - Chosen block (nominal row/col range): ___
> - Date: ___

### Stage 1 — prepare the three arms for the chosen block

```bash
python experiments/reticle_registration_pilot/stage1_prepare_block.py \
    --raw-dir /path/to/raw_686_tiles \
    --config config/production.json \
    --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \
    --row-min <r0> --row-max <r1> --col-min <c0> --col-max <c1> \
    --out-base experiments/reticle_registration_pilot/data/block
```

Runs `main.run_pipeline()` three times in-process: `--no-grid` into
`control_a/`, `--no-grid` again independently into `control_b/` (covers
preparation *and* registration reproducibility, not registration alone), and
the full pipeline into `treatment/`. Then hard-gates: `treatment`'s
freshly-generated masks must match Stage 0's whole-acquisition masks for
these tiles, pixel-for-pixel. **If this gate fails, stop** — it means grid
detection isn't deterministic on identical input, and the stratification
(Stage 0) and the treatment arm (Stage 1) are describing two different
detections. Resolve that before going any further.

### Stage 2 — run registration, capture everything

```bash
python experiments/reticle_registration_pilot/stage2_capture_registration.py \
    --config config/production.json \
    --manifest experiments/reticle_registration_pilot/data/block/stage1_manifest.json \
    --max-shift 30 \
    --out experiments/reticle_registration_pilot/data/block/stage2_capture.json
```

The only script that calls `EdgeAligner.run()` — three times (control_a,
control_b, treatment). Slow; everything Stage 3 could need is captured here
so Stage 3 never re-registers anything.

`--max-shift` (microns) is ASHLAR's own `EdgeAligner` parameter — the
maximum per-tile corrective shift it will accept before discarding an edge
regardless of its error score. Default is `15`, matching both ASHLAR's own
default and the production `ashlar` CLI call's implicit default — but that
value saturates for this acquisition (real stage/grid calibration error
pushes legitimate edges past `15µm / pixel_size`), so choose it empirically
with `sweep_max_shift.py` (below) rather than trusting the default. Each
captured edge now also records `discard_reason` (`"shift"`, `"error"`,
`"both"`, or `null` if kept) — derived from the captured shift/error against
the run's own `max_error`/`max_shift_pixels`, exactly replicating ASHLAR's
own discard condition without modifying ASHLAR itself — so a high discard
count can be attributed to the right cause instead of conflated into one
number.

Also applies a block-geometry correctness check before registering anything
(shared with Stage 1 and `sweep_max_shift.py`, see
`common/edge_geometry.py`'s module docs): ASHLAR's `tile_rc()` derives
`(row, col)` from a directory's local file-enumeration index divided by
`width`/`height`, with no bounds validation — left at the whole
acquisition's `width`/`height` for a block-sized directory, this silently
scrambles relative nominal geometry. Block `width`/`height` are always
derived from the block's own row/col range (never hand-typed), the tile set
is asserted to be a solid, gap-free rectangle, and the block's 4 corner
tiles are checked against ASHLAR's own `tile_rc()` output before any
`EdgeAligner.run()` call. Any failure here raises loudly and stops the run.

#### Choosing `max_shift` — sweep it first

```bash
python experiments/reticle_registration_pilot/sweep_max_shift.py \
    --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \
    --cleaned-dir /path/to/cleaned_686_tiles \
    --config config/production.json \
    --row-min <r0> --row-max <r1> --col-min <c0> --col-max <c1> \
    --max-shift-values 15,25,30,40,60 \
    --out experiments/reticle_registration_pilot/data/sweep_max_shift/report.json
```

Reuses `run_registration`/`capture_run` directly from
`stage2_capture_registration.py`, so the `discard_reason` derivation is
never duplicated. Runs entirely on a block cropped from `--cleaned-dir` (the
prior whole-acquisition run's output) — no `stage1_prepare_block.py` or
`main.run_pipeline()` involved, no raw tiles needed; the block's tiles are
copied once (into `--work-dir`) and registered once per swept value. Prints
and writes, per value: `max_shift_pixels`, the permutation-derived
`run_max_error`, edges kept, edges discarded by shift, edges discarded by
error (not mutually exclusive — an edge discarded by both counts toward
both), and the maximum absolute shift component among *kept* edges only (a
saturation-headroom indicator) — split into an overall line plus
`side_by_side`/`stacked` sub-lines, since adjacency changes which family of
line dominates each strip. Pick the smallest `max_shift` where
`discarded_by_shift` has flattened out without `discarded_by_error` moving,
then pass it to Stage 2 via `--max-shift`.

### Stage 3 — analyze

```bash
python experiments/reticle_registration_pilot/stage3_analyze.py \
    --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \
    --stage2-json experiments/reticle_registration_pilot/data/block/stage2_capture.json \
    --out experiments/reticle_registration_pilot/data/block/stage3_report.json
```

Prints a summary (determinism check first — if `control_a`/`control_b` aren't
exactly or near-exactly equal, that's a finding in itself and has to be
accounted for before anything else means anything) and writes the full report
JSON: discarded-edge counts, error distributions, discard/kept transitions,
common-threshold cross-check, paired parallel/perpendicular Δshift
decomposition (edges accepted in both arms only), and tile-level position
drift — all stratified by line-presence category.

**Before trusting any aggregate result**: manually spot-check a handful of
edges in each stratum — both the classification and the reported Δshift
numbers — against the real tile images and masks. The classifier in
`common/edge_classification.py` is new code with no ground truth beyond this
kind of check.

`inspect_edges.py` automates the visual half of that check: given a category
and a sample size, it renders one PNG per sampled edge — the nominal overlap
rectangle cropped from both tiles' grid-cleaned images, each tile's real
persisted mask overlaid in a distinct colour on both panels, annotated with
the edge's tile stems, adjacency, and each tile's real detected line
orientation/angle (from a fresh detection re-run, not a mask re-fit).

```bash
python experiments/reticle_registration_pilot/inspect_edges.py \
    --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \
    --raw-dir /path/to/raw_686_tiles \
    --cleaned-dir /path/to/cleaned_686_tiles \
    --config config/production.json \
    --category both_present_merged \
    --sample-size 10 \
    --out-dir experiments/reticle_registration_pilot/data/inspect
```

`measure_line_offsets.py` is a separate, numeric diagnostic: for every edge
where the same line family (H or V) is detected in BOTH tiles and actually
reaches the shared overlap, it measures each tile's independent view of that
line's position (centroid perpendicular to its orientation, in the overlap
crop's own coordinate frame — directly comparable between the two tiles
since `local_i`/`local_j` describe the identical nominal rectangle) and
reports `offset_px = centroid_i - centroid_j`. This uses nominal grid
geometry only — no ASHLAR registration involved — so it characterizes
stage/grid calibration error independent of anything ASHLAR does later.
Distribution reported separately by adjacency (`side_by_side`/`stacked`) and
family (H/V), in original tile pixels.

```bash
python experiments/reticle_registration_pilot/measure_line_offsets.py \
    --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \
    --raw-dir /path/to/raw_686_tiles \
    --config config/production.json \
    --out experiments/reticle_registration_pilot/data/line_offsets.json
```

## Layout

```
common/
  repo_path.py          # sys.path + chdir bootstrap so stage scripts can import src/main.py from anywhere
  json_utils.py          # numpy-aware json.dump wrapper (positions/shifts/errors are all numpy)
  edge_geometry.py        # nominal adjacency + overlap regions (no registration) + block-geometry correctness (derive_block_dims/assert_block_is_solid_rectangle/verify_block_corner_ordering), shared by stage1/stage2/sweep_max_shift
  detection_source.py     # runs the real binarization->grid_detection->grid_refinement chain per tile, in-process
  edge_classification.py  # classifies an overlap from real per-tile detection geometry — see CATEGORIES for the full list
stage0_screen_acquisition.py
stage1_prepare_block.py
stage2_capture_registration.py
stage3_analyze.py
inspect_edges.py         # visual spot-check: renders sampled edges of one category as PNGs
measure_line_offsets.py  # numeric diagnostic: nominal-geometry offset between the same line as seen from each tile
sweep_max_shift.py       # sweeps EdgeAligner's max_shift over a real block to choose it empirically
data/                    # gitignored — run outputs live here, not in git
```
