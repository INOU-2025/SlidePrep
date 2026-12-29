# Grid Detection Method Evaluation

## Overview

`src/utils/detection/evaluate_detection_methods.py` is a batch tool for
visually comparing the pipeline's grid detector with two classic Hough
transform baselines. It runs each method on every image in a folder and writes
one overlay per image into a folder per method.

| Method | Implementation | Output |
|---|---|---|
| `template_matching` | The pipeline's `GridDetectionStep` / `AdaptiveLineDetector`, unchanged and using the config's `grid_detection` section | Contours of the matched regions, through 3 strategies: general, then thick_border, then thin_border |
| `hough_standard` | `cv2.HoughLines` in `src/utils/detection/hough_detector.py` | Infinite lines, drawn across the whole tile |
| `hough_probabilistic` | `cv2.HoughLinesP` in `src/utils/detection/hough_detector.py` | Finite segments |

**Every method gets the same input:** the tile binarized by the pipeline's
`BinarizationStep`, using the config's `binarization` section. The tile is
binarized once and shared by all methods. Each method inverts it, so grid
lines become white foreground, which is the template detector's own
preprocessing. The Hough baselines add no edge detection or thinning, so any
difference in results comes from the detector alone.

The Hough detectors are research-only. They are not wired into the pipeline
and have no config section.

## Usage

```bash
# Run all 3 methods
python src/utils/detection/evaluate_detection_methods.py path/to/config.json

# Run a subset
python src/utils/detection/evaluate_detection_methods.py path/to/config.json --methods template_matching,hough_standard
```

The config must include `binarization` and `grid_detection` sections. The
production-style configs, such as `config/benchmark_sample.json`, also
satisfy the loader's other required sections (`stitching.pixel_size`). The
script uses `general.input_path`, `general.suffix_filter` and the debug
output path: `test.output_path` if it is set, otherwise
`general.output_path`.

## Output

```
<output>/
├── template_matching/<image>_detection.png
├── hough_standard/<image>_detection.png
├── hough_probabilistic/<image>_detection.png
└── <log_file_name>
```

- **Overlays** are drawn on the original grayscale tile. Every method uses the
  same colors: **vertical in green, horizontal in blue**.
  - `template_matching` draws each contour's rotated bounding box.
  - Border strategies are drawn in darker shades, with a red tint over the
    border zone, by the existing `DetectionDrawer`.
- **Log:** for each tile and method, the horizontal and vertical counts and
  the runtime. The summary gives, per method, success and failure counts, the
  tiles where both orientations were found, mean lines per tile and mean
  time per tile.

The counts are not directly comparable across methods. Template matching
counts matched regions, standard Hough counts lines left after duplicate
suppression, and probabilistic Hough counts raw segments.

## Hough parameters

The defaults live in `HoughParams`. Size-dependent values are fractions of
the shorter image side, which is 1024 px on 1344×1024 tiles.

| Parameter | Default | Why |
|---|---|---|
| `theta_deg` | 0.25° | The grid is tilted by about 2°, so the usual 1° step is too coarse |
| `max_angle_deviation_deg` | 10° | Lines further than this from horizontal or vertical are discarded as non-grid |
| `votes_fraction` (standard) | 0.5 | A line needs foreground support along half the short side |
| `merge_rho_px` (standard) | 30 px | A thick band produces many near-parallel lines. Lines that cross the image's central row or column less than 30 px apart are duplicates, and the one with the most votes is kept |
| `votes_fraction_p` / `min_length_fraction` (probabilistic) | 0.1 / 0.1 | Segments of at least about 100 px |
| `max_line_gap_px` (probabilistic) | 10 px | Bridges small breaks in a line |

**Probabilistic segments are not merged on purpose.** The fragmentation and
the stacks of parallel segments on thick lines are part of what is being
compared.

## Reading the results

- **Angle prior.** Template matching only finds lines at the angles in
  `grid_detection.angles`. With the production `[-2.0]`, a line at 1°, or at
  2° in the other direction, is not detected. The Hough baselines accept any
  angle within ±10° of the axes. This makes them robust to tilt, but also
  willing to fit lines through anything elongated or large.
- **Large dark regions.** Out-of-focus areas, debris or dense tissue become
  large filled regions after binarization. Any straight line through them
  collects many votes.
  - Standard Hough then draws a fan of lines at different angles.
  - Probabilistic Hough fills the region with segments.
  - Template matching requires a band of the template's thickness and length
    and responds much less.
- **Curved edges.** Probabilistic Hough also picks up short straight-looking
  stretches of shell outlines.

## Strategy stage figures

`src/utils/detection/visualize_detection_strategies.py` shows *how* the
template-matching detector works. For every tile it writes one image per
search stage of `AdaptiveLineDetector`. All values come from the config's
`grid_detection` section; these are the production numbers:

| Stage | Config key | Template | Search region | Min area |
|---|---|---|---|---|
| 1. Global search | `general` | 300×20 px | full image | 100 px² |
| 2. Edge-strip search | `thick_border` | 60×7 px | 30 px border strip | 2 px² |
| 3. Narrower edge-strip search | `thin_border` | 30×7 px | 20 px border strip | 1 px² |

All stages share the match threshold (`TM_SQDIFF_NORMED < 0.1`) and the
angles (`[-2.0]`).
- **Stage 1** always runs. Its high minimum area finds long lines, where
  false positives are unlikely because a real line is large.
- **Stage 2** runs only for an orientation stage 1 didn't find. It lowers the
  minimum area to catch stubs, short pieces of a line cut by the tile edge.
  Restricting the search to the border strip is what makes the low threshold
  safe: a stub touches the border by definition, so the interior is ignored.
  Horizontal stubs are kept only in the top and bottom strips, vertical stubs
  only in the left and right strips.
- **Stage 3** runs only if the orientation is still missing. It uses an even
  smaller template, a narrower strip and a lower minimum area.

The search stops as soon as both orientations are found.

```bash
# All tiles
python src/utils/detection/visualize_detection_strategies.py path/to/config.json

# Selected tiles (filename fragments)
python src/utils/detection/visualize_detection_strategies.py path/to/config.json --tiles s003_,s113_
```

Output, one folder per stage, with filenames that keep each tile's three
images together:

```
<output>/
├── 1_global/<tile>_1_global.png
├── 2_edge_strip_30px/<tile>_2_edge_strip.png
├── 3_edge_strip_20px/<tile>_3_narrow_edge_strip.png
└── <log_file_name>
```

### Reading a stage image

- **Header:**
  - the stage's template size and angle, match threshold, minimum area and
    search region;
  - an inset of its two templates, enlarged;
  - one line per orientation with the filter funnel: match regions, then
    rejected as too small, then rejected as outside the strip, then kept;
  - what the pipeline did at this stage: `ADDED n`, `nothing found -> next
    stage`, or `not run (found in stage N)`.
- **Tinted strips** (stages 2–3): the search region. The top and bottom
  strips (blue) are searched for horizontal stubs; the left and right strips
  (green) for vertical stubs.
- **Translucent tint:** raw template matches, below the threshold. Blue is
  horizontal and green is vertical. Matches are shown at the template center,
  where the detector places them.
- **Boxes:**
  - solid blue or green: kept detections;
  - **dashed:** what the stage *would* keep, for an orientation the pipeline
    didn't run it on because an earlier stage already found it;
  - **orange:** rejected as too small;
  - **dark gray:** rejected as outside the strip.

Each stage is run for both orientations on every tile, so every image shows
what that stage would detect. The `pipeline:` status and the dashed boxes
show what the pipeline actually used. The log ends with a per-stage summary:
how many tiles each stage ran on and added detections to, the average filter
funnel, and the orientations still missing after stage 3.

The intermediates come from
`AdaptiveLineDetector.detect_single_orientation_stages`, the same code path
the pipeline uses, so the figures show exactly what the detector computes.

## Inpainting mask figures

`src/utils/detection/render_inpaint_masks.py` renders, for every tile, the
mask that grid refinement and mask creation hand to inpainting. It runs the
production pipeline up to mask creation through `PipelineService`:
binarization, then grid detection, then grid refinement, then mask creation.
Inpainting is skipped. The tool records each step's output on the way, so the
mask is exactly what the pipeline produces.

```bash
python src/utils/detection/render_inpaint_masks.py path/to/config.json [--tiles s452_]
```

The config needs the `binarization`, `grid_detection` and `grid_refinement`
sections, for example `config/benchmark_sample.json` with the input and
output paths changed.

```
<output>/
├── masks/<tile>_mask.png              # exact binary mask (255 = inpaint)
├── overlays/<tile>_mask_overlay.png   # mask on the tile, with header
└── <log_file_name>
```

**In the overlay:**
- red fill: the mask;
- red outline: the refined contours;
- thin blue (horizontal) and green (vertical) boxes: the detections before
  refinement, as `DetectionDrawer` colors them.

**The header lists:**
- the refinement settings: target thickness and bias, target angles and
  tolerance, classifier threshold;
- detected versus refined counts per orientation, with the detection
  strategy used;
- the share of the tile the mask covers.

**The log** gives the same counts per tile and ends with a summary: tiles
rendered, failures, empty masks and mask coverage.
