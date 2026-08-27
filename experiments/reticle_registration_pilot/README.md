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

`--reticle-pitch-um` is optional (the chamber's known real-world line spacing, from external metadata/specs, e.g. 1000 for a 1mm grid) — if given, it's converted to pixels via the config's `pixel_size` and compared against the pitch *measured* from the masks; a mismatch beyond 5% is flagged for review before proceeding.

Reports category counts across every geometrically-adjacent tile pair in the
whole acquisition — `none` / `horizontal_line` / `vertical_line`, plus
`both_present_separate` (two distinct components, one H one V — under
8-connectivity, separate components can't be touching), `both_present_merged`
(one component, but not elongated enough to be a simple line — the expected
signature of a real touching crossing), `unclear_single_line` (one reliable,
elongated component whose angle matches neither nominal family), and
`ambiguous_multi` (anything else). The first three plus `none` are clean;
the last four all mean "more than one line, or something not confidently a
single line" — these are what tests the manuscript's "overlap holds at most
one line, never an intersection" assumption (reported together as
`num_multi_line_edges`, excluding `unclear_single_line` since that's one
line at the wrong angle, not more than one). Also reports the raw tiles'
actual file format (tests whether the JPEG-vs-TIFF confound applies at all).

A component's angle is only trusted if it's elongated enough to plausibly be
a line, not a blob — see `common/edge_classification.py`'s
`DEFAULT_LINE_THICKNESS_PX`/`DEFAULT_RELIABLE_LENGTH_FACTOR`/
`DEFAULT_MIN_ELONGATION_RATIO` if the chamber's actual line thickness differs
from the ~22px default.

Also reports (under `geometry` in the JSON, and printed): the overlap width
in pixels for both strip orientations, derived from config
(`stitching.overlap x tile_size`) — not just declared, since these are the
numbers that end up in a manuscript — and the reticle's real pitch, measured
directly from detected line positions in the full tile masks (grouped by
nominal grid row/column, since the pitch exceeds a tile's own dimensions so
every tile in the same row/column sees the same physical line), independent
of any external metadata. `num_unclear_single_line_edges` and the angles
behind them are also reported: a large count would mean the ~15° angle
tolerance around 1.7°/-88.3° is miscalibrated, or the lines are genuinely
more tilted than declared — a real finding about the data either way.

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
    --out experiments/reticle_registration_pilot/data/block/stage2_capture.json
```

The only script that calls `EdgeAligner.run()` — three times (control_a,
control_b, treatment). Slow; everything Stage 3 could need is captured here
so Stage 3 never re-registers anything.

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

## Layout

```
common/
  repo_path.py          # sys.path + chdir bootstrap so stage scripts can import src/main.py from anywhere
  json_utils.py          # numpy-aware json.dump wrapper (positions/shifts/errors are all numpy)
  edge_geometry.py        # nominal adjacency + overlap regions, no registration — builds EdgeAligner but never calls .run()
  edge_classification.py  # classifies an overlap's mask content — see CATEGORIES for the full list
stage0_screen_acquisition.py
stage1_prepare_block.py
stage2_capture_registration.py
stage3_analyze.py
data/                    # gitignored — run outputs live here, not in git
```
