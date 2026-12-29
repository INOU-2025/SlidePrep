# Binarization Method Evaluation

## Overview

The `evaluate_binarization_methods.py` script is a batch tool for visually
comparing the binarization methods exposed by `BinarizationMethods`
(`src/utils/binarization/__init__.py`). It runs each selected method on every
image in a folder and writes the results into one folder per method, so the
outputs can be compared side by side.

It calls `BinarizationMethods` directly rather than the pipeline's
`BinarizationStep`, because the step only runs the production
`combined_differential` method (see
[BINARIZATION_METHODS_GUIDE.md](BINARIZATION_METHODS_GUIDE.md)). Each method
runs with its default parameters.

## Usage

```bash
# Run all 7 methods
python src/utils/binarization/evaluate_binarization_methods.py path/to/config.json

# Run a subset
python src/utils/binarization/evaluate_binarization_methods.py path/to/config.json --methods otsu,adaptive,combined_differential
```

- `config` (required): path to the config file. There is no default.
- `--methods` (optional): comma-separated, case-insensitive method names.
  The available names are `global`, `otsu`, `adaptive`, `multi_otsu`,
  `line_enhanced`, `morphological` and `combined_differential`. If you omit
  the flag, all methods run. An unknown name exits with an error that lists
  the valid names.

## Output

Results are written under the debug output path. That is `test.output_path`
if it is set, otherwise `general.output_path`, joined with
`debug.relative_path` if present:

```
<output>/
├── otsu/
│   ├── <image>_binarized.png
│   └── ...
├── combined_differential/
│   └── ...
└── <log_file_name>        # when log.log_to_file is true
```

- **Images.** One 0/255 PNG per input image per method, in a folder named
  after the method.
- **Log.** For each image and method, the log records the foreground (black)
  pixel percentage, or the error if the method failed. A final summary gives
  success and failure counts per method. With `log_to_console: false` the
  summary appears only in the log file. The script prints the output folder
  when it finishes.

No ground truth is used, so the script reports no quality metrics.

**Polarity:** every output marks the foreground black (0) on a white (255)
background, so images and foreground percentages are directly comparable.
The methods themselves don't share a convention. With default parameters,
`global`, `otsu`, `line_enhanced` and `morphological` mark the dark class
white, so the script inverts their output (see `WHITE_FOREGROUND_METHODS`).
It inverts the *output* rather than passing `invert=True`, so each method
behaves exactly as it normally does. For example, `morphological`'s close
still acts on the foreground. `adaptive`, `multi_otsu` and
`combined_differential` already mark the dark class black and are unchanged.
Calling `BinarizationMethods` directly still returns each method's native
polarity.

Some differences between methods reflect how they work, not polarity:
`adaptive` thresholds against the local mean, so the interior of a dark
region wider than its block (11 px by default) comes out white.
`combined_differential` deliberately removes compact blobs (area 300–1500 px,
aspect ratio ≤ 1.5) as spurious cellular content.

## Configuration

A ready-made evaluation config lives at `config/test/binarization.json`. The
script reads only these keys:
- `general.input_path`: source folder for images
- `general.suffix_filter`: optional filename suffix filter (e.g. `_ch00`)
- `general.output_path` / `test.output_path`: base output directory
- `log.*`: logging destination and level

The `binarization.threshold_method` key configures the pipeline's
`BinarizationStep`. This script does not use it.

## Related tooling

- `scripts/test_binarization.py config/test/binarization.json` runs the
  production `BinarizationStep` through the shared `StepTestRunner` for a
  quick single-step smoke test.
- `tests/test_binarization.py` has unit tests for `BinarizationStep`
  (grayscale and RGB inputs).
- `tests/test_evaluate_binarization_methods.py` covers this script's method
  parsing, image discovery and per-method output.
