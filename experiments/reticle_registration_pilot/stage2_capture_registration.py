#!/usr/bin/env python
"""Stage 2: run ASHLAR registration over the three prepared arms and capture edge-level data.

The only script in this pilot that ever calls ``EdgeAligner.run()``.
Registration is slow — this script's whole job is to serialize everything
Stage 3 could possibly need, so Stage 3 never has to re-register anything.

For each of control_a / control_b / treatment, builds
``FileSeriesReader`` -> ``EdgeAligner(..., randomize=False)`` (the same
construction ``write_inpaint_mask()`` uses in ``src/utils/stitching_utils.py``,
written directly here since it isn't exposed as an importable function and
extracting one would mean touching ``src/``), runs it, and captures:

  - positions, mosaic_shape
  - max_error (the permutation-derived threshold itself — it moves between
    arms for reasons unrelated to edge quality, since compute_threshold()
    samples its null distribution from that run's own image content)
  - per-edge shift, error_pre_threshold (from all_errors, zipped with
    _cache.keys() — the post-threshold field is inf for every discarded
    edge and must never be used for a distribution), error_post_threshold,
    in_spanning_tree

Usage:
    python stage2_capture_registration.py \\
        --config config/production.json \\
        --manifest experiments/reticle_registration_pilot/data/block/stage1_manifest.json \\
        --out experiments/reticle_registration_pilot/data/block/stage2_capture.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
from ashlar import reg
from ashlar.fileseries import FileSeriesReader

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common import json_utils

ensure_repo_root_on_path()

from src.core.app_config_manager import AppConfigManager  # noqa: E402

# Free hardening for the determinism check (plan Assumption 2) — graph nodes
# are plain tile-index integers, so PYTHONHASHSEED doesn't actually affect
# anything here (int hashing is never randomized), but pinning costs nothing.
os.environ.setdefault("PYTHONHASHSEED", "0")
random.seed(0)
np.random.seed(0)


def load_stitching_config(config_path: str, existing_dir_for_general_paths: str):
    with open(config_path) as f:
        config_data = json.load(f)
    config_data.setdefault("general", {})
    config_data["general"]["input_path"] = existing_dir_for_general_paths
    config_data["general"]["output_path"] = existing_dir_for_general_paths
    return AppConfigManager.from_dict(config_data).stitching_config


def run_registration(tile_dir: str, config) -> reg.EdgeAligner:
    reader = FileSeriesReader(
        tile_dir,
        pattern=config.pattern,
        overlap=config.overlap,
        width=config.width,
        height=config.height,
        layout=config.layout,
        direction=config.direction,
        pixel_size=config.pixel_size,
    )
    channel = config.align_channel if config.align_channel is not None else 0
    aligner = reg.EdgeAligner(
        reader,
        channel=channel,
        max_shift=15,
        alpha=0.01,
        max_error=None,
        filter_sigma=0.0,
        do_make_thumbnail=False,
        randomize=False,
    )
    aligner.run()
    return aligner


def capture_tile_filenames(aligner: reg.EdgeAligner) -> dict:
    """Local tile index -> {channel_map key: filename}, for cross-referencing
    against Stage 0's (globally-indexed) tile table by filename stem — this
    run's own local index numbering has no relationship to Stage 0's."""
    md = aligner.metadata
    return {
        str(i): {str(c): md.filename(i, c) for c in md.channel_map}
        for i in range(md.num_images)
    }


def capture_run(aligner: reg.EdgeAligner) -> dict:
    cache_items = list(aligner._cache.items())  # noqa: SLF001 — this is exactly the internal ashlar exposes for this
    # all_errors was captured by register_all() before the inf-overwrite loop
    # ran, in the same order _cache was being populated — zipping the two
    # (both read post-run, in the same stable dict-insertion order) recovers
    # each edge's PRE-threshold error even though _cache's own error field
    # has since been overwritten to inf for discarded edges.
    assert len(cache_items) == len(aligner.all_errors), (
        "aligner._cache and aligner.all_errors disagree in length — "
        "the order-preservation assumption this capture relies on doesn't hold "
        "for this ashlar version; do not trust error_pre_threshold below."
    )

    spanning_tree_edges = {tuple(sorted(e)) for e in aligner.spanning_tree.edges}

    edges = {}
    for (key, (shift, error_post)), error_pre in zip(cache_items, aligner.all_errors):
        i, j = key
        edges[f"{i},{j}"] = {
            "tile_i": i,
            "tile_j": j,
            "shift": np.asarray(shift).tolist(),
            "error_pre_threshold": float(error_pre),
            "error_post_threshold": float(error_post) if np.isfinite(error_post) else None,
            "kept_by_threshold": bool(np.isfinite(error_post)),
            "in_spanning_tree": tuple(sorted(key)) in spanning_tree_edges,
        }

    positions = {str(i): np.asarray(pos).tolist() for i, pos in enumerate(aligner.positions)}

    return {
        "max_error": float(aligner.max_error),
        "mosaic_shape": list(aligner.mosaic_shape),
        "positions": positions,
        "tile_filenames": capture_tile_filenames(aligner),
        "edges": edges,
        "num_edges_total": len(edges),
        "num_edges_discarded": sum(1 for e in edges.values() if not e["kept_by_threshold"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="Stage 1's manifest JSON.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    args.config = os.path.abspath(args.config)
    args.manifest = os.path.abspath(args.manifest)
    args.out = os.path.abspath(args.out)
    chdir_to_repo_root()

    with open(args.manifest) as f:
        manifest = json.load(f)

    dirs = {
        "control_a": manifest["control_a_dir"],
        "control_b": manifest["control_b_dir"],
        "treatment": manifest["treatment_dir"],
    }

    output = {"manifest_path": args.manifest, "runs": {}}
    for label, tile_dir in dirs.items():
        print(f"Registering '{label}' ({tile_dir})...")
        stitching_config = load_stitching_config(args.config, tile_dir)
        aligner = run_registration(tile_dir, stitching_config)
        run_data = capture_run(aligner)
        output["runs"][label] = run_data
        print(f"  max_error={run_data['max_error']:.4f}  "
              f"edges={run_data['num_edges_total']}  discarded={run_data['num_edges_discarded']}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json_utils.dump(output, f)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
