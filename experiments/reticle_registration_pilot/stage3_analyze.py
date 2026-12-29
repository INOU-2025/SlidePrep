#!/usr/bin/env python
"""Stage 3: analyze Stage 2's capture. Never touches ashlar, never re-registers.

Cross-references Stage 0's classification (globally-indexed, from the whole
acquisition) against Stage 2's capture (locally-indexed, scoped to the
block) by filename stem — the two index spaces share no numbering
relationship, only stems do. Reports, stratified by category (see
``common.edge_classification.CATEGORIES`` — none / horizontal_line /
vertical_line / both_present_separate / both_present_merged /
unclear_single_line / ambiguous_multi):

  - discarded-edge counts per arm
  - per-edge error distributions per arm (pre-threshold only — the
    post-threshold field is inf for every discarded edge and would poison
    any distribution)
  - discarded<->kept transitions between control_a and treatment, with each
    arm's own max_error reported side by side (Decision 4: the threshold
    itself moves between arms for reasons unrelated to edge quality)
  - common-threshold cross-check: each arm's errors reclassified against the
    OTHER arm's max_error, isolating "edges changed" from "threshold moved"
  - paired parallel/perpendicular decomposition of the change in each edge's
    own pairwise shift (treatment - control_a), restricted to edges accepted
    by the threshold in BOTH arms (Decision 2) — a discarded edge's shift
    failed the threshold; it is not a degraded measurement, it's not a
    measurement, and decomposing garbage minus a real value is meaningless
  - tile-level absolute-position drift (control_a -> treatment), reported
    undecomposed, plus a row/column drift-trend view — this targets the
    distinct "misalignment accumulates when chaining tiles" claim, not the
    pairwise mechanism
  - determinism check: control_a vs control_b, covering both preparation and
    registration (Decision 6)

Usage:
    python stage3_analyze.py \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --stage2-json experiments/reticle_registration_pilot/data/block/stage2_capture.json \\
        --out experiments/reticle_registration_pilot/data/block/stage3_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict, Counter

from common import json_utils
from common.edge_classification import CATEGORIES

ANGLE_H = 1.7
ANGLE_V = -88.3


def build_stem_to_local_index(stage2_run: dict) -> dict[str, int]:
    mapping = {}
    for local_index_str, channels in stage2_run["tile_filenames"].items():
        local_index = int(local_index_str)
        for fname in channels.values():
            stem = os.path.splitext(fname)[0]
            mapping[stem] = local_index
    return mapping


def edge_key(i: int, j: int) -> str:
    a, b = sorted((i, j))
    return f"{a},{b}"


def join_block_edges(stage0: dict, stage2: dict) -> tuple[list[dict], int]:
    """Every stage0 edge whose both tiles are in the block, joined against
    all three arms' captured edge data. Returns (joined_edges, num_skipped)."""
    stem_to_local = build_stem_to_local_index(stage2["runs"]["control_a"])
    runs = stage2["runs"]

    joined = []
    skipped = 0
    for e in stage0["edges"]:
        stem_i, stem_j = e.get("stem_i"), e.get("stem_j")
        if stem_i is None or stem_j is None:
            skipped += 1
            continue
        if stem_i not in stem_to_local or stem_j not in stem_to_local:
            continue  # not both in this block — expected for most whole-acquisition edges
        li, lj = stem_to_local[stem_i], stem_to_local[stem_j]
        key = edge_key(li, lj)

        arm_data = {}
        ok = True
        for arm in ("control_a", "control_b", "treatment"):
            if key not in runs[arm]["edges"]:
                ok = False
                break
            arm_data[arm] = runs[arm]["edges"][key]
        if not ok:
            skipped += 1
            continue

        joined.append({
            "category": e["category"],
            "adjacency": e["adjacency"],
            "local_i": li,
            "local_j": lj,
            "stem_i": stem_i,
            "stem_j": stem_j,
            **{arm: arm_data[arm] for arm in arm_data},
        })
    return joined, skipped


def discarded_counts(joined_edges: list[dict]) -> dict:
    result = {cat: {"control_a": 0, "control_b": 0, "treatment": 0, "total": 0} for cat in CATEGORIES}
    for e in joined_edges:
        cat = e["category"]
        result[cat]["total"] += 1
        for arm in ("control_a", "control_b", "treatment"):
            if not e[arm]["kept_by_threshold"]:
                result[cat][arm] += 1
    return result


def error_distributions(joined_edges: list[dict]) -> dict:
    result = {}
    for cat in CATEGORIES:
        result[cat] = {}
        for arm in ("control_a", "control_b", "treatment"):
            values = [e[arm]["error_pre_threshold"] for e in joined_edges if e["category"] == cat]
            if values:
                result[cat][arm] = {
                    "n": len(values), "min": min(values), "max": max(values),
                    "mean": sum(values) / len(values),
                    "median": sorted(values)[len(values) // 2],
                    "values": values,
                }
            else:
                result[cat][arm] = {"n": 0}
    return result


def error_stats(values: list[float]) -> dict:
    """n, median, and IQR (Q1/Q3, inclusive/linear-interpolation method) of a
    pre-threshold error sample. Unlike a discard count (a thresholded
    binary), this doesn't hide the size of the underlying change — reported
    even for cells where nothing crossed the threshold at all."""
    if not values:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    if len(values) == 1:
        v = values[0]
        return {"n": 1, "median": v, "q25": v, "q75": v, "iqr": 0.0}
    q25, _, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return {"n": len(values), "median": statistics.median(values), "q25": q25, "q75": q75, "iqr": q75 - q25}


def category_adjacency_breakdown(joined_edges: list[dict]) -> dict:
    """Every (category, adjacency) cell — none/horizontal_line/vertical_line/
    both_present_separate/both_present_merged x side_by_side/stacked — with,
    per arm: total/kept/discarded_by_error/discarded_by_shift/discard_rate,
    plus the pre-threshold error distribution (n/median/IQR) over ALL edges
    in the cell regardless of kept/discarded status. Pure regrouping of
    Stage 0's adjacency field and Stage 2's already-captured per-edge data —
    no new registration, no new preparation.
    """
    result = {}
    for cat in CATEGORIES:
        result[cat] = {}
        for adjacency in ("side_by_side", "stacked"):
            cell_edges = [e for e in joined_edges if e["category"] == cat and e["adjacency"] == adjacency]
            total = len(cell_edges)
            by_arm = {}
            for arm in ("control_a", "control_b", "treatment"):
                arm_edges = [e[arm] for e in cell_edges]
                kept = sum(1 for a in arm_edges if a["kept_by_threshold"])
                discarded_by_error = sum(1 for a in arm_edges if a["discard_reason"] in ("error", "both"))
                discarded_by_shift = sum(1 for a in arm_edges if a["discard_reason"] in ("shift", "both"))
                by_arm[arm] = {
                    "kept": kept,
                    "discarded_by_error": discarded_by_error,
                    "discarded_by_shift": discarded_by_shift,
                    "discard_rate": ((total - kept) / total) if total else None,
                    "error_pre_threshold": error_stats([a["error_pre_threshold"] for a in arm_edges]),
                }
            result[cat][adjacency] = {"total_edges": total, "by_arm": by_arm}
    return result


def print_category_adjacency_breakdown(breakdown: dict) -> None:
    print("\nCategory x adjacency breakdown (per arm: kept / discarded_by_error / discarded_by_shift / "
          "discard_rate; error_pre_threshold median [Q1, Q3]):")
    for cat in CATEGORIES:
        for adjacency in ("side_by_side", "stacked"):
            cell = breakdown[cat][adjacency]
            total = cell["total_edges"]
            print(f"  {cat:22s} {adjacency:13s} (n={total})")
            for arm in ("control_a", "control_b", "treatment"):
                a = cell["by_arm"][arm]
                rate = f"{a['discard_rate']:.1%}" if a["discard_rate"] is not None else "n/a"
                es = a["error_pre_threshold"]
                err = (f"median={es['median']:.4f} [{es['q25']:.4f}, {es['q75']:.4f}]"
                       if es["n"] else "n/a")
                print(f"      {arm:10s} kept={a['kept']:4d}  disc_error={a['discarded_by_error']:4d}  "
                      f"disc_shift={a['discarded_by_shift']:4d}  discard_rate={rate:>6s}  "
                      f"error_pre_threshold: {err}")


def transition_counts(joined_edges: list[dict]) -> dict:
    result = {}
    for cat in CATEGORIES:
        counts = Counter()
        for e in joined_edges:
            if e["category"] != cat:
                continue
            a_kept = e["control_a"]["kept_by_threshold"]
            t_kept = e["treatment"]["kept_by_threshold"]
            counts[(a_kept, t_kept)] += 1
        result[cat] = {
            "kept_to_kept": counts[(True, True)],
            "kept_to_discarded": counts[(True, False)],
            "discarded_to_kept": counts[(False, True)],
            "discarded_to_discarded": counts[(False, False)],
        }
    return result


def common_threshold_cross_check(joined_edges: list[dict], stage2: dict) -> dict:
    """Reclassify each arm's errors against the OTHER arm's max_error threshold."""
    max_error_a = stage2["runs"]["control_a"]["max_error"]
    max_error_t = stage2["runs"]["treatment"]["max_error"]

    result = {cat: {
        "max_error_control_a": max_error_a, "max_error_treatment": max_error_t,
        "control_a_kept_own_threshold": 0, "control_a_kept_treatment_threshold": 0,
        "treatment_kept_own_threshold": 0, "treatment_kept_control_a_threshold": 0,
        "n": 0,
    } for cat in CATEGORIES}

    for e in joined_edges:
        cat = e["category"]
        r = result[cat]
        r["n"] += 1
        err_a = e["control_a"]["error_pre_threshold"]
        err_t = e["treatment"]["error_pre_threshold"]
        if err_a <= max_error_a:
            r["control_a_kept_own_threshold"] += 1
        if err_a <= max_error_t:
            r["control_a_kept_treatment_threshold"] += 1
        if err_t <= max_error_t:
            r["treatment_kept_own_threshold"] += 1
        if err_t <= max_error_a:
            r["treatment_kept_control_a_threshold"] += 1
    return result


def paired_decomposition(joined_edges: list[dict]) -> dict:
    """Delta-shift (treatment - control_a) decomposed parallel/perpendicular
    to the edge's own line orientation, restricted to edges accepted by the
    threshold in BOTH control_a and treatment (Decision 2)."""
    result = {cat: [] for cat in ("horizontal_line", "vertical_line")}
    excluded_not_paired_accepted = 0

    for e in joined_edges:
        cat = e["category"]
        if cat not in result:
            continue
        if not (e["control_a"]["kept_by_threshold"] and e["treatment"]["kept_by_threshold"]):
            excluded_not_paired_accepted += 1
            continue

        angle_deg = ANGLE_H if cat == "horizontal_line" else ANGLE_V
        angle_rad = math.radians(angle_deg)
        parallel_unit = (math.sin(angle_rad), math.cos(angle_rad))  # (dy, dx)
        perp_unit = (-math.cos(angle_rad), math.sin(angle_rad))

        shift_a = e["control_a"]["shift"]
        shift_t = e["treatment"]["shift"]
        delta = (shift_t[0] - shift_a[0], shift_t[1] - shift_a[1])

        parallel_component = delta[0] * parallel_unit[0] + delta[1] * parallel_unit[1]
        perp_component = delta[0] * perp_unit[0] + delta[1] * perp_unit[1]

        result[cat].append({
            "stem_i": e["stem_i"], "stem_j": e["stem_j"],
            "delta_shift": list(delta),
            "parallel_component": parallel_component,
            "perpendicular_component": perp_component,
        })

    return {"by_category": result, "excluded_not_accepted_in_both_arms": excluded_not_paired_accepted}


def tile_position_drift(stage0: dict, stage2: dict) -> dict:
    """Undecomposed |Δposition| between control_a and treatment, per tile,
    plus row/column drift-trend views. Targets the propagation claim, not
    the pairwise mechanism."""
    stem_to_local = build_stem_to_local_index(stage2["runs"]["control_a"])
    local_to_nominal = {}
    for t in stage0["tiles"]:
        for fname in t["filenames_by_channel"].values():
            stem = os.path.splitext(fname)[0]
            if stem in stem_to_local:
                local_to_nominal[stem_to_local[stem]] = (t["nominal_row"], t["nominal_col"])

    pos_a = stage2["runs"]["control_a"]["positions"]
    pos_t = stage2["runs"]["treatment"]["positions"]

    per_tile = []
    for local_index_str, (row, col) in ((str(i), rc) for i, rc in local_to_nominal.items()):
        if local_index_str not in pos_a or local_index_str not in pos_t:
            continue
        pa, pt = pos_a[local_index_str], pos_t[local_index_str]
        delta = (pt[0] - pa[0], pt[1] - pa[1])
        magnitude = math.hypot(*delta)
        direction_deg = math.degrees(math.atan2(delta[0], delta[1]))
        per_tile.append({
            "local_index": int(local_index_str), "nominal_row": row, "nominal_col": col,
            "delta_position": list(delta), "magnitude": magnitude, "direction_deg": direction_deg,
        })

    by_row = defaultdict(list)
    by_col = defaultdict(list)
    for t in per_tile:
        by_row[t["nominal_row"]].append((t["nominal_col"], t["magnitude"]))
        by_col[t["nominal_col"]].append((t["nominal_row"], t["magnitude"]))
    for row in by_row:
        by_row[row].sort()
    for col in by_col:
        by_col[col].sort()

    return {
        "per_tile": per_tile,
        "drift_trend_by_row": {str(k): v for k, v in sorted(by_row.items())},
        "drift_trend_by_col": {str(k): v for k, v in sorted(by_col.items())},
    }


def determinism_check(stage2: dict) -> dict:
    a = stage2["runs"]["control_a"]
    b = stage2["runs"]["control_b"]

    positions_exact = a["positions"] == b["positions"]
    max_pos_diff = max(
        (abs(a["positions"][k][d] - b["positions"][k][d])
         for k in a["positions"] if k in b["positions"] for d in (0, 1)),
        default=0.0,
    )

    edges_exact = a["edges"] == b["edges"]
    max_shift_diff = max(
        (abs(a["edges"][k]["shift"][d] - b["edges"][k]["shift"][d])
         for k in a["edges"] if k in b["edges"] for d in (0, 1)),
        default=0.0,
    )
    max_error_diff_edges = max(
        (abs(a["edges"][k]["error_pre_threshold"] - b["edges"][k]["error_pre_threshold"])
         for k in a["edges"] if k in b["edges"]),
        default=0.0,
    )

    return {
        "positions_exactly_equal": positions_exact,
        "max_position_abs_diff": max_pos_diff,
        "edges_exactly_equal": edges_exact,
        "max_shift_abs_diff": max_shift_diff,
        "max_error_pre_threshold_abs_diff": max_error_diff_edges,
        "max_error_threshold_a": a["max_error"],
        "max_error_threshold_b": b["max_error"],
        "max_error_threshold_exactly_equal": a["max_error"] == b["max_error"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage0-json", required=True)
    parser.add_argument("--stage2-json", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.stage0_json) as f:
        stage0 = json.load(f)
    with open(args.stage2_json) as f:
        stage2 = json.load(f)

    joined_edges, num_skipped = join_block_edges(stage0, stage2)
    print(f"Joined {len(joined_edges)} edges across Stage 0 classification and Stage 2 capture "
          f"({num_skipped} skipped — missing stem/mask or cross-arm mismatch).")

    report = {
        "num_joined_edges": len(joined_edges),
        "num_skipped_edges": num_skipped,
        "discarded_edge_counts": discarded_counts(joined_edges),
        "error_distributions": error_distributions(joined_edges),
        "category_adjacency_breakdown": category_adjacency_breakdown(joined_edges),
        "transition_counts_control_a_to_treatment": transition_counts(joined_edges),
        "common_threshold_cross_check": common_threshold_cross_check(joined_edges, stage2),
        "paired_delta_shift_decomposition": paired_decomposition(joined_edges),
        "tile_position_drift": tile_position_drift(stage0, stage2),
        "determinism_check_control_a_vs_control_b": determinism_check(stage2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json_utils.dump(report, f)

    det = report["determinism_check_control_a_vs_control_b"]
    print(f"\nDeterminism (control_a vs control_b): "
          f"positions_exact={det['positions_exactly_equal']} "
          f"edges_exact={det['edges_exactly_equal']} "
          f"max_error_exact={det['max_error_threshold_exactly_equal']}")
    if not (det["positions_exactly_equal"] and det["edges_exactly_equal"]):
        print("  NOT bit-exact — max abs diffs: "
              f"position={det['max_position_abs_diff']:.6g} "
              f"shift={det['max_shift_abs_diff']:.6g} "
              f"error={det['max_error_pre_threshold_abs_diff']:.6g}")
        print("  This is itself a finding (preparation and/or registration nondeterminism) "
              "that has to be accounted for before the control-vs-treatment comparison means anything.")

    print(f"\nDiscarded-edge counts: {json.dumps(report['discarded_edge_counts'], indent=2)}")

    print_category_adjacency_breakdown(report["category_adjacency_breakdown"])

    decomp = report["paired_delta_shift_decomposition"]
    for cat, entries in decomp["by_category"].items():
        print(f"\n{cat}: {len(entries)} edges accepted in both arms "
              f"(decomposition is meaningless outside this set — "
              f"{decomp['excluded_not_accepted_in_both_arms']} edges excluded across all categories for this reason)")

    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
