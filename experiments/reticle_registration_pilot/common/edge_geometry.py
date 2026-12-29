"""Nominal tile-grid geometry — adjacency and overlap regions, no registration.

Builds an ``ashlar.reg.EdgeAligner`` but never calls ``.run()`` on it: its
``neighbors_graph`` property and ``metadata.tile_position``/``tile_size`` are
computed purely from nominal grid geometry (filenames + config), so accessing
them triggers no phase correlation, no threshold permutation test, nothing
expensive. This is deliberate (Decision 3 in the plan): classification must
be nominal-geometry-only, identical across all three registration arms, never
derived from a registered ``positions`` array that differs between arms.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ashlar import reg
from ashlar.fileseries import FileSeriesReader


@dataclass(frozen=True)
class TileInfo:
    index: int
    filenames_by_channel: dict[int, str]  # channel_map index -> filename, all channels for this series
    nominal_row: int
    nominal_col: int


def build_nominal_aligner(tile_dir: str, config) -> reg.EdgeAligner:
    """Construct (but never run) an EdgeAligner purely for its nominal geometry.

    Args:
        tile_dir: Directory of tiles matching ``config.pattern``.
        config: A ``StitchingConfig`` (or anything with the same attributes:
            pattern, overlap, width, height, layout, direction, pixel_size).

    Returns:
        An ``EdgeAligner`` that has NOT had ``.run()`` called on it. Only
        ``.neighbors_graph``, ``.metadata``, ``.num_images`` are safe/cheap to
        use; anything touching registered positions/shifts would require
        ``.run()`` and is out of scope here by design.
    """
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
    # channel is irrelevant here — we never call .run(), so no image data is
    # ever read for registration purposes.
    return reg.EdgeAligner(reader, channel=channel)


def list_tiles(aligner: reg.EdgeAligner) -> list[TileInfo]:
    """Every tile's index, per-channel filenames, and nominal (row, col) grid position.

    Filenames are keyed by ``channel_map`` index (not raw channel value —
    ``metadata.filename(series, c)`` expects the former), covering every
    channel present for that series. Which channel is "the grid-cleaned one"
    is a per-tile fact discoverable only by checking which channel has an
    ``inpaint_masks/`` sidecar, exactly like ``write_inpaint_mask()`` does —
    this function deliberately does not guess.
    """
    md = aligner.metadata
    tiles = []
    for i in range(md.num_images):
        row, col = md.tile_rc(i)
        filenames = {c: md.filename(i, c) for c in md.channel_map}
        tiles.append(TileInfo(index=i, filenames_by_channel=filenames, nominal_row=int(row), nominal_col=int(col)))
    return tiles


def nominal_edges(aligner: reg.EdgeAligner) -> list[tuple[int, int]]:
    """All geometrically-adjacent tile pairs, sorted ``(i, j)`` with ``i < j``."""
    return [tuple(sorted(e)) for e in aligner.neighbors_graph.edges]


def overlap_rect_local(aligner: reg.EdgeAligner, i: int, j: int):
    """Nominal overlap rectangle between tiles i and j, in each tile's own local pixel coords.

    Returns ``((y0_i, y1_i, x0_i, x1_i), (y0_j, y1_j, x0_j, x1_j))``, or
    ``None`` if the nominal footprints don't actually intersect (shouldn't
    happen for an edge already in ``neighbors_graph``, but checked
    defensively since that graph's adjacency test is a looser L1-distance
    heuristic, not an exact intersection test).
    """
    md = aligner.metadata
    pos_i = md.tile_position(i)  # (row, col) nominal top-left, float
    pos_j = md.tile_position(j)
    size = md.tile_size(i)  # (height, width), same for all tiles

    y0_i, x0_i = pos_i
    y1_i, x1_i = pos_i + size
    y0_j, x0_j = pos_j
    y1_j, x1_j = pos_j + size

    iy0, ix0 = max(y0_i, y0_j), max(x0_i, x0_j)
    iy1, ix1 = min(y1_i, y1_j), min(x1_i, x1_j)
    if iy0 >= iy1 or ix0 >= ix1:
        return None

    local_i = (int(round(iy0 - y0_i)), int(round(iy1 - y0_i)), int(round(ix0 - x0_i)), int(round(ix1 - x0_i)))
    local_j = (int(round(iy0 - y0_j)), int(round(iy1 - y0_j)), int(round(ix0 - x0_j)), int(round(ix1 - x0_j)))
    return local_i, local_j


def find_grid_cleaned_mask(tile: TileInfo, mask_dir: str) -> tuple[str, str] | None:
    """Find this tile's grid-cleaned channel by checking which one has a mask sidecar.

    Mirrors ``PipelineService.write_tile_mask()``'s naming convention
    (``<mask_dir>/<tile_stem>.png``) and ``write_inpaint_mask()``'s
    "try every channel, use whichever has a mask" lookup — at most one
    channel is ever grid-cleaned per series.

    Returns:
        ``(stem, mask_path)`` for the grid-cleaned channel, or ``None`` if
        this tile has no mask at all (e.g. it never matched ``suffix_filter``,
        or grid removal didn't run for this job).
    """
    for fname in tile.filenames_by_channel.values():
        stem = os.path.splitext(fname)[0]
        candidate = os.path.join(mask_dir, f"{stem}.png")
        if os.path.exists(candidate):
            return stem, candidate
    return None


# ---------------------------------------------------------------------------
# Block-scoped geometry correctness.
#
# ashlar.fileseries.FileSeriesMetadata.tile_rc(i) computes (row, col) as
# i // width, i % width (or the height-based equivalent for
# direction="vertical") where i is the LOCAL enumeration index (0..N-1) over
# whatever files are actually present in a directory, sorted by their
# embedded series number — never validated against width/height, and with no
# connection to a tile's true global series number beyond sort order. For the
# whole acquisition this is harmless (nothing missing, so local index == true
# series number). For a directory holding only a rectangular SUBSET of the
# acquisition (a "block"), leaving width/height at the whole acquisition's
# values silently scrambles relative nominal geometry: wrong tile_rc() ->
# wrong tile_position() -> wrong neighbors_graph adjacency and wrong
# per-pair overlap windows. This is the same mechanism already confirmed
# empirically elsewhere in this project (a 697-vs-686-tile directory silently
# placed 11 extra tiles as a phantom 15th column).
#
# The functions below are the one place this gets fixed: block width/height
# are always DERIVED from the requested row/col range, never hand-typed, and
# both a solid-rectangle count/coverage check and a corner-ordering check are
# run before anything trusts a block-scoped aligner's own geometry. Needed
# identically by stage1_prepare_block.py, stage2_capture_registration.py, and
# sweep_max_shift.py — centralized here rather than duplicated 3x, since a
# copy-paste drift in any one copy would silently reintroduce the exact bug
# this exists to prevent.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockDims:
    row_min: int
    row_max: int
    col_min: int
    col_max: int
    width: int   # col_max - col_min + 1
    height: int  # row_max - row_min + 1


def derive_block_dims(row_min: int, row_max: int, col_min: int, col_max: int) -> BlockDims:
    """Block width/height — ALWAYS derived from the row/col range, never passed by hand."""
    width = col_max - col_min + 1
    height = row_max - row_min + 1
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid block range: row=[{row_min},{row_max}] col=[{col_min},{col_max}]")
    return BlockDims(row_min=row_min, row_max=row_max, col_min=col_min, col_max=col_max, width=width, height=height)


def select_block_tiles(stage0_tiles: list[dict], row_min: int, row_max: int, col_min: int, col_max: int) -> list[dict]:
    """Every tile from Stage 0's ``tiles`` table within a nominal row/col range (inclusive)."""
    return [
        t for t in stage0_tiles
        if row_min <= t["nominal_row"] <= row_max and col_min <= t["nominal_col"] <= col_max
    ]


def assert_block_is_solid_rectangle(block_tiles: list[dict], dims: BlockDims) -> None:
    """Fail loudly if the selected tiles don't form a solid, gap-free rectangle.

    Two checks: (1) count — ``len(block_tiles) == dims.width * dims.height``,
    exactly what would have caught the earlier 697-vs-686 bug at the time;
    (2) full coverage — the SET of ``(nominal_row, nominal_col)`` present
    exactly equals the full expected grid, defense in depth beyond the count
    check alone (a duplicate tile could otherwise mask a real gap). Raises
    ``ValueError`` (not a bare ``assert``, which can be stripped with
    ``-O``) — a gap here silently shifts every tile after it into the wrong
    cell once ``tile_rc()`` runs on the block.
    """
    expected_n = dims.width * dims.height
    if len(block_tiles) != expected_n:
        raise ValueError(
            f"Block row=[{dims.row_min},{dims.row_max}] col=[{dims.col_min},{dims.col_max}] "
            f"expects a solid {dims.width}x{dims.height}={expected_n}-tile rectangle, found "
            f"{len(block_tiles)}. A gap here silently corrupts every tile's local index/position "
            "after the gap (ashlar's tile_rc() has no bounds validation) — fix the range or "
            "investigate the missing tiles before proceeding."
        )
    expected_coords = {(r, c) for r in range(dims.row_min, dims.row_max + 1) for c in range(dims.col_min, dims.col_max + 1)}
    actual_coords = {(t["nominal_row"], t["nominal_col"]) for t in block_tiles}
    if actual_coords != expected_coords:
        missing = sorted(expected_coords - actual_coords)
        extra = sorted(actual_coords - expected_coords)
        raise ValueError(
            f"Block is not a solid rectangle despite matching tile count: missing={missing} unexpected/duplicate={extra}"
        )


def with_block_dims(config, dims: BlockDims):
    """A copy of ``config`` (a ``StitchingConfig``) with width/height overridden to the block's own derived dims."""
    return config.model_copy(update={"width": dims.width, "height": dims.height})


def verify_block_corner_ordering(block_aligner: reg.EdgeAligner, dims: BlockDims, block_tiles: list[dict]) -> list[dict]:
    """Check the block's 4 corner tiles' LOCAL (row, col) — as ``block_aligner``'s
    own ``tile_rc()`` computes them — against what they should be: each
    corner's true global ``(nominal_row, nominal_col)`` from ``block_tiles``,
    translated to the block's own origin (``local = (nominal_row - row_min,
    nominal_col - col_min)``).

    ``tile_rc()`` assumes the local file-enumeration order (sorted by
    embedded series number) matches the raster/serpentine order implied by
    ``direction``/``layout``; cropping a rectangle out of a larger
    acquisition doesn't guarantee that holds by itself (the solid-rectangle
    check above only confirms the right TILES are present, not that ashlar
    will order them correctly) — this is what actually confirms it, for the
    4 corners at least.

    ``block_aligner`` must already be built with dims-corrected width/height
    (see ``with_block_dims``) over the SAME tile directory ``block_tiles``
    was copied into — that's the caller's responsibility; this function only
    checks, never mutates. Raises ``ValueError`` naming every failing corner
    if any mismatch. Returns the 4 per-corner check records on success.

    NOTE: ``TileInfo.nominal_row``/``nominal_col`` as returned by
    ``list_tiles(block_aligner)`` here means "block-LOCAL row/col per
    ashlar's own tile_rc()" — NOT the whole-acquisition global meaning the
    same field name has everywhere else in this codebase (Stage 0's tiles,
    or ``list_tiles()`` over the full acquisition).
    """
    corners = [
        ("row_min,col_min", dims.row_min, dims.col_min),
        ("row_min,col_max", dims.row_min, dims.col_max),
        ("row_max,col_min", dims.row_max, dims.col_min),
        ("row_max,col_max", dims.row_max, dims.col_max),
    ]
    nominal_to_stem = {
        (t["nominal_row"], t["nominal_col"]): os.path.splitext(next(iter(t["filenames_by_channel"].values())))[0]
        for t in block_tiles
    }
    block_local_tiles = list_tiles(block_aligner)
    stem_to_local = {
        os.path.splitext(fname)[0]: ti.index
        for ti in block_local_tiles for fname in ti.filenames_by_channel.values()
    }
    local_by_index = {ti.index: ti for ti in block_local_tiles}

    results = []
    for label, exp_row, exp_col in corners:
        stem = nominal_to_stem.get((exp_row, exp_col))
        if stem is None:
            raise ValueError(
                f"Corner {label} ({exp_row},{exp_col}) not found among block_tiles — "
                "call assert_block_is_solid_rectangle() first."
            )
        local_index = stem_to_local.get(stem)
        if local_index is None:
            raise ValueError(f"Corner {label} stem '{stem}' not found in block_aligner's tile set.")
        actual = local_by_index[local_index]
        expected = (exp_row - dims.row_min, exp_col - dims.col_min)
        matched = (actual.nominal_row, actual.nominal_col) == expected
        results.append({
            "corner": label, "stem": stem,
            "expected_local_rc": expected,
            "actual_local_rc": (actual.nominal_row, actual.nominal_col),
            "matched": matched,
        })

    failed = [r for r in results if not r["matched"]]
    if failed:
        detail = "; ".join(
            f"{r['corner']} (stem={r['stem']}): expected {r['expected_local_rc']}, ashlar computed {r['actual_local_rc']}"
            for r in failed
        )
        raise ValueError(f"Block corner ordering check FAILED for {len(failed)}/4 corners: {detail}")
    return results
