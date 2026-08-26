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
