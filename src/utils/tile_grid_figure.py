"""Draws seam lines at tile overlaps over a crop of an assembled mosaic,
from real per-tile registration positions — a QA/figure tool, not a
pipeline step.

Deliberately takes raw positions/tile_size/neighbor-edge tuples rather than
an Ashlar reader or aligner: callers that already ran registration (e.g.
:func:`src.utils.stitching_utils.write_inpaint_mask`, or
``scripts/draw_tile_grid.py``) pass its ``aligner.positions``/tile size/
``aligner.neighbors_graph.edges()`` straight through, so this module never
re-derives placement or adjacency itself, and never imports ``ashlar`` or
``networkx``.

Draws seams, not tile outlines: two neighboring tiles overlap by design
(~10% in production), so drawing each tile's full rectangle puts two edges
inside every shared overlap band, producing a doubled/nested-rectangle
artifact that visually resembles the reticle the pipeline removes. Instead,
one dashed line is drawn through the midline of each real overlap band —
where the seam actually is.

A given grid boundary (one column boundary, or one row boundary) is crossed
by more than one neighbor-tile pair — one per row it runs through, or per
column — each independently registered. Seams sharing a boundary are merged
into a single line (average midline, union extent) rather than drawn
separately, or the doubled-rectangle artifact above would reappear as a
doubled/multiplied line instead. The merged line is therefore a straight
best-fit summary of the boundary, not the exact (possibly slightly
staggered, tile-to-tile) path any individual registered seam took —
appropriate for a QA/figure tool, not a precision measurement.
"""

from __future__ import annotations

import math
import os
from typing import Iterable, Sequence

import cv2
import numpy as np
import tifffile
import zarr

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1), half-open, pixels
Segment = tuple[int, int, int, int]  # (x0, y0, x1, y1) endpoints, pixels


def bounding_box_for_tiles(
    positions: Sequence[Sequence[float]],
    tile_size: Sequence[float],
    tile_indices: Sequence[int],
    padding: int = 0,
) -> Box:
    """Absolute mosaic-pixel crop box covering exactly the given tiles.

    ``tile_indices`` are Ashlar's own per-tile indices — the same ``i`` that
    indexes ``positions`` (``aligner.positions[i]``) and
    ``reader.metadata.filename(i, c)``. To find a tile's row/col in the
    declared grid: ``row, col = reader.metadata.tile_rc(i)``.

    Args:
        positions: Per-tile ``(row, col)`` absolute mosaic-pixel positions.
        tile_size: ``(height, width)`` shared by every tile.
        tile_indices: Which tiles to cover, by their position in ``positions``.
        padding: Extra pixels added on every side, so boundary lines for the
            outermost requested tiles aren't flush against the crop edge.

    Returns:
        ``(x0, y0, x1, y1)`` bounding box covering every listed tile, plus
        padding. Not clipped to the mosaic's own extent — negative values
        or values beyond the mosaic are the caller's/reader's concern, same
        as any other crop box.
    """
    if not tile_indices:
        raise ValueError("tile_indices must not be empty")

    tile_h, tile_w = tile_size
    rows = [positions[i][0] for i in tile_indices]
    cols = [positions[i][1] for i in tile_indices]

    x0 = min(cols) - padding
    y0 = min(rows) - padding
    x1 = max(c + tile_w for c in cols) + padding
    y1 = max(r + tile_h for r in rows) + padding
    return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))


def _seam_segment(
    pos_i: Sequence[float],
    pos_j: Sequence[float],
    tile_size: Sequence[float],
) -> Segment | None:
    """The seam line between two adjacent tiles, in absolute mosaic pixels.

    Mirrors ``ashlar.reg.Intersection``'s overlap-rectangle logic (top-left =
    per-axis max of the two tiles' top-lefts, bottom-right = per-axis min of
    their bottom-rights) but using each tile's *real*, post-registration
    position rather than Ashlar's own nominal-position version of it — the
    seam should reflect where the tiles actually ended up, not the declared
    grid.

    Orientation comes from the overlap rectangle's own aspect ratio, not
    from grid row/col — robust to a tile having drifted slightly off its
    nominal grid line during registration:

    - overlap narrower than it is tall -> tiles are side-by-side -> the seam
      is a vertical line through the overlap's horizontal midpoint.
    - overlap wider than (or equal to) tall -> tiles are stacked -> the seam
      is a horizontal line through the overlap's vertical midpoint.

    Args:
        pos_i: Tile i's real ``(row, col)`` top-left corner.
        pos_j: Tile j's real ``(row, col)`` top-left corner.
        tile_size: ``(height, width)`` shared by every tile.

    Returns:
        ``(x0, y0, x1, y1)`` seam endpoints in absolute mosaic pixels, or
        ``None`` if the two tiles' real positions no longer actually
        overlap (registration moved a nominal neighbor apart) — a defensive
        skip, not an error, since this is expected to be rare but possible.
    """
    row_i, col_i = pos_i
    row_j, col_j = pos_j
    h, w = tile_size

    ox0 = max(col_i, col_j)
    oy0 = max(row_i, row_j)
    ox1 = min(col_i + w, col_j + w)
    oy1 = min(row_i + h, row_j + h)

    overlap_w = ox1 - ox0
    overlap_h = oy1 - oy0
    if overlap_w <= 0 or overlap_h <= 0:
        return None

    if overlap_w < overlap_h:
        x_mid = (ox0 + ox1) / 2
        return (int(round(x_mid)), int(round(oy0)), int(round(x_mid)), int(round(oy1)))
    else:
        y_mid = (oy0 + oy1) / 2
        return (int(round(ox0)), int(round(y_mid)), int(round(ox1)), int(round(y_mid)))


def _merge_seam_group(group: list[Segment], vertical: bool) -> Segment:
    """Collapses several seams sharing one grid boundary into a single line.

    The midline coordinate (x for a vertical seam, y for a horizontal one)
    is averaged across the group; the line spans the union of the group's
    own extents along its length. With staggered registered positions this
    produces a straight best-fit line through what is, tile to tile,
    actually a slightly staggered boundary — a legible summary for a QA
    figure, not a claim that the underlying seam is perfectly straight.
    """
    if vertical:
        x_mid = round(sum(s[0] for s in group) / len(group))
        y0 = min(s[1] for s in group)
        y1 = max(s[3] for s in group)
        return (x_mid, y0, x_mid, y1)
    else:
        y_mid = round(sum(s[1] for s in group) / len(group))
        x0 = min(s[0] for s in group)
        x1 = max(s[2] for s in group)
        return (x0, y_mid, x1, y_mid)


def seam_segments_in_crop(
    positions: Sequence[Sequence[float]],
    tile_size: Sequence[float],
    neighbor_edges: Iterable[tuple[int, int]],
    tile_rc: Sequence[tuple[int, int]],
    crop_box: Box,
) -> list[Segment]:
    """One merged seam segment per grid boundary that intersects ``crop_box``.

    A single column boundary (or row boundary) in the tile grid is crossed
    by one neighbor-tile pair per row (or column) it runs through, each with
    its own independently-registered position. Emitting one segment per
    edge therefore draws several nearly-coincident lines on top of each
    other at the same seam — visibly a doubled/multiplied line. Pairs that
    share a grid boundary (same pair of grid columns, for a vertical seam;
    same pair of grid rows, for a horizontal one — determined from
    ``tile_rc``, not from proximity of the registered positions themselves)
    are merged via :func:`_merge_seam_group` into one segment before the
    crop filter runs, so the merge reflects the boundary's full extent
    across the mosaic, not just the portion inside this particular crop.

    Args:
        positions: Per-tile ``(row, col)`` absolute mosaic-pixel top-left
            corners, in the same order/units as Ashlar's own
            ``EdgeAligner.positions`` (row=y, col=x).
        tile_size: ``(height, width)`` shared by every tile, e.g.
            ``FileSeriesMetadata.tile_size(0)``.
        neighbor_edges: Plain ``(i, j)`` tile-index pairs Ashlar considers
            geometrically adjacent — pass ``list(aligner.neighbors_graph.edges())``
            directly; this module never re-derives adjacency, and diagonal/
            corner-only pairs are already excluded by that graph.
        tile_rc: Per-tile ``(row, col)`` position *in the declared tile
            grid* (not pixels) — pass
            ``[reader.metadata.tile_rc(i) for i in range(n_tiles)]``. Used
            only to decide which seams share a grid boundary; this module
            still never imports ``ashlar`` to derive it itself.
        crop_box: ``(x0, y0, x1, y1)`` region of the mosaic to render, in
            absolute mosaic pixels. Half-open: a seam exactly on the
            boundary with zero-width overlap is not counted as intersecting.

    Returns:
        One merged ``(x0, y0, x1, y1)`` segment per intersecting grid
        boundary, translated into the crop's own coordinate frame (i.e.
        ``crop_box``'s top-left maps to ``(0, 0)``). Not clipped to the
        crop — the caller's drawing step clips implicitly.
    """
    groups: dict[tuple[bool, tuple[int, int]], list[Segment]] = {}
    for i, j in neighbor_edges:
        seam = _seam_segment(positions[i], positions[j], tile_size)
        if seam is None:
            continue
        sx0, sy0, sx1, sy1 = seam
        vertical = sx0 == sx1
        row_i, col_i = tile_rc[i]
        row_j, col_j = tile_rc[j]
        boundary = tuple(sorted((col_i, col_j))) if vertical else tuple(sorted((row_i, row_j)))
        groups.setdefault((vertical, boundary), []).append(seam)

    crop_x0, crop_y0, crop_x1, crop_y1 = crop_box

    segments: list[Segment] = []
    for (vertical, _boundary), group in groups.items():
        sx0, sy0, sx1, sy1 = _merge_seam_group(group, vertical)

        intersects = (
            sx0 < crop_x1 and sx1 > crop_x0
            and sy0 < crop_y1 and sy1 > crop_y0
        )
        if not intersects:
            continue

        segments.append((sx0 - crop_x0, sy0 - crop_y0, sx1 - crop_x0, sy1 - crop_y0))
    return segments


def _draw_dashed_line(
    image: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_length: int,
    gap_length: int,
) -> None:
    """Draws a dashed line from ``pt1`` to ``pt2`` onto ``image`` in place.

    OpenCV has no dashed-line primitive — this steps along the ``pt1``-to-
    ``pt2`` unit vector in ``dash_length + gap_length`` increments, drawing
    one short ``cv2.line`` per dash. Implemented generally (not as an
    axis-aligned special case) even though every segment this module
    produces is axis-aligned, since the general form costs only a couple of
    extra lines and stays correct regardless.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return

    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    period = dash_length + gap_length

    pos = 0.0
    while pos < length:
        dash_end = min(pos + dash_length, length)
        start = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
        end = (int(round(x1 + ux * dash_end)), int(round(y1 + uy * dash_end)))
        cv2.line(image, start, end, color, thickness)
        pos += period


def draw_tile_grid(
    crop_image: np.ndarray,
    seam_segments: Sequence[Segment],
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 1,
    dash_length: int = 10,
    gap_length: int = 6,
) -> np.ndarray:
    """Draws tile seam lines onto a copy of ``crop_image``.

    Deliberately thin and dashed, not thick and solid: a dashed line reads
    as an annotation over the image; a thick solid one reads as content —
    don't "helpfully" thicken this back up.

    Args:
        crop_image: The crop to annotate — grayscale (2D) or BGR (3D).
        seam_segments: Crop-relative ``(x0, y0, x1, y1)`` seam endpoints, as
            returned by :func:`seam_segments_in_crop`. Out-of-frame
            coordinates are clipped by OpenCV's own drawing calls, same as
            any partially-visible seam.
        color: BGR line color (default: red — visible against grayscale
            microscopy content without being mistaken for tissue).
        thickness: Line thickness in pixels ("thin" by default: 1px).
        dash_length: Length of each dash, in pixels.
        gap_length: Length of the gap between dashes, in pixels.

    Returns:
        A BGR uint8 copy of ``crop_image`` with seams drawn.
    """
    if crop_image.ndim == 2:
        annotated = cv2.cvtColor(crop_image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = crop_image.copy()

    for x0, y0, x1, y1 in seam_segments:
        _draw_dashed_line(annotated, (x0, y0), (x1, y1), color, thickness, dash_length, gap_length)

    return annotated


def overlay_mask(
    crop_image: np.ndarray,
    mask_crop: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """Overlays a binary mask onto a copy of ``crop_image`` as a
    semi-transparent color, wherever the mask is nonzero.

    This is the single place the "mosaic crop and mask crop must be exactly
    aligned" invariant is enforced — both direct callers and
    :func:`render_tile_grid_panels` get the same guarantee via this check,
    rather than risking a silently misaligned blend.

    Args:
        crop_image: The crop to annotate — grayscale (2D) or BGR (3D).
        mask_crop: Same-size single-channel mask, e.g. from
            :func:`read_mosaic_crop` against the mask TIFF — nonzero means
            "reconstructed", matching ``compose_mosaic_mask``'s convention
            (0=observed, 255=reconstructed).
        color: BGR overlay color (default: green — distinct from this
            module's default boundary color, red, and from blue).
        alpha: Overlay opacity in ``[0, 1]``; 0 = invisible, 1 = solid color.

    Returns:
        A BGR uint8 copy of ``crop_image`` with the mask blended in.

    Raises:
        ValueError: If ``mask_crop``'s shape doesn't match ``crop_image``'s,
            or ``alpha`` is outside ``[0, 1]``.
    """
    if crop_image.shape[:2] != mask_crop.shape[:2]:
        raise ValueError(
            f"crop_image shape {crop_image.shape[:2]} does not match "
            f"mask_crop shape {mask_crop.shape[:2]} — mosaic and mask crops "
            "must come from the same effective crop box."
        )
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1 (got {alpha})")

    if crop_image.ndim == 2:
        base = cv2.cvtColor(crop_image, cv2.COLOR_GRAY2BGR)
    else:
        base = crop_image.copy()

    mask_bool = mask_crop > 0
    blended = base.astype(np.float32)
    blended[mask_bool] = (1 - alpha) * blended[mask_bool] + alpha * np.array(color, dtype=np.float32)
    return np.round(blended).astype(np.uint8)


def clip_box_to_shape(box: Box, width: int, height: int) -> Box:
    """Clips ``box`` to ``[0, 0, width, height]``.

    Plain Python/numpy slicing reinterprets a negative index as "from the
    end" rather than clamping to 0 — silently returning a shifted or empty
    result instead of the intended near-edge crop. This makes the clamp
    explicit so a crop box that runs past the mosaic's own extent (e.g.
    from ``bounding_box_for_tiles``'s ``padding`` near the border) behaves
    like an ordinary partial crop, not a silently wrong one.
    """
    x0, y0, x1, y1 = box
    return (max(0, x0), max(0, y0), min(width, x1), min(height, y1))


def read_mosaic_crop(mosaic_path: str, crop_box: Box, channel: int = 0) -> tuple[np.ndarray, Box]:
    """Reads only ``crop_box`` from a (possibly multi-gigapixel) OME-TIFF.

    Uses the pyramid's full-resolution level via zarr so only the tiles
    covering the crop are decoded from disk — never loads the full mosaic.

    Args:
        mosaic_path: Path to the assembled OME-TIFF.
        crop_box: ``(x0, y0, x1, y1)`` region to read, in absolute mosaic
            pixels at full resolution. Clipped to the mosaic's own extent
            if it runs past it on any side.
        channel: Which channel to read if the mosaic has more than one
            (ignored for single-channel mosaics).

    Returns:
        ``(cropped_array, effective_box)`` — the pixel data, and the
        (possibly clipped) box it actually corresponds to. Callers that
        also need tile-relative coordinates (e.g.
        :func:`render_tile_grid_figure`) must use ``effective_box``, not
        the original ``crop_box``, or boundaries will be offset from the
        image they're drawn onto.

    Raises:
        ValueError: If ``crop_box`` doesn't overlap the mosaic at all.
    """
    with tifffile.TiffFile(mosaic_path) as tif:
        store = tif.series[0].aszarr(level=0)
        z = zarr.open(store, mode="r")
        height, width = z.shape[-2:]

        x0, y0, x1, y1 = clip_box_to_shape(crop_box, width, height)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"crop_box {crop_box} does not overlap the mosaic "
                f"(extent is {width}x{height})"
            )

        if z.ndim == 3:
            crop = np.asarray(z[channel, y0:y1, x0:x1])
        else:
            crop = np.asarray(z[y0:y1, x0:x1])
        return crop, (x0, y0, x1, y1)


def render_tile_grid_figure(
    mosaic_path: str,
    crop_box: Box,
    positions: Sequence[Sequence[float]],
    tile_size: Sequence[float],
    neighbor_edges: Iterable[tuple[int, int]],
    tile_rc: Sequence[tuple[int, int]],
    output_path: str,
    channel: int = 0,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 1,
    dash_length: int = 10,
    gap_length: int = 6,
) -> str:
    """Reads a crop of the mosaic, draws intersecting tile seams on it, and
    writes the result as a PNG at the crop's native resolution.

    If ``crop_box`` runs past the mosaic's own extent (e.g. tile-index
    ``padding`` pushing it beyond the border), it is clipped rather than
    wrapping or erroring — the output PNG is then smaller than the
    originally requested box, matching what pixels actually exist.

    Args:
        mosaic_path: Path to the assembled OME-TIFF.
        crop_box: ``(x0, y0, x1, y1)`` region to render, absolute mosaic
            pixels at full resolution.
        positions: Per-tile ``(row, col)`` positions from the registration
            pass — pass ``aligner.positions`` directly, do not re-derive.
        tile_size: ``(height, width)`` shared by every tile.
        neighbor_edges: Plain ``(i, j)`` tile-index pairs Ashlar considers
            adjacent — pass ``list(aligner.neighbors_graph.edges())`` directly.
        tile_rc: Per-tile ``(row, col)`` grid indices — pass
            ``[reader.metadata.tile_rc(i) for i in range(n_tiles)]``. Used by
            :func:`seam_segments_in_crop` to merge seams that share a grid
            boundary into a single line.
        output_path: Where to write the annotated PNG.
        channel: Which mosaic channel to read as the background, if any.
        color: BGR seam line color.
        thickness: Seam line thickness in pixels.
        dash_length: Length of each dash, in pixels.
        gap_length: Length of the gap between dashes, in pixels.

    Returns:
        ``output_path``.
    """
    crop, effective_box = read_mosaic_crop(mosaic_path, crop_box, channel=channel)
    if effective_box != tuple(crop_box):
        print(f"Note: crop {tuple(crop_box)} clipped to mosaic extent -> {effective_box}")
    segments = seam_segments_in_crop(positions, tile_size, neighbor_edges, tile_rc, effective_box)
    annotated = draw_tile_grid(crop, segments, color=color, thickness=thickness,
                                dash_length=dash_length, gap_length=gap_length)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, annotated)
    return output_path


def render_tile_grid_panels(
    mosaic_path: str,
    crop_box: Box,
    positions: Sequence[Sequence[float]],
    tile_size: Sequence[float],
    neighbor_edges: Iterable[tuple[int, int]],
    tile_rc: Sequence[tuple[int, int]],
    output_prefix: str,
    mask_path: str | None = None,
    channel: int = 0,
    boundary_color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 1,
    dash_length: int = 10,
    gap_length: int = 6,
    mask_color: tuple[int, int, int] = (0, 255, 0),
    mask_alpha: float = 0.4,
) -> dict[str, str | None]:
    """Renders three pixel-aligned panels from the *same* crop: clean,
    tile-seam boundaries, and inpainting-mask overlay.

    All three come from a single :func:`read_mosaic_crop` call — not three
    independent crops — so they cannot drift apart from each other; the
    mask crop (if produced) is read using that same call's *effective*
    (already-clipped) box, not the original ``crop_box``, for the same
    reason. Deliberately does not call :func:`render_tile_grid_figure`
    internally, to avoid a second, redundant mosaic read.

    Args:
        mosaic_path: Path to the assembled OME-TIFF.
        crop_box: ``(x0, y0, x1, y1)`` region to render, absolute mosaic
            pixels at full resolution.
        positions: Per-tile ``(row, col)`` positions from the registration
            pass — pass ``aligner.positions`` directly, do not re-derive.
        tile_size: ``(height, width)`` shared by every tile.
        neighbor_edges: Plain ``(i, j)`` tile-index pairs Ashlar considers
            adjacent — pass ``list(aligner.neighbors_graph.edges())`` directly.
        tile_rc: Per-tile ``(row, col)`` grid indices — pass
            ``[reader.metadata.tile_rc(i) for i in range(n_tiles)]``. Used by
            :func:`seam_segments_in_crop` to merge seams that share a grid
            boundary into a single line.
        output_prefix: Base path the three panels are written alongside —
            written as ``<output_prefix>_clean.png``, ``_boundaries.png``,
            and (if produced) ``_mask.png``.
        mask_path: Path to the composed inpainting mask TIFF, e.g. from
            :func:`src.utils.stitching_utils.mosaic_mask_path`. If ``None``
            or the file doesn't exist, the mask panel is skipped with a
            printed note — not an error, since a job that never ran grid
            removal (e.g. ``--no-grid``) legitimately has no mask.
        channel: Which mosaic channel to read as the background, if any.
        boundary_color: BGR seam line color (boundaries panel).
        thickness: Seam line thickness in pixels (boundaries panel).
        dash_length: Dash length in pixels (boundaries panel).
        gap_length: Gap length in pixels (boundaries panel).
        mask_color: BGR overlay color (mask panel).
        mask_alpha: Overlay opacity in ``[0, 1]`` (mask panel).

    Returns:
        ``{"clean": path, "boundaries": path, "mask": path_or_None}``.
    """
    crop, effective_box = read_mosaic_crop(mosaic_path, crop_box, channel=channel)
    if effective_box != tuple(crop_box):
        print(f"Note: crop {tuple(crop_box)} clipped to mosaic extent -> {effective_box}")

    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    paths: dict[str, str | None] = {}

    clean = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop.copy()
    paths["clean"] = f"{output_prefix}_clean.png"
    cv2.imwrite(paths["clean"], clean)

    segments = seam_segments_in_crop(positions, tile_size, neighbor_edges, tile_rc, effective_box)
    boundaries = draw_tile_grid(crop, segments, color=boundary_color, thickness=thickness,
                                 dash_length=dash_length, gap_length=gap_length)
    paths["boundaries"] = f"{output_prefix}_boundaries.png"
    cv2.imwrite(paths["boundaries"], boundaries)

    if mask_path is None:
        print("No mask requested — skipping mask panel.")
        paths["mask"] = None
    elif not os.path.exists(mask_path):
        print(f"Note: mask not found at {mask_path} — skipping mask panel "
              "(expected if grid removal never ran for this job).")
        paths["mask"] = None
    else:
        mask_crop, _ = read_mosaic_crop(mask_path, effective_box, channel=0)
        overlaid = overlay_mask(crop, mask_crop, color=mask_color, alpha=mask_alpha)
        paths["mask"] = f"{output_prefix}_mask.png"
        cv2.imwrite(paths["mask"], overlaid)

    return paths
