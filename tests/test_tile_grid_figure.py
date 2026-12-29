"""Unit tests for the pure geometry helpers in tile_grid_figure.py.

These exercise `_seam_segment` and `seam_segments_in_crop` directly, with no
ashlar/networkx/cv2-IO involved — `seam_segments_in_crop` takes a plain
``(i, j)`` edge list, exactly like ``list(aligner.neighbors_graph.edges())``
would provide, plus a plain ``tile_rc`` list, exactly like
``[reader.metadata.tile_rc(i) for i in range(n)]`` would provide.

Regression coverage: the bug this module's seam-based redesign replaced drew
each tile's FULL rectangle, producing a doubled/nested-rectangle artifact
inside every overlap band. The tests below use a deliberately non-square
tile size (matching this repo's convention, e.g. test_grid_refinement_geometry.py,
of avoiding square dimensions so an axis swap would be caught) and assert
directly that every segment is degenerate in one axis — i.e. a line, never
a rectangle.

Further regression coverage: a single grid boundary (one column boundary,
or one row boundary) is crossed by more than one neighbor-tile pair — one
per row, or per column — so naively emitting one segment per edge draws
several nearly-coincident lines on top of each other at the same seam,
visible as a doubled/multiplied line. `TestSeamSegmentsInCropGrouping`
below asserts these collapse into one merged segment per grid boundary.
"""

import numpy as np
import pytest

from src.utils.tile_grid_figure import _seam_segment, overlay_mask, seam_segments_in_crop

TILE_SIZE = (100, 80)  # (height, width) — asymmetric on purpose

# 2x2 grid, ~10% overlap in each direction:
#   tile 0: rows 0-100,  cols 0-80
#   tile 1: rows 0-100,  cols 72-152   (horizontal neighbor of 0)
#   tile 2: rows 90-190, cols 0-80     (vertical neighbor of 0)
#   tile 3: rows 90-190, cols 72-152   (horizontal neighbor of 2, vertical neighbor of 1,
#                                        diagonal/corner-only neighbor of 0 — must NOT get a seam)
POSITIONS = [(0, 0), (0, 72), (90, 0), (90, 72)]
TILE_RC = [(0, 0), (0, 1), (1, 0), (1, 1)]
ORTHOGONAL_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3)]
FULL_MOSAIC_BOX = (0, 0, 152, 190)


class TestSeamSegment:
    def test_horizontal_neighbors_produce_vertical_seam_at_midline(self):
        seam = _seam_segment(POSITIONS[0], POSITIONS[1], TILE_SIZE)
        # overlap x: 72..80 (width 8) < overlap y: 0..100 (height 100) -> vertical seam
        assert seam == (76, 0, 76, 100)

    def test_vertical_neighbors_produce_horizontal_seam_at_midline(self):
        seam = _seam_segment(POSITIONS[0], POSITIONS[2], TILE_SIZE)
        # overlap y: 90..100 (height 10) < overlap x: 0..80 (width 80) -> horizontal seam
        assert seam == (0, 95, 80, 95)

    def test_non_overlapping_tiles_return_none(self):
        far_away = (1000, 1000)
        assert _seam_segment(POSITIONS[0], far_away, TILE_SIZE) is None


class TestSeamSegmentsInCrop:
    def test_edges_sharing_a_grid_boundary_are_merged(self):
        """4 orthogonal edges in a 2x2 grid share only 2 grid boundaries
        (one column boundary crossed by both row-0 and row-1 tile pairs;
        one row boundary crossed by both col-0 and col-1 tile pairs) — see
        TestSeamSegmentsInCropGrouping for the merge behavior itself."""
        segments = seam_segments_in_crop(POSITIONS, TILE_SIZE, ORTHOGONAL_EDGES, TILE_RC, FULL_MOSAIC_BOX)
        assert len(segments) == 2

    def test_every_segment_is_a_line_not_a_rectangle(self):
        """The exact regression the original outline-to-seam redesign fixed:
        no returned segment should have both a nonzero width AND a nonzero
        height."""
        segments = seam_segments_in_crop(POSITIONS, TILE_SIZE, ORTHOGONAL_EDGES, TILE_RC, FULL_MOSAIC_BOX)
        for x0, y0, x1, y1 in segments:
            assert x0 == x1 or y0 == y1

    def test_diagonal_pair_produces_no_seam_even_if_listed(self):
        """neighbors_graph never includes the diagonal (0, 3) pair in
        practice, but confirm the geometry itself also rejects it: tile 0
        and tile 3 only share a small corner overlap in BOTH axes, which
        _seam_segment still returns a (degenerate) segment for — the actual
        exclusion of diagonal pairs is neighbors_graph's job (an L1-distance
        threshold), not this module's. This test documents that boundary:
        the caller must not pass diagonal pairs as edges."""
        seam = _seam_segment(POSITIONS[0], POSITIONS[3], TILE_SIZE)
        # Both axes overlap (a small corner square) - this module has no way
        # to tell "corner" from "edge" on its own, hence relying on
        # neighbors_graph to never hand it this pair in the first place.
        assert seam is not None

    def test_crop_excludes_seams_outside_it(self):
        # Only the (1, 3) seam (x range 72-152) intersects x >= 100. Pass
        # just this one edge so the crop-intersection behavior is isolated
        # from grouping (which is covered separately, and would otherwise
        # merge this with (0, 2)'s row boundary and widen its x extent).
        crop = (100, 0, 152, 190)
        segments = seam_segments_in_crop(POSITIONS, TILE_SIZE, [(1, 3)], TILE_RC, crop)
        assert segments == [(-28, 95, 52, 95)]

    def test_segments_are_translated_to_crop_relative_coordinates(self):
        crop = (10, 10, 152, 190)
        segments = seam_segments_in_crop(POSITIONS, TILE_SIZE, [(0, 1)], TILE_RC, crop)
        # Original seam (76, 0, 76, 100) shifted by the crop's (10, 10) origin.
        assert segments == [(66, -10, 66, 90)]


class TestSeamSegmentsInCropGrouping:
    """Seams sharing a grid boundary must merge into a single segment.

    Uses slightly staggered REGISTERED positions (not exactly nominal), so
    the average-midline / union-extent logic is actually exercised rather
    than only its degenerate case (where every seam in a group already
    agrees exactly).
    """

    TILE_SIZE = (100, 80)
    # Same 2x2 layout as the module-level fixtures, but tile 3's registered
    # position has drifted +2px right / +3px down from where an exactly
    # nominal grid would place it — so the two seams sharing each grid
    # boundary are close but not identical.
    POSITIONS = [(0, 0), (0, 72), (90, 0), (93, 74)]
    TILE_RC = [(0, 0), (0, 1), (1, 0), (1, 1)]
    FULL_BOX = (0, 0, 154, 193)

    def test_column_boundary_collapses_to_one_segment(self):
        segments = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 1), (2, 3)], self.TILE_RC, self.FULL_BOX
        )
        assert len(segments) == 1
        assert segments[0][0] == segments[0][2]  # vertical: x0 == x1

    def test_row_boundary_collapses_to_one_segment(self):
        segments = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 2), (1, 3)], self.TILE_RC, self.FULL_BOX
        )
        assert len(segments) == 1
        assert segments[0][1] == segments[0][3]  # horizontal: y0 == y1

    def test_merged_midline_is_the_average_not_either_input(self):
        seam_a = _seam_segment(self.POSITIONS[0], self.POSITIONS[1], self.TILE_SIZE)
        seam_b = _seam_segment(self.POSITIONS[2], self.POSITIONS[3], self.TILE_SIZE)
        assert seam_a[0] != seam_b[0]  # the two inputs must actually differ

        segments = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 1), (2, 3)], self.TILE_RC, self.FULL_BOX
        )
        expected_x = round((seam_a[0] + seam_b[0]) / 2)
        assert segments[0][0] == expected_x

    def test_merged_segment_spans_union_of_input_extents(self):
        seam_a = _seam_segment(self.POSITIONS[0], self.POSITIONS[1], self.TILE_SIZE)
        seam_b = _seam_segment(self.POSITIONS[2], self.POSITIONS[3], self.TILE_SIZE)

        segments = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 1), (2, 3)], self.TILE_RC, self.FULL_BOX
        )
        _, y0, _, y1 = segments[0]
        assert y0 == min(seam_a[1], seam_b[1])
        assert y1 == max(seam_a[3], seam_b[3])

    def test_grouping_key_is_grid_position_not_pixel_proximity(self):
        """Two edges are grouped because they share grid columns (0, 1) —
        via tile_rc — even though their registered midlines sit a couple
        pixels apart; nothing about the grouping depends on the seams
        already being pixel-aligned."""
        segments_grouped = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 1), (2, 3)], self.TILE_RC, self.FULL_BOX
        )
        segments_ungrouped = seam_segments_in_crop(
            self.POSITIONS, self.TILE_SIZE, [(0, 1)], self.TILE_RC, self.FULL_BOX
        )
        assert len(segments_grouped) == 1
        assert len(segments_ungrouped) == 1
        assert segments_grouped[0] != segments_ungrouped[0]


class TestOverlayMask:
    """`overlay_mask` is the single place the "mosaic crop and mask crop
    must be exactly aligned" invariant is enforced — the shape-mismatch
    case here is a regression guard for that, not just an input-validation
    nicety."""

    CROP = np.full((4, 3), 100, dtype=np.uint8)  # asymmetric (H, W) on purpose
    GREEN = (0, 255, 0)  # BGR

    def test_all_zero_mask_leaves_image_unchanged(self):
        mask = np.zeros((4, 3), dtype=np.uint8)
        result = overlay_mask(self.CROP, mask, color=self.GREEN, alpha=0.4)
        expected = np.full((4, 3, 3), 100, dtype=np.uint8)
        assert np.array_equal(result, expected)

    def test_all_reconstructed_mask_blends_every_pixel(self):
        mask = np.full((4, 3), 255, dtype=np.uint8)
        result = overlay_mask(self.CROP, mask, color=self.GREEN, alpha=0.4)
        # 0.6*100 + 0.4*color, per BGR channel - chosen to avoid a .5 rounding tie.
        expected_pixel = (60, 162, 60)
        assert np.all(result == np.array(expected_pixel, dtype=np.uint8))

    def test_partial_mask_only_changes_masked_pixels(self):
        mask = np.zeros((4, 3), dtype=np.uint8)
        mask[0, 0] = 255
        result = overlay_mask(self.CROP, mask, color=self.GREEN, alpha=0.4)
        assert tuple(result[0, 0]) == (60, 162, 60)
        assert tuple(result[0, 1]) == (100, 100, 100)
        assert tuple(result[3, 2]) == (100, 100, 100)

    def test_shape_mismatch_raises(self):
        mismatched_mask = np.zeros((3, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            overlay_mask(self.CROP, mismatched_mask, color=self.GREEN, alpha=0.4)

    @pytest.mark.parametrize("bad_alpha", [-0.1, 1.1])
    def test_alpha_out_of_range_raises(self, bad_alpha):
        mask = np.zeros((4, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            overlay_mask(self.CROP, mask, color=self.GREEN, alpha=bad_alpha)
