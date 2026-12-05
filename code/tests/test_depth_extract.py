import numpy as np
import pytest

from shalemaro.perception.depth_extract import (
    Region,
    empty_reference,
    extract_candidates,
    tape_workspace,
)

TABLE_MM = 850
SHAPE = (100, 120)
WORKSPACE = Region(10, 10, 95, 75)


def test_reference_ignores_zero_and_requires_half_valid() -> None:
    samples = np.full((10, 3, 3), TABLE_MM, dtype=np.uint16)
    samples[:5, 0, 0] = 0
    samples[:6, 0, 1] = 0
    samples[0, 0, 2] = TABLE_MM - 100
    baseline = empty_reference(samples)
    assert baseline[0, :].tolist() == [TABLE_MM, 0, TABLE_MM]


def test_empty_scene_and_invalid_depth() -> None:
    reference = np.full(SHAPE, TABLE_MM, dtype=np.uint16)
    frame = reference.copy()
    frame[25:40, 25:40] = 0
    frame[45:60, 25:40] += 20
    reference[60:80, 25:40] = 0
    assert not extract_candidates(frame, reference, WORKSPACE)


def test_separate_regions_report_height_and_orientation() -> None:
    reference = np.full(SHAPE, TABLE_MM, dtype=np.uint16)
    frame = reference.copy()
    frame[25:36, 25:46] -= 18
    frame[45:64, 65:84] -= 39
    single, stack = extract_candidates(frame, reference, WORKSPACE)
    assert single.box == Region(25, 25, 21, 11)
    assert single.centroid_px == (35, 30)
    assert single.median_height_mm == 18
    assert single.orientation_deg == pytest.approx(0)
    assert stack.median_height_mm == 39
    assert stack.orientation_deg is None


def test_rotated_region() -> None:
    reference = np.full(SHAPE, TABLE_MM, dtype=np.uint16)
    frame = reference.copy()
    y, x = np.indices(SHAPE)
    diagonal = (abs((x - 45) + (y - 45)) <= 25) & (abs(x - y) <= 5)
    frame[diagonal] -= 20
    (candidate,) = extract_candidates(frame, reference, WORKSPACE)
    assert candidate.orientation_deg == pytest.approx(45)


def test_touching_regions_merge_and_boundary_clips() -> None:
    reference = np.full(SHAPE, TABLE_MM, dtype=np.uint16)
    frame = reference.copy()
    frame[20:35, 2:20] -= 19
    frame[20:35, 20:35] -= 20
    frame[40:55, :9] -= 30
    (candidate,) = extract_candidates(frame, reference, WORKSPACE)
    assert candidate.box == Region(10, 20, 25, 15)


def test_tape_polygon_excludes_objects_inside_its_bounding_box() -> None:
    corners = np.array([(10, 50), (55, 10), (100, 50), (55, 90)])
    roi, workspace = tape_workspace(SHAPE, corners)
    _, reversed_workspace = tape_workspace(SHAPE, corners[::-1])
    assert np.array_equal(workspace, reversed_workspace)
    reference = np.full(SHAPE, TABLE_MM, dtype=np.uint16)
    frame = reference.copy()
    frame[15:30, 15:30] -= 50
    frame[43:57, 47:62] -= 20
    (brick,) = extract_candidates(frame, reference, roi, workspace=workspace)
    assert brick.box == Region(47, 43, 15, 14)
    with pytest.raises(ValueError, match="convex"):
        tape_workspace(SHAPE, corners[[0, 2, 1, 3]])
