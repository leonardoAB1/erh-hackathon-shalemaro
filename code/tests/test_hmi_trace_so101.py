import numpy as np

from shalemaro.hmi.trace_so101 import (
    DUPLO_W_MM,
    GRIP_ROW,
    GRIPPER_PX,
    _turn,
    grip_gap,
)

HEIGHT = 100
JAW_W = 20


def _jaws(gap_px: int) -> np.ndarray:
    """Two vertical jaws with an empty gap between them."""
    img = np.zeros((HEIGHT, 2 * JAW_W + gap_px + 20), np.uint8)
    img[:, 10 : 10 + JAW_W] = 1
    img[:, 10 + JAW_W + gap_px : 10 + 2 * JAW_W + gap_px] = 2
    return img


def test_grip_gap_finds_the_space_between_the_jaws() -> None:
    gap = round(DUPLO_W_MM * GRIPPER_PX)
    found = grip_gap(_jaws(gap))
    assert found["right"] - found["left"] == gap + 1
    assert found["row"] == round(HEIGHT * GRIP_ROW)


def test_turn_rotates_about_its_axis() -> None:
    t = _turn([0, 0, 1], np.pi / 2)
    np.testing.assert_allclose(t[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-9)
