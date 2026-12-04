import numpy as np
import pytest

from floodsight.change import coverage_percent, flood_change


def test_new_water_is_flood_and_old_water_is_permanent():
    pre = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    post = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    flood, permanent = flood_change(pre, post)
    assert flood.tolist() == [[0, 1], [0, 0]]
    assert permanent.tolist() == [[1, 0], [0, 0]]


def test_receding_water_is_never_counted_as_flood():
    pre = np.array([[1, 1]], dtype=np.uint8)
    post = np.array([[0, 1]], dtype=np.uint8)
    flood, permanent = flood_change(pre, post)
    assert flood.sum() == 0
    assert permanent.tolist() == [[0, 1]]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        flood_change(np.zeros((2, 2)), np.zeros((3, 3)))


def test_coverage_percent():
    assert coverage_percent(np.array([[1, 0], [0, 0]])) == 25.0
