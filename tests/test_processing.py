"""Characterization tests for image resizing."""

import numpy as np
import pytest

from apple_depth.processing import resize_to_width


def _solid_image(height: int, width: int) -> np.ndarray:
    """Create a solid-colour uint8 RGB image."""
    return np.full((height, width, 3), 128, dtype=np.uint8)


def test_resize_to_width_no_op_without_max_width() -> None:
    """Verify no resize and scale 1.0 when max_width is unset."""
    image = _solid_image(10, 40)

    resized, scale = resize_to_width(image, None)

    assert scale == 1.0
    assert resized.shape == (10, 40, 3)
    np.testing.assert_array_equal(resized, image)


@pytest.mark.parametrize(
    ("height", "width", "max_width"),
    [
        (10, 40, 40),
        (10, 40, 41),
        (10, 40, 100),
    ],
)
def test_resize_to_width_no_op_within_max_width(
    height: int, width: int, max_width: int
) -> None:
    """Verify no resize and scale 1.0 when width fits within max_width."""
    image = _solid_image(height, width)

    resized, scale = resize_to_width(image, max_width)

    assert scale == 1.0
    assert resized.shape == (height, width, 3)
    np.testing.assert_array_equal(resized, image)


def test_resize_to_width_downscales_and_reports_scale() -> None:
    """Verify halving the width halves the height and reports 0.5."""
    image = _solid_image(10, 40)

    resized, scale = resize_to_width(image, 20)

    assert resized.shape == (5, 20, 3)
    assert scale == 0.5
    assert resized.dtype == np.uint8
    np.testing.assert_array_equal(resized, np.full((5, 20, 3), 128, dtype=np.uint8))


def test_resize_to_width_reports_fractional_scale() -> None:
    """Verify a third-width resize reports max_width / width as scale."""
    image = _solid_image(7, 30)

    resized, scale = resize_to_width(image, 10)

    assert scale == pytest.approx(10 / 30)
    assert resized.shape == (2, 10, 3)


def test_resize_to_width_rounds_height() -> None:
    """Verify height rounds via round() when downscaling (2.5 to 2)."""
    image = _solid_image(5, 40)

    resized, scale = resize_to_width(image, 20)

    assert resized.shape == (2, 20, 3)
    assert scale == 0.5


def test_resize_to_width_enforces_minimum_height() -> None:
    """Verify height never drops below 1 when downscaling wide images."""
    image = _solid_image(2, 100)

    resized, scale = resize_to_width(image, 10)

    assert resized.shape == (1, 10, 3)
    assert scale == pytest.approx(0.1)
