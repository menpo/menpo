"""Sampling with OpenCV's remap, which Image.sample uses when OpenCV is installed, gives what scipy gives."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from menpo.image import Image
from menpo.image.interpolation import scipy_interpolation

try:
    from menpo.image.interpolation import cv2_remap_interpolation, cv2_remap_supports
except ImportError:  # OpenCV is an optional dependency
    cv2_remap_interpolation = None  # type: ignore[assignment]
    cv2_remap_supports = None  # type: ignore[assignment]
pytestmark = pytest.mark.skipif(
    cv2_remap_interpolation is None, reason="OpenCV is an optional dependency"
)


def remap(*args: Any, **kwargs: Any) -> np.ndarray:
    assert cv2_remap_interpolation is not None  # the module is skipped without OpenCV
    return cv2_remap_interpolation(*args, **kwargs)


def remap_supports(*args: Any) -> bool:
    assert cv2_remap_supports is not None  # the module is skipped without OpenCV
    return cv2_remap_supports(*args)


def smooth_pixels(dtype: type, n_channels: int = 2) -> np.ndarray:
    rows, cols = np.mgrid[:40, :50]
    pixels = np.stack(
        [np.sin(rows / 7.0 + k) + np.cos(cols / 5.0) for k in range(n_channels)]
    )
    if np.issubdtype(dtype, np.integer):
        pixels = (pixels + 2) * 50
    return pixels.astype(dtype)


def points(n: int, outside: bool = False) -> np.ndarray:
    rng = np.random.RandomState(n)
    low, high = (-3.0, 45.0) if outside else (0.0, 39.0)
    return rng.uniform(low, high, size=(n, 2))


@pytest.mark.parametrize(
    "dtype", [np.float64, np.float32, np.uint8, np.uint16, np.int16]
)
@pytest.mark.parametrize("mode", ["constant", "nearest"])
def test_linear_sampling_is_scipys_to_a_32nd_of_a_pixel(dtype, mode):
    pixels = smooth_pixels(dtype)
    pts = points(500, outside=True)
    cv2 = remap(pixels, pts, mode=mode, order=1, cval=3.0)
    scipy = scipy_interpolation(pixels, pts, mode=mode, order=1, cval=3.0)
    assert cv2.dtype == pixels.dtype and cv2.shape == scipy.shape
    # the positions are quantized to 1/32 of a pixel: the error is at most that much of the largest step between
    # neighbouring pixels (plus one for the rounding of integer pixels)
    step = max(np.abs(np.diff(pixels.astype(float), axis=a)).max() for a in (1, 2))
    atol = step / 32 + (1 if np.issubdtype(dtype, np.integer) else 1e-6)
    assert_allclose(cv2.astype(float), scipy.astype(float), atol=atol, rtol=0)


@pytest.mark.parametrize("dtype", [np.float64, np.uint8, bool])
def test_nearest_neighbour_sampling_is_scipys(dtype):
    pixels = smooth_pixels(np.float64) > 0 if dtype is bool else smooth_pixels(dtype)
    pts = points(500)
    cv2 = remap(pixels, pts, order=0)
    assert cv2.dtype == pixels.dtype
    assert_array_equal(cv2, scipy_interpolation(pixels, pts, order=0))


def test_integer_points_sample_the_pixels():
    pixels = smooth_pixels(np.float64)
    rows, cols = np.mgrid[:40, :50]
    pts = np.stack([rows.ravel(), cols.ravel()], axis=1).astype(float)
    assert_array_equal(remap(pixels, pts), pixels.reshape(2, -1))


def test_more_points_than_an_opencv_map_side_holds():
    # OpenCV's maps are images with sides under 32767: the points are laid out in rows
    pixels = smooth_pixels(np.float64)
    pts = points(70001)
    sampled = remap(pixels, pts, order=0)
    assert sampled.shape == (2, 70001)
    assert_array_equal(sampled, scipy_interpolation(pixels, pts, order=0))


def test_no_points():
    pixels = smooth_pixels(np.float64)
    assert remap(pixels, np.empty((0, 2))).shape == (2, 0)


@pytest.mark.parametrize(
    "pixels, order, mode",
    [
        (smooth_pixels(np.float64), 3, "constant"),
        (smooth_pixels(np.float64), 1, "reflect"),
        (smooth_pixels(np.int32), 1, "constant"),
        (np.zeros((1, 4, 4, 4)), 1, "constant"),
    ],
)
def test_what_opencv_cannot_sample_is_left_to_scipy(pixels, order, mode):
    assert not remap_supports(pixels, order, mode)


def test_an_image_samples_with_opencv():
    image = Image(smooth_pixels(np.float64))
    pts = points(100)
    assert_array_equal(image.sample(pts), remap(image.pixels, pts))
    # and with scipy what OpenCV cannot
    assert_array_equal(
        image.sample(pts, order=3), scipy_interpolation(image.pixels, pts, order=3)
    )


@pytest.mark.parametrize("order", [0, 1])
def test_points_beyond_the_edge_pixels_are_cval_as_scipy_gives(order):
    pixels = np.arange(16.0).reshape(1, 4, 4) + 1
    pts = np.array(
        [[r, 1.0] for r in (-0.6, -0.4, -0.01, 0.0, 2.99, 3.0, 3.01, 3.4, 3.6)]
    )
    assert_allclose(
        remap(pixels, pts, order=order, cval=-9),
        scipy_interpolation(pixels, pts, order=order, cval=-9),
        atol=1 / 32 * 4,
    )


@pytest.mark.parametrize("mode", ["constant", "nearest"])
def test_half_pixel_mask_samples_match_scipy(mode):
    pixels = np.array([[[False, True, False, True]]])
    pts = np.array([[0.0, x] for x in (0.49999999, 0.5, 1.5, 2.5, 3.5)])
    assert_array_equal(
        remap(pixels, pts, order=0, mode=mode),
        scipy_interpolation(pixels, pts, order=0, mode=mode),
    )
