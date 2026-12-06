"""gradient takes the differences of np.gradient along every spatial axis of every channel at once."""

import numpy as np
import pytest

from menpo.feature import gradient
from menpo.image import Image


def per_channel(pixels):
    # what gradient computed, one channel at a time: the y gradients of every channel, then the x gradients
    grads = [np.gradient(channel, edge_order=1) for channel in pixels]
    return np.concatenate(
        [np.stack([g[d] for g in grads]) for d in range(pixels.ndim - 1)]
    )


@pytest.mark.parametrize(
    "shape", [(1, 9, 7), (3, 20, 30), (68, 17, 17), (2, 5, 6, 7), (4, 2, 2)]
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gradient_is_that_of_each_channel(shape, dtype):
    pixels = np.random.RandomState(0).rand(*shape).astype(dtype)
    nabla = gradient(pixels)
    assert nabla.dtype == dtype
    np.testing.assert_array_equal(nabla, per_channel(pixels))


def test_gradient_of_integers_is_in_floats():
    pixels = np.arange(2 * 4 * 5, dtype=np.int64).reshape(2, 4, 5) ** 2
    nabla = gradient(pixels)
    assert nabla.dtype == np.float64
    np.testing.assert_array_equal(nabla, per_channel(pixels))


def test_gradient_of_an_image_is_an_image_of_its_channels_gradients():
    pixels = np.random.RandomState(1).rand(3, 10, 12)
    np.testing.assert_array_equal(gradient(Image(pixels)).pixels, per_channel(pixels))


def test_an_axis_of_one_pixel_has_no_gradient():
    with pytest.raises(ValueError):
        gradient(np.zeros((2, 1, 5)))


def test_uint8_is_still_refused():
    with pytest.raises(TypeError):
        gradient(np.zeros((1, 4, 4), dtype=np.uint8))
