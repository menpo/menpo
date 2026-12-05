"""Dense SIFT is computed on the greyscale intensities of an image with several channels."""

import sys
import types

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.image import Image


@pytest.fixture
def recorded_dsift(monkeypatch):
    # cyvlfeat stand-in that records the array dsift is given (so this runs without cyvlfeat installed)
    seen = []

    def fake_dsift(
        image, step, size, bounds, norm, fast, float_descriptors, geometry, verbose
    ):
        seen.append(np.array(image))
        h, w = image.shape
        # a centre per pixel, as a window step of one gives
        rows, cols = np.mgrid[:h, :w]
        centers = np.stack([rows.ravel(), cols.ravel()], axis=1).astype(float)
        return centers, np.zeros((h * w, int(np.prod(geometry))), dtype=np.float32)

    modules = {
        name: types.ModuleType(name)
        for name in ("cyvlfeat", "cyvlfeat.sift", "cyvlfeat.sift.dsift")
    }
    setattr(modules["cyvlfeat.sift.dsift"], "dsift", fake_dsift)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "menpo.feature.optional.vlfeat", raising=False)
    from menpo.feature.optional.vlfeat import dsift

    return dsift, seen


@pytest.mark.parametrize(
    "n_channels, mode", [(3, "luminosity"), (2, "average"), (5, "average")]
)
def test_dsift_of_a_colour_image_is_of_its_greyscale(recorded_dsift, n_channels, mode):
    dsift, seen = recorded_dsift
    image = Image(np.random.RandomState(0).rand(n_channels, 12, 10))
    dsift(image)
    assert_allclose(seen[-1], image.as_greyscale(mode=mode).pixels[0])


def test_dsift_of_a_greyscale_image_is_of_its_pixels(recorded_dsift):
    dsift, seen = recorded_dsift
    image = Image(np.random.RandomState(0).rand(1, 12, 10))
    dsift(image)
    assert_allclose(seen[-1], image.pixels[0])
