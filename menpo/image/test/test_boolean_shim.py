"""BooleanImage is deprecated: a mask is an Image of one channel of bool pixels. What the shim keeps working."""

import copy
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from menpo.base import MenpoDeprecationWarning
from menpo.image import BooleanImage, Image, MaskedImage
from menpo.image.boolean import BooleanImage as BooleanImageFromModule
from menpo.image.boolean import mask_from_array
from menpo.shape import PointCloud

deprecated = pytest.warns(MenpoDeprecationWarning, match="deprecated")


def _is_a_mask(x):
    return type(x) is Image and x.pixels.dtype == bool and x.n_channels == 1


def test_the_name_is_importable_from_both_places():
    assert BooleanImage is BooleanImageFromModule


# the constructors warn and give an Image


def test_the_constructor_gives_a_mask():
    with pytest.warns(MenpoDeprecationWarning, match="Image\\(mask_data\\)"):
        mask = BooleanImage(np.eye(3, dtype=bool))
    assert _is_a_mask(mask)
    assert_array_equal(mask.pixels[0], np.eye(3, dtype=bool))


def test_the_constructor_takes_n_dimensions_without_a_channel_axis():
    with deprecated:
        mask = BooleanImage(np.ones((3, 120, 121)))
    assert mask.n_channels == 1 and mask.n_dims == 3 and mask.shape == (3, 120, 121)
    assert mask.pixels.dtype == bool


def test_the_constructor_coerces_to_bool():
    with deprecated:
        mask = BooleanImage(np.array([[0.0, 2.0], [0.5, 0.0]]))
    assert_array_equal(mask.pixels[0], [[False, True], [True, False]])


def test_the_constructor_copies_as_it_did():
    values = np.zeros((10, 10), dtype=bool)
    with deprecated:
        shared = BooleanImage(values, copy=False)
        copied = BooleanImage(values)
    assert np.shares_memory(shared.pixels, values)
    assert not np.shares_memory(copied.pixels, values)


def test_the_constructor_warns_when_it_has_to_copy():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        BooleanImage(np.zeros((10, 10)), copy=False)
    messages = [str(x.message) for x in w]
    assert any("copy flag was NOT honoured" in m for m in messages)
    assert any("deprecated" in m for m in messages)


def test_init_blank_fills_with_true_by_default():
    with deprecated:
        mask = BooleanImage.init_blank((4, 5))
    assert _is_a_mask(mask) and mask.shape == (4, 5) and mask.all_true()
    with deprecated:
        assert not BooleanImage.init_blank((4, 5), fill=False).pixels.any()


@pytest.mark.parametrize(
    "round, shape", [("floor", (56, 12)), ("ceil", (57, 13)), ("round", (56, 13))]
)
def test_init_blank_rounds_as_it_did(round, shape):
    with deprecated:
        mask = BooleanImage.init_blank(
            (56.1, 12.6 if round == "round" else 12.1), round=round
        )
    assert_allclose(mask.shape, shape)


def test_init_blank_rejects_an_unknown_rounding():
    with deprecated, pytest.raises(ValueError):
        BooleanImage.init_blank((12, 12), round="ads")


def test_init_from_channels_at_back_has_no_channel_axis_to_move():
    with deprecated:
        mask = BooleanImage.init_from_channels_at_back(np.ones((4, 5)))
    assert _is_a_mask(mask) and mask.shape == (4, 5)


SQUARE = PointCloud(np.array([[0.0, 0.0], [0.0, 8.0], [8.0, 8.0], [8.0, 0.0]]))


def test_init_from_pointcloud_without_constraining_is_the_fill():
    with deprecated:
        mask = BooleanImage.init_from_pointcloud(SQUARE, fill=False, constrain=False)
    assert _is_a_mask(mask) and mask.shape == (8, 8) and mask.n_true() == 0


def test_init_from_pointcloud_constrains_to_the_pointcloud():
    with deprecated:
        mask = BooleanImage.init_from_pointcloud(SQUARE, group="square", boundary=2)
    assert _is_a_mask(mask) and mask.shape == (12, 12)
    assert mask.pixels[0, 6, 6] and not mask.pixels[0, 0, 0]
    assert_array_equal(mask.landmarks["square"].points, SQUARE.points + 2)
    # the same as the recipe that replaces it
    recipe = Image.init_from_pointcloud(
        SQUARE, group="square", boundary=2, fill=True, dtype=bool
    )
    assert_array_equal(mask.pixels, recipe.constrain_to_landmarks("square").pixels)


def test_init_from_pointcloud_constrained_ignores_the_fill():
    with deprecated:
        a = BooleanImage.init_from_pointcloud(SQUARE, fill=True, constrain=True)
        b = BooleanImage.init_from_pointcloud(SQUARE, fill=False, constrain=True)
    assert_array_equal(a.pixels, b.pixels)


def test_mask_from_array_is_the_constructor_without_the_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", MenpoDeprecationWarning)
        mask = mask_from_array(np.ones((2, 3, 4)))
    assert _is_a_mask(mask) and mask.shape == (2, 3, 4)


# isinstance asks whether something is a mask


def test_isinstance_is_true_for_a_mask():
    assert isinstance(Image.init_blank((3, 3), dtype=bool), BooleanImage)
    assert isinstance(Image(np.zeros((3, 3), dtype=bool)), BooleanImage)


@pytest.mark.parametrize(
    "x",
    [
        Image(np.zeros((3, 3))),
        Image(np.zeros((2, 3, 3), dtype=bool)),
        MaskedImage(np.zeros((1, 3, 3), dtype=bool)),
        np.zeros((3, 3), dtype=bool),
        "mask",
    ],
)
def test_isinstance_is_false_for_anything_else(x):
    assert not isinstance(x, BooleanImage)


def test_a_mask_is_not_a_subclass():
    # documented: only isinstance carries over
    assert not issubclass(Image, BooleanImage)


# .mask of a mask: deprecated, the values without the channel axis


def test_mask_of_a_mask_warns_and_writes_through():
    mask = Image.init_blank((3, 4), fill=False, dtype=bool)
    with pytest.warns(MenpoDeprecationWarning, match="pixels\\[0\\]"):
        values = mask.mask  # ty: ignore[missing-attribute]  # hidden from checkers on purpose
    assert values.shape == (3, 4)
    values[1, 2] = True
    assert mask.pixels[0, 1, 2]


def test_other_images_have_no_mask():
    image = Image(np.zeros((3, 4)))
    with pytest.raises(AttributeError, match="mask"):
        image.mask  # ty: ignore[missing-attribute]
    assert not hasattr(image, "mask")
    assert not hasattr(Image(np.zeros((2, 3, 4), dtype=bool)), "mask")


def test_a_masked_image_mask_is_untouched():
    masked = MaskedImage(np.zeros((1, 3, 4)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", MenpoDeprecationWarning)
        assert _is_a_mask(masked.mask)


def test_unknown_attributes_still_raise():
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        Image.init_blank((3, 3), dtype=bool).nope  # ty: ignore[missing-attribute]


# pickles: old BooleanImage pickles are tested in test_pickles_from_0_13


def test_a_mask_pickles_and_copies_as_an_image():
    with deprecated:
        mask = BooleanImage.init_blank((3, 4))
    for protocol in (2, 5):
        loaded = pickle.loads(pickle.dumps(mask, protocol=protocol))
        assert _is_a_mask(loaded)
        assert_array_equal(loaded.pixels, mask.pixels)
    assert _is_a_mask(copy.deepcopy(mask)) and _is_a_mask(mask.copy())
