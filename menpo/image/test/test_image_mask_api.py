"""The mask API on a plain :map:`Image` of one channel of bool pixels."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from menpo.base import MenpoDeprecationWarning
from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud
from menpo.transform import Translation

MASK = np.array(
    [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ],
    dtype=bool,
)


def _mask():
    return Image(MASK.copy())


def test_a_2d_bool_array_is_a_mask():
    mask = _mask()
    assert mask.pixels.dtype == bool and mask.pixels.shape == (1, 4, 5)


def test_counts_and_proportions():
    mask = _mask()
    assert mask.n_true() == 5 and mask.n_false() == 15
    assert not mask.all_true()
    assert Image.init_blank((3, 3), fill=True, dtype=bool).all_true()
    assert mask.proportion_true() == pytest.approx(0.25)
    assert mask.proportion_false() == pytest.approx(0.75)


def test_indices_and_bounds():
    mask = _mask()
    assert_array_equal(mask.true_indices(), np.argwhere(MASK))
    assert_array_equal(mask.false_indices(), np.argwhere(~MASK))
    min_b, max_b = mask.bounds_true()
    assert_array_equal(min_b, [1, 1]) and assert_array_equal(max_b, [2, 3])
    min_b, max_b = mask.bounds_false()
    assert_array_equal(min_b, [0, 0]) and assert_array_equal(max_b, [3, 4])


def test_all_true_indices_are_every_pixel():
    full = Image.init_blank((2, 3), fill=True, dtype=bool)
    assert_array_equal(full.true_indices(), full.indices())


def test_invert_gives_a_copy():
    mask = _mask()
    inverted = mask.invert()
    assert type(inverted) is Image
    assert_array_equal(inverted.pixels[0], ~MASK)
    assert_array_equal(mask.pixels[0], MASK)


def test_constrain_to_a_pointcloud():
    mask = Image.init_blank((10, 10), fill=True, dtype=bool)
    mask.landmarks["box"] = PointCloud(
        np.array([[2.0, 2.0], [2.0, 6.0], [6.0, 6.0], [6.0, 2.0]])
    )
    constrained = mask.constrain_to_landmarks("box")
    assert type(constrained) is Image
    assert constrained.pixels[0, 4, 4] and not constrained.pixels[0, 0, 0]
    hull = mask.constrain_to_pointcloud(
        mask.landmarks["box"], point_in_pointcloud="convex_hull"
    )
    assert hull.n_true() > 0 and not hull.pixels[0, 9, 9]


def test_invert_needs_bool_pixels() -> None:  # annotated: mypy checks it
    # declared: what numpy's stubs infer for the array differs between numpy versions
    floats: Image[np.float64] = Image(MASK.astype(np.float64))
    with pytest.raises(TypeError, match="bool"):
        floats.invert()  # type: ignore[misc]  # ty: ignore[invalid-argument-type]


def test_the_questions_take_any_image_of_one_channel_non_zero_is_true() -> None:
    # a 0/255 mask, as read from an 8-bit file
    grey = Image(np.where(MASK, 255, 0).astype(np.uint8))
    assert grey.n_true() == 5 and grey.n_false() == 15 and not grey.all_true()
    assert grey.proportion_true() == pytest.approx(0.25)
    assert_array_equal(grey.true_indices(), np.argwhere(MASK))
    assert_array_equal(grey.false_indices(), np.argwhere(~MASK))
    assert_array_equal(grey.bounds_true()[0], _mask().bounds_true()[0])
    assert_array_equal(grey.bounds_false()[1], _mask().bounds_false()[1])
    # floats: anything but 0 is True, NaN included (as numpy's nonzero)
    floats = Image(np.array([[0.0, 0.5], [np.nan, -1.0]]))
    assert floats.n_true() == 3
    assert_array_equal(floats.false_indices(), [[0, 0]])


def test_the_mask_methods_need_one_channel():
    two = Image(np.ones((2, 4, 5), dtype=bool))
    with pytest.raises(ValueError, match="one channel"):
        two.n_true()


def test_str_of_a_mask_says_how_much_is_true():
    assert "25.0%" in str(_mask())
    assert "n_channels" in str(Image(np.zeros((3, 4, 5))))


def test_warping_a_mask_into_a_mask_gives_a_mask():
    mask = _mask()
    warped = mask.warp_to_mask(mask, Translation([0.0, 0.0]))
    assert not isinstance(warped, MaskedImage)
    assert warped.pixels.dtype == bool
    assert_array_equal(warped.pixels[0], MASK)


def test_an_image_warped_into_a_mask_is_masked():
    image = Image(np.arange(20, dtype=float).reshape(4, 5))
    warped = image.warp_to_mask(_mask(), Translation([0.0, 0.0]))
    assert isinstance(warped, MaskedImage)
    assert_array_equal(warped.mask.pixels[0], MASK)
    assert_array_equal(warped.pixels[0][MASK], image.pixels[0][MASK])


def test_a_masked_image_takes_an_image_as_its_mask():
    mask = _mask()
    mask.landmarks["corner"] = PointCloud(np.array([[0.0, 0.0]]))
    masked = MaskedImage(np.ones((3, 4, 5)), mask=mask)
    assert masked.mask.pixels.dtype == bool
    assert_array_equal(masked.mask.pixels[0], MASK)
    assert "corner" in masked.mask.landmarks
    # any image of one channel is coerced to bool, as an array is
    masked = MaskedImage(np.ones((3, 4, 5)), mask=Image(MASK.astype(np.uint8)))
    assert_array_equal(masked.mask.pixels[0], MASK)
    with pytest.raises(ValueError, match="one channel"):
        MaskedImage(np.ones((3, 4, 5)), mask=Image(np.ones((2, 4, 5), dtype=bool)))


def test_a_mask_cannot_be_normalized():
    from menpo.feature import normalize_norm, normalize_std

    mask = _mask()
    for normalize in (normalize_std, normalize_norm):
        with pytest.raises(TypeError, match="mask"):
            normalize(mask)
    with pytest.warns(MenpoDeprecationWarning), pytest.raises(TypeError, match="mask"):
        mask.normalize_std()
    with pytest.warns(MenpoDeprecationWarning), pytest.raises(TypeError, match="mask"):
        mask.as_masked().normalize_norm()
    # any other image still can be
    assert normalize_std(Image(np.arange(20.0).reshape(4, 5))).pixels.dtype == float
