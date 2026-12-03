import numpy as np
from numpy.testing import assert_allclose

from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud


def test_boolean_image_constrain_landmarks():
    mask = Image.init_blank((10, 10), fill=True, dtype=bool)
    mask.landmarks["test"] = PointCloud(np.array([[1, 1], [8, 1], [8, 8], [1, 8]]))
    new_mask = mask.constrain_to_landmarks("test")
    assert_allclose(new_mask.pixels[1:-1, 1:-1], True)
    assert new_mask.n_true() == 64


def test_boolean_image_constrain_pointcloud_pwa():
    mask = Image.init_blank((10, 10), fill=True, dtype=bool)
    pc = PointCloud(np.array([[1, 1], [8, 1], [8, 8], [1, 8]]))
    new_mask = mask.constrain_to_pointcloud(pc, point_in_pointcloud="pwa")
    assert_allclose(new_mask.pixels[:, 1:-1, 1:-1], True)
    assert new_mask.n_true() == 64


def test_boolean_image_constrain_pointcloud_convex_hull():
    mask = Image.init_blank((10, 10), fill=True, dtype=bool)
    pc = PointCloud(np.array([[1, 1], [8, 1], [8, 8], [1, 8]]))
    new_mask = mask.constrain_to_pointcloud(pc, point_in_pointcloud="convex_hull")
    assert_allclose(new_mask.pixels[:, 2:-1, 2:-1], True)
    # Points on the boundary are OUTSIDE
    assert new_mask.n_true() == 56


SQUARE = PointCloud(np.array([[2.0, 2.0], [2.0, 6.0], [6.0, 6.0], [6.0, 2.0]]))


def test_constraining_keeps_what_is_inside_and_zeroes_the_rest():
    image = Image(np.arange(1.0, 101.0).reshape(10, 10))
    constrained = image.constrain_to_pointcloud(SQUARE)
    assert type(constrained) is Image and constrained.pixels.dtype == float
    inside = constrained.pixels[0] != 0
    assert inside[4, 4] and not inside[0, 0] and not inside[9, 9]
    np.testing.assert_array_equal(
        constrained.pixels[0][inside], image.pixels[0][inside]
    )
    # the image it was called on is untouched
    assert image.pixels.min() == 1


def test_constraining_zeroes_every_channel():
    image = Image(np.ones((3, 10, 10)))
    constrained = image.constrain_to_pointcloud(SQUARE)
    np.testing.assert_array_equal(constrained.pixels[0], constrained.pixels[2])
    assert (
        constrained.pixels[:, 0, 0].sum() == 0
        and constrained.pixels[:, 4, 4].sum() == 3
    )


def test_constraining_a_mask_keeps_its_holes():
    mask = Image.init_blank((10, 10), fill=True, dtype=bool)
    mask.pixels[0, 4, 4] = False
    constrained = mask.constrain_to_pointcloud(SQUARE)
    assert not constrained.pixels[0, 4, 4]  # still a hole
    assert constrained.pixels[0, 3, 3] and not constrained.pixels[0, 0, 0]
    # from an all-True mask: the hull
    full = Image.init_blank((10, 10), fill=True, dtype=bool).constrain_to_pointcloud(
        SQUARE
    )
    np.testing.assert_array_equal(
        constrained.pixels[0], full.pixels[0] & mask.pixels[0]
    )


def test_constraining_the_mask_of_a_masked_image_intersects_it():
    masked = MaskedImage(np.ones((1, 10, 10)))
    masked.landmarks["square"] = SQUARE
    masked.mask.pixels[0, 4, 4] = False
    constrained = masked.constrain_mask_to_landmarks("square")
    assert not constrained.mask.pixels[0, 4, 4] and constrained.mask.pixels[0, 3, 3]
    assert not constrained.mask.pixels[0, 0, 0]
