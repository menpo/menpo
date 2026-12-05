"""The affine alignment is the least squares of the centred points, accurate far from the origin."""

import numpy as np
from numpy.testing import assert_allclose
from pytest import raises

from menpo.shape import PointCloud
from menpo.transform import Affine, AlignmentAffine


def test_align_2d_affine_far_from_the_origin():
    # the normal equations of the homogeneous points lose 10 digits at an offset of 1e5
    rng = np.random.RandomState(4)
    expected = np.array([[1.1, 0.2, 3.0], [-0.1, 0.9, -2.0], [0, 0, 1]])
    for offset in [0.0, 1e3, 1e5, 1e6]:
        source = PointCloud(rng.randn(68, 2) + offset)
        target = Affine(expected).apply(source)
        estimate = AlignmentAffine(source, target)
        assert_allclose(estimate.h_matrix[:2, :2], expected[:2, :2], atol=1e-9)
        assert_allclose(
            estimate.apply(source).points, target.points, atol=1e-9 * max(offset, 1)
        )


def test_align_affine_of_points_on_a_line_is_an_error():
    source = PointCloud(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))
    with raises(np.linalg.LinAlgError):
        AlignmentAffine(source, source)
