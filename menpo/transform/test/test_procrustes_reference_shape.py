"""Generalised Procrustes analysis starts from a reference shape (the first), so it does not depend on the mean of
the unaligned shapes."""

import numpy as np
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import GeneralizedProcrustesAnalysis


def _similarity_residual(a, b):
    # how far b is from a similarity of a, relative to its size
    from menpo.transform import AlignmentSimilarity

    return AlignmentSimilarity(a, b).alignment_error() / b.norm()


def test_procrustes_of_a_shape_and_its_half_turn():
    # the mean of the unaligned shapes is a single point: the alignment starts from the first shape
    from menpo.transform import Rotation

    rng = np.random.RandomState(0)
    shape = PointCloud(rng.randn(10, 2))
    half_turn = Rotation.init_from_2d_ccw_angle(180).apply(shape)
    gpa = GeneralizedProcrustesAnalysis([shape, half_turn])
    assert gpa.converged
    mean = gpa.mean_aligned_shape()
    assert np.isfinite(mean.points).all()
    assert _similarity_residual(shape, mean) < 1e-9
    assert gpa.mean_alignment_error() < 1e-9 * mean.norm()


def test_procrustes_mean_does_not_depend_on_the_order_of_the_shapes():
    rng = np.random.RandomState(3)
    base = rng.randn(15, 2)
    shapes = []
    for _ in range(8):
        angle, scale = rng.uniform(-np.pi, np.pi), rng.uniform(0.5, 2)
        cos, sin = np.cos(angle), np.sin(angle)
        rotated = (base + 0.1 * rng.randn(15, 2)) @ np.array(
            [[cos, -sin], [sin, cos]]
        ).T
        shapes.append(PointCloud(scale * rotated + 5 * rng.randn(2)))
    means = [
        GeneralizedProcrustesAnalysis(order).mean_aligned_shape()
        for order in (shapes, shapes[::-1], shapes[3:] + shapes[:3])
    ]
    for mean in means[1:]:
        assert _similarity_residual(means[0], mean) < 1e-6
    # at the mean size of the shapes
    size = np.mean([shape.norm() for shape in shapes])
    for mean in means:
        assert_allclose(mean.norm(), size, rtol=1e-6)
