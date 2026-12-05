import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.interpolate import RBFInterpolator

from menpo.shape import PointCloud
from menpo.transform.rbf import R2LogRRBF
from menpo.transform.thinplatesplines import ThinPlateSplines

square_src_landmarks = np.array([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]])

square_tgt_landmarks = np.array([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]])

perturbed_tgt_landmarks = np.array([[-0.6, -1.3], [-0.8, 1.2], [0.7, -0.8], [1.3, 0.5]])

x = np.arange(-1, 1, 0.01)
y = np.arange(-1, 1, 0.01)
xx, yy = np.meshgrid(x, y)
square_sample_points = np.array([xx.ravel(), yy.ravel()]).T

src = PointCloud(square_src_landmarks)
tgt = PointCloud(square_tgt_landmarks)
tgt_perturbed = PointCloud(perturbed_tgt_landmarks)


def test_tps_maps_src_to_tgt():
    tps = ThinPlateSplines(src, tgt_perturbed)
    assert_allclose(tps.apply(square_src_landmarks), perturbed_tgt_landmarks)


def test_tps_n_dims():
    tps = ThinPlateSplines(src, tgt_perturbed)
    assert tps.n_dims == 2


def test_tps_build_pseudoinverse():
    tps = ThinPlateSplines(src, tgt)
    tps_pinv = tps.pseudoinverse()

    assert tps.source == tps_pinv.target
    assert tps.target == tps_pinv.source
    # TODO: test the kernel


def test_tps_pseudoinverse_maps_tgt_to_src():
    tps = ThinPlateSplines(src, tgt_perturbed)
    tps_pinv = tps.pseudoinverse()

    assert_allclose(tps_pinv.kernel.c, perturbed_tgt_landmarks)
    assert_allclose(tps_pinv.apply(perturbed_tgt_landmarks), square_src_landmarks)


def test_tps_pseudoinverse_preserves_custom_kernel():
    tps = ThinPlateSplines(src, tgt_perturbed, kernel=R2LogRRBF(square_src_landmarks))
    tps_pinv = tps.pseudoinverse()

    assert isinstance(tps_pinv.kernel, R2LogRRBF)
    assert_allclose(tps_pinv.kernel.c, perturbed_tgt_landmarks)
    assert_allclose(tps_pinv.apply(perturbed_tgt_landmarks), square_src_landmarks)


def test_tps_apply():
    src = PointCloud(np.array([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]]))
    tgt = PointCloud(np.array([[-2.0, -2.0], [-2, 2], [2, -2], [2, 2]]))
    pts = PointCloud(np.array([[-0.1, -1.0], [-0.5, 1.0], [2.1, -2.5]]))
    tps = ThinPlateSplines(src, tgt)
    result = tps.apply(pts)
    expected = np.array([[-0.2, -2.0], [-1.0, 2.0], [4.2, -5.0]])
    assert_allclose(result.points, expected)


def test_tps_apply_batched():
    src = PointCloud(np.array([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]]))
    tgt = PointCloud(np.array([[-2.0, -2.0], [-2, 2], [2, -2], [2, 2]]))
    pts = PointCloud(np.array([[-0.1, -1.0], [-0.5, 1.0], [2.1, -2.5]]))
    tps = ThinPlateSplines(src, tgt)
    result = tps.apply(pts, batch_size=2)
    expected = np.array([[-0.2, -2.0], [-1.0, 2.0], [4.2, -5.0]])
    assert_allclose(result.points, expected)


def test_the_pseudoinverse_of_a_tps_subclass_is_of_that_subclass() -> None:
    # a subclass whose initialiser takes other parameters, as menpofit's differentiable TPS does
    class LoggedTPS(ThinPlateSplines):
        def __init__(self, source: PointCloud, target: PointCloud) -> None:
            ThinPlateSplines.__init__(self, source, target)

    rng = np.random.RandomState(0)
    source = PointCloud(rng.rand(10, 2))
    target = PointCloud(source.points + 0.05 * rng.rand(10, 2))
    tps = LoggedTPS(source, target)
    inverse = tps.pseudoinverse()
    assert type(inverse) is LoggedTPS
    assert_allclose(inverse.source.points, target.points)
    assert_allclose(inverse.target.points, source.points)
    expected = ThinPlateSplines(source, target).pseudoinverse()
    points = rng.rand(5, 2)
    assert_allclose(inverse.apply(points), expected.apply(points))


@pytest.mark.parametrize("scale", [1e-4, 0.05, 1.0, 100.0, 1e4])
def test_tps_is_the_exact_thin_plate_spline_at_any_scale(scale: float) -> None:
    # pixel coordinates make the TPS matrix badly scaled (singular values down to 1e-6 at [0, 100]): it is solved,
    # not pseudo-inverted with a fixed threshold
    rng = np.random.RandomState(6)
    source = rng.uniform(0, 1, (30, 2)) * scale + 3 * scale
    target = source + 0.05 * scale * rng.standard_normal(source.shape)
    tps = ThinPlateSplines(PointCloud(source), PointCloud(target))
    assert_allclose(tps.apply(source), target, rtol=0, atol=1e-9 * scale)
    # the side conditions P^T w = 0, relative to the size of the weights
    p = np.hstack([np.ones((30, 1)), source])
    w = tps.coefficients[:-3]
    assert np.abs(p.T @ w).max() <= 1e-9 * np.abs(p).max() * np.abs(w).max()
    # the same interpolant as scipy's, inside the hull and beyond it
    points = rng.uniform(-0.5, 1.5, (200, 2)) * scale + 3 * scale
    expected = RBFInterpolator(source, target, kernel="thin_plate_spline")(points)
    assert_allclose(tps.apply(points), expected, rtol=0, atol=1e-8 * scale)


def test_tps_set_target_is_a_new_tps() -> None:
    rng = np.random.RandomState(1)
    source = PointCloud(rng.uniform(0, 100, (20, 2)))
    tps = ThinPlateSplines(source, PointCloud(source.points + rng.randn(20, 2)))
    target = PointCloud(source.points + 5 * rng.randn(20, 2))
    tps.set_target(target)
    points = rng.uniform(0, 100, (50, 2))
    assert_allclose(tps.apply(points), ThinPlateSplines(source, target).apply(points))


def test_tps_coincident_source_points_map_to_the_mean_of_their_targets() -> None:
    rng = np.random.RandomState(2)
    unique = rng.uniform(0, 100, (10, 2))
    source = np.vstack([unique, unique[3]])
    target = source + rng.randn(11, 2)
    tps = ThinPlateSplines(PointCloud(source), PointCloud(target))
    merged = target[:10].copy()
    merged[3] = (target[3] + target[10]) / 2
    points = rng.uniform(0, 100, (50, 2))
    expected = ThinPlateSplines(PointCloud(unique), PointCloud(merged))
    assert_allclose(tps.apply(points), expected.apply(points))
    assert_allclose(tps.apply(unique), merged, atol=1e-9)
