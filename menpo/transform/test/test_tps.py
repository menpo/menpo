import numpy as np
from numpy.testing import assert_allclose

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
    tps = ThinPlateSplines(src, tgt_perturbed, min_singular_val=1e-5)
    tps_pinv = tps.pseudoinverse()

    assert_allclose(tps_pinv.kernel.c, perturbed_tgt_landmarks)
    assert tps_pinv.min_singular_val == 1e-5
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
