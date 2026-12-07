import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import GeneralizedProcrustesAnalysis


def test_procrustes_no_target():
    # square
    src_1 = PointCloud(np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]))
    # rhombus
    src_2 = PointCloud(np.array([[2.0, 0.0], [4.0, 2.0], [6.0, 0.0], [4.0, -2.0]]))
    # trapezoid
    src_3 = PointCloud(np.array([[-0.5, -1.5], [2.5, -1.5], [2.8, -2.5], [-0.2, -2.5]]))
    # (in the first source's orientation, which these coordinates are in)
    gpa = GeneralizedProcrustesAnalysis(
        [src_1, src_2, src_3], allow_mirror=True, orientation="first"
    )
    aligned_1 = gpa.transforms[0].apply(gpa.sources[0])
    aligned_2 = gpa.transforms[1].apply(gpa.sources[1])
    aligned_3 = gpa.transforms[2].apply(gpa.sources[2])
    assert gpa.converged is True
    assert gpa.n_iterations == 6
    assert gpa.n_sources == 3
    assert np.round(gpa.initial_target_scale * 100) == 333.0
    assert np.round(gpa.mean_alignment_error() * 10) == 7.0
    assert_allclose(
        np.around(aligned_1.points, decimals=1), np.around(aligned_2.points, decimals=1)
    )
    res_3 = np.array([[0.6, 1.6], [0.4, -1.4], [-0.6, -1.6], [-0.4, 1.4]])
    assert_allclose(np.around(aligned_3.points, decimals=1), res_3)
    assert_allclose(gpa.target.points, gpa.mean_aligned_shape().points)


def test_procrustes_with_target():
    # square
    src_1 = PointCloud(np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]))
    # trapezoid
    src_2 = PointCloud(np.array([[-0.5, -1.5], [2.5, -1.5], [2.8, -2.5], [-0.2, -2.5]]))
    # rhombus as target
    src_trg = PointCloud(np.array([[2.0, 0.0], [4.0, 2.0], [6.0, 0.0], [4.0, -2.0]]))
    gpa = GeneralizedProcrustesAnalysis(
        [src_1, src_2], target=src_trg, allow_mirror=True
    )
    aligned_1 = gpa.transforms[0].apply(gpa.sources[0])
    aligned_2 = gpa.transforms[1].apply(gpa.sources[1])
    assert gpa.converged is True
    assert gpa.n_iterations == 6
    assert gpa.n_sources == 2
    assert gpa.initial_target_scale == 4.0
    assert np.round(gpa.mean_alignment_error() * 100) == 93.0
    res_1 = np.array([[2.1, 0.0], [4.0, 1.9], [5.9, 0.0], [4.0, -1.9]])
    assert_allclose(np.around(aligned_1.points, decimals=1), res_1)
    res_2 = np.array([[2.1, -0.9], [4.9, 1.5], [5.9, 0.9], [3.1, -1.5]])
    assert_allclose(np.around(aligned_2.points, decimals=1), res_2)
    mean = np.array([[2.0, -0.5], [4.5, 1.8], [6.0, 0.5], [3.5, -1.8]])
    assert_allclose(np.around(gpa.mean_aligned_shape().points, decimals=1), mean)


def test_procrustes_target_of_the_wrong_size_is_a_value_error():
    from pytest import raises

    sources = [PointCloud(np.random.rand(5, 2)), PointCloud(np.random.rand(5, 2))]
    with raises(ValueError):
        GeneralizedProcrustesAnalysis(sources, target=PointCloud(np.random.rand(7, 2)))
    with raises(ValueError):
        GeneralizedProcrustesAnalysis(sources, target=PointCloud(np.random.rand(5, 3)))


def _umeyama(source, target, rotation, allow_mirror):
    # the least-squares similarity of Umeyama (1991), from the SVD of the correlation
    n_dims = source.shape[1]
    centred_source = source - source.mean(axis=0)
    centred_target = target - target.mean(axis=0)
    u, d, vt = np.linalg.svd(centred_target.T @ centred_source)
    signs = np.ones(n_dims)
    if not allow_mirror and np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    if rotation:
        r = u @ np.diag(signs) @ vt
        s = (d * signs).sum() / (centred_source**2).sum()
    else:
        r = np.eye(n_dims)
        s = np.trace(centred_target.T @ centred_source) / (centred_source**2).sum()
    h_matrix = np.eye(n_dims + 1)
    h_matrix[:-1, :-1] = s * r
    h_matrix[:-1, -1] = target.mean(axis=0) - s * r @ source.mean(axis=0)
    return h_matrix


def _sse(h_matrix, source, target):
    return ((source @ h_matrix[:-1, :-1].T + h_matrix[:-1, -1] - target) ** 2).sum()


@pytest.mark.parametrize("n_dims", [2, 3])
@pytest.mark.parametrize("rotation", [True, False])
@pytest.mark.parametrize("allow_mirror", [True, False])
def test_procrustes_is_the_least_squares_similarity(n_dims, rotation, allow_mirror):
    from menpo.transform import AlignmentSimilarity
    from menpo.transform.homogeneous.similarity import (
        _procrustes_h_matrix_nd,
        procrustes_alignment,
    )

    rng = np.random.RandomState(n_dims)
    for _ in range(20):
        source = rng.randn(15, n_dims)
        target = rng.randn(15, n_dims) * 2 + 1
        expected = _umeyama(source, target, rotation, allow_mirror)
        h_matrix = procrustes_alignment(
            PointCloud(source),
            PointCloud(target),
            rotation=rotation,
            allow_mirror=allow_mirror,
        ).h_matrix
        assert_allclose(h_matrix, expected, rtol=0, atol=1e-12)
        # the 2D closed form and the general path agree
        nd = _procrustes_h_matrix_nd(source, target, rotation, allow_mirror)
        assert_allclose(nd, expected, rtol=0, atol=1e-12)
        if rotation:
            alignment = AlignmentSimilarity(
                PointCloud(source), PointCloud(source), allow_mirror=allow_mirror
            )
            alignment.set_target(PointCloud(target))
            assert_allclose(alignment.h_matrix, expected, rtol=0, atol=1e-12)


def _procrustes_by_composing_transforms(source, target, rotation, allow_mirror):
    # the alignment as a composition of menpo's transforms: centre the source, rotate it onto the centred target,
    # scale it by the least-squares scale, and move it to the target's centre
    from menpo.transform import Rotation, Similarity, Translation, UniformScale
    from menpo.transform.homogeneous.rotation import optimal_rotation_matrix

    n_dims = source.n_dims
    centred_source = Translation(-source.centre()).apply(source)
    centred_target = Translation(-target.centre()).apply(target)
    p = Similarity.init_identity(n_dims)
    p.compose_before_inplace(Translation(-source.centre()))
    if rotation:
        r = Rotation(
            optimal_rotation_matrix(
                centred_source, centred_target, allow_mirror=allow_mirror
            ),
            skip_checks=True,
        )
        p.compose_before_inplace(r)
    rotated = p.apply(source).points
    scale = (rotated * centred_target.points).sum() / (centred_source.points**2).sum()
    p.compose_before_inplace(UniformScale(scale, n_dims, skip_checks=True))
    p.compose_before_inplace(Translation(target.centre()))
    return p.h_matrix


@pytest.mark.parametrize("n_dims", [2, 3])
@pytest.mark.parametrize("rotation", [True, False])
@pytest.mark.parametrize("allow_mirror", [True, False])
def test_procrustes_is_the_composition_of_its_transforms(
    n_dims, rotation, allow_mirror
):
    # the matrix is computed directly (in 2D in closed form): it is the composition of the transforms it is made of
    from menpo.transform.homogeneous.similarity import procrustes_alignment

    rng = np.random.RandomState(n_dims)
    for _ in range(20):
        source = PointCloud(rng.randn(15, n_dims))
        target = PointCloud(rng.randn(15, n_dims) * 2 + 1)
        expected = _procrustes_by_composing_transforms(
            source, target, rotation, allow_mirror
        )
        h_matrix = procrustes_alignment(
            source, target, rotation=rotation, allow_mirror=allow_mirror
        ).h_matrix
        assert_allclose(h_matrix, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("n_dims", [2, 3])
def test_procrustes_recovers_a_similarity(n_dims):
    from menpo.transform.homogeneous.similarity import procrustes_alignment

    rng = np.random.RandomState(1)
    q, _ = np.linalg.qr(rng.randn(n_dims, n_dims))
    q[:, 0] *= np.sign(np.linalg.det(q))
    source = rng.randn(20, n_dims)
    target = 2.5 * source @ q.T + np.arange(1, n_dims + 1)
    h_matrix = procrustes_alignment(PointCloud(source), PointCloud(target)).h_matrix
    assert_allclose(h_matrix[:-1, :-1], 2.5 * q, atol=1e-12)
    assert_allclose(h_matrix[:-1, -1], np.arange(1, n_dims + 1), atol=1e-12)


def test_procrustes_minimizes_the_squared_error_in_2d():
    # a 2D similarity [[a, -b], [b, a]] + t is linear in (a, b, t): its least squares by lstsq
    from menpo.transform.homogeneous.similarity import procrustes_alignment

    rng = np.random.RandomState(2)
    source = rng.randn(30, 2)
    target = 1.7 * source @ np.array([[0.6, -0.8], [0.8, 0.6]]).T + 2 * rng.randn(30, 2)
    x, y = source.T
    design = np.zeros((60, 4))
    design[0::2] = np.stack([x, -y, np.ones(30), np.zeros(30)], axis=1)
    design[1::2] = np.stack([y, x, np.zeros(30), np.ones(30)], axis=1)
    (a, b, tx, ty), *_ = np.linalg.lstsq(design, target.ravel(), rcond=None)
    expected = np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])
    h_matrix = procrustes_alignment(PointCloud(source), PointCloud(target)).h_matrix
    assert_allclose(h_matrix, expected, atol=1e-12)


def test_procrustes_minimizes_the_squared_error_in_3d():
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation as ScipyRotation

    from menpo.transform.homogeneous.similarity import procrustes_alignment

    rng = np.random.RandomState(3)
    source = rng.randn(30, 3)
    rotation = ScipyRotation.from_rotvec([0.3, -0.5, 0.2]).as_matrix()
    target = 1.7 * source @ rotation.T + 2 * rng.randn(30, 3)

    def sse(p):
        linear = np.exp(p[0]) * ScipyRotation.from_rotvec(p[1:4]).as_matrix()
        return ((source @ linear.T + p[4:] - target) ** 2).sum()

    start = np.concatenate([[0.0], np.zeros(3), np.zeros(3)])
    best = minimize(sse, start, method="BFGS", options={"gtol": 1e-10})
    h_matrix = procrustes_alignment(PointCloud(source), PointCloud(target)).h_matrix
    assert _sse(h_matrix, source, target) <= best.fun + 1e-9
    linear = np.exp(best.x[0]) * ScipyRotation.from_rotvec(best.x[1:4]).as_matrix()
    assert_allclose(h_matrix[:-1, :-1], linear, atol=1e-5)


@pytest.mark.parametrize("allow_mirror", [True, False])
def test_a_mirrored_copy_is_aligned_by_a_reflection_only_if_mirroring_is_allowed(
    allow_mirror,
):
    from menpo.transform.homogeneous.similarity import procrustes_alignment

    rng = np.random.RandomState(0)
    source = PointCloud(rng.randn(20, 2))
    angle = 0.7
    reflection = np.array(
        [[np.cos(angle), np.sin(angle)], [np.sin(angle), -np.cos(angle)]]
    )
    target = PointCloud(2.5 * source.points.dot(reflection.T) + [3.0, -1.0])
    h_matrix = procrustes_alignment(source, target, allow_mirror=allow_mirror).h_matrix
    if allow_mirror:
        assert_allclose(h_matrix[:2, :2], 2.5 * reflection, atol=1e-12)
        assert_allclose(h_matrix[:2, 2], [3.0, -1.0], atol=1e-12)
    else:
        assert np.linalg.det(h_matrix[:2, :2]) > 0
