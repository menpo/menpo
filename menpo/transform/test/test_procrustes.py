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
    gpa = GeneralizedProcrustesAnalysis([src_1, src_2, src_3], allow_mirror=True)
    aligned_1 = gpa.transforms[0].apply(gpa.sources[0])
    aligned_2 = gpa.transforms[1].apply(gpa.sources[1])
    aligned_3 = gpa.transforms[2].apply(gpa.sources[2])
    assert gpa.converged is True
    assert gpa.n_iterations == 5
    assert gpa.n_sources == 3
    assert np.round(gpa.initial_target_scale * 100) == 195.0
    assert np.round(gpa.mean_alignment_error() * 10) == 4.0
    assert_allclose(
        np.around(aligned_1.points, decimals=1), np.around(aligned_2.points, decimals=1)
    )
    res_3 = np.array([[0.7, -0.3], [2.6, -0.4], [2.7, -1.0], [0.9, -0.9]])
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
    assert gpa.n_iterations == 2
    assert gpa.n_sources == 2
    assert gpa.initial_target_scale == 4.0
    assert np.round(gpa.mean_alignment_error() * 100) == 93.0
    assert_allclose(
        np.around(aligned_1.points, decimals=1), np.around(src_trg.points, decimals=1)
    )
    res_2 = np.array([[2.0, -0.9], [4.9, 1.6], [6.0, 0.9], [3.1, -1.6]])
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


def _procrustes_by_composing_transforms(source, target, rotation, allow_mirror):
    # procrustes_alignment as it was written, composing the transforms it is made of
    from menpo.transform import Rotation, Similarity, Translation, UniformScale
    from menpo.transform.homogeneous.rotation import optimal_rotation_matrix

    tgt_t = Translation(-target.centre(), skip_checks=True)
    src_t = Translation(-source.centre(), skip_checks=True)
    src_s = UniformScale(target.norm() / source.norm(), source.n_dims, skip_checks=True)
    p = Similarity.init_identity(source.n_dims)
    p.compose_before_inplace(src_t)
    p.compose_before_inplace(src_s)
    if rotation:
        aligned_src = p.apply(source)
        aligned_tgt = tgt_t.apply(target)
        r = Rotation(
            optimal_rotation_matrix(
                aligned_src, aligned_tgt, allow_mirror=allow_mirror
            ),
            skip_checks=True,
        )
        p.compose_before_inplace(r)
    p.compose_before_inplace(tgt_t.pseudoinverse())
    return p.h_matrix


@pytest.mark.parametrize("n_dims", [2, 3])
@pytest.mark.parametrize("rotation", [True, False])
@pytest.mark.parametrize("allow_mirror", [True, False])
def test_procrustes_is_the_composition_of_its_transforms(
    n_dims, rotation, allow_mirror
):
    # it computes the matrix directly: in 3D with the same operations in the same order (so exactly), in 2D in
    # closed form (to rounding)
    from menpo.transform import AlignmentSimilarity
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
        same = (
            np.testing.assert_array_equal
            if n_dims == 3
            else lambda x, y: assert_allclose(
                x, y, rtol=0, atol=1e-12 * np.abs(y).max()
            )
        )
        same(h_matrix, expected)
        if rotation:
            alignment = AlignmentSimilarity(source, source, allow_mirror=allow_mirror)
            alignment.set_target(target)
            same(alignment.h_matrix, expected)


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
