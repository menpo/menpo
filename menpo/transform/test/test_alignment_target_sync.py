"""An alignment's target follows its matrix: a composition or a vector moves it to the aligned source, and it is
the target it is given when it is made."""

import numpy as np
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import (
    Affine,
    AlignmentAffine,
    AlignmentRotation,
    AlignmentSimilarity,
    AlignmentTranslation,
    AlignmentUniformScale,
    Rotation,
    Similarity,
    Translation,
    UniformScale,
)

_rng = np.random.RandomState(4)
_source = PointCloud(_rng.randn(12, 2))
_target = PointCloud(_source.points + 0.3 * _rng.randn(12, 2))


_AnyAlignment = (
    AlignmentAffine
    | AlignmentSimilarity
    | AlignmentRotation
    | AlignmentUniformScale
    | AlignmentTranslation
)


def _alignments() -> list[_AnyAlignment]:
    return [
        AlignmentAffine(_source, _target),
        AlignmentSimilarity(_source, _target),
        AlignmentSimilarity(_source, _target, rotation=False),
        AlignmentRotation(_source, _target),
        AlignmentUniformScale(_source, _target),
        AlignmentTranslation(_source, _target),
    ]


def _same_kind(alignment: Affine) -> Affine:
    # a transform of the alignment's kind (so it composes in place) that moves it
    if isinstance(alignment, AlignmentRotation):
        return Rotation.init_from_2d_ccw_angle(20)
    if isinstance(alignment, AlignmentUniformScale):
        return UniformScale(1.3, 2)
    if isinstance(alignment, AlignmentTranslation):
        return Translation([0.5, -1.0])
    if isinstance(alignment, AlignmentSimilarity):
        return Similarity(np.array([[1.1, -0.4, 0.5], [0.4, 1.1, -1.0], [0, 0, 1]]))
    return Affine(np.array([[1.1, 0.3, 0.5], [-0.2, 0.9, -1.0], [0, 0, 1]]))


def test_an_alignment_keeps_the_target_it_is_given() -> None:
    for alignment in _alignments():
        assert_allclose(alignment.target.points, _target.points)
        assert alignment.alignment_error() > 0


def test_composing_an_alignment_moves_its_target() -> None:
    for alignment in _alignments():
        for compose in ("compose_after_inplace", "compose_before_inplace"):
            moved = alignment.copy()
            getattr(moved, compose)(_same_kind(alignment))
            assert_allclose(moved.target.points, moved.apply(_source).points)


def test_an_alignment_from_a_vector_moves_its_target() -> None:
    for alignment in _alignments():
        if isinstance(alignment, AlignmentRotation):
            continue  # (tested by test_align_2d_rotation_set_rotation_matrix)
        vector = alignment.as_vector() + 0.1
        moved = alignment.from_vector(vector)
        assert_allclose(moved.target.points, moved.apply(_source).points)
        moved = alignment.copy()
        moved.compose_after_from_vector_inplace(np.full_like(vector, 0.1))
        assert_allclose(moved.target.points, moved.apply(_source).points)


def test_a_similarity_alignment_without_rotation_keeps_it_on_a_new_target() -> None:
    alignment = AlignmentSimilarity(_source, _target, rotation=False)
    rotated = Rotation.init_from_2d_ccw_angle(40).apply(_target)
    alignment.set_target(rotated)
    expected = AlignmentSimilarity(_source, rotated, rotation=False)
    assert_allclose(alignment.h_matrix, expected.h_matrix)
    linear = alignment.h_matrix[:2, :2]
    assert_allclose(linear, linear[0, 0] * np.eye(2))


def test_a_similarity_alignment_pickled_without_rotation_aligns_with_rotation() -> None:
    import pickle

    alignment = AlignmentSimilarity(_source, _target)
    del alignment.rotation  # as older menpo pickled it
    restored = pickle.loads(pickle.dumps(alignment))
    assert restored.rotation is True
    restored.set_target(_target)
    assert_allclose(restored.h_matrix, AlignmentSimilarity(_source, _target).h_matrix)
