"""Generalised Procrustes analysis aligns the sources in their mean orientation, not the first source's."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import GeneralizedProcrustesAnalysis, Rotation


def _turn(points, degrees):
    a = np.deg2rad(degrees)
    return points @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T


def _sources(first_degrees=0.0, seed=0):
    rng = np.random.RandomState(seed)
    base = rng.randn(20, 2)
    angles = [first_degrees] + list(rng.uniform(-10, 10, 7))
    return [
        PointCloud(
            rng.uniform(0.5, 2) * _turn(base + 0.05 * rng.randn(20, 2), a)
            + 3 * rng.randn(2)
        )
        for a in angles
    ], base


def _angle(source, target):
    from menpo.transform import AlignmentSimilarity

    linear = AlignmentSimilarity(source, target).h_matrix[:2, :2]
    return np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))


def test_the_aligned_sources_do_not_depend_on_their_order():
    sources, _ = _sources(first_degrees=30)
    gpa = GeneralizedProcrustesAnalysis(sources)
    for k in (1, 4):
        other = GeneralizedProcrustesAnalysis(sources[k:] + sources[:k])
        # the same up to where they are: the frame starts at the first source's centre
        for a, b in zip(other.transforms, gpa.transforms[k:] + gpa.transforms[:k]):
            x, y = a.aligned_source().points, b.aligned_source().points
            assert_allclose(x - x.mean(0), y - y.mean(0), atol=1e-6)
    # with "first", the first source's orientation comes with it
    first = GeneralizedProcrustesAnalysis(sources, orientation="first")
    turned = GeneralizedProcrustesAnalysis(
        sources[1:] + sources[:1], orientation="first"
    )
    assert abs(_angle(first.mean_aligned_shape(), turned.mean_aligned_shape())) > 10


def test_an_upside_down_first_source_does_not_turn_them_upside_down():
    upright, base = _sources(first_degrees=0)
    upside_down, _ = _sources(first_degrees=180)
    mean = GeneralizedProcrustesAnalysis(upside_down).mean_aligned_shape()
    # the others are within 10 degrees of upright: their mean orientation is near upright too
    assert abs(_angle(PointCloud(base), mean)) < 25
    assert (
        abs(_angle(GeneralizedProcrustesAnalysis(upright).mean_aligned_shape(), mean))
        < 25
    )
    first = GeneralizedProcrustesAnalysis(
        upside_down, orientation="first"
    ).mean_aligned_shape()
    assert abs(abs(_angle(PointCloud(base), first)) - 180) < 15


def test_the_alignment_is_as_good_in_either_orientation():
    sources, _ = _sources(first_degrees=40)
    mean = GeneralizedProcrustesAnalysis(sources)
    first = GeneralizedProcrustesAnalysis(sources, orientation="first")
    assert mean.mean_alignment_error() == pytest.approx(
        first.mean_alignment_error(), rel=1e-6
    )
    assert_allclose(mean.target.points, mean.mean_aligned_shape().points)
    assert mean.target.norm() == pytest.approx(first.target.norm())


def test_it_turns_shapes_in_3d():
    rng = np.random.RandomState(2)
    base = rng.randn(12, 3)
    sources = []
    for _ in range(6):
        q, _ = np.linalg.qr(rng.randn(3, 3))
        q *= np.sign(np.linalg.det(q))
        small = np.eye(3) + 0.1 * (q - np.eye(3))
        u, _, vt = np.linalg.svd(small)
        sources.append(PointCloud((base + 0.02 * rng.randn(12, 3)) @ (u @ vt).T))
    big_first = [
        PointCloud(
            sources[0].points
            @ Rotation.init_from_3d_ccw_angle_around_x(150).h_matrix[:3, :3].T
        )
    ] + sources[1:]
    a = GeneralizedProcrustesAnalysis(big_first).mean_aligned_shape()
    b = GeneralizedProcrustesAnalysis(
        big_first[1:] + big_first[:1]
    ).mean_aligned_shape()
    assert_allclose(a.points - a.centre(), b.points - b.centre(), atol=1e-6)


def test_a_given_target_is_kept():
    sources, _ = _sources()
    target = PointCloud(_turn(sources[0].points, 50))
    gpa = GeneralizedProcrustesAnalysis(sources, target=target)
    assert_allclose(gpa.target.points, target.points)


def test_an_unknown_orientation_is_a_value_error():
    sources, _ = _sources()
    unknown: Any = "last"
    with pytest.raises(ValueError):
        GeneralizedProcrustesAnalysis(sources, orientation=unknown)
