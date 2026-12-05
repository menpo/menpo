import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

import menpo
from menpo.shape import PointCloud
from menpo.transform.piecewiseaffine.base import (
    CachedPWA,
    PythonPWA,
    TriangleContainmentError,
)

b = menpo.io.import_builtin_asset("breakingbad.jpg").as_masked()
b = b.crop_to_landmarks_proportion(0.1)
b = b.rescale_landmarks_to_diagonal_range(120)
b = b.constrain_mask_to_landmarks()
points = b.mask.true_indices()
src = b.landmarks["PTS"]
tgt = src.copy()


def moved_target():
    return PointCloud(src.points + np.random.RandomState(0).randn(src.n_points, 2))


def test_cached_pwa_same_as_python_pwa():
    # the cached transform applies its barycentric weights as a matrix: the same up to rounding
    cached_pwa = CachedPWA(src, moved_target())
    python_pwa = PythonPWA(src, moved_target())
    assert_allclose(
        cached_pwa.apply(points), python_pwa.apply(points), rtol=0, atol=1e-12
    )


def test_barycentric_weights_map_points_to_the_target():
    pwa = CachedPWA(src, moved_target())
    weights = pwa.barycentric_weights(points)
    assert weights.shape == (len(points), src.n_points)
    assert_allclose(np.asarray(weights.sum(axis=1)).ravel(), 1)
    assert np.all(np.diff(weights.indptr) == 3)
    # the vertices of the triangles are mapped to their targets (a landmark the Delaunay triangulation left out
    # of every triangle is not a vertex)
    vertices = np.unique(pwa.trilist)
    assert_allclose(
        pwa.barycentric_weights(src.points[vertices]) @ pwa.target.points,
        pwa.target.points[vertices],
        atol=1e-12,
    )
    assert_allclose(weights @ pwa.target.points, pwa.apply(points))


def test_cached_pwa_follows_its_target():
    pwa = CachedPWA(src, tgt)
    pwa.apply(points)
    new_target = moved_target()
    pwa.set_target(new_target)
    assert_allclose(
        pwa.apply(points), PythonPWA(src, new_target).apply(points), atol=1e-12
    )


def test_cached_pwa_sees_points_changed_in_place():
    pwa = CachedPWA(src, moved_target())
    changing = points.astype(float)
    pwa.apply(changing)
    # towards the centre: still inside the (convex) triangulation
    changing += 0.05 * (src.centre() - changing)
    assert_allclose(
        pwa.apply(changing), PythonPWA(src, moved_target()).apply(changing), atol=1e-12
    )


def test_cached_pwa_keeps_its_cache_when_points_are_outside():
    pwa = CachedPWA(src, moved_target())
    first = pwa.apply(points)
    with pytest.raises(TriangleContainmentError):
        pwa.apply(np.array([[-1000.0, -1000.0]]))
    assert pwa.barycentric_weights(points) is pwa._weights
    assert_equal(pwa.apply(points), first)


def test_python_pwa_batch_same():
    python_pwa = PythonPWA(src, tgt)
    assert_equal(python_pwa.apply(points), python_pwa.apply(points, batch_size=10))


def test_cached_pwa_same_twice():
    cached_pwa = CachedPWA(src, tgt)
    r1 = cached_pwa.apply(points)
    # now using cache
    r2 = cached_pwa.apply(points)
    assert_equal(r1, r2)


def test_cached_pwa_forgets_cache():
    cached_pwa = CachedPWA(src, tgt)
    r1 = cached_pwa.apply(points)
    cached_pwa.apply(points[40:60])
    # cache is now set to something other than points
    # should clear cache and be fine
    r2 = cached_pwa.apply(points)
    assert_equal(r1, r2)
