from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.testing import assert_allclose
from pytest import raises

from menpo.shape import PointCloud, TriMesh
from menpo.shape.mesh.closest_point import (
    ClosestPointLocator,
    closest_points_on_triangles,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def bumpy_grid(n: int = 12) -> TriMesh:
    # a grid in x and y with a bump in z, so the closest point is not just a projection onto a plane
    grid = TriMesh.init_2d_grid((n, n))
    z = np.sin(grid.points[:, 0] / 3) * np.cos(grid.points[:, 1] / 4)
    return TriMesh(np.column_stack([grid.points, z]), trilist=grid.trilist)


def _brute_force(
    points: NDArray[Any], trilist: NDArray[Any], q: NDArray[Any], n_samples: int = 200
) -> NDArray[Any]:
    """Closest point by dense barycentric sampling of every triangle (slow, simple)."""
    a, b, c = (points[trilist[:, i]] for i in range(3))
    u, v = np.meshgrid(np.linspace(0, 1, n_samples), np.linspace(0, 1, n_samples))
    ok = (u + v) <= 1
    u, v = u[ok], v[ok]
    samples = (
        a[:, None]
        + u[None, :, None] * (b - a)[:, None]
        + v[None, :, None] * (c - a)[:, None]
    )  # (n_tris, n_samples, 3)
    d = np.linalg.norm(samples[None] - q[:, None, None], axis=-1)
    return d.reshape(len(q), -1).min(axis=1)


def test_closest_point_matches_brute_force_distance() -> None:
    rng = np.random.RandomState(0)
    points = rng.rand(30, 3)
    trilist = rng.randint(0, 30, (25, 3))
    trilist = trilist[
        (trilist[:, 0] != trilist[:, 1]) & (trilist[:, 1] != trilist[:, 2])
    ]
    q = rng.randn(40, 3)
    nearest, tri = ClosestPointLocator(points, trilist)(q)
    expected = _brute_force(points, trilist, q)
    got = np.linalg.norm(nearest - q, axis=1)
    # the dense sampling can only be farther than the exact answer, by at most its step
    assert np.all(got <= expected + 1e-9)
    assert_allclose(got, expected, atol=0.02)
    # the returned point lies on the returned triangle
    on_tri = closest_points_on_triangles(
        nearest, *(points[trilist[tri, i]] for i in range(3))
    )
    assert_allclose(on_tri, nearest, atol=1e-9)


def test_closest_point_on_a_vertex_returns_the_vertex() -> None:
    mesh = bumpy_grid()
    nearest, tri = ClosestPointLocator.from_trimesh(mesh)(mesh.points[:50])
    assert_allclose(nearest, mesh.points[:50], atol=1e-12)
    assert all(i in mesh.trilist[t] for i, t in enumerate(tri))


def test_closest_point_fails_on_2d_mesh() -> None:
    with raises(ValueError):
        ClosestPointLocator.from_trimesh(TriMesh(np.random.random((5, 2))))


def test_snap_pointcloud_to_surface() -> None:
    mesh = bumpy_grid()
    snapped, tri = mesh.snap_pointcloud_to_surface(PointCloud(mesh.points[:10] + 1e-4))
    assert snapped.n_points == 10 and tri.shape == (10,)
    assert_allclose(snapped.points, mesh.points[:10], atol=1e-3)


def _exhaustive(locator: ClosestPointLocator, q: NDArray[Any]) -> NDArray[Any]:
    # the exact distance to every triangle, for every query: the smallest
    n_tris = len(locator.a)
    d = np.empty((len(q), n_tris))
    for t in range(n_tris):
        a, b, c = (
            np.repeat(v[t][None], len(q), 0) for v in (locator.a, locator.b, locator.c)
        )
        d[:, t] = np.linalg.norm(closest_points_on_triangles(q, a, b, c) - q, axis=1)
    return d.min(axis=1)


def _grid_with_large_triangles() -> tuple[NDArray[Any], NDArray[Any]]:
    # a fine bumpy grid and, beside it, a few triangles a hundred times larger
    mesh = bumpy_grid(20)
    points, trilist = mesh.points, mesh.trilist
    big = np.array(
        [
            [0.0, 0, 5],
            [400, 0, 5],
            [0, 400, 5],
            [-300, -300, -50],
            [300, -280, -60],
            [-20, 350, -40],
        ]
    )
    trilist = np.vstack([trilist, len(points) + np.array([[0, 1, 2], [3, 4, 5]])])
    return np.vstack([points, big]), trilist


def test_a_few_large_triangles_do_not_change_the_answer() -> None:
    # the triangles are searched in groups by size: a large one must still be found when it is the nearest
    points, trilist = _grid_with_large_triangles()
    locator = ClosestPointLocator(points, trilist)
    rng = np.random.RandomState(1)
    q = np.vstack(
        [points[:200] + rng.randn(200, 3) * 0.3, rng.uniform(-300, 300, (100, 3))]
    )
    nearest, tri = locator(q)
    assert_allclose(
        np.linalg.norm(nearest - q, axis=1), _exhaustive(locator, q), rtol=0, atol=1e-9
    )
    assert np.any(
        tri >= len(trilist) - 2
    )  # some queries are nearest to the large triangles


def test_the_queries_can_be_processed_in_chunks() -> None:
    points, trilist = _grid_with_large_triangles()
    q = np.random.RandomState(2).uniform(-5, 25, (500, 3))
    whole = ClosestPointLocator(points, trilist)
    chunked = ClosestPointLocator(points, trilist, chunk_size=7)
    for x, y in zip(whole(q), chunked(q)):
        np.testing.assert_array_equal(x, y)


def test_a_few_large_triangles_do_not_widen_every_search(monkeypatch: Any) -> None:
    # each query gathers the triangles near it, not every triangle within the largest triangle's size of it: with
    # the mesh-wide radius, two large triangles made every query gather the whole grid (and a 53k-vertex face model
    # needed over 20 GB)
    import menpo.shape.mesh.closest_point as cp

    gathered: list[int] = []

    tree_cls = cp.cKDTree

    class CountingTree:
        # a KD-tree that counts what its ball queries gather
        def __init__(self, data: NDArray[Any]) -> None:
            self.tree = tree_cls(data)
            self.data = self.tree.data

        def query(self, *args: Any, **kwargs: Any) -> Any:
            return self.tree.query(*args, **kwargs)

        def query_ball_point(self, x: Any, r: Any) -> Any:
            found = self.tree.query_ball_point(x, r)
            gathered.append(sum(len(f) for f in found))
            return found

    monkeypatch.setattr(cp, "cKDTree", CountingTree)
    points, trilist = _grid_with_large_triangles()
    q = points[:400] + np.random.RandomState(3).randn(400, 3) * 0.1
    cp.ClosestPointLocator(points, trilist)(q)
    per_query = sum(gathered) / len(q)
    assert per_query < 40, per_query


def test_chunk_size_must_be_positive() -> None:
    points, trilist = _grid_with_large_triangles()
    with raises(ValueError):
        ClosestPointLocator(points, trilist, chunk_size=0)


def _masked_reference(
    p: NDArray[Any], a: NDArray[Any], b: NDArray[Any], c: NDArray[Any]
) -> NDArray[Any]:
    # Ericson 5.1.5 written region by region (the version this replaced), to check the barycentric one against
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4 = (
        (ab * ap).sum(1),
        (ac * ap).sum(1),
        (ab * bp).sum(1),
        (ac * bp).sum(1),
    )
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out = np.empty_like(p)
    for i in range(len(p)):
        if d1[i] <= 0 and d2[i] <= 0:
            out[i] = a[i]
        elif d3[i] >= 0 and d4[i] <= d3[i]:
            out[i] = b[i]
        elif d6[i] >= 0 and d5[i] <= d6[i]:
            out[i] = c[i]
        elif vc[i] <= 0 and d1[i] >= 0 and d3[i] <= 0:
            out[i] = a[i] + d1[i] / (d1[i] - d3[i]) * ab[i]
        elif vb[i] <= 0 and d2[i] >= 0 and d6[i] <= 0:
            out[i] = a[i] + d2[i] / (d2[i] - d6[i]) * ac[i]
        elif va[i] <= 0 and d4[i] - d3[i] >= 0 and d5[i] - d6[i] >= 0:
            u = (d4[i] - d3[i]) / ((d4[i] - d3[i]) + (d5[i] - d6[i]))
            out[i] = b[i] + u * (c[i] - b[i])
        else:
            denom = 1.0 / (va[i] + vb[i] + vc[i])
            out[i] = a[i] + ab[i] * vb[i] * denom + ac[i] * vc[i] * denom
    return out


def test_closest_points_on_triangles_in_every_region() -> None:
    # queries all around triangles: every vertex, edge and the inside is the answer for some of them
    rng = np.random.RandomState(1)
    a, b, c = (rng.randn(3000, 3) for _ in range(3))
    p = (a + b + c) / 3 + 2 * rng.randn(3000, 3)
    got = closest_points_on_triangles(p, a, b, c)
    assert_allclose(got, _masked_reference(p, a, b, c), atol=1e-12)
    # the answer is on the triangle, and no point of the triangle is nearer
    u, v = rng.rand(2, 50, 1)
    flip = (u + v) > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    samples = a[:, None] + u[None] * (b - a)[:, None] + v[None] * (c - a)[:, None]
    nearest_sample = np.linalg.norm(samples - p[:, None], axis=2).min(axis=1)
    assert np.all(np.linalg.norm(got - p, axis=1) <= nearest_sample + 1e-12)


def test_threads_give_the_same_answer() -> None:
    mesh = bumpy_grid(30)
    q = np.random.RandomState(2).randn(5000, 3) * 5 + 10
    one = ClosestPointLocator(mesh.points, mesh.trilist, chunk_size=256)(q)
    for workers in (4, -1):
        many = ClosestPointLocator(
            mesh.points, mesh.trilist, chunk_size=256, workers=workers
        )(q)
        assert_allclose(many[0], one[0], atol=0)
        np.testing.assert_array_equal(many[1], one[1])


def test_workers_must_be_positive_or_minus_one() -> None:
    mesh = bumpy_grid()
    for workers in (0, -2):
        with raises(ValueError, match="workers"):
            ClosestPointLocator(mesh.points, mesh.trilist, workers=workers)
