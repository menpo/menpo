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
