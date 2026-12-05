r"""Barycentric coordinates of points on the triangles of a mesh."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.shape import PointCloud
    from menpo.shape.mesh.base import TriMesh


def barycentric_coordinates(
    point: NDArray[Any], a: NDArray[Any], b: NDArray[Any], c: NDArray[Any]
) -> NDArray[Any]:
    r"""The barycentric coordinates ``(u, v)`` of ``point`` in the triangle ``(a, b, c)``: ``point`` is
    ``u * a + v * b + (1 - u - v) * c`` (by least squares if it is not in the plane of the triangle).
    """
    T = np.hstack(((a - c)[:, None], (b - c)[:, None]))
    return np.linalg.lstsq(T, point - c)[0]


def barycentric_coordinates_for_indices(
    mesh: TriMesh, tri_index: int, point: NDArray[Any]
) -> NDArray[Any]:
    r"""The :func:`barycentric_coordinates` of ``point`` in the triangle ``tri_index`` of ``mesh``."""
    a, b, c = mesh.points[mesh.trilist[tri_index]]
    return barycentric_coordinates(point, a, b, c)


def barycentric_points_from_contained_points(
    mesh: TriMesh, pointcloud: PointCloud, tri_index: NDArray[Any]
) -> NDArray[Any]:
    r"""The barycentric coordinates ``(u, v, w)`` of each point of ``pointcloud`` in its triangle of ``mesh``
    (``tri_index``, one per point), which the point lies in.
    """
    # http://gamedev.stackexchange.com/questions/23743/whats-the-most-efficient-way-to-find-barycentric-coordinates
    abc_per_tri = mesh.points[mesh.trilist[tri_index]]

    a = abc_per_tri[:, 0, :]
    b = abc_per_tri[:, 1, :]
    c = abc_per_tri[:, 2, :]
    p = pointcloud.points

    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = (v0 * v0).sum(axis=1)
    d01 = (v0 * v1).sum(axis=1)
    d11 = (v1 * v1).sum(axis=1)
    d20 = (v2 * v0).sum(axis=1)
    d21 = (v2 * v1).sum(axis=1)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1 - v - w

    return np.vstack([u, v, w]).T
