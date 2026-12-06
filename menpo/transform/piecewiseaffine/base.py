from __future__ import annotations

from copy import deepcopy
from itertools import chain
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from menpo.base import Copyable, describe
from menpo.transform.base import Alignment, Invertible, Transform

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.shape.mesh.base import TriMesh
    from menpo.shape.pointcloud import PointCloud

# TODO View is broken for PWA (TriangleContainmentError)


class TriangleContainmentError(Exception):
    r"""
    Exception that is thrown when an attempt is made to map a point with a
    PWATransform that does not lie in a source triangle.

    points_outside_source_domain : ``(d,)`` `ndarray`
        A `bool` value for the ``d`` points that were attempted to be applied.
        If ``True```, the point was outside of the domain.
    """

    def __init__(self, points_outside_source_domain: NDArray[Any]) -> None:
        super(TriangleContainmentError, self).__init__()
        self.points_outside_source_domain = points_outside_source_domain


# how many triangles index_alpha_beta looks for the points of at a time
_TRIANGLES_PER_CHUNK = 1024
# how far outside a triangle, relative to its size, a point is still in it (for index_alpha_beta)
_CONTAINMENT_TOLERANCE = 1e-10


def containment_from_alpha_beta(
    alpha: NDArray[Any], beta: NDArray[Any]
) -> NDArray[Any]:
    r"""
    Check `alpha` and `beta` are within a triangle (``alpha >= 0``,
    ``beta >= 0``, ``alpha + beta <= 1``). Returns the indices of the triangles
    that are `alpha` and `beta` are in. If any of the points are not contained
    in a triangle, raises a `TriangleContainmentError`.

    Parameters
    ----------
    alpha : ``(K, n_tris)`` `ndarray`
        Alpha for each point and triangle being tested.
    beta : ``(K, n_tris)`` `ndarray`
        Beta for each point and triangle being tested.

    Returns
    -------
    tri_index : ``(L,)`` `ndarray`
        Triangle index for each `points`, assigning each
        point in a triangle to the triangle index.

    Raises
    ------
    TriangleContainmentError
        All `points` must be contained in a source triangle. Check
        `error.points_outside_source_domain` to handle this case.
    """
    # (K, n_tris), boolean for whether a given triangle contains a given
    #  point
    point_containment = np.logical_and(
        np.logical_and(alpha >= 0, beta >= 0), alpha + beta <= 1
    )
    # is each point in a triangle?
    point_in_a_triangle = np.any(point_containment, axis=1)
    if np.any(~point_in_a_triangle):
        raise TriangleContainmentError(~point_in_a_triangle)
    point_index, tri_index = np.nonzero(point_containment)
    # don't want duplicates! ensure that here:
    index = np.zeros(alpha.shape[0])
    index[point_index] = tri_index
    return index.astype(np.uint32)


def alpha_beta(
    i: NDArray[Any], ij: NDArray[Any], ik: NDArray[Any], points: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""
    Calculates the `alpha` and `beta` values (barycentric coordinates) for each
    triangle for all points provided. Note that this does not raise a
    `TriangleContainmentError`.

    Parameters
    ----------
    i : ``(n_tris, 2)`` `ndarray`
        The coordinate of the i'th point of each triangle
    ij : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the j'th point of each
        triangle
    ik : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the k'th point of each
        triangle
    points : ``(n_points, 2)`` `ndarray`
        Points to calculate the barycentric coordinates for.

    Returns
    -------
    alpha : ``(n_points, n_tris)`` `ndarray`
        The `alpha` for each point and triangle. Alpha can be interpreted
        as the contribution of the `ij` vector to the position of the point in
        question.
    beta : ``(n_points, n_tris)`` `ndarray`
        The beta for each point and triangle. Beta can be interpreted as
        the contribution of the ik vector to the position of the point in
        question.
    """
    ip = points[..., None] - i
    dot_jj = np.einsum("dt, dt -> t", ij, ij)
    dot_kk = np.einsum("dt, dt -> t", ik, ik)
    dot_jk = np.einsum("dt, dt -> t", ij, ik)
    dot_pj = np.einsum("vdt, dt -> vt", ip, ij)
    dot_pk = np.einsum("vdt, dt -> vt", ip, ik)

    d = 1.0 / (dot_jj * dot_kk - dot_jk * dot_jk)
    alpha = (dot_kk * dot_pj - dot_jk * dot_pk) * d
    beta = (dot_jj * dot_pk - dot_jk * dot_pj) * d
    return alpha, beta


def index_alpha_beta(
    i: NDArray[Any], ij: NDArray[Any], ik: NDArray[Any], points: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """
    Finds for each input point the index of it's bounding triangle and the
    `alpha` and `beta` value for that point in the triangle. Note this means
    that the following statements will always be true::

        alpha + beta <= 1
        alpha >= 0
        beta >= 0

    for each triangle result, up to a tolerance: a point within ``1e-10`` of
    the size of a triangle (its longest edge, or its largest coordinate) is in
    it, so that a point on an edge, inside the mesh or on its boundary, is not
    lost to a rounding error. A point in more than one triangle (on an edge or
    a vertex) belongs to the one with the highest index.

    Trying to map a point that does not exist in a triangle throws a
    `TriangleContainmentError`.

    Parameters
    ----------
    i : ``(n_tris, 2)`` `ndarray`
        The coordinate of the i'th point of each triangle
    ij : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the j'th point of each
        triangle
    ik : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the k'th point of each
        triangle
    points : ``(n_points, 2)`` `ndarray`
        Points to calculate the barycentric coordinates for.

    Returns
    -------
    tri_index : ``(n_tris,)`` `ndarray`
        Triangle index for each of the `points`, assigning each point to its
        containing triangle.
    alpha : ``(n_tris,)`` `ndarray`
        Alpha for containing triangle of each point.
    beta : ``(n_tris,)`` `ndarray`
        Beta for containing triangle of each point.

    Raises
    ------
    TriangleContainmentError
        All `points` must be contained in a source triangle. Check
        `error.points_outside_source_domain` to handle this case.
    """
    points = np.asarray(points)
    n_points, n_tris = points.shape[0], i.shape[1]
    tri_index = np.zeros(n_points, dtype=np.uint32)
    alpha = np.zeros(n_points)
    beta = np.zeros(n_points)
    found = np.zeros(n_points, dtype=bool)

    # Only the finite points can be in a triangle (a NaN is in none), and the KD-tree needs them.
    finite = np.flatnonzero(np.isfinite(points).all(axis=1))
    if len(finite) and n_tris:
        # The triangles are described by one ball each, around their bounding box. A KD-tree of the *points* gives,
        # for every triangle at once, the points in its ball, so that a point is only tested against the triangles
        # that are near it, and not against all of them (that is a matrix of n_points x n_tris).
        vertices = np.stack([i, i + ij, i + ik])  # (3, 2, n_tris)
        lower, upper = vertices.min(axis=0).T, vertices.max(axis=0).T
        centres = (lower + upper) / 2
        scale = max(
            1.0, float(np.abs(points[finite]).max()), float(np.abs(vertices).max())
        )
        dot_jj = np.einsum("dt, dt -> t", ij, ij)
        dot_kk = np.einsum("dt, dt -> t", ik, ik)
        dot_jk = np.einsum("dt, dt -> t", ij, ik)
        d = 1.0 / (dot_jj * dot_kk - dot_jk * dot_jk)
        # A point on an edge must not fall between the triangles (or off the mesh) by a rounding error, so a point
        # within a distance of _CONTAINMENT_TOLERANCE of the size of a triangle (its longest edge, or its
        # coordinates, whichever is larger) is in it. A coordinate is that distance from its edge times the
        # length of the edge over twice the area: alpha (of ij) from ik, beta (of ik) from ij, 1 - alpha - beta
        # from jk. A triangle with no area (to the rounding of its squared area: one whose height is under 1e-8 of
        # its longest edge) contains nothing.
        dot_jk_edge = dot_jj + dot_kk - 2 * dot_jk
        area2 = np.sqrt(np.maximum(dot_jj * dot_kk - dot_jk * dot_jk, 0))
        longest = np.sqrt(np.maximum(np.maximum(dot_jj, dot_kk), dot_jk_edge))
        size = np.maximum(longest, np.abs(vertices).max(axis=(0, 1)))
        flat = area2 <= 1e-8 * longest * longest
        reach = _CONTAINMENT_TOLERANCE * size / np.where(flat, 1, area2)
        tol_alpha = np.where(flat, -np.inf, reach * np.sqrt(dot_kk))
        tol_beta = np.where(flat, -np.inf, reach * np.sqrt(dot_jj))
        tol_gamma = np.where(flat, -np.inf, reach * np.sqrt(dot_jk_edge))
        # (a ball also holds the points within that tolerance of its triangle)
        radii = (
            np.hypot(*(upper - lower).T) / 2 * (1 + 1e-9)
            + 2 * _CONTAINMENT_TOLERANCE * size
            + 1e-12 * scale
        )
        tree = cKDTree(points[finite])

        # in chunks of triangles, so that the candidates of a mesh whose triangles overlap a lot cannot all be
        # in memory at once. Later chunks have the higher triangle indices, which win a point that is in several.
        for start in range(0, n_tris, _TRIANGLES_PER_CHUNK):
            chunk = slice(start, start + _TRIANGLES_PER_CHUNK)
            lists = tree.query_ball_point(centres[chunk], radii[chunk])
            counts = np.fromiter(map(len, lists), dtype=np.intp, count=len(lists))
            if not counts.sum():
                continue
            tri = np.repeat(np.arange(start, start + len(lists)), counts)
            point = finite[
                np.fromiter(chain.from_iterable(lists), np.intp, int(counts.sum()))
            ]
            # the barycentric coordinates of each candidate pair, as alpha_beta computes them
            ip = points[point] - i[:, tri].T
            dot_pj = np.einsum("md, dm -> m", ip, ij[:, tri])
            dot_pk = np.einsum("md, dm -> m", ip, ik[:, tri])
            a = (dot_kk[tri] * dot_pj - dot_jk[tri] * dot_pk) * d[tri]
            b = (dot_jj[tri] * dot_pk - dot_jk[tri] * dot_pj) * d[tri]
            inside = (
                (a >= -tol_alpha[tri])
                & (b >= -tol_beta[tri])
                & (a + b <= 1 + tol_gamma[tri])
            )
            point, tri, a, b = point[inside], tri[inside], a[inside], b[inside]
            if not len(point):
                continue
            # a point that is in more than one triangle (on an edge or a vertex) belongs to the last of them
            order = np.lexsort((tri, point))
            point, tri, a, b = point[order], tri[order], a[order], b[order]
            last = np.append(point[1:] != point[:-1], True)
            point = point[last]
            tri_index[point], alpha[point], beta[point] = tri[last], a[last], b[last]
            found[point] = True

    if not np.all(found):
        raise TriangleContainmentError(~found)
    return tri_index, alpha, beta


def barycentric_vectors(
    points: NDArray[Any], trilist: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Compute the affine transformation between each triangle in the `source`
    and `target`. This is calculated analytically.

    Parameters
    ----------
    points : ``(n_points, 2)`` `ndarray`
        Points to calculate the barycentric coordinates for.
    trilist: ``(n_tris, 3)`` `ndarray`
        The 0-based index triangulation joining the points.

    Returns
    -------
    i : ``(n_tris, 2)`` `ndarray`
        The coordinate of the i'th point of each triangle
    ij : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the j'th point of each
        triangle
    ik : ``(n_tris, 2)`` `ndarray`
        The vector between the i'th point and the k'th point of each
        triangle
    """
    # we permute the axes of the indexed point set to have shape
    # [3, n_dims, n_tris] for ease of indexing in.
    x = np.transpose(points[trilist], axes=[1, 2, 0])
    return x[0], x[1] - x[0], x[2] - x[0]


# Note we inherit from Alignment first to get it's n_dims behavior
class AbstractPWA(Alignment, Transform, Invertible):
    r"""
    A piecewise affine transformation.

    This is composed of a number of triangles defined be a set of `source` and
    `target` vertices. These vertices are related by a common triangle `list`.
    No limitations on the nature of the triangle `list` are imposed. Points can
    then be mapped via barycentric coordinates from the `source` to the `target`
    space. Trying to map points that are not contained by any source triangle
    throws a `TriangleContainmentError`, which contains diagnostic information.

    Parameters
    ----------
    source : :map:`PointCloud` or :map:`TriMesh`
        The source points. If a TriMesh is provided, the triangulation on
        the TriMesh is used. If a PointCloud is provided, a Delaunay
        triangulation of the source is performed automatically.
    target : :map:`PointCloud`
        The target points. Note that the trilist is entirely decided by the
        source.

    Raises
    ------
    ValueError
        Source and target must both be 2D.
    TriangleContainmentError
        All points to apply must be contained in a source triangle. Check
        `error.points_outside_source_domain` to handle this case.
    """

    _source: TriMesh  # a PointCloud is triangulated before Alignment stores it

    def __init__(self, source: PointCloud, target: PointCloud) -> None:
        from menpo.shape import TriMesh  # to avoid circular import

        if not isinstance(source, TriMesh):
            source = TriMesh(source.points)
        Alignment.__init__(self, source, target)
        if self.n_dims != 2:
            raise ValueError("source and target must be 2 dimensional")
        self.ti: np.ndarray  # set right after, before anything reads it
        self.tij: np.ndarray  # set right after, before anything reads it
        self.tik: np.ndarray  # set right after, before anything reads it
        self._rebuild_target_vectors()

    def __str__(self) -> str:
        return describe(self, {"n_dims": self.n_dims, "n_tris": self.n_tris})

    @property
    def source(self) -> TriMesh:
        r"""
        The source :map:`TriMesh` that is used in the alignment, a Delaunay
        triangulation of the source if a :map:`PointCloud` was given.

        The source is not mutable.

        :type: :map:`TriMesh`
        """
        return self._source

    @property
    def n_tris(self) -> int:
        r"""
        The number of triangles in the triangle list.

        :type: `int`
        """
        return self.source.n_tris

    @property
    def trilist(self) -> NDArray[Any]:
        r"""
        The triangle list.

        :type: ``(n_tris, 3)`` `ndarray`
        """
        return self.source.trilist

    def _rebuild_target_vectors(self) -> None:
        r"""
        Rebuild the vectors that are used in the apply method. This needs to
        be called whenever the target is changed.
        """
        t = self.target.points[self.trilist]
        # get vectors ij ik for the target
        self.tij, self.tik = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        # target i'th vertex positions
        self.ti = t[:, 0]

    def _sync_state_from_target(self) -> None:
        r"""
        PWA is particularly efficient to sync from target - we don't have to
        do much at all, just rebuild the target vectors.
        """
        self._rebuild_target_vectors()

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        """
        Applies this transform to a new set of vectors.

        Parameters
        ----------
        x : ``(K, 2)`` `ndarray`
            Points to apply this transform to.

        Returns
        -------
        transformed : ``(K, 2)`` `ndarray`
            The transformed array.
        """
        tri_index, alpha, beta = self.index_alpha_beta(x)
        return (
            self.ti[tri_index]
            + alpha[:, None] * self.tij[tri_index]
            + beta[:, None] * self.tik[tri_index]
        )

    def _apply_batched(
        self, x: NDArray[Any], batch_size: int | None, **kwargs: Any
    ) -> NDArray[Any]:
        # This is a rare case where we need to override the batched apply
        # method. In this case, we override it because we want to the
        # possibly raised TriangleContainmentError to contain ALL the points
        # that were considered, and not just the first batch of points.
        if batch_size is None:
            return self._apply(x, **kwargs)
        else:
            outputs = []
            points_outside_source_domain = []
            n_points = x.shape[0]
            exception_thrown = False
            for lo_ind in range(0, n_points, batch_size):
                try:
                    hi_ind = lo_ind + batch_size
                    outputs.append(self._apply(x[lo_ind:hi_ind], **kwargs))
                except TriangleContainmentError as e:
                    exception_thrown = True
                    points_outside_source_domain.append(e.points_outside_source_domain)
                else:
                    # No exception was thrown, so all points were inside
                    points_outside_source_domain.append(
                        np.zeros(batch_size, dtype=bool)
                    )

            if exception_thrown:
                raise TriangleContainmentError(np.hstack(points_outside_source_domain))
            else:
                return np.vstack(outputs)

    def index_alpha_beta(
        self, points: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """
        Finds for each input point the index of its bounding triangle and the
        `alpha` and `beta` value for that point in the triangle. Note this
        means that the following statements will always be true::

            alpha + beta <= 1
            alpha >= 0
            beta >= 0

        for each triangle result.

        Trying to map a point that does not exist in a triangle throws a
        `TriangleContainmentError`.

        Parameters
        ----------
        points : ``(K, 2)`` `ndarray`
            Points to test.

        Returns
        -------
        tri_index : ``(L,)`` `ndarray`
            Triangle index for each of the `points`, assigning each
            point to it's containing triangle.
        alpha : ``(L,)`` `ndarray`
            Alpha for containing triangle of each point.
        beta : ``(L,)`` `ndarray`
            Beta for containing triangle of each point.

        Raises
        ------
        TriangleContainmentError
            All `points` must be contained in a source triangle. Check
            `error.points_outside_source_domain` to handle this case.
        """
        raise NotImplementedError()

    @property
    def has_true_inverse(self) -> bool:
        """
        The inverse is true.

        :type: ``True``
        """
        return True

    def pseudoinverse(self) -> Self:
        r"""
        The pseudoinverse of the transform - that is, the transform that
        results from swapping `source` and `target`, or more formally, negating
        the transforms parameters. If the transform has a true inverse this
        is returned instead.

        :type: ``type(self)``
        """
        from menpo.shape import PointCloud, TriMesh  # to avoid circular import

        new_source = TriMesh(
            self.target.points,
            self.source.trilist,
            skip_checks=True,
        )
        new_target = PointCloud(self.source.points)
        return type(self)(new_source, new_target)


class PythonPWA(AbstractPWA):
    def __init__(self, source: PointCloud, target: PointCloud) -> None:
        super(PythonPWA, self).__init__(source, target)
        si, sij, sik = barycentric_vectors(self.source.points, self.trilist)
        self.s, self.sij, self.sik = si, sij, sik

    def index_alpha_beta(
        self, points: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        return index_alpha_beta(self.s, self.sij, self.sik, points)


class CachedPWA(PythonPWA):
    r"""
    A piecewise affine transformation that remembers where the last points it
    was applied to are in its source triangles.

    The barycentric coordinates of points in the source triangles depend only
    on the source, so applying the transform to the same points again (the
    usual case when warping an image to a fixed template while the target
    changes) costs one sparse product with the target's vertices.
    """

    def __init__(self, source: PointCloud, target: PointCloud) -> None:
        super(CachedPWA, self).__init__(source, target)
        self._applied_points: NDArray[Any] | None = None
        self._iab: tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None = None
        self._weights: csr_matrix | None = None

    def _cache(self, points: NDArray[Any]) -> None:
        if (
            self._applied_points is not None
            and points.shape == self._applied_points.shape
            and np.array_equal(points, self._applied_points)
        ):
            return
        # index_alpha_beta can raise TriangleContainmentError: the cache is
        # only replaced once it has succeeded
        iab = PythonPWA.index_alpha_beta(self, points)
        tri_index, alpha, beta = iab
        # each point is (1 - alpha - beta) of its triangle's first vertex,
        # alpha of the second and beta of the third
        weights = np.stack([1 - alpha - beta, alpha, beta], axis=1)
        self._weights = csr_matrix(
            (
                weights.ravel(),
                (np.repeat(np.arange(len(points)), 3), self.trilist[tri_index].ravel()),
            ),
            shape=(len(points), self.n_points),
        )
        self._iab = iab
        # a copy: the caller may change its array in place
        self._applied_points = points.copy()

    def index_alpha_beta(
        self, points: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        self._cache(points)
        assert self._iab is not None  # set by _cache
        return self._iab

    def barycentric_weights(self, points: NDArray[Any]) -> csr_matrix:
        r"""
        The sparse ``(n_points, n_vertices)`` matrix of the barycentric weights
        of the points in the source triangles that contain them, so that the
        transform maps them to ``weights @ target.points``.

        Parameters
        ----------
        points : ``(n_points, 2)`` `ndarray`
            Points inside the source triangles.

        Returns
        -------
        weights : ``(n_points, n_vertices)`` `scipy.sparse.csr_matrix`
            Three weights per row, summing to one.

        Raises
        ------
        TriangleContainmentError
            If a point is not in any source triangle.
        """
        self._cache(points)
        assert self._weights is not None  # set by _cache
        return self._weights

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        return np.asarray(self.barycentric_weights(x) @ self.target.points)
