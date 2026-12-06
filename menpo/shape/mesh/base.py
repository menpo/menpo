from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

# coding=utf-8
from warnings import warn

import numpy as np

from menpo.base import describe

from .. import PointCloud
from ..adjacency import mask_adjacency_array, reindex_adjacency_array
from .normals import compute_face_normals, compute_vertex_normals

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from menpo.image.base import Image
    from menpo.shape.graph import PointUndirectedGraph
    from menpo.visualize.base import Renderer
    from menpo.visualize.types import (
        Colour,
        Colours,
        FigureId,
        FigureSize,
        FontName,
        FontStyle,
        FontWeight,
        Limits,
        LineStyle,
        MarkerStyle,
        Ticks,
    )


def grid_tcoords(shape: tuple[int, ...]) -> NDArray[Any]:
    r"""
    Return texture coordinates laid out on a grid. This is useful for creating
    a textured version of an image whereby the underlying mesh maps
    1-1 with a texture. Therefore, the provided shape should be the shape
    of the texture.

    Parameters
    ----------
    shape : `tuple` of 2 `int`
        The size of the grid to create, this defines the number of points
        across each dimension in the grid. The first element is the number
        of rows and the second is the number of columns.

    Returns
    -------
    tcoords : ``(M, 2)`` `ndarray`
        The texture coordinates of a uniform grid. The origin will be
        at the image origin (appropriate for viewing texture mapped planes
        such as viewing image height maps).
    """
    # Default tcoords are just a grid, which assumes the input texture
    # is an image the same size as the input grid. The meshgrid is made in
    # an ordering that attempts to reduce the amount of copying required but
    # places the texture coordinates in the correct arrangement.
    grid = np.meshgrid(
        np.linspace(0, 1, num=shape[1]), np.linspace(1, 0, num=shape[0]), indexing="xy"
    )
    return np.require(np.stack(grid, axis=2).reshape([-1, 2]), requirements=["C"])


def trilist_to_adjacency_array(trilist: NDArray[Any]) -> NDArray[Any]:
    r"""
    Turn an ``(M, 3)`` trilist into an adjacency array suitable for building
    graphs.

    Parameters
    ----------
    trilist : ``(M, 3)`` `ndarray`
        The trilist to transform into an adjacency array

    Returns
    -------
    adj_array : ``(M * 3, 2)`` `ndarray`
        The adjacency array including the edges that complete the triangle
        which are implicit in a trilist.
    """
    wrap_around_adj = np.hstack([trilist[:, -1][..., None], trilist[:, 0][..., None]])
    # Build the array of all pairs
    return np.concatenate([trilist[:, :2], trilist[:, 1:], wrap_around_adj])


def subsampled_grid_triangulation(
    shape: tuple[int, ...], subsampling: int = 1
) -> NDArray[Any]:
    r"""
    Create a triangulation based on a regular grid. This will be a right
    handed triangulation with the separating triangle edge going from
    the top left of a grid point to the bottom right.

    Optionally, the triangulation can be subsampled which has the effect
    of skipping points. This is useful for subsampling a dense pointcloud.

    Parameters
    ----------
    shape : `tuple` of 2 `int`
        The size of the grid to assume, this defines the number of points
        across each dimension in the grid. The first element is the number
        of rows and the second is the number of columns.
    subsampling : `int`, optional
        Will be used to index into the implicit grid and has the effect
        of subsampling the grid (every subsampling'th vertex is chosen).

    Returns
    -------
    trilist : ``(M, 3)`` `ndarray`
        The triangle list created on an implicit regular grid.
    """
    # Quickly create the indices in a grid
    indices_grid = np.zeros(shape)
    flat_vals_grid = indices_grid.ravel()
    flat_vals_grid[:] = np.arange(np.prod(shape))

    # Subsample the grid if necessary - useful for making very dense grids
    # much sparser
    indices_grid = indices_grid[::subsampling, ::subsampling]

    # Bottom-left triangles (right handed)
    tri_down_left = np.concatenate(
        [
            indices_grid[:-1, :-1].ravel()[..., None],
            indices_grid[1:, :-1].ravel()[..., None],
            indices_grid[1:, 1:].ravel()[..., None],
        ],
        axis=-1,
    )

    # Top-right triangles (right handed)
    tri_up_right = np.concatenate(
        [
            indices_grid[:-1, :-1].ravel()[..., None],
            indices_grid[1:, 1:].ravel()[..., None],
            indices_grid[:-1, 1:].ravel()[..., None],
        ],
        axis=-1,
    )

    return np.vstack([tri_down_left, tri_up_right]).astype(np.uint32)


def _check_trilist(
    trilist: NDArray[Any] | Sequence[Any], n_points: float
) -> NDArray[Any]:
    r"""
    Check that `trilist` is a triangle list of ``n_points`` points: an
    ``(M, 3)`` array of point indices that are integers from ``0`` to
    ``n_points - 1``. An integer array is returned as it is. A float array whose
    values are all whole numbers is converted to integers (numpy cannot index
    with floats, so a float triangle list fails later in ``tri_areas``,
    ``vertex_normals``, and so on).

    Raises
    ------
    ValueError
        If it is not of shape ``(M, 3)``, holds booleans or other non-numbers or
        fractions, or refers to a point that does not exist (a negative index
        would silently count from the end).
    """
    trilist = np.asarray(trilist)
    if trilist.ndim != 2 or trilist.shape[1] != 3:
        raise ValueError(
            "trilist must have shape (n_tris, 3), but has shape {}".format(
                trilist.shape
            )
        )
    if trilist.dtype.kind == "f":
        if not np.all(np.isfinite(trilist)) or np.any(trilist != np.floor(trilist)):
            bad = trilist[~np.isfinite(trilist) | (trilist != np.floor(trilist))]
            raise ValueError(
                "trilist must hold point indices, which are whole numbers, but "
                "it holds {}".format(bad[0])
            )
        trilist = trilist.astype(np.intp)
    elif trilist.dtype.kind not in "iu":
        raise ValueError(
            "trilist must hold integer point indices, but has dtype {}".format(
                trilist.dtype
            )
        )
    if trilist.size:
        lowest, highest = int(trilist.min()), int(trilist.max())
        if lowest < 0:
            raise ValueError("trilist holds the negative point index {}".format(lowest))
        if highest >= n_points:
            raise ValueError(
                "trilist refers to point {}, but there are only {} points "
                "(indices 0 to {})".format(highest, n_points, n_points - 1)
            )
    return trilist


class TriMesh(PointCloud):
    r"""
    A :map:`PointCloud` with a connectivity defined by a triangle list. These
    are designed to be explicitly 2D or 3D.

    Parameters
    ----------
    points : ``(n_points, n_dims)`` `ndarray`
        The array representing the points.
    trilist : ``(M, 3)`` `ndarray` or ``None``, optional
        The triangle list: the indices of the 3 points of each triangle, so
        whole numbers from ``0`` to ``n_points - 1``. An integer array is kept
        as it is; an array of floats that are whole numbers is converted to
        integers. If `None`, a Delaunay triangulation of the points will be
        used instead.
    copy: `bool`, optional
        If ``False``, the points will not be copied on assignment.
        Any trilist will also not be copied.
        In general this should only be used if you know what you are doing.
    skip_checks : `bool`, optional
        If ``True``, the trilist is not checked (or converted from floats). It
        is the caller's job to give a ``(M, 3)`` integer array of valid point
        indices; anything else fails later, or worse, gives wrong results (a
        negative index counts from the end).

    Raises
    ------
    ValueError
        If the trilist is not of shape ``(M, 3)``, does not hold integers, or
        refers to a point that does not exist (unless `skip_checks`).
    """

    def __init__(
        self,
        points: NDArray[Any],
        trilist: NDArray[Any] | None = None,
        copy: bool = True,
        skip_checks: bool = False,
    ) -> None:
        super(TriMesh, self).__init__(points, copy=copy)
        if trilist is None:
            from scipy.spatial import Delaunay  # expensive import

            trilist = Delaunay(points).simplices
        elif not skip_checks:
            trilist = _check_trilist(trilist, self.n_points)
        if not copy:
            if not trilist.flags.c_contiguous:
                warn(
                    "The copy flag was NOT honoured. A copy HAS been made. "
                    "Please ensure the data you pass is C-contiguous."
                )
                trilist = np.array(trilist, copy=True, order="C")
        else:
            trilist = np.array(trilist, copy=True, order="C")
        self.trilist = trilist

    @classmethod
    def init_2d_grid(
        cls, shape: Sequence[int], spacing: float | Sequence[float] | None = None
    ) -> TriMesh:
        r"""
        Create a TriMesh that exists on a regular 2D grid. The first
        dimension is the number of rows in the grid and the second dimension
        of the shape is the number of columns. ``spacing`` optionally allows
        the definition of the distance between points (uniform over points).
        The spacing may be different for rows and columns.

        The triangulation will be right-handed and the diagonal will go from
        the top left to the bottom right of a square on the grid.

        Parameters
        ----------
        shape : `tuple` of 2 `int`
            The size of the grid to create, this defines the number of points
            across each dimension in the grid. The first element is the number
            of rows and the second is the number of columns.
        spacing : `int` or `tuple` of 2 `int`, optional
            The spacing between points. If a single `int` is provided, this
            is applied uniformly across each dimension. If a `tuple` is
            provided, the spacing is applied non-uniformly as defined e.g.
            ``(2, 3)`` gives a spacing of 2 for the rows and 3 for the
            columns.

        Returns
        -------
        trimesh : :map:`TriMesh`
            A TriMesh arranged in a grid.
        """
        pc = PointCloud.init_2d_grid(shape, spacing=spacing)
        points = pc.points
        return cls(
            points,
            trilist=subsampled_grid_triangulation(tuple(shape), subsampling=1),
            copy=False,
        )

    @classmethod
    def init_from_depth_image(cls, depth_image: Image) -> Self:
        r"""
        Return a 3D triangular mesh from the given depth image. The depth image
        is assumed to represent height/depth values and the XY coordinates
        are assumed to unit spaced and represent image coordinates. This is
        particularly useful for visualising depth values that have been
        recovered from images.

        Parameters
        ----------
        depth_image : :map:`Image` or subclass
            A single channel image that contains depth values - as commonly
            returned by RGBD cameras, for example.

        Returns
        -------
        depth_cloud : ``type(cls)``
            A new 3D TriMesh with unit XY coordinates and the given depth
            values as Z coordinates. The trilist is constructed as in
            :meth:`init_2d_grid`.
        """
        from menpo.image import MaskedImage

        new_tmesh = cls.init_2d_grid(depth_image.shape)
        if isinstance(depth_image, MaskedImage):
            new_tmesh = new_tmesh.from_mask(depth_image.mask.as_vector())
        return cls(
            np.hstack([new_tmesh.points, depth_image.as_vector(keep_channels=True).T]),
            trilist=new_tmesh.trilist,
            copy=False,
        )

    def __str__(self) -> str:
        return describe(
            self,
            {"n_points": self.n_points, "n_dims": self.n_dims, "n_tris": self.n_tris},
        )

    @property
    def n_tris(self) -> int:
        r"""
        The number of triangles in the triangle list.

        :type: `int`
        """
        return len(self.trilist)

    def tojson(self) -> dict[str, Any]:
        r"""
        Convert this :map:`TriMesh` to a dictionary representation suitable
        for inclusion in the LJSON landmark format. Note that this enforces a
        simpler representation, and as such is not suitable for
        a permanent serialization of a :map:`TriMesh` (to be clear,
        :map:`TriMesh`'s serialized as part of a landmark set will be rebuilt
        as a :map:`PointUndirectedGraph`).

        Returns
        -------
        json : `dict`
            Dictionary with ``points`` and ``connectivity`` keys.
        """
        return self.as_pointgraph().tojson()

    def from_mask(self, mask: NDArray[Any]) -> TriMesh:
        """
        A 1D boolean array with the same number of elements as the number of
        points in the TriMesh. This is then broadcast across the dimensions
        of the mesh and returns a new mesh containing only those
        points that were ``True`` in the mask.

        Parameters
        ----------
        mask : ``(n_points,)`` `ndarray`
            1D array of booleans

        Returns
        -------
        mesh : :map:`TriMesh`
            A new mesh that has been masked.
        """
        if mask.shape[0] != self.n_points:
            raise ValueError(
                "Mask must be a 1D boolean array of the same "
                "number of entries as points in this TriMesh."
            )

        tm = self.copy()
        if np.all(mask):  # Fast path for all true
            return tm
        else:
            # Recalculate the mask to remove isolated vertices
            isolated_mask = self._isolated_mask(mask)
            # Recreate the adjacency array with the updated mask
            masked_adj = mask_adjacency_array(isolated_mask, self.trilist)
            tm.trilist = reindex_adjacency_array(masked_adj)
            tm.points = tm.points[isolated_mask, :]
            return tm

    def from_tri_mask(self, tri_mask: NDArray[Any]) -> TriMesh:
        """
        A 1D boolean array with the same number of elements as the number of
        triangles in the TriMesh. This is then broadcast across the dimensions
        of the mesh and returns a new mesh containing only those
        triangles that were ``True`` in the mask.

        Parameters
        ----------
        mask : ``(n_tris,)`` `ndarray`
            1D array of booleans

        Returns
        -------
        mesh : :map:`TriMesh`
            A new mesh that has been masked by triangles.
        """
        selected = self.trilist[tri_mask]
        vertices, inverse = np.unique(selected.ravel(), return_inverse=True)
        point_mask = np.zeros(self.n_points, dtype=bool)
        point_mask[vertices] = True
        # from_mask also selects per-vertex colours and texture coordinates.
        mesh = self.from_mask(point_mask)
        mesh.trilist = inverse.reshape(selected.shape).astype(
            self.trilist.dtype, copy=False
        )
        return mesh

    def _isolated_mask(self, mask: NDArray[Any]) -> NDArray[Any]:
        # Find the triangles we need to keep
        masked_adj = mask_adjacency_array(mask, self.trilist)
        # Find isolated vertices (vertices that don't exist in valid
        # triangles)
        isolated_indices = np.setdiff1d(np.nonzero(mask)[0], masked_adj)

        # Create a 'new mask' that contains the points the use asked
        # for MINUS the points that we can't create triangles for
        new_mask = mask.copy()
        new_mask[isolated_indices] = False
        return new_mask

    def as_pointgraph(
        self, copy: bool = True, skip_checks: bool = False
    ) -> PointUndirectedGraph:
        """
        Converts the TriMesh to a :map:`PointUndirectedGraph`.

        Parameters
        ----------
        copy : `bool`, optional
            If ``True``, the graph will be a copy.
        skip_checks : `bool`, optional
            If ``True``, no checks will be performed.

        Returns
        -------
        pointgraph : :map:`PointUndirectedGraph`
            The point graph.
        """
        from .. import PointUndirectedGraph
        from ..graph import _convert_edges_to_symmetric_adjacency_matrix

        # Since we have triangles we need the last connection
        # that 'completes' the triangle
        adjacency_matrix = _convert_edges_to_symmetric_adjacency_matrix(
            trilist_to_adjacency_array(self.trilist), self.points.shape[0]
        )
        pg = PointUndirectedGraph(
            self.points, adjacency_matrix, copy=copy, skip_checks=skip_checks
        )
        # This is always a copy
        pg.landmarks = self.landmarks
        return pg

    def vertex_normals(self) -> NDArray[Any]:
        r"""
        Compute the per-vertex normals from the current set of points and
        triangle list. Only valid for 3D dimensional meshes.

        Returns
        -------
        normals : ``(n_points, 3)`` `ndarray`
            Normal at each point.

        Raises
        ------
        ValueError
            If mesh is not 3D
        """
        if self.n_dims != 3:
            raise ValueError("Normals are only valid for 3D meshes")
        return compute_vertex_normals(self.points, self.trilist)

    def tri_normals(self) -> NDArray[Any]:
        r"""
        Compute the triangle face normals from the current set of points and
        triangle list. Only valid for 3D dimensional meshes.

        Returns
        -------
        normals : ``(n_tris, 3)`` `ndarray`
            Normal at each triangle face.

        Raises
        ------
        ValueError
            If mesh is not 3D
        """
        if self.n_dims != 3:
            raise ValueError("Normals are only valid for 3D meshes")
        return compute_face_normals(self.points, self.trilist)

    def tri_areas(self) -> NDArray[Any]:
        r"""The area of each triangle face.

        Returns
        -------
        areas : ``(n_tris,)`` `ndarray`
            Area of each triangle, ordered as the trilist is

        Raises
        ------
        ValueError
            If mesh is not 2D or 3D
        """
        t = self.points[self.trilist]
        ij, ik = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        if self.n_dims == 2:
            # z component of the cross product (np.cross no longer accepts 2D vectors)
            return np.abs((ij[:, 0] * ik[:, 1] - ij[:, 1] * ik[:, 0]) * 0.5)
        elif self.n_dims == 3:
            return np.linalg.norm(np.cross(ij, ik), axis=1) * 0.5
        else:
            raise ValueError("tri_areas can only be calculated on a 2D or 3D mesh")

    def mean_tri_area(self) -> float:
        r"""The mean area of each triangle face in this :map:`TriMesh`.

        Returns
        -------
        mean_tri_area : ``float``
            The mean area of each triangle face in this :map:`TriMesh`

        Raises
        ------
        ValueError
            If mesh is not 3D
        """
        return np.mean(self.tri_areas())

    def boundary_tri_index(self) -> NDArray[Any]:
        r"""Boolean index into triangles that are at the edge of the TriMesh.
        The boundary vertices can be visualized as follows
        ::

            tri_mask = mesh.boundary_tri_index()
            boundary_points = mesh.points[mesh.trilist[tri_mask].ravel()]
            pc = menpo.shape.PointCloud(boundary_points)
            pc.view()

        Returns
        -------
        boundary_tri_index : ``(n_tris,)`` `ndarray`
            For each triangle (ABC), returns whether any of it's edges is not
            also an edge of another triangle (and so this triangle exists on
            the boundary of the TriMesh)
        """
        # Compute the edge indices so that we can find duplicated edges
        edge_indices = self.edge_indices()
        # Compute the triangle indices and repeat them so that when we loop
        # over the edges we get the correct triangle index per edge
        # (e.g. [0, 0, 0, 1, 1, 1, ...])
        tri_indices = np.arange(self.trilist.shape[0]).repeat(3)

        # Loop over the edges to find the "lonely" triangles that have an edge
        # that isn't shared with another triangle. Due to the definition of a
        # triangle and the careful ordering chosen above, each edge will be
        # seen either exactly once or exactly twice.
        # Note that some triangles may appear more than once as it's possible
        # for a triangle to only share one edge with the rest of the mesh (so
        # it would have two "lonely" edges
        lonely_triangles = {}
        for edge, t_i in zip(edge_indices, tri_indices):
            # Sorted the edge indices since we may see an edge (0, 1) and then
            # see it again as (1, 0) when in fact that is the same edge
            sorted_edge = tuple(sorted(edge))
            if sorted_edge not in lonely_triangles:
                lonely_triangles[sorted_edge] = t_i
            else:
                # If we've already seen the edge the we will never see it again
                # so we can just remove it from the candidate set
                del lonely_triangles[sorted_edge]

        mask = np.zeros(self.n_tris, dtype=bool)
        mask[np.array(list(lonely_triangles.values()))] = True
        return mask

    def edge_vectors(self) -> NDArray[Any]:
        r"""A vector of edges of each triangle face.

        Note that there will be two edges present in cases where two triangles
        'share' an edge. Consider :meth:`unique_edge_vectors` for a
        single vector for each physical edge on the :map:`TriMesh`.

        Returns
        -------
        edges : ``(n_tris * 3, n_dims)`` `ndarray`
            For each triangle (ABC), returns the edge vectors AB, BC, CA. All
            edges are concatenated for a total of ``n_tris * 3`` edges.
            The ordering is done so that each triangle is returned in order
            e.g. [AB_1, BC_1, CA_1, AB_2, BC_2, CA_2, ...]
        """
        t = self.points[self.trilist]
        return np.hstack(
            (t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 2] - t[:, 0])
        ).reshape(-1, self.n_dims)

    def edge_indices(self) -> NDArray[Any]:
        r"""An unordered index into points that rebuilds the edges of this
        :map:`TriMesh`.

        Note that there will be two edges present in cases where two triangles
        'share' an edge. Consider :meth:`unique_edge_indices` for a single index
        for each physical edge on the :map:`TriMesh`.

        Returns
        -------
        edge_indices : ``(n_tris * 3, 2)`` `ndarray`
            For each triangle (ABC), returns the pair of point indices that
            rebuild AB, BC, CA. All edge indices are concatenated for a total
            of ``n_tris * 3`` edge_indices. The ordering is done so that each
            triangle is returned in order
            e.g. [AB_1, BC_1, CA_1, AB_2, BC_2, CA_2, ...]
        """
        tl = self.trilist
        return np.hstack((tl[:, [0, 1]], tl[:, [1, 2]], tl[:, [2, 0]])).reshape(-1, 2)

    def unique_edge_indices(self) -> NDArray[Any]:
        r"""An unordered index into points that rebuilds the unique edges of
        this :map:`TriMesh`.

        Note that each physical edge will only be counted once in this method
        (i.e. edges shared between neighbouring triangles are only counted once
        not twice). The ordering should be considered random.

        Returns
        -------
        unique_edge_indices : ``(n_unique_edges, 2)`` `ndarray`
            Return a point index that rebuilds all edges present in this
            :map:`TriMesh` only once.
        """
        # Get a sorted list of edge pairs. sort ensures that each edge is
        # ordered from lowest index to highest.
        edge_pairs = np.sort(self.edge_indices())

        # We want to remove duplicates - this is a little hairy: basically we
        # get a view on the array where each pair is considered by numpy to be
        # one item
        edge_pair_view = np.ascontiguousarray(edge_pairs).view(
            np.dtype((np.void, edge_pairs.dtype.itemsize * edge_pairs.shape[1]))
        )
        # Now we can use this view to ask for only unique edges...
        unique_edge_index = np.unique(edge_pair_view, return_index=True)[1]
        # And use that to filter our original list down
        return edge_pairs[unique_edge_index]

    def unique_edge_vectors(self) -> NDArray[Any]:
        r"""An unordered vector of unique edges for the whole :map:`TriMesh`.

        Note that each physical edge will only be counted once in this method
        (i.e. edges shared between neighbouring triangles are only counted once
        not twice). The ordering should be considered random.

        Returns
        -------
        unique_edge_vectors : ``(n_unique_edges, n_dims)`` `ndarray`
            Vectors for each unique edge in this :map:`TriMesh`.
        """
        x = self.points[self.unique_edge_indices()]
        return x[:, 1] - x[:, 0]

    def edge_lengths(self) -> NDArray[Any]:
        r"""The length of each edge in this :map:`TriMesh`.

        Note that there will be two edges present in cases where two triangles
        'share' an edge. Consider :meth:`unique_edge_indices` for a single
        index for each physical edge on the :map:`TriMesh`. The ordering
        matches the case for edges and edge_indices.

        Returns
        -------
        edge_lengths : ``(n_tris * 3, )`` `ndarray`
            Scalar euclidean lengths for each edge in this :map:`TriMesh`.
        """
        return np.linalg.norm(self.edge_vectors(), axis=1)

    def unique_edge_lengths(self) -> NDArray[Any]:
        r"""The length of each edge in this :map:`TriMesh`.

        Note that each physical edge will only be counted once in this method
        (i.e. edges shared between neighbouring triangles are only counted once
        not twice). The ordering should be considered random.

        Returns
        -------
        edge_lengths : ``(n_tris * 3, )`` `ndarray`
            Scalar euclidean lengths for each edge in this :map:`TriMesh`.
        """
        return np.linalg.norm(self.unique_edge_vectors(), axis=1)

    def mean_edge_length(self, unique: bool = True) -> float:
        r"""The mean length of each edge in this :map:`TriMesh`.

        Parameters
        ----------
        unique : `bool`, optional
            If ``True``, each shared edge will only be counted once towards
            the average. If false, shared edges will be counted twice.

        Returns
        -------
        mean_edge_length : ``float``
            The mean length of each edge in this :map:`TriMesh`
        """
        return np.mean(self.unique_edge_lengths() if unique else self.edge_lengths())

    def snap_pointcloud_to_surface(
        self, pointcloud: PointCloud
    ) -> tuple[PointCloud, NDArray[Any]]:
        r"""Constrain points in a :map:`PointCloud` to lie as close as possible to
        this :map:`TriMesh`.

        Each point in the provided `pointcloud` will be projected to the surface
        of this mesh in the minimum possible distance. Only a 3D mesh can do this.

        Parameters
        ----------
        pointcloud : :map:`PointCloud`
            The pointcloud that will be projected onto this mesh.

        Returns
        -------
        snapped_pointcloud, tri_indices : :map:`PointCloud`, ``(n_points, )`` `ndarray`
            A tuple of the snapped :map:`PointCloud` and the indices of the
            triangles involved in the snapping.
        """
        from .closest_point import ClosestPointLocator

        locator = ClosestPointLocator.from_trimesh(self)
        snapped_points, indices = locator(pointcloud.points)
        return PointCloud(snapped_points, copy=False), indices

    def barycentric_coordinates_of_pointcloud(
        self, pointcloud: PointCloud
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""Return the barycentric coordinates of points in a :map:`PointCloud`
        that have been constrained to lie as close as possible to this
        :map:`TriMesh`.

        Each point in the provided `pointcloud` will be projected to the surface
        of this mesh in the minimum possible distance. The barycentric coordinates
        and the triangle index of each point will be returned.

        Parameters
        ----------
        pointcloud : :map:`PointCloud`
            The pointcloud that will be projected onto this mesh.

        Returns
        -------
        bcoords, tri_indices : ``(n_points, 3)`` `ndarray`, ``(n_points, )`` `ndarray`
            A tuple of the barycentric coordinates and the indices of the
            triangles involved for each snapped point.
        """
        from .barycentric import barycentric_points_from_contained_points

        p, i = self.snap_pointcloud_to_surface(pointcloud)
        return barycentric_points_from_contained_points(self, p, i), i

    def barycentric_coordinate_interpolation(
        self,
        per_vertex_interpolant: NDArray[Any],
        bcoords: NDArray[Any],
        tri_indices: NDArray[Any],
    ) -> NDArray[Any]:
        r"""Interpolate some per-vertex value on this mesh using barycentric coordinates.

        Parameters
        ----------
        per_vertex_interpolant : ``(n_points, k)`` `ndarray`
            Any array of per-vertex data. This will be linearly blended over every
            triangle referenced in ``tri_indices`` with the relevant weights
            given in ``bcoords``.
        bcoords : ``(n_samples, 3)`` `ndarray`
            The barycentric coordinates that will be used in the projection
        tri_indices : ``(n_samples, )`` `ndarray`
            The index of the triangle that the above ``bcoords`` correspond to.

        Returns
        -------
        `ndarray` : ``(n_samples, k)``
            The interpolated values of ``per_vertex_interpolant``.
        """
        shape = per_vertex_interpolant.shape
        if not len(shape) == 2 or shape[0] != self.n_points:
            raise ValueError("per_vertex_interpolant must be of shape (n_points, k)")
        t = per_vertex_interpolant[self.trilist[tri_indices]]
        return np.sum(t * bcoords[..., None], axis=1)

    def project_barycentric_coordinates(
        self, bcoords: NDArray[Any], tri_indices: NDArray[Any]
    ) -> PointCloud:
        r"""Projects a set of barycentric coordinates onto this mesh surface,
        returning a :map:`PointCloud`.

        Parameters
        ----------
        bcoords: ``(n_samples, 3)`` `ndarray`
            The barycentric coordinates that will be used in the projection
        tri_indices : ``(n_samples, )`` `ndarray`
            The index of the triangle that the above ``bcoords`` correspond to.

        Returns
        -------
        pointcloud : :map:`PointCloud`
            A :map:`PointCloud` representation of the provided barycentric
            coordinates on this :map:`TriMesh`
        """
        interped_points = self.barycentric_coordinate_interpolation(
            self.points, bcoords, tri_indices
        )
        return PointCloud(interped_points, copy=False)

    def _view_2d(
        self,
        *,
        figure_id: FigureId = None,
        new_figure: bool = False,
        image_view: bool = True,
        render_lines: bool = True,
        line_colour: Colours = "r",
        line_style: LineStyle = "-",
        line_width: float = 1.0,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: float = 5,
        marker_face_colour: Colours = "k",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_numbering: bool = False,
        numbers_horizontal_align: str = "center",
        numbers_vertical_align: str = "bottom",
        numbers_font_name: FontName = "sans-serif",
        numbers_font_size: float = 10,
        numbers_font_style: FontStyle = "normal",
        numbers_font_weight: FontWeight = "normal",
        numbers_font_colour: Colours = "k",
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
        label: str | None = None,
    ) -> Renderer:
        r"""
        Visualization of the TriMesh in 2D.

        Returns
        -------
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        image_view : `bool`, optional
            If ``True`` the TriMesh will be viewed as if it is in the image
            coordinate system.
        render_lines : `bool`, optional
            If ``True``, the edges will be rendered.
        line_colour : See Below, optional
            The colour of the lines.
            Example options::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        line_style : ``{-, --, -., :}``, optional
            The style of the lines.
        line_width : `float`, optional
            The width of the lines.
        render_markers : `bool`, optional
            If ``True``, the markers will be rendered.
        marker_style : See Below, optional
            The style of the markers. Example options ::

                {., ,, o, v, ^, <, >, +, x, D, d, s, p, *, h, H, 1, 2, 3, 4, 8}

        marker_size : `int`, optional
            The size of the markers in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_colour : See Below, optional
            The edge colour of the markers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_width : `float`, optional
            The width of the markers' edge.
        render_numbering : `bool`, optional
            If ``True``, the landmarks will be numbered.
        numbers_horizontal_align : ``{center, right, left}``, optional
            The horizontal alignment of the numbers' texts.
        numbers_vertical_align : ``{center, top, bottom, baseline}``, optional
            The vertical alignment of the numbers' texts.
        numbers_font_name : See Below, optional
            The font of the numbers. Example options ::

                {serif, sans-serif, cursive, fantasy, monospace}

        numbers_font_size : `int`, optional
            The font size of the numbers.
        numbers_font_style : ``{normal, italic, oblique}``, optional
            The font style of the numbers.
        numbers_font_weight : See Below, optional
            The font weight of the numbers.
            Example options ::

                {ultralight, light, normal, regular, book, medium, roman,
                semibold, demibold, demi, bold, heavy, extra bold, black}

        numbers_font_colour : See Below, optional
            The font colour of the numbers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        render_axes : `bool`, optional
            If ``True``, the axes will be rendered.
        axes_font_name : See Below, optional
            The font of the axes.
            Example options ::

                {serif, sans-serif, cursive, fantasy, monospace}

        axes_font_size : `int`, optional
            The font size of the axes.
        axes_font_style : {``normal``, ``italic``, ``oblique``}, optional
            The font style of the axes.
        axes_font_weight : See Below, optional
            The font weight of the axes.
            Example options ::

                {ultralight, light, normal, regular, book, medium, roman,
                semibold, demibold, demi, bold, heavy, extra bold, black}

        axes_x_limits : `float` or (`float`, `float`) or ``None``, optional
            The limits of the x axis. If `float`, then it sets padding on the
            right and left of the TriMesh as a percentage of the TriMesh's
            width. If `tuple` or `list`, then it defines the axis limits. If
            ``None``, then the limits are set automatically.
        axes_y_limits : (`float`, `float`) `tuple` or ``None``, optional
            The limits of the y axis. If `float`, then it sets padding on the
            top and bottom of the TriMesh as a percentage of the TriMesh's
            height. If `tuple` or `list`, then it defines the axis limits. If
            ``None``, then the limits are set automatically.
        axes_x_ticks : `list` or `tuple` or ``None``, optional
            The ticks of the x axis.
        axes_y_ticks : `list` or `tuple` or ``None``, optional
            The ticks of the y axis.
        figure_size : (`float`, `float`) `tuple` or ``None``, optional
            The size of the figure in inches.
        label : `str`, optional
            The name entry in case of a legend.

        Returns
        -------
        viewer : :map:`PointGraphViewer2d`
            The viewer object.
        """
        from menpo.visualize import PointGraphViewer2d

        return PointGraphViewer2d(
            figure_id, new_figure, self.points, trilist_to_adjacency_array(self.trilist)
        ).render(
            image_view=image_view,
            render_lines=render_lines,
            line_colour=line_colour,
            line_style=line_style,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_face_colour=marker_face_colour,
            marker_edge_colour=marker_edge_colour,
            marker_edge_width=marker_edge_width,
            render_numbering=render_numbering,
            numbers_horizontal_align=numbers_horizontal_align,
            numbers_vertical_align=numbers_vertical_align,
            numbers_font_name=numbers_font_name,
            numbers_font_size=numbers_font_size,
            numbers_font_style=numbers_font_style,
            numbers_font_weight=numbers_font_weight,
            numbers_font_colour=numbers_font_colour,
            render_axes=render_axes,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            axes_x_limits=axes_x_limits,
            axes_y_limits=axes_y_limits,
            axes_x_ticks=axes_x_ticks,
            axes_y_ticks=axes_y_ticks,
            figure_size=figure_size,
            label=label,
        )

    def _view_landmarks_2d(
        self,
        *,
        group: str | None = None,
        with_labels: None | str | list[str] = None,
        without_labels: None | str | list[str] = None,
        figure_id: FigureId = None,
        new_figure: bool = False,
        image_view: bool = True,
        render_lines: bool = True,
        line_colour: Colours = "k",
        line_style: LineStyle = "-",
        line_width: float = 2,
        render_markers: bool = True,
        marker_style: MarkerStyle = "s",
        marker_size: float = 7,
        marker_face_colour: Colours = "k",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_lines_lms: bool = True,
        line_colour_lms: Colours | None = None,
        line_style_lms: str = "-",
        line_width_lms: float = 1,
        render_markers_lms: bool = True,
        marker_style_lms: MarkerStyle = "o",
        marker_size_lms: float = 5,
        marker_face_colour_lms: Colours | None = None,
        marker_edge_colour_lms: Colours | None = None,
        marker_edge_width_lms: float = 1.0,
        render_numbering: bool = False,
        numbers_horizontal_align: str = "center",
        numbers_vertical_align: str = "bottom",
        numbers_font_name: FontName = "sans-serif",
        numbers_font_size: float = 10,
        numbers_font_style: FontStyle = "normal",
        numbers_font_weight: FontWeight = "normal",
        numbers_font_colour: Colours = "k",
        render_legend: bool = False,
        legend_title: str = "",
        legend_font_name: FontName = "sans-serif",
        legend_font_style: str = "normal",
        legend_font_size: int = 10,
        legend_font_weight: FontWeight = "normal",
        legend_marker_scale: float | None = None,
        legend_location: int = 2,
        legend_bbox_to_anchor: tuple[float, float] = (1.05, 1.0),
        legend_border_axes_pad: float | None = None,
        legend_n_columns: int = 1,
        legend_horizontal_spacing: float | None = None,
        legend_vertical_spacing: float | None = None,
        legend_border: bool = True,
        legend_border_padding: float | None = None,
        legend_shadow: bool = False,
        legend_rounded_corners: bool = False,
        render_axes: bool = False,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
    ) -> Renderer:
        """
        Visualize the landmarks. This method will appear on the `TriMesh` as
        ``view_landmarks``.

        Parameters
        ----------
        group : `str` or``None`` optional
            The landmark group to be visualized. If ``None`` and there are more
            than one landmark groups, an error is raised.
        with_labels : ``None`` or `str` or `list` of `str`, optional
            If not ``None``, only show the given label(s). Should **not** be
            used with the ``without_labels`` kwarg.
        without_labels : ``None`` or `str` or `list` of `str`, optional
            If not ``None``, show all except the given label(s). Should **not**
            be used with the ``with_labels`` kwarg.
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        image_view : `bool`, optional
            If ``True`` the PointCloud will be viewed as if it is in the image
            coordinate system.
        render_lines : `bool`, optional
            If ``True``, the edges will be rendered.
        line_colour : See Below, optional
            The colour of the lines.
            Example options::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        line_style : ``{-, --, -., :}``, optional
            The style of the lines.
        line_width : `float`, optional
            The width of the lines.
        render_markers : `bool`, optional
            If ``True``, the markers will be rendered.
        marker_style : See Below, optional
            The style of the markers. Example options ::

                {., ,, o, v, ^, <, >, +, x, D, d, s, p, *, h, H, 1, 2, 3, 4, 8}

        marker_size : `int`, optional
            The size of the markers in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_colour : See Below, optional
            The edge colour of the markers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_width : `float`, optional
            The width of the markers' edge.
        render_lines_lms : `bool`, optional
            If ``True``, the edges of the landmarks will be rendered.
        line_colour_lms : See Below, optional
            The colour of the lines of the landmarks.
            Example options::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        line_style_lms : ``{-, --, -., :}``, optional
            The style of the lines of the landmarks.
        line_width_lms : `float`, optional
            The width of the lines of the landmarks.
        render_markers : `bool`, optional
            If ``True``, the markers of the landmarks will be rendered.
        marker_style : See Below, optional
            The style of the markers of the landmarks. Example options ::

                {., ,, o, v, ^, <, >, +, x, D, d, s, p, *, h, H, 1, 2, 3, 4, 8}

        marker_size : `int`, optional
            The size of the markers of the landmarks in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers of the landmarks.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_colour : See Below, optional
            The edge colour of the markers of the landmarks.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_edge_width : `float`, optional
            The width of the markers' edge of the landmarks.
        render_numbering : `bool`, optional
            If ``True``, the landmarks will be numbered.
        numbers_horizontal_align : ``{center, right, left}``, optional
            The horizontal alignment of the numbers' texts.
        numbers_vertical_align : ``{center, top, bottom, baseline}``, optional
            The vertical alignment of the numbers' texts.
        numbers_font_name : See Below, optional
            The font of the numbers. Example options ::

                {serif, sans-serif, cursive, fantasy, monospace}

        numbers_font_size : `int`, optional
            The font size of the numbers.
        numbers_font_style : ``{normal, italic, oblique}``, optional
            The font style of the numbers.
        numbers_font_weight : See Below, optional
            The font weight of the numbers.
            Example options ::

                {ultralight, light, normal, regular, book, medium, roman,
                semibold, demibold, demi, bold, heavy, extra bold, black}

        numbers_font_colour : See Below, optional
            The font colour of the numbers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        render_legend : `bool`, optional
            If ``True``, the legend will be rendered.
        legend_title : `str`, optional
            The title of the legend.
        legend_font_name : See below, optional
            The font of the legend. Example options ::

                {serif, sans-serif, cursive, fantasy, monospace}

        legend_font_style : ``{normal, italic, oblique}``, optional
            The font style of the legend.
        legend_font_size : `int`, optional
            The font size of the legend.
        legend_font_weight : See Below, optional
            The font weight of the legend.
            Example options ::

                {ultralight, light, normal, regular, book, medium, roman,
                semibold, demibold, demi, bold, heavy, extra bold, black}

        legend_marker_scale : `float`, optional
            The relative size of the legend markers with respect to the original
        legend_location : `int`, optional
            The location of the legend. The predefined values are:

            =============== ==
            'best'          0
            'upper right'   1
            'upper left'    2
            'lower left'    3
            'lower right'   4
            'right'         5
            'center left'   6
            'center right'  7
            'lower center'  8
            'upper center'  9
            'center'        10
            =============== ==

        legend_bbox_to_anchor : (`float`, `float`) `tuple`, optional
            The bbox that the legend will be anchored.
        legend_border_axes_pad : `float`, optional
            The pad between the axes and legend border.
        legend_n_columns : `int`, optional
            The number of the legend's columns.
        legend_horizontal_spacing : `float`, optional
            The spacing between the columns.
        legend_vertical_spacing : `float`, optional
            The vertical space between the legend entries.
        legend_border : `bool`, optional
            If ``True``, a frame will be drawn around the legend.
        legend_border_padding : `float`, optional
            The fractional whitespace inside the legend border.
        legend_shadow : `bool`, optional
            If ``True``, a shadow will be drawn behind legend.
        legend_rounded_corners : `bool`, optional
            If ``True``, the frame's corners will be rounded (fancybox).
        render_axes : `bool`, optional
            If ``True``, the axes will be rendered.
        axes_font_name : See Below, optional
            The font of the axes. Example options ::

                {serif, sans-serif, cursive, fantasy, monospace}

        axes_font_size : `int`, optional
            The font size of the axes.
        axes_font_style : ``{normal, italic, oblique}``, optional
            The font style of the axes.
        axes_font_weight : See Below, optional
            The font weight of the axes.
            Example options ::

                {ultralight, light, normal, regular, book, medium, roman,
                semibold,demibold, demi, bold, heavy, extra bold, black}

        axes_x_limits : `float` or (`float`, `float`) or ``None``, optional
            The limits of the x axis. If `float`, then it sets padding on the
            right and left of the PointCloud as a percentage of the PointCloud's
            width. If `tuple` or `list`, then it defines the axis limits. If
            ``None``, then the limits are set automatically.
        axes_y_limits : (`float`, `float`) `tuple` or ``None``, optional
            The limits of the y axis. If `float`, then it sets padding on the
            top and bottom of the PointCloud as a percentage of the PointCloud's
            height. If `tuple` or `list`, then it defines the axis limits. If
            ``None``, then the limits are set automatically.
        axes_x_ticks : `list` or `tuple` or ``None``, optional
            The ticks of the x axis.
        axes_y_ticks : `list` or `tuple` or ``None``, optional
            The ticks of the y axis.
        figure_size : (`float`, `float`) `tuple` or ``None`` optional
            The size of the figure in inches.

        Raises
        ------
        ValueError
            If both ``with_labels`` and ``without_labels`` are passed.
        ValueError
            If the landmark manager doesn't contain the provided group label.
        """
        from menpo.shape.labelled import (
            labelled_view_options,
        )  # to avoid circular import

        if not self.has_landmarks:
            raise ValueError(
                "PointGraph does not have landmarks attached, unable to view landmarks."
            )
        self_view = self.view(
            figure_id=figure_id,
            new_figure=new_figure,
            image_view=image_view,
            figure_size=figure_size,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_face_colour=marker_face_colour,
            marker_edge_colour=marker_edge_colour,
            marker_edge_width=marker_edge_width,
            render_lines=render_lines,
            line_colour=line_colour,
            line_style=line_style,
            line_width=line_width,
        )
        # correct group label in legend
        if group is None:
            group = self.landmarks.group_labels[0]
        landmark_view = self.landmarks[group].view(
            **labelled_view_options(
                self.landmarks[group],
                with_labels=with_labels,
                without_labels=without_labels,
                group=group,
                render_legend=render_legend,
                legend_title=legend_title,
                legend_font_name=legend_font_name,
                legend_font_style=legend_font_style,
                legend_font_size=legend_font_size,
                legend_font_weight=legend_font_weight,
                legend_marker_scale=legend_marker_scale,
                legend_location=legend_location,
                legend_bbox_to_anchor=legend_bbox_to_anchor,
                legend_border_axes_pad=legend_border_axes_pad,
                legend_n_columns=legend_n_columns,
                legend_horizontal_spacing=legend_horizontal_spacing,
                legend_vertical_spacing=legend_vertical_spacing,
                legend_border=legend_border,
                legend_border_padding=legend_border_padding,
                legend_shadow=legend_shadow,
                legend_rounded_corners=legend_rounded_corners,
            ),
            figure_id=self_view.figure_id,
            new_figure=False,
            image_view=image_view,
            render_lines=render_lines_lms,
            line_colour=line_colour_lms,
            line_style=line_style_lms,
            line_width=line_width_lms,
            render_markers=render_markers_lms,
            marker_style=marker_style_lms,
            marker_size=marker_size_lms,
            marker_face_colour=marker_face_colour_lms,
            marker_edge_colour=marker_edge_colour_lms,
            marker_edge_width=marker_edge_width_lms,
            render_numbering=render_numbering,
            numbers_horizontal_align=numbers_horizontal_align,
            numbers_vertical_align=numbers_vertical_align,
            numbers_font_name=numbers_font_name,
            numbers_font_size=numbers_font_size,
            numbers_font_style=numbers_font_style,
            numbers_font_weight=numbers_font_weight,
            numbers_font_colour=numbers_font_colour,
            render_axes=render_axes,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            axes_x_limits=axes_x_limits,
            axes_y_limits=axes_y_limits,
            axes_x_ticks=axes_x_ticks,
            axes_y_ticks=axes_y_ticks,
            figure_size=figure_size,
        )

        return landmark_view

    def _view_3d(
        self,
        *,
        figure_id: FigureId = None,
        new_figure: bool = True,
        mesh_type: str = "wireframe",
        line_width: float = 2,
        colour: Colour = "r",
        marker_style: str = "sphere",
        marker_size: float | None = None,
        marker_resolution: int = 8,
        normals: NDArray[Any] | None = None,
        normals_colour: Colour = "k",
        normals_line_width: float = 2,
        normals_marker_style: str = "2darrow",
        normals_marker_resolution: int = 8,
        normals_marker_size: float | None = None,
        step: int | None = None,
        alpha: float = 1.0,
        render_lines: bool = False,
        line_colour: Colour = "k",
        render_markers: bool = False,
        marker_colour: Colour = "k",
        render_numbering: bool = False,
        numbers_colour: Colour = "k",
        numbers_size: float | None = None,
    ) -> Renderer:
        r"""
        Visualization of the TriMesh in 3D.

        Parameters
        ----------
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        mesh_type : `str`, optional
            The representation type to be used for the mesh.
            Example options ::

                {surface, wireframe, points, mesh, fancymesh}

        line_width : `float`, optional
            The width of the lines, if there are any.
        colour : See Below, optional
            The colour of the markers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        marker_style : `str`, optional
            The style of the markers.
            Example options ::

                {2darrow, 2dcircle, 2dcross, 2ddash, 2ddiamond, 2dhooked_arrow,
                 2dsquare, 2dthick_arrow, 2dthick_cross, 2dtriangle, 2dvertex,
                 arrow, axes, cone, cube, cylinder, point, sphere}

        marker_size : `float` or ``None``, optional
            The size of the markers. This size can be seen as a scale factor
            applied to the size markers, which is by default calculated from
            the inter-marker spacing. If ``None``, then an optimal marker size
            value will be set automatically. It only applies for the
            'fancymesh'.
        marker_resolution : `int`, optional
            The resolution of the markers. For spheres, for instance, this is
            the number of divisions along theta and phi. It only applies for
            the 'fancymesh'.
        normals : ``(n_points, 3)`` `ndarray` or ``None``, optional
            If ``None``, then the normals will not be rendered. If `ndarray`,
            then the provided normals will be rendered as well. Note that a
            normal must be provided for each point in the TriMesh.
        normals_colour : See Below, optional
            The colour of the normals.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        normals_line_width : `float`, optional
            The width of the lines of the normals. It only applies if `normals`
            is not ``None``.
        normals_marker_style : `str`, optional
            The style of the markers of the normals. It only applies if `normals`
            is not ``None``.
            Example options ::

                {2darrow, 2dcircle, 2dcross, 2ddash, 2ddiamond, 2dhooked_arrow,
                 2dsquare, 2dthick_arrow, 2dthick_cross, 2dtriangle, 2dvertex,
                 arrow, axes, cone, cube, cylinder, point, sphere}

        normals_marker_resolution : `int`, optional
            The resolution of the markers of the normals. For spheres, for
            instance, this is the number of divisions along theta and phi. It
            only applies if `normals` is not ``None``.
        normals_marker_size : `float` or ``None``, optional
            The size of the markers. This size can be seen as a scale factor
            applied to the size markers, which is by default calculated from
            the inter-marker spacing. If ``None``, then an optimal marker size
            value will be set automatically. It only applies if `normals` is not
            ``None``.
        step : `int` or ``None``, optional
            If `int`, then one every `step` markers will be rendered.
            If ``None``, then all vertexes will be rendered. It only applies for
            the 'fancymesh' and if `normals` is not ``None``.
        alpha : `float`, optional
            Defines the transparency (opacity) of the object.
        render_lines : `bool`, optional
            If ``True``, the edges of the mesh are drawn over it, as the lines
            of a :map:`PointGraph` (`line_width` applies to them too).
        line_colour : See Below, optional
            The colour of those lines.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        render_markers : `bool`, optional
            If ``True``, the points of the mesh are drawn over it, as the
            markers of a :map:`PointCloud` (`marker_style`, `marker_size`,
            `marker_resolution`, `step` and `alpha` apply to them too).
        marker_colour : See Below, optional
            The colour of the markers of the points.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        render_numbering : `bool`, optional
            If ``True``, the points of the mesh are numbered.
        numbers_colour : See Below, optional
            The colour of the numbers.
            Example options ::

                {r, g, b, c, m, k, w}
                or
                (3, ) ndarray

        numbers_size : `float` or ``None``, optional
            The size of the numbers. This size can be seen as a scale factor
            applied to the numbers, which is by default calculated from
            the inter-marker spacing. If ``None``, then an optimal numbers size
            value will be set automatically.

        Returns
        -------
        renderer : `menpo3d.visualize.TriMeshViewer3D`
            The Menpo3D rendering object.
        """
        try:
            from menpo3d.visualize import TriMeshViewer3d

            renderer = TriMeshViewer3d(figure_id, new_figure, self.points, self.trilist)
            renderer.render(
                mesh_type=mesh_type,
                line_width=line_width,
                colour=colour,
                marker_style=marker_style,
                marker_size=marker_size,
                marker_resolution=marker_resolution,
                normals=normals,
                normals_colour=normals_colour,
                normals_line_width=normals_line_width,
                normals_marker_style=normals_marker_style,
                normals_marker_resolution=normals_marker_resolution,
                normals_marker_size=normals_marker_size,
                step=step,
                alpha=alpha,
            )
        except ImportError as e:
            from menpo.visualize import Menpo3dMissingError

            raise Menpo3dMissingError(e)
        self._view_graph_over_3d(
            renderer,
            render_lines=render_lines,
            line_colour=line_colour,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_colour=marker_colour,
            marker_resolution=marker_resolution,
            step=step,
            alpha=alpha,
            render_numbering=render_numbering,
            numbers_colour=numbers_colour,
            numbers_size=numbers_size,
        )
        return renderer

    def _view_graph_over_3d(
        self,
        mesh_view: Renderer,
        *,
        render_lines: bool,
        line_colour: Colour,
        line_width: float,
        render_markers: bool,
        marker_style: str,
        marker_size: float | None,
        marker_colour: Colour,
        marker_resolution: int,
        step: int | None,
        alpha: float,
        render_numbering: bool,
        numbers_colour: Colour,
        numbers_size: float | None,
    ) -> None:
        # the edges, points and numbers of the mesh drawn over its 3D view, as a PointGraph draws them
        if not (render_lines or render_markers or render_numbering):
            return
        from menpo3d.visualize import PointGraphViewer3d

        edges = (
            trilist_to_adjacency_array(self.trilist) if render_lines else np.empty(0)
        )
        PointGraphViewer3d(mesh_view.figure_id, False, self.points, edges).render(
            render_lines=render_lines,
            line_colour=line_colour,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_colour=marker_colour,
            marker_resolution=marker_resolution,
            step=step,
            alpha=alpha,
            render_numbering=render_numbering,
            numbers_colour=numbers_colour,
            numbers_size=numbers_size,
        )
