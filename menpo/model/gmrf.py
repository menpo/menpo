from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from scipy.sparse import bsr_matrix

from menpo.base import describe, name_of_callable
from menpo.math import as_matrix
from menpo.shape import UndirectedGraph
from menpo.visualize import bytes_str, print_dynamic, print_progress

from .base import InstanceConversions, InstanceT
from .vectorizable import VectorizableBackedModel, VectorizableT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import DTypeLike, NDArray

    from menpo.base import LazyList
    from menpo.model.pca import PCAModel, PCAVectorModel
    from menpo.shape.graph import DirectedGraph, Tree


def _covariance_matrix_inverse(
    cov_mat: NDArray[Any], n_components: float | None
) -> NDArray[Any]:
    # The (pseudo-)inverse of a sample covariance over its numerical range,
    # truncated to its n_components largest eigenvalues if given. With fewer
    # samples than features the covariance is singular, and inverting it
    # outright gives a meaningless, indefinite matrix of huge values; over its
    # range the inverse is positive semi-definite and equals the inverse of a
    # full rank covariance to rounding.
    eigenvalues, eigenvectors = _covariance_eigenpairs(cov_mat, n_components)
    return (eigenvectors / eigenvalues).dot(eigenvectors.T)


def _covariance_eigenpairs(
    cov_mat: NDArray[Any], n_components: float | None
) -> tuple[NDArray[Any], NDArray[Any]]:
    # The eigenpairs of a sample covariance that _covariance_matrix_inverse
    # inverts: those of its numerical range, at most n_components of them,
    # largest first
    eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    tolerance = eigenvalues[0] * cov_mat.shape[0] * np.finfo(cov_mat.dtype).eps
    rank = int(np.sum(eigenvalues > tolerance))
    if n_components is not None:
        rank = min(rank, int(n_components))
    return eigenvalues[:rank], eigenvectors[:, :rank]


def _is_inverted_exactly(cov_mat: NDArray[Any], n_components: float | None) -> bool:
    # whether _covariance_matrix_inverse gives the true inverse (full rank,
    # not truncated)
    return _covariance_eigenpairs(cov_mat, n_components)[0].size == cov_mat.shape[0]


def _tree_degrees(graph: UndirectedGraph | DirectedGraph | Tree) -> NDArray[Any] | None:
    # The degree of each vertex if the graph, its edges taken as undirected, is a
    # tree (connected and acyclic: n_vertices - 1 edges that connect every
    # vertex), otherwise None
    n_vertices = graph.n_vertices
    if n_vertices < 2 or graph.n_edges != n_vertices - 1:
        return None
    # union-find: with n_vertices - 1 edges the graph is a tree if and only if
    # no edge joins two vertices that are already connected
    parent = list(range(n_vertices))

    def root(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for v1, v2 in graph.edges:
        r1, r2 = root(int(v1)), root(int(v2))
        if r1 == r2:
            return None
        parent[r1] = r2
    return np.bincount(np.asarray(graph.edges).ravel(), minlength=n_vertices)


def _store_vertex_covariances(
    store: dict[int, NDArray[Any]], covmat: NDArray[Any], v1: int, v2: int, n: int
) -> None:
    # The covariances of an edge's two vertices (n features each), the diagonal blocks of the edge's covariance,
    # for _tree_separator_precisions: copies, as views would keep every edge's covariance alive until the precision
    # is built, and once per vertex (every edge of a vertex has the same block)
    if v1 not in store:
        store[v1] = covmat[:n, :n].copy()
    if v2 not in store:
        store[v2] = covmat[n:, n:].copy()


def _tree_separator_precisions(
    graph: UndirectedGraph | DirectedGraph | Tree,
    vertex_covariances: dict[int, NDArray[Any]],
    n_components: float | None,
    edges_inverted_exactly: bool,
) -> list[tuple[int, NDArray[Any]]]:
    # For a tree the maximum likelihood precision of a GMRF (in concatenation
    # mode; with the covariances normalised by N, bias=1, and by N - 1 by
    # default, which scales it by (N - 1) / N) is
    #     Q = sum_edges inv(S_e) - sum_vertices (deg(v) - 1) inv(S_v)
    # (each block in its place), with S_e and S_v the covariances of the edges
    # and vertices: its covariance has the empirical covariances on every
    # edge and vertex. These are the vertex blocks (deg(v) - 1) inv(S_v) to
    # subtract from the sum over the edges; none if the graph is not a tree.
    # The formula needs the edge covariances inverted exactly: if one is
    # singular (fewer samples than features) or truncated to n_components,
    # the difference can be indefinite, so the sum over the edges (positive
    # semi-definite) is kept, as for a graph with cycles.
    degrees = _tree_degrees(graph)
    if degrees is None or not edges_inverted_exactly:
        return []
    return [
        (
            v,
            (degrees[v] - 1)
            * _covariance_matrix_inverse(vertex_covariances[v], n_components),
        )
        for v in range(graph.n_vertices)
        if degrees[v] != 1
    ]


@overload
def _create_sparse_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[True],
    verbose: bool = False,
) -> tuple[bsr_matrix[Any], NDArray[Any]]: ...


@overload
def _create_sparse_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[False] = False,
    verbose: bool = False,
) -> bsr_matrix[Any]: ...


def _create_sparse_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    return_covariances: bool = False,
    verbose: bool = False,
) -> Any:
    # check mode argument
    if mode not in ["concatenation", "subtraction"]:
        raise ValueError(
            "mode must be either ''concatenation'' "
            "or ''subtraction''; {} is given.".format(mode)
        )

    # Initialize arrays
    all_blocks = np.zeros(
        (graph.n_edges * 4, n_features_per_vertex, n_features_per_vertex), dtype=dtype
    )
    if return_covariances:
        if mode == "concatenation":
            cov_shape = (
                graph.n_edges,
                2 * n_features_per_vertex,
                2 * n_features_per_vertex,
            )
        else:
            cov_shape = (graph.n_edges, n_features_per_vertex, n_features_per_vertex)
        all_covariances = np.zeros(cov_shape, dtype=dtype)
    columns = np.zeros(graph.n_edges * 4)
    rows = np.zeros(graph.n_edges * 4)

    # Print information if asked
    if verbose:
        edges: Iterable[int] = print_progress(
            range(graph.n_edges),
            n_items=graph.n_edges,
            prefix="Precision per edge",
            end_with_newline=False,
        )
    else:
        edges = range(graph.n_edges)

    vertex_covariances: dict[int, NDArray[Any]] = {}
    # the vertices' covariances are needed only for a tree (see _tree_separator_precisions)
    is_tree = mode == "concatenation" and _tree_degrees(graph) is not None
    edges_inverted_exactly = True
    # Compute covariance matrix for each edge, invert it and store it
    count = -1
    for e in edges:
        # edge vertices
        v1 = graph.edges[e, 0]
        v2 = graph.edges[e, 1]

        # find indices in data matrix
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        v2_from = v2 * n_features_per_vertex
        v2_to = (v2 + 1) * n_features_per_vertex

        # data concatenation
        if mode == "concatenation":
            edge_data = X[:, list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
        else:
            edge_data = X[:, v1_from:v1_to] - X[:, v2_from:v2_to]

        # compute covariance matrix
        covmat = np.cov(edge_data, rowvar=False, bias=bool(bias))
        if return_covariances:
            all_covariances[e] = covmat
        if is_tree:
            _store_vertex_covariances(
                vertex_covariances, covmat, v1, v2, n_features_per_vertex
            )

        # invert it
        if mode == "concatenation":
            edges_inverted_exactly &= _is_inverted_exactly(covmat, n_components)
        covmat = _covariance_matrix_inverse(covmat, n_components)

        # store it
        if mode == "concatenation":
            # v1, v1
            count += 1
            all_blocks[count] = covmat[:n_features_per_vertex, :n_features_per_vertex]
            rows[count] = v1
            columns[count] = v1
            # v2, v2
            count += 1
            all_blocks[count] = covmat[n_features_per_vertex::, n_features_per_vertex::]
            rows[count] = v2
            columns[count] = v2
            # v1, v2
            count += 1
            all_blocks[count] = covmat[:n_features_per_vertex, n_features_per_vertex::]
            rows[count] = v1
            columns[count] = v2
            # v2, v1
            count += 1
            all_blocks[count] = covmat[n_features_per_vertex::, :n_features_per_vertex]
            rows[count] = v2
            columns[count] = v1
        else:
            # v1, v1
            count += 1
            all_blocks[count] = covmat
            rows[count] = v1
            columns[count] = v1
            # v2, v2
            count += 1
            all_blocks[count] = covmat
            rows[count] = v2
            columns[count] = v2
            # v1, v2
            count += 1
            all_blocks[count] = -covmat
            rows[count] = v1
            columns[count] = v2
            # v2, v1
            count += 1
            all_blocks[count] = -covmat
            rows[count] = v2
            columns[count] = v1

    # for a tree, subtract the separators' precisions (see
    # _tree_separator_precisions)
    if mode == "concatenation":
        separators = _tree_separator_precisions(
            graph, vertex_covariances, n_components, edges_inverted_exactly
        )
        if separators:
            vertices = np.array([v for v, _ in separators])
            all_blocks = np.concatenate(
                (all_blocks, -np.array([b for _, b in separators], dtype=dtype))
            )
            rows = np.concatenate((rows, vertices))
            columns = np.concatenate((columns, vertices))

    # sort rows, columns and all_blocks
    rows_arg_sort = rows.argsort()
    columns = columns[rows_arg_sort]
    all_blocks = all_blocks[rows_arg_sort]
    rows = rows[rows_arg_sort]

    # create indptr
    n_rows = graph.n_vertices
    indptr = np.zeros(n_rows + 1)
    for i in range(n_rows):
        (inds,) = np.where(rows == i)
        if inds.size == 0:
            indptr[i + 1] = indptr[i]
        else:
            indptr[i] = inds[0]
            indptr[i + 1] = inds[-1] + 1

    # create block sparse matrix
    if return_covariances:
        return (
            bsr_matrix(
                (all_blocks, columns, indptr),
                shape=(n_features, n_features),
                dtype=dtype,
            ),
            all_covariances,
        )
    else:
        return bsr_matrix(
            (all_blocks, columns, indptr), shape=(n_features, n_features), dtype=dtype
        )


@overload
def _create_dense_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[True],
    verbose: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]: ...


@overload
def _create_dense_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[False] = False,
    verbose: bool = False,
) -> NDArray[Any]: ...


def _create_dense_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    return_covariances: bool = False,
    verbose: bool = False,
) -> Any:
    # check mode argument
    if mode not in ["concatenation", "subtraction"]:
        raise ValueError(
            "mode must be either ''concatenation'' "
            "or ''subtraction''; {} is given.".format(mode)
        )

    # Initialize precision
    precision = np.zeros((n_features, n_features), dtype=dtype)
    if return_covariances:
        if mode == "concatenation":
            cov_shape = (
                graph.n_edges,
                2 * n_features_per_vertex,
                2 * n_features_per_vertex,
            )
        else:
            cov_shape = (graph.n_edges, n_features_per_vertex, n_features_per_vertex)
        all_covariances = np.zeros(cov_shape, dtype=dtype)

    # Print information if asked
    if verbose:
        print_dynamic(
            "Allocated precision matrix of size {}".format(bytes_str(precision.nbytes))
        )
        edges: Iterable[int] = print_progress(
            range(graph.n_edges),
            n_items=graph.n_edges,
            prefix="Precision per edge",
            end_with_newline=False,
        )
    else:
        edges = range(graph.n_edges)

    vertex_covariances: dict[int, NDArray[Any]] = {}
    # the vertices' covariances are needed only for a tree (see _tree_separator_precisions)
    is_tree = mode == "concatenation" and _tree_degrees(graph) is not None
    edges_inverted_exactly = True
    # Compute covariance matrix for each edge, invert it and store it
    for e in edges:
        # edge vertices
        v1 = graph.edges[e, 0]
        v2 = graph.edges[e, 1]

        # find indices in data matrix
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        v2_from = v2 * n_features_per_vertex
        v2_to = (v2 + 1) * n_features_per_vertex

        # data concatenation
        if mode == "concatenation":
            edge_data = X[:, list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
        else:
            edge_data = X[:, v1_from:v1_to] - X[:, v2_from:v2_to]

        # compute covariance matrix
        covmat = np.cov(edge_data, rowvar=False, bias=bool(bias))
        if return_covariances:
            all_covariances[e] = covmat
        if is_tree:
            _store_vertex_covariances(
                vertex_covariances, covmat, v1, v2, n_features_per_vertex
            )

        # invert it
        if mode == "concatenation":
            edges_inverted_exactly &= _is_inverted_exactly(covmat, n_components)
        covmat = _covariance_matrix_inverse(covmat, n_components)

        # store it
        if mode == "concatenation":
            # v1, v1
            precision[v1_from:v1_to, v1_from:v1_to] += covmat[
                :n_features_per_vertex, :n_features_per_vertex
            ]
            # v2, v2
            precision[v2_from:v2_to, v2_from:v2_to] += covmat[
                n_features_per_vertex::, n_features_per_vertex::
            ]
            # v1, v2
            precision[v1_from:v1_to, v2_from:v2_to] = covmat[
                :n_features_per_vertex, n_features_per_vertex::
            ]
            # v2, v1
            precision[v2_from:v2_to, v1_from:v1_to] = covmat[
                n_features_per_vertex::, :n_features_per_vertex
            ]
        elif mode == "subtraction":
            # v1, v2
            precision[v1_from:v1_to, v2_from:v2_to] = -covmat
            # v2, v1
            precision[v2_from:v2_to, v1_from:v1_to] = -covmat
            # v1, v1
            precision[v1_from:v1_to, v1_from:v1_to] += covmat
            # v2, v2
            precision[v2_from:v2_to, v2_from:v2_to] += covmat

    # for a tree, subtract the separators' precisions (see
    # _tree_separator_precisions)
    if mode == "concatenation":
        for v, block in _tree_separator_precisions(
            graph, vertex_covariances, n_components, edges_inverted_exactly
        ):
            i_from = v * n_features_per_vertex
            i_to = (v + 1) * n_features_per_vertex
            precision[i_from:i_to, i_from:i_to] -= block

    # return covariances
    if return_covariances:
        return precision, all_covariances
    else:
        return precision


@overload
def _create_sparse_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[True],
    verbose: bool = False,
) -> tuple[bsr_matrix[Any], NDArray[Any]]: ...


@overload
def _create_sparse_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[False] = False,
    verbose: bool = False,
) -> bsr_matrix[Any]: ...


def _create_sparse_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    return_covariances: bool = False,
    verbose: bool = False,
) -> Any:
    # initialize covariances matrix
    all_blocks = np.zeros(
        (graph.n_vertices, n_features_per_vertex, n_features_per_vertex), dtype=dtype
    )
    if return_covariances:
        all_covariances = np.zeros(
            (graph.n_vertices, n_features_per_vertex, n_features_per_vertex),
            dtype=dtype,
        )
    columns = np.zeros(graph.n_vertices)
    rows = np.zeros(graph.n_vertices)

    # Print information if asked
    if verbose:
        vertices: Iterable[int] = print_progress(
            range(graph.n_vertices),
            n_items=graph.n_vertices,
            prefix="Precision per vertex",
            end_with_newline=False,
        )
    else:
        vertices = range(graph.n_vertices)

    # Compute covariance matrix for each patch
    for v in vertices:
        # find indices in target precision matrix
        i_from = v * n_features_per_vertex
        i_to = (v + 1) * n_features_per_vertex

        # compute covariance
        covmat = np.cov(X[:, i_from:i_to], rowvar=False, bias=bool(bias))
        if return_covariances:
            all_covariances[v] = covmat

        # invert it
        all_blocks[v] = _covariance_matrix_inverse(covmat, n_components)

        # store the inverse covariance and its locations
        rows[v] = v
        columns[v] = v

    # sort rows, columns and all_blocks
    rows_arg_sort = rows.argsort()
    columns = columns[rows_arg_sort]
    all_blocks = all_blocks[rows_arg_sort]
    rows = rows[rows_arg_sort]

    # create indptr
    n_rows = graph.n_vertices
    indptr = np.zeros(n_rows + 1)
    for i in range(n_rows):
        (inds,) = np.where(rows == i)
        if inds.size == 0:
            indptr[i + 1] = indptr[i]
        else:
            indptr[i] = inds[0]
            indptr[i + 1] = inds[-1] + 1

    # create block sparse matrix
    if return_covariances:
        return (
            bsr_matrix(
                (all_blocks, columns, indptr),
                shape=(n_features, n_features),
                dtype=dtype,
            ),
            all_covariances,
        )
    else:
        return bsr_matrix(
            (all_blocks, columns, indptr), shape=(n_features, n_features), dtype=dtype
        )


@overload
def _create_dense_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[True],
    verbose: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]: ...


@overload
def _create_dense_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    *,
    return_covariances: Literal[False] = False,
    verbose: bool = False,
) -> NDArray[Any]: ...


def _create_dense_diagonal_precision(
    X: NDArray[Any],
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | None = None,
    bias: float = 0,
    return_covariances: bool = False,
    verbose: bool = False,
) -> Any:
    # Initialize precision
    precision = np.zeros((n_features, n_features), dtype=dtype)
    if return_covariances:
        all_covariances = np.zeros(
            (graph.n_vertices, n_features_per_vertex, n_features_per_vertex),
            dtype=dtype,
        )
    if verbose:
        print_dynamic(
            "Allocated precision matrix of size {}".format(bytes_str(precision.nbytes))
        )

    # Print information if asked
    if verbose:
        vertices: Iterable[int] = print_progress(
            range(graph.n_vertices),
            n_items=graph.n_vertices,
            prefix="Precision per vertex",
            end_with_newline=False,
        )
    else:
        vertices = range(graph.n_vertices)

    # Compute covariance matrix for each patch
    for v in vertices:
        # find indices in target precision matrix
        i_from = v * n_features_per_vertex
        i_to = (v + 1) * n_features_per_vertex

        # compute covariance
        covmat = np.cov(X[:, i_from:i_to], rowvar=False, bias=bool(bias))
        if return_covariances:
            all_covariances[v] = covmat

        # invert it
        covmat = _covariance_matrix_inverse(covmat, n_components)

        # insert to precision matrix
        precision[i_from:i_to, i_from:i_to] = covmat

    # return covariances
    if return_covariances:
        return precision, all_covariances
    else:
        return precision


def _increment_sparse_precision(
    X: NDArray[Any],
    mean_vector: NDArray[Any],
    covariances: NDArray[Any],
    n: int,
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | float | None = None,
    bias: bool | int = 0,
    verbose: bool = False,
) -> tuple[Any, ...]:
    # check mode argument
    if mode not in ["concatenation", "subtraction"]:
        raise ValueError(
            "mode must be either ''concatenation'' "
            "or ''subtraction''; {} is given.".format(mode)
        )

    # Initialize arrays
    all_blocks = np.zeros(
        (graph.n_edges * 4, n_features_per_vertex, n_features_per_vertex), dtype=dtype
    )
    columns = np.zeros(graph.n_edges * 4)
    rows = np.zeros(graph.n_edges * 4)

    # Print information if asked
    if verbose:
        edges: Iterable[int] = print_progress(
            range(graph.n_edges),
            n_items=graph.n_edges,
            prefix="Precision per edge",
            end_with_newline=False,
        )
    else:
        edges = range(graph.n_edges)

    vertex_covariances: dict[int, NDArray[Any]] = {}
    # the vertices' covariances are needed only for a tree (see _tree_separator_precisions)
    is_tree = mode == "concatenation" and _tree_degrees(graph) is not None
    edges_inverted_exactly = True
    # Compute covariance matrix for each edge, invert it and store it
    count = -1
    for e in edges:
        # edge vertices
        v1 = graph.edges[e, 0]
        v2 = graph.edges[e, 1]

        # find indices in data matrix
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        v2_from = v2 * n_features_per_vertex
        v2_to = (v2 + 1) * n_features_per_vertex

        # data concatenation
        if mode == "concatenation":
            edge_data = X[:, list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
            m = mean_vector[list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
        else:
            edge_data = X[:, v1_from:v1_to] - X[:, v2_from:v2_to]
            m = mean_vector[v1_from:v1_to] - mean_vector[v2_from:v2_to]

        # increment
        _, covariances[e] = _increment_multivariate_gaussian_cov(
            edge_data, m, covariances[e], n, bias=bias
        )
        if is_tree:
            _store_vertex_covariances(
                vertex_covariances, covariances[e], v1, v2, n_features_per_vertex
            )

        # invert it
        if mode == "concatenation":
            edges_inverted_exactly &= _is_inverted_exactly(covariances[e], n_components)
        covmat = _covariance_matrix_inverse(covariances[e], n_components)

        # store it
        if mode == "concatenation":
            # v1, v1
            count += 1
            all_blocks[count] = covmat[:n_features_per_vertex, :n_features_per_vertex]
            rows[count] = v1
            columns[count] = v1
            # v2, v2
            count += 1
            all_blocks[count] = covmat[n_features_per_vertex::, n_features_per_vertex::]
            rows[count] = v2
            columns[count] = v2
            # v1, v2
            count += 1
            all_blocks[count] = covmat[:n_features_per_vertex, n_features_per_vertex::]
            rows[count] = v1
            columns[count] = v2
            # v2, v1
            count += 1
            all_blocks[count] = covmat[n_features_per_vertex::, :n_features_per_vertex]
            rows[count] = v2
            columns[count] = v1
        else:
            # v1, v1
            count += 1
            all_blocks[count] = covmat
            rows[count] = v1
            columns[count] = v1
            # v2, v2
            count += 1
            all_blocks[count] = covmat
            rows[count] = v2
            columns[count] = v2
            # v1, v2
            count += 1
            all_blocks[count] = -covmat
            rows[count] = v1
            columns[count] = v2
            # v2, v1
            count += 1
            all_blocks[count] = -covmat
            rows[count] = v2
            columns[count] = v1

    # for a tree, subtract the separators' precisions (see
    # _tree_separator_precisions)
    if mode == "concatenation":
        separators = _tree_separator_precisions(
            graph, vertex_covariances, n_components, edges_inverted_exactly
        )
        if separators:
            vertices = np.array([v for v, _ in separators])
            all_blocks = np.concatenate(
                (all_blocks, -np.array([b for _, b in separators], dtype=dtype))
            )
            rows = np.concatenate((rows, vertices))
            columns = np.concatenate((columns, vertices))

    # sort rows, columns and all_blocks
    rows_arg_sort = rows.argsort()
    columns = columns[rows_arg_sort]
    all_blocks = all_blocks[rows_arg_sort]
    rows = rows[rows_arg_sort]

    # create indptr
    n_rows = graph.n_vertices
    indptr = np.zeros(n_rows + 1)
    for i in range(n_rows):
        (inds,) = np.where(rows == i)
        if inds.size == 0:
            indptr[i + 1] = indptr[i]
        else:
            indptr[i] = inds[0]
            indptr[i + 1] = inds[-1] + 1

    # create block sparse matrix
    return (
        bsr_matrix(
            (all_blocks, columns, indptr), shape=(n_features, n_features), dtype=dtype
        ),
        covariances,
    )


def _increment_dense_precision(
    X: NDArray[Any],
    mean_vector: NDArray[Any],
    covariances: NDArray[Any],
    n: int,
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    mode: str = "concatenation",
    dtype: DTypeLike = np.float32,
    n_components: int | float | None = None,
    bias: bool | int = 0,
    verbose: bool = False,
) -> tuple[Any, ...]:
    # check mode argument
    if mode not in ["concatenation", "subtraction"]:
        raise ValueError(
            "mode must be either ''concatenation'' "
            "or ''subtraction''; {} is given.".format(mode)
        )

    # Initialize precision
    precision = np.zeros((n_features, n_features), dtype=dtype)

    # Print information if asked
    if verbose:
        print_dynamic(
            "Allocated precision matrix of size {}".format(bytes_str(precision.nbytes))
        )
        edges: Iterable[int] = print_progress(
            range(graph.n_edges),
            n_items=graph.n_edges,
            prefix="Precision per edge",
            end_with_newline=False,
        )
    else:
        edges = range(graph.n_edges)

    vertex_covariances: dict[int, NDArray[Any]] = {}
    # the vertices' covariances are needed only for a tree (see _tree_separator_precisions)
    is_tree = mode == "concatenation" and _tree_degrees(graph) is not None
    edges_inverted_exactly = True
    # Compute covariance matrix for each edge, invert it and store it
    for e in edges:
        # edge vertices
        v1 = graph.edges[e, 0]
        v2 = graph.edges[e, 1]

        # find indices in data matrix
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        v2_from = v2 * n_features_per_vertex
        v2_to = (v2 + 1) * n_features_per_vertex

        # data concatenation
        if mode == "concatenation":
            edge_data = X[:, list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
            m = mean_vector[list(range(v1_from, v1_to)) + list(range(v2_from, v2_to))]
        else:
            edge_data = X[:, v1_from:v1_to] - X[:, v2_from:v2_to]
            m = mean_vector[v1_from:v1_to] - mean_vector[v2_from:v2_to]

        # increment
        _, covariances[e] = _increment_multivariate_gaussian_cov(
            edge_data, m, covariances[e], n, bias=bias
        )
        if is_tree:
            _store_vertex_covariances(
                vertex_covariances, covariances[e], v1, v2, n_features_per_vertex
            )

        # invert it
        if mode == "concatenation":
            edges_inverted_exactly &= _is_inverted_exactly(covariances[e], n_components)
        covmat = _covariance_matrix_inverse(covariances[e], n_components)

        # store it
        if mode == "concatenation":
            # v1, v1
            precision[v1_from:v1_to, v1_from:v1_to] += covmat[
                :n_features_per_vertex, :n_features_per_vertex
            ]
            # v2, v2
            precision[v2_from:v2_to, v2_from:v2_to] += covmat[
                n_features_per_vertex::, n_features_per_vertex::
            ]
            # v1, v2
            precision[v1_from:v1_to, v2_from:v2_to] = covmat[
                :n_features_per_vertex, n_features_per_vertex::
            ]
            # v2, v1
            precision[v2_from:v2_to, v1_from:v1_to] = covmat[
                n_features_per_vertex::, :n_features_per_vertex
            ]
        elif mode == "subtraction":
            # v1, v2
            precision[v1_from:v1_to, v2_from:v2_to] = -covmat
            # v2, v1
            precision[v2_from:v2_to, v1_from:v1_to] = -covmat
            # v1, v1
            precision[v1_from:v1_to, v1_from:v1_to] += covmat
            # v2, v2
            precision[v2_from:v2_to, v2_from:v2_to] += covmat

    # for a tree, subtract the separators' precisions (see
    # _tree_separator_precisions)
    if mode == "concatenation":
        for v, block in _tree_separator_precisions(
            graph, vertex_covariances, n_components, edges_inverted_exactly
        ):
            i_from = v * n_features_per_vertex
            i_to = (v + 1) * n_features_per_vertex
            precision[i_from:i_to, i_from:i_to] -= block

    # return covariances
    return precision, covariances


def _increment_sparse_diagonal_precision(
    X: NDArray[Any],
    mean_vector: NDArray[Any],
    covariances: NDArray[Any],
    n: int,
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | float | None = None,
    bias: bool | int = 0,
    verbose: bool = False,
) -> tuple[Any, ...]:
    # initialize covariances matrix
    all_blocks = np.zeros(
        (graph.n_vertices, n_features_per_vertex, n_features_per_vertex), dtype=dtype
    )
    columns = np.zeros(graph.n_vertices)
    rows = np.zeros(graph.n_vertices)

    # Print information if asked
    if verbose:
        vertices: Iterable[int] = print_progress(
            range(graph.n_vertices),
            n_items=graph.n_vertices,
            prefix="Precision per vertex",
            end_with_newline=False,
        )
    else:
        vertices = range(graph.n_vertices)

    # Compute covariance matrix for each patch
    for v in vertices:
        # find indices in target precision matrix
        i_from = v * n_features_per_vertex
        i_to = (v + 1) * n_features_per_vertex

        # get data
        edge_data = X[:, i_from:i_to]
        m = mean_vector[i_from:i_to]

        # increment
        _, covariances[v] = _increment_multivariate_gaussian_cov(
            edge_data, m, covariances[v], n, bias=bias
        )

        # invert it
        all_blocks[v] = _covariance_matrix_inverse(covariances[v], n_components)

        # store the inverse covariance and its locations
        rows[v] = v
        columns[v] = v

    # sort rows, columns and all_blocks
    rows_arg_sort = rows.argsort()
    columns = columns[rows_arg_sort]
    all_blocks = all_blocks[rows_arg_sort]
    rows = rows[rows_arg_sort]

    # create indptr
    n_rows = graph.n_vertices
    indptr = np.zeros(n_rows + 1)
    for i in range(n_rows):
        (inds,) = np.where(rows == i)
        if inds.size == 0:
            indptr[i + 1] = indptr[i]
        else:
            indptr[i] = inds[0]
            indptr[i + 1] = inds[-1] + 1

    # create block sparse matrix
    return (
        bsr_matrix(
            (all_blocks, columns, indptr), shape=(n_features, n_features), dtype=dtype
        ),
        covariances,
    )


def _increment_dense_diagonal_precision(
    X: NDArray[Any],
    mean_vector: NDArray[Any],
    covariances: NDArray[Any],
    n: int,
    graph: UndirectedGraph | DirectedGraph | Tree,
    n_features: int,
    n_features_per_vertex: int,
    dtype: DTypeLike = np.float32,
    n_components: int | float | None = None,
    bias: bool | int = 0,
    verbose: bool = False,
) -> tuple[Any, ...]:
    # Initialize precision
    precision = np.zeros((n_features, n_features), dtype=dtype)

    # Print information if asked
    if verbose:
        print_dynamic(
            "Allocated precision matrix of size {}".format(bytes_str(precision.nbytes))
        )
        vertices: Iterable[int] = print_progress(
            range(graph.n_vertices),
            n_items=graph.n_vertices,
            prefix="Precision per vertex",
            end_with_newline=False,
        )
    else:
        vertices = range(graph.n_vertices)

    # Compute covariance matrix for each patch
    for v in vertices:
        # find indices in target precision matrix
        i_from = v * n_features_per_vertex
        i_to = (v + 1) * n_features_per_vertex

        # get data
        edge_data = X[:, i_from:i_to]
        m = mean_vector[i_from:i_to]

        # increment
        _, covariances[v] = _increment_multivariate_gaussian_cov(
            edge_data, m, covariances[v], n, bias=bias
        )

        # invert it
        precision[i_from:i_to, i_from:i_to] = _covariance_matrix_inverse(
            covariances[v], n_components
        )

    # return covariances
    return precision, covariances


def _precision_function(
    graph: UndirectedGraph | DirectedGraph | Tree,
    sparse: bool,
    mode: str,
    increment: bool,
) -> Callable[..., Any]:
    """The function that creates (or increments) the precision matrix of a GMRF: block diagonal when the graph has no
    edges, sparse or dense as asked."""
    if graph.n_edges == 0:
        if increment:
            return (
                _increment_sparse_diagonal_precision
                if sparse
                else _increment_dense_diagonal_precision
            )
        return (
            _create_sparse_diagonal_precision
            if sparse
            else _create_dense_diagonal_precision
        )
    if increment:
        if sparse:
            return partial(_increment_sparse_precision, mode=mode)
        return partial(_increment_dense_precision, mode=mode)
    if sparse:
        return partial(_create_sparse_precision, mode=mode)
    return partial(_create_dense_precision, mode=mode)


def _increment_multivariate_gaussian_mean(
    X: NDArray[Any], m: NDArray[Any], n: float
) -> NDArray[Any]:
    # Get new number of samples
    new_n = X.shape[0]

    # Update mean vector
    # m_{new} = (n m + \sum_{i=1}^{n_{new}} x_i) / (n + n_{new})
    # where: m       -> old mean vector
    #        n_{new} -> new number of samples
    #        n       -> old number of samples
    #        x_i     -> new data vectors
    return (n * m + np.sum(X, axis=0)) / (n + new_n)


def _increment_multivariate_gaussian_cov(
    X: NDArray[Any], m: NDArray[Any], S: NDArray[Any], n: float, bias: float = 0
) -> tuple[Any, ...]:
    # Get new number of samples
    new_n = X.shape[0]

    # Update mean vector
    # m_{new} = (n m + \sum_{i=1}^{n_{new}} x_i) / (n + n_{new})
    # where: m_{new} -> new mean vector
    #        m       -> old mean vector
    #        n_{new} -> new number of samples
    #        n       -> old number of samples
    #        x_i     -> new data vectors
    new_m = _increment_multivariate_gaussian_mean(X, m, n)

    # Select the normalization value
    if bias == 1:
        k = n
    elif bias == 0:
        k = n - 1
    else:
        raise ValueError("bias must be either 0 or 1")

    # Update the scatter matrix with Chan et al.'s pairwise formula (the old
    # scatter is k S): add the scatter of the new samples about their own mean
    # and that of the two means about the new one,
    #     k S + X_c^T X_c + (n n_{new} / (n + n_{new})) d d^T,  d = m_X - m,
    # which, unlike the raw moments, does not subtract large numbers
    m_X = np.mean(X, axis=0)
    X_c = X - m_X
    d = (m_X - m)[:, None]
    new_S = (k * S + X_c.T.dot(X_c) + (n * new_n / (n + new_n)) * d.dot(d.T)) / (
        k + new_n
    )

    return new_m, new_S


class GMRFVectorModel(InstanceConversions[InstanceT]):
    r"""
    Trains a Gaussian Markov Random Field (GMRF).

    Parameters
    ----------
    samples : `ndarray` or `list` or `iterable` of `ndarray`
        List or iterable of numpy arrays to build the model from, or an
        existing data matrix.
    graph : :map:`UndirectedGraph` or :map:`DirectedGraph` or :map:`Tree`
        The graph that defines the relations between the features.
    n_samples : `int`, optional
        If provided then ``samples``  must be an iterator that yields
        ``n_samples``. If not provided then samples has to be a `list` (so we
        know how large the data matrix needs to be).
    mode : ``{'concatenation', 'subtraction'}``, optional
        Defines the feature vector of each edge. Assuming that
        :math:`\mathbf{x}_i` and :math:`\mathbf{x}_j` are the feature vectors
        of two adjacent vertices (:math:`i,j:(v_i,v_j)\in E`), then the edge's
        feature vector in the case of ``'concatenation'`` is

        .. math::
           \left[{\mathbf{x}_i}^T, {\mathbf{x}_j}^T\right]^T

        and in the case of ``'subtraction'``

        .. math::
           \mathbf{x}_i - \mathbf{x}_j

    n_components : `int` or ``None``, optional
        When ``None`` (default), the covariance matrix of each edge is inverted
        using `np.linalg.inv`. If `int`, it is inverted using truncated SVD
        using the specified number of compnents.
    dtype : `numpy.dtype`, optional
        The data type of the GMRF's precision matrix. For example, it can be set
        to `numpy.float32` for single precision or to `numpy.float64` for double
        precision. Depending on the size of the precision matrix, this option can
        you a lot of memory.
    sparse : `bool`, optional
        When ``True``, the GMRF's precision matrix has type
        `scipy.sparse.bsr_matrix`, otherwise it is a `numpy.array`.
    bias : `int`, optional
        Default normalization is by ``(N - 1)``, where ``N`` is the number of
        observations given (unbiased estimate). If `bias` is 1, then
        normalization is by ``N``. These values can be overridden by using
        the keyword ``ddof`` in numpy versions >= 1.5.
    incremental : `bool`, optional
        This argument must be set to ``True`` in case the user wants to
        incrementally update the GMRF. Note that if ``True``, the model
        occupies 2x memory.
    verbose : `bool`, optional
        If ``True``, the progress of the model's training is printed.

    Notes
    -----
    Let us denote a graph as :math:`G=(V,E)`, where
    :math:`V=\{v_i,v_2,\ldots, v_{|V|}\}` is the set of :math:`|V|` vertices and
    there is an edge :math:`(v_i,v_j)\in E` for each pair of connected vertices.
    Let us also assume that we have a set of random variables
    :math:`X=\{X_i\}, \forall i:v_i\in V`, which represent an abstract feature
    vector of length :math:`k` extracted from each vertex :math:`v_i`, i.e.
    :math:`\mathbf{x}_i,i:v_i\in V`.

    A GMRF is described by an undirected graph, where the vertexes stand for
    random variables and the edges impose statistical constraints on these
    random variables. Thus, the GMRF models the set of random variables with
    a multivariate normal distribution

    .. math::
       p(X=\mathbf{x}|G)\sim\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})

    We denote by :math:`\mathbf{Q}` the block-sparse precision matrix that is
    the inverse of the covariance matrix :math:`\boldsymbol{\Sigma}`, i.e.
    :math:`\mathbf{Q}=\boldsymbol{\Sigma}^{-1}`.  By applying the GMRF we make
    the assumption that the random variables satisfy the three Markov
    properties (pairwise, local and global) and that the blocks of the
    precision matrix that correspond to disjoint vertexes are zero, i.e.

    .. math::
       \mathbf{Q}_{ij}=\mathbf{0}_{k\times k},\forall i,j:(v_i,v_j)\notin E

    In ``'concatenation'`` mode, when the graph (its edges taken as undirected)
    is a tree, :math:`\mathbf{Q}` is the maximum likelihood estimate of the
    GMRF [1] (if ``bias=1``; with the default ``bias=0`` the covariances are
    normalised by :math:`N - 1`, not :math:`N`, which scales it by
    :math:`(N - 1)/N`)

    .. math::
       \mathbf{Q} = \sum_{(v_i,v_j)\in E} {\boldsymbol{\Sigma}_{ij}}^{-1}
       - \sum_{v_i\in V} (\deg(v_i) - 1) {\boldsymbol{\Sigma}_i}^{-1}

    where :math:`\boldsymbol{\Sigma}_{ij}` and :math:`\boldsymbol{\Sigma}_i`
    are the sample covariances of the edge's and the vertex's features, each
    inverse placed in the blocks of its vertices: the model's covariance
    has the sample covariance of every edge and vertex. For a graph with
    cycles (or one that is not connected) :math:`\mathbf{Q}` is the sum of
    the edges' inverse covariances alone, the construction of [2], which
    counts the variance of the vertices shared by several edges more than
    once and so is more confident (has less variance) than the samples. In
    ``'subtraction'`` mode :math:`\mathbf{Q}` is the sum over the edges of
    the inverse covariance of :math:`\mathbf{x}_i - \mathbf{x}_j`, placed
    as :math:`\left[\begin{smallmatrix}1 & -1\\ -1 & 1\end{smallmatrix}\right]
    \otimes {\boldsymbol{\Sigma}_{i-j}}^{-1}` in the blocks of its vertices [2].

    References
    ----------
    .. [1] H. Rue, and L. Held. "Gaussian Markov random fields: theory and
       applications," CRC Press, 2005.
    .. [2] E. Antonakos, J. Alabort-i-Medina, and S. Zafeiriou. "Active
       Pictorial Structures", IEEE International Conference on Computer Vision
       & Pattern Recognition (CVPR), Boston, MA, USA, pp. 5435-5444, June 2015.
    """

    def __init__(
        self,
        samples: NDArray[Any] | Sequence[Any] | LazyList[Any],
        graph: UndirectedGraph | DirectedGraph | Tree,
        n_samples: int | None = None,
        mode: str = "concatenation",
        n_components: int | None = None,
        dtype: DTypeLike = np.float64,
        sparse: bool = True,
        bias: int = 0,
        incremental: bool = False,
        verbose: bool = False,
    ) -> None:
        # Generate data matrix
        # (n_samples, n_features)
        data, self.n_samples = self._data_to_matrix(samples, n_samples)

        # n_features and n_features_per_vertex
        self.n_features = data.shape[1]
        self.n_features_per_vertex = int(self.n_features / graph.n_vertices)

        # Assign arguments
        self.graph = graph
        self.mode = mode
        self.n_components = n_components
        self.sparse = sparse
        self.dtype = dtype
        self.bias = bias
        self.is_incremental = incremental

        # Compute mean vector
        self.mean_vector = np.mean(data, axis=0)
        self.precision: bsr_matrix[Any] | NDArray[Any]
        self._covariance_matrices: NDArray[Any] | None

        # Select correct method to create the precision matrix based on the
        # graph type and the sparse flag
        constructor = _precision_function(
            self.graph, self.sparse, self.mode, increment=False
        )

        # Create the precision matrix and optionally store the covariance
        # matrices
        if self.is_incremental:
            self.precision, self._covariance_matrices = constructor(
                data,
                self.graph,
                self.n_features,
                self.n_features_per_vertex,
                dtype=self.dtype,
                n_components=self.n_components,
                bias=self.bias,
                return_covariances=self.is_incremental,
                verbose=verbose,
            )
        else:
            self._covariance_matrices = None
            self.precision = constructor(
                data,
                self.graph,
                self.n_features,
                self.n_features_per_vertex,
                dtype=self.dtype,
                n_components=self.n_components,
                bias=self.bias,
                return_covariances=self.is_incremental,
                verbose=verbose,
            )

    def _data_to_matrix(
        self,
        data: NDArray[Any] | Sequence[InstanceT],
        n_samples: int | None,
        verbose: bool = False,
    ) -> tuple[NDArray[Any], int]:
        # build a data matrix from all the samples
        if n_samples is None:
            n_samples = len(data)
        # Assumed data is ndarray of (n_samples, n_features) or list of samples
        if not isinstance(data, np.ndarray):
            # Make sure we have an array, slice of the number of requested
            # samples
            data = np.array(data)[:n_samples]
        return data, n_samples

    def mean(self) -> InstanceT:
        r"""
        Return the mean of the model: ``mean_vector`` for a model of vectors,
        an object like the samples for a :map:`GMRFModel`.
        """
        return self._as_instance(self.mean_vector)

    def increment_inplace(
        self,
        samples: NDArray[Any] | Sequence[InstanceT],
        n_samples: int | None = None,
        verbose: bool = False,
    ) -> None:
        r"""
        Update the mean and precision matrix of the GMRF, in place, by updating
        the distributions of all the edges.

        Parameters
        ----------
        samples : `ndarray` or `list` or `iterable` of instances
            List or iterable of instances of the model (numpy arrays for a
            :map:`GMRFVectorModel`) to update the model with, or an existing
            data matrix.
        n_samples : `int`, optional
            If provided then ``samples``  must be an iterator that yields
            ``n_samples``. If not provided then samples has to be a
            list (so we know how large the data matrix needs to be).
        verbose : `bool`, optional
            If ``True``, the progress of the model's incremental update is
            printed.
        """
        # Check if it can be incrementally updated
        if not self.is_incremental:
            raise ValueError("GMRF cannot be incrementally updated.")

        # Build a data matrix from the new samples
        data, _ = self._data_to_matrix(samples, n_samples, verbose=verbose)

        # Increment the model
        self._increment(data=data, verbose=verbose)

    def _increment(self, data: NDArray[Any], verbose: bool) -> None:
        if data.ndim != 2 or data.shape[1] != self.n_features or not len(data):
            raise ValueError(
                f"Expected a nonempty matrix with {self.n_features} features"
            )

        # Select correct method to create the precision matrix based on the
        # graph type and the sparse flag
        constructor = _precision_function(
            self.graph, self.sparse, self.mode, increment=True
        )

        # Create the precision matrix and optionally store the covariance
        # matrices
        assert self._covariance_matrices is not None  # only incremental models
        # The constructor updates covariance blocks as it visits them.
        precision, covariances = constructor(
            data,
            self.mean_vector,
            self._covariance_matrices.copy(),
            self.n_samples,
            self.graph,
            self.n_features,
            self.n_features_per_vertex,
            dtype=self.dtype,
            n_components=self.n_components,
            bias=self.bias,
            verbose=verbose,
        )

        # Update mean and number of samples
        mean = _increment_multivariate_gaussian_mean(
            data, self.mean_vector, self.n_samples
        )
        self.precision = precision
        self._covariance_matrices = covariances
        self.mean_vector = mean
        self.n_samples += data.shape[0]

    def mahalanobis_distance(
        self,
        samples: InstanceT | list[InstanceT],
        subtract_mean: bool = True,
        square_root: bool = False,
    ) -> NDArray[Any]:
        r"""
        Compute the mahalanobis distance given a sample :math:`\mathbf{x}` or an
        array of samples :math:`\mathbf{X}`, i.e.

        .. math::
           \sqrt{(\mathbf{x}-\boldsymbol{\mu})^T \mathbf{Q} (\mathbf{x}-\boldsymbol{\mu})}
           \text{ or }
           \sqrt{(\mathbf{X}-\boldsymbol{\mu})^T \mathbf{Q} (\mathbf{X}-\boldsymbol{\mu})}

        Parameters
        ----------
        samples : instance or `list` of instances
            An instance of the model or a list of them. The instances of a
            :map:`GMRFVectorModel` are vectors, and an array of multiple data
            vectors is taken too.
        subtract_mean : `bool`, optional
            When ``True``, the mean vector is subtracted from the data vector.
        square_root : `bool`, optional
            If ``False``, the mahalanobis distance gets squared.
        """
        if isinstance(samples, list):
            data = np.array([self._as_vector(s) for s in samples])
        else:
            data = self._as_vector(samples)
        if data.ndim == 1:
            data = data[None, :]
        return self._mahalanobis_distance(
            samples=data, subtract_mean=subtract_mean, square_root=square_root
        )

    def _mahalanobis_distance(
        self, samples: NDArray[Any], subtract_mean: bool, square_root: bool
    ) -> NDArray[Any]:
        # we assume that samples is an ndarray of n_samples x n_features

        # create data matrix
        if subtract_mean:
            n_samples = samples.shape[0]
            samples = samples - np.tile(self.mean_vector[..., None], n_samples).T

        # compute mahalanobis per sample
        if self.sparse:
            # if sparse, unfortunately the einstein sum is not implemented
            tmp = self.precision.dot(samples.T)
            d = samples.dot(tmp)
            d = np.diag(d)
        else:
            # if dense, then the einstein sum is much faster
            precision = cast("NDArray[Any]", self.precision)  # dense when not sparse
            d = np.einsum("ij,ij->i", np.dot(samples, precision), samples)

        # if only one sample, then return a scalar
        if d.shape[0] == 1:
            d = d[0]

        # square root
        if square_root:
            return np.sqrt(d)
        else:
            return d

    def principal_components_analysis(
        self, max_n_components: int | None = None
    ) -> PCAVectorModel[InstanceT]:
        r"""
        Returns a :map:`PCAVectorModel` with the Principal Components.

        Note that the eigenvalue decomposition is applied directly on the
        precision matrix and then the eigenvalues are inverted.

        Parameters
        ----------
        max_n_components : `int` or ``None``, optional
            The maximum number of principal components. If ``None``, all the
            components are returned.

        Returns
        -------
        pca : :map:`PCAVectorModel`
            The PCA model.
        """
        from .pca import PCAVectorModel

        # ty does not infer the type parameter from the mean, so it is given
        return PCAVectorModel[InstanceT].init_from_covariance_matrix(
            C=cast("NDArray[Any]", self.precision),  # sparse works too
            mean=self.mean(),
            n_samples=self.n_samples,
            centred=True,
            is_inverse=True,
            max_n_components=max_n_components,
        )

    @property
    def _str_title(self) -> str:
        r"""
        Returns a string containing the name of the model.

        :type: `str`
        """
        tmp = "a"
        if isinstance(self.graph, UndirectedGraph):
            tmp = "an"
        return "GMRF model on {} {}".format(tmp, self.graph)

    def __str__(self) -> str:
        return describe(
            self,
            {
                "n_variables": self.graph.n_vertices,
                "n_features_per_variable": self.n_features_per_vertex,
                "n_features": self.n_features,
                "n_samples": self.n_samples,
            },
            [
                ("graph", self.graph),
                ("mode", self.mode),
                ("q_storage", "scipy.sparse" if self.sparse else "numpy.array"),
                ("dtype", name_of_callable(self.dtype)),
                ("n_svd_components", self.n_components),
                ("is_incremental", self.is_incremental),
            ],
        )


class GMRFModel(VectorizableBackedModel[VectorizableT], GMRFVectorModel[VectorizableT]):
    r"""
    Trains a Gaussian Markov Random Field (GMRF).

    Parameters
    ----------
    samples : `list` or `iterable` of :map:`Vectorizable`
        List or iterable of samples to build the model from.
    graph : :map:`UndirectedGraph` or :map:`DirectedGraph` or :map:`Tree`
        The graph that defines the relations between the features.
    n_samples : `int`, optional
        If provided then ``samples``  must be an iterator that yields
        ``n_samples``. If not provided then samples has to be a `list` (so we
        know how large the data matrix needs to be).
    mode : ``{'concatenation', 'subtraction'}``, optional
        Defines the feature vector of each edge. Assuming that
        :math:`\mathbf{x}_i` and :math:`\mathbf{x}_j` are the feature vectors
        of two adjacent vertices (:math:`i,j:(v_i,v_j)\in E`), then the edge's
        feature vector in the case of ``'concatenation'`` is

        .. math::
           \left[{\mathbf{x}_i}^T, {\mathbf{x}_j}^T\right]^T

        and in the case of ``'subtraction'``

        .. math::
           \mathbf{x}_i - \mathbf{x}_j

    n_components : `int` or ``None``, optional
        When ``None`` (default), the covariance matrix of each edge is inverted
        using `np.linalg.inv`. If `int`, it is inverted using truncated SVD
        using the specified number of compnents.
    dtype : `numpy.dtype`, optional
        The data type of the GMRF's precision matrix. For example, it can be set
        to `numpy.float32` for single precision or to `numpy.float64` for double
        precision. Depending on the size of the precision matrix, this option can
        you a lot of memory.
    sparse : `bool`, optional
        When ``True``, the GMRF's precision matrix has type
        `scipy.sparse.bsr_matrix`, otherwise it is a `numpy.array`.
    bias : `int`, optional
        Default normalization is by ``(N - 1)``, where ``N`` is the number of
        observations given (unbiased estimate). If `bias` is 1, then
        normalization is by ``N``. These values can be overridden by using
        the keyword ``ddof`` in numpy versions >= 1.5.
    incremental : `bool`, optional
        This argument must be set to ``True`` in case the user wants to
        incrementally update the GMRF. Note that if ``True``, the model
        occupies 2x memory.
    verbose : `bool`, optional
        If ``True``, the progress of the model's training is printed.

    Notes
    -----
    Let us denote a graph as :math:`G=(V,E)`, where
    :math:`V=\{v_i,v_2,\ldots, v_{|V|}\}` is the set of :math:`|V|` vertices and
    there is an edge :math:`(v_i,v_j)\in E` for each pair of connected vertices.
    Let us also assume that we have a set of random variables
    :math:`X=\{X_i\}, \forall i:v_i\in V`, which represent an abstract feature
    vector of length :math:`k` extracted from each vertex :math:`v_i`, i.e.
    :math:`\mathbf{x}_i,i:v_i\in V`.

    A GMRF is described by an undirected graph, where the vertexes stand for
    random variables and the edges impose statistical constraints on these
    random variables. Thus, the GMRF models the set of random variables with
    a multivariate normal distribution

    .. math::
       p(X=\mathbf{x}|G)\sim\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})

    We denote by :math:`\mathbf{Q}` the block-sparse precision matrix that is
    the inverse of the covariance matrix :math:`\boldsymbol{\Sigma}`, i.e.
    :math:`\mathbf{Q}=\boldsymbol{\Sigma}^{-1}`.  By applying the GMRF we make
    the assumption that the random variables satisfy the three Markov
    properties (pairwise, local and global) and that the blocks of the
    precision matrix that correspond to disjoint vertexes are zero, i.e.

    .. math::
       \mathbf{Q}_{ij}=\mathbf{0}_{k\times k},\forall i,j:(v_i,v_j)\notin E

    In ``'concatenation'`` mode, when the graph (its edges taken as undirected)
    is a tree, :math:`\mathbf{Q}` is the maximum likelihood estimate of the
    GMRF [1] (if ``bias=1``; with the default ``bias=0`` the covariances are
    normalised by :math:`N - 1`, not :math:`N`, which scales it by
    :math:`(N - 1)/N`)

    .. math::
       \mathbf{Q} = \sum_{(v_i,v_j)\in E} {\boldsymbol{\Sigma}_{ij}}^{-1}
       - \sum_{v_i\in V} (\deg(v_i) - 1) {\boldsymbol{\Sigma}_i}^{-1}

    where :math:`\boldsymbol{\Sigma}_{ij}` and :math:`\boldsymbol{\Sigma}_i`
    are the sample covariances of the edge's and the vertex's features, each
    inverse placed in the blocks of its vertices: the model's covariance
    has the sample covariance of every edge and vertex. For a graph with
    cycles (or one that is not connected) :math:`\mathbf{Q}` is the sum of
    the edges' inverse covariances alone, the construction of [2], which
    counts the variance of the vertices shared by several edges more than
    once and so is more confident (has less variance) than the samples. In
    ``'subtraction'`` mode :math:`\mathbf{Q}` is the sum over the edges of
    the inverse covariance of :math:`\mathbf{x}_i - \mathbf{x}_j`, placed
    as :math:`\left[\begin{smallmatrix}1 & -1\\ -1 & 1\end{smallmatrix}\right]
    \otimes {\boldsymbol{\Sigma}_{i-j}}^{-1}` in the blocks of its vertices [2].

    References
    ----------
    .. [1] H. Rue, and L. Held. "Gaussian Markov random fields: theory and
       applications," CRC Press, 2005.
    .. [2] E. Antonakos, J. Alabort-i-Medina, and S. Zafeiriou. "Active
       Pictorial Structures", IEEE International Conference on Computer Vision
       & Pattern Recognition (CVPR), Boston, MA, USA, pp. 5435-5444, June 2015.
    """

    def __init__(
        self,
        samples: Sequence[VectorizableT],
        graph: UndirectedGraph | DirectedGraph | Tree,
        mode: str = "concatenation",
        n_components: int | None = None,
        dtype: DTypeLike = np.float64,
        sparse: bool = True,
        n_samples: int | None = None,
        bias: int = 0,
        incremental: bool = False,
        verbose: bool = False,
    ) -> None:
        # Build a data matrix from all the samples
        data, template = as_matrix(
            samples, length=n_samples, return_template=True, verbose=verbose
        )
        self._adopt_template(template)
        n_samples = data.shape[0]

        GMRFVectorModel.__init__(
            self,
            data,
            graph,
            mode=mode,
            n_components=n_components,
            dtype=dtype,
            sparse=sparse,
            n_samples=n_samples,
            bias=bias,
            incremental=incremental,
            verbose=verbose,
        )

    def _data_to_matrix(
        self,
        data: NDArray[Any] | Sequence[VectorizableT],
        n_samples: int | None,
        verbose: bool = False,
    ) -> tuple[NDArray[Any], int]:
        if isinstance(data, np.ndarray):
            return super()._data_to_matrix(data, n_samples, verbose=verbose)
        matrix = as_matrix(data, length=n_samples, verbose=verbose)
        return matrix, matrix.shape[0]

    def principal_components_analysis(
        self, max_n_components: int | None = None
    ) -> PCAModel[VectorizableT]:
        r"""
        Returns a :map:`PCAModel` with the Principal Components.

        Note that the eigenvalue decomposition is applied directly on the
        precision matrix and then the eigenvalues are inverted.

        Parameters
        ----------
        max_n_components : `int` or ``None``, optional
            The maximum number of principal components. If ``None``, all the
            components are returned.

        Returns
        -------
        pca : :map:`PCAModel`
            The PCA model.
        """
        from .pca import PCAModel

        return PCAModel[VectorizableT].init_from_covariance_matrix(
            C=cast("NDArray[Any]", self.precision),  # sparse works too
            mean=self.mean(),
            n_samples=self.n_samples,
            centred=True,
            is_inverse=True,
            max_n_components=max_n_components,
        )
