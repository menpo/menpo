import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import bsr_matrix

from menpo.model import GMRFVectorModel
from menpo.shape import DirectedGraph, UndirectedGraph


def _tree_samples(seed=0, n_vertices=6, k=2, n_samples=200):
    rng = np.random.RandomState(seed)
    d = n_vertices * k
    X = rng.standard_normal((n_samples, d)) @ rng.standard_normal((d, d))
    return X + 5


def _block(v, k):
    return slice(v * k, (v + 1) * k)


def _dense(Q: bsr_matrix | np.ndarray) -> np.ndarray:
    return Q.toarray() if isinstance(Q, bsr_matrix) else Q


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("directed", [True, False])
def test_a_tree_gmrf_has_the_sample_covariance_on_every_edge_and_vertex(
    sparse, directed
):
    # a star (vertex 1 has degree 3) with a tail: a tree, given in either kind
    # of graph
    k, n_vertices = 2, 6
    edges = np.array([[1, 0], [1, 2], [1, 3], [3, 4], [4, 5]])
    graph = (
        DirectedGraph.init_from_edges(edges, n_vertices)
        if directed
        else UndirectedGraph.init_from_edges(edges, n_vertices)
    )
    X = _tree_samples(k=k, n_vertices=n_vertices)
    gmrf = GMRFVectorModel(X, graph, mode="concatenation", sparse=sparse)
    Q = _dense(gmrf.precision)
    S = np.cov(X, rowvar=False)
    C = np.linalg.inv(Q)
    for v1, v2 in edges:
        idx = np.r_[np.arange(v1 * k, (v1 + 1) * k), np.arange(v2 * k, (v2 + 1) * k)]
        assert_allclose(C[np.ix_(idx, idx)], S[np.ix_(idx, idx)], rtol=1e-10)
    # and the precision is zero off the edges
    assert_allclose(Q[_block(0, k), _block(5, k)], 0)


def test_a_gmrf_of_a_graph_with_cycles_sums_the_edge_precisions():
    k, n_vertices = 2, 4
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    graph = UndirectedGraph.init_from_edges(edges, n_vertices)
    X = _tree_samples(k=k, n_vertices=n_vertices)
    gmrf = GMRFVectorModel(X, graph, mode="concatenation", sparse=False)
    S = np.cov(X, rowvar=False)
    Q = np.zeros_like(S)
    for v1, v2 in edges:
        idx = np.r_[np.arange(v1 * k, (v1 + 1) * k), np.arange(v2 * k, (v2 + 1) * k)]
        Q[np.ix_(idx, idx)] += np.linalg.inv(S[np.ix_(idx, idx)])
    assert_allclose(_dense(gmrf.precision), Q, rtol=1e-10)


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_an_incremental_tree_gmrf_is_the_batch_one(sparse, dtype):
    k, n_vertices = 2, 6
    edges = np.array([[1, 0], [1, 2], [1, 3], [3, 4], [4, 5]])
    graph = UndirectedGraph.init_from_edges(edges, n_vertices)
    X = _tree_samples(k=k, n_vertices=n_vertices)
    batch = GMRFVectorModel(X, graph, mode="concatenation", sparse=sparse, dtype=dtype)
    incremental = GMRFVectorModel(
        X[:120],
        graph,
        mode="concatenation",
        sparse=sparse,
        dtype=dtype,
        incremental=True,
    )
    incremental.increment_inplace(X[120:])
    other = GMRFVectorModel(
        X, graph, mode="concatenation", sparse=not sparse, dtype=dtype
    )

    rtol = 1e-10 if dtype == np.float64 else 1e-4
    Q = _dense(batch.precision)
    scale = np.abs(Q).max()
    assert Q.dtype == dtype
    assert_allclose(_dense(incremental.precision), Q, atol=rtol * scale)
    assert_allclose(_dense(other.precision), Q, atol=rtol * scale)


def test_edge_list_reads_do_not_grow_with_the_number_of_edges():
    class CountingGraph(UndirectedGraph):
        reads = 0

        @property
        def edges(self):
            self.reads += 1
            return super().edges

    def count_reads(n_vertices, sparse):
        graph = CountingGraph(
            np.diag(np.ones(n_vertices - 1), 1) + np.diag(np.ones(n_vertices - 1), -1)
        )
        data = np.random.default_rng(2).normal(size=(12, n_vertices))
        model = GMRFVectorModel(data, graph, sparse=sparse, incremental=True)
        model.increment_inplace(data)
        return graph.reads

    for sparse in (True, False):
        assert count_reads(4, sparse) == count_reads(16, sparse)
