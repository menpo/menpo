import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_almost_equal,
)
from scipy.sparse import bsr_matrix

from menpo.math import as_matrix
from menpo.shape import DirectedGraph, PointCloud, UndirectedGraph

from .. import GMRFModel, GMRFVectorModel, PCAModel, PCAVectorModel


def _compute_sum_cost_block_sparse(
    samples, test_sample, graph, n_features_per_vertex, subtract_mean, mode
):
    # create ndarray with data
    data = as_matrix(samples, length=None, return_template=False)
    # initialize cost
    cost = 0.0
    # for loop over the graph's edges
    for e in graph.edges:
        v1 = e[0]
        v2 = e[1]
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        v2_from = v2 * n_features_per_vertex
        v2_to = (v2 + 1) * n_features_per_vertex
        # slice data and test vector
        y = test_sample.as_vector()
        if mode == "concatenation":
            x = np.hstack((data[:, v1_from:v1_to], data[:, v2_from:v2_to]))
            y = np.hstack((y[v1_from:v1_to], y[v2_from:v2_to]))
        else:
            x = data[:, v1_from:v1_to] - data[:, v2_from:v2_to]
            y = y[v1_from:v1_to] - y[v2_from:v2_to]
        # compute mean and covariance
        cov = np.linalg.inv(np.cov(x.T))
        mean = np.mean(x, axis=0)
        # compute and sum cost
        if subtract_mean:
            v = y - mean
        else:
            v = y
        cost += v.dot(cov).T.dot(v)
    return cost


def _compute_sum_cost_block_diagonal(
    samples, test_sample, graph, n_features_per_vertex, subtract_mean
):
    # create ndarray with data
    data = as_matrix(samples, length=None, return_template=False)
    # initialize cost
    cost = 0.0
    # for loop over the graph's edges
    for v1 in graph.vertices:
        v1_from = v1 * n_features_per_vertex
        v1_to = (v1 + 1) * n_features_per_vertex
        # slice data and test vector
        y = test_sample.as_vector()
        x = data[:, v1_from:v1_to]
        y = y[v1_from:v1_to]
        # compute mean and covariance
        cov = np.linalg.inv(np.cov(x.T))
        mean = np.mean(x, axis=0)
        # compute and sum cost
        if subtract_mean:
            v = y - mean
        else:
            v = y
        cost += v.dot(cov).T.dot(v)
    return cost


def test_mahalanobis_distance():
    # arguments values
    mode_values = ["concatenation", "subtraction"]
    n_features_per_vertex_values = [2, 3]
    sparse_values = [True, False]
    subtract_mean_values = [True, False]
    n_components_values = [None, 30]

    # create graph
    n_vertices = 6
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]])
    graphs = [
        DirectedGraph.init_from_edges(edges, n_vertices),
        UndirectedGraph(np.zeros((n_vertices, n_vertices))),
    ]

    for n_features_per_vertex in n_features_per_vertex_values:
        # create samples
        n_samples = 50
        samples = []
        for i in range(n_samples):
            samples.append(
                PointCloud(np.random.rand(n_vertices, n_features_per_vertex))
            )
        test_sample = PointCloud(np.random.rand(n_vertices, n_features_per_vertex))

        for graph in graphs:
            for mode in mode_values:
                for sparse in sparse_values:
                    for n_components in n_components_values:
                        # train GMRF
                        gmrf = GMRFModel(
                            samples,
                            graph,
                            mode=mode,
                            sparse=sparse,
                            n_components=n_components,
                            dtype=np.float64,
                        )

                        for subtract_mean in subtract_mean_values:
                            # compute costs
                            if graph.n_edges == 0:
                                cost1 = _compute_sum_cost_block_diagonal(
                                    samples,
                                    test_sample,
                                    graph,
                                    n_features_per_vertex,
                                    subtract_mean,
                                )
                            else:
                                cost1 = _compute_sum_cost_block_sparse(
                                    samples,
                                    test_sample,
                                    graph,
                                    n_features_per_vertex,
                                    subtract_mean,
                                    mode,
                                )
                            cost2 = gmrf.mahalanobis_distance(
                                test_sample, subtract_mean=subtract_mean
                            )
                            assert_almost_equal(cost1, cost2)


def test_increment():
    # arguments values
    mode_values = ["concatenation", "subtraction"]
    n_features_per_vertex_values = [2, 3]
    sparse_values = [True, False]
    n_components_values = [None, 30]

    # create graph
    n_vertices = 6
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]])
    graphs = [
        DirectedGraph.init_from_edges(edges, n_vertices),
        UndirectedGraph(np.zeros((n_vertices, n_vertices))),
    ]

    for n_features_per_vertex in n_features_per_vertex_values:
        # create samples
        n_samples = 100
        samples = []
        for i in range(n_samples):
            samples.append(np.random.rand(n_vertices * n_features_per_vertex))

        for graph in graphs:
            for mode in mode_values:
                for sparse in sparse_values:
                    for n_components in n_components_values:
                        # Incremental GMRF
                        gmrf1 = GMRFVectorModel(
                            samples[:50],
                            graph,
                            mode=mode,
                            sparse=sparse,
                            n_components=n_components,
                            dtype=np.float64,
                            incremental=True,
                        )
                        gmrf1.increment_inplace(samples[50::])

                        # Non incremental GMRF
                        gmrf2 = GMRFVectorModel(
                            samples,
                            graph,
                            mode=mode,
                            sparse=sparse,
                            n_components=n_components,
                            dtype=np.float64,
                        )

                        # Compare
                        if sparse:
                            assert isinstance(gmrf1.precision, bsr_matrix)
                            assert isinstance(gmrf2.precision, bsr_matrix)
                            assert_array_almost_equal(
                                gmrf1.precision.todense(), gmrf2.precision.todense()
                            )
                        assert_array_almost_equal(gmrf1.mean_vector, gmrf2.mean_vector)


def test_a_gmrf_of_shapes_is_the_vector_gmrf_of_their_vectors():
    # the instance model takes and gives shapes where the vector model takes and gives their vectors
    rng = np.random.RandomState(0)
    shapes = [PointCloud(rng.rand(6, 2)) for _ in range(40)]
    vectors = [s.as_vector() for s in shapes]
    graph = DirectedGraph.init_from_edges(
        np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]), 6
    )
    shape_model = GMRFModel(shapes[:30], graph, incremental=True)
    vector_model = GMRFVectorModel(vectors[:30], graph, incremental=True)
    shape_model.increment_inplace(shapes[30:])
    vector_model.increment_inplace(vectors[30:])

    mean = shape_model.mean()
    assert isinstance(mean, PointCloud)
    assert_array_almost_equal(mean.as_vector(), vector_model.mean())
    assert isinstance(shape_model.precision, bsr_matrix)
    assert isinstance(vector_model.precision, bsr_matrix)
    assert_array_almost_equal(
        shape_model.precision.todense(), vector_model.precision.todense()
    )
    test = shapes[:3]
    assert_almost_equal(
        shape_model.mahalanobis_distance(test[0]),
        vector_model.mahalanobis_distance(vectors[0]),
    )
    assert_array_almost_equal(
        shape_model.mahalanobis_distance(test),
        vector_model.mahalanobis_distance(vectors[:3]),
    )
    # a matrix of vectors is a list of them
    assert_array_almost_equal(
        vector_model.mahalanobis_distance(np.array(vectors[:3])),
        vector_model.mahalanobis_distance(vectors[:3]),
    )

    pca = shape_model.principal_components_analysis(max_n_components=4)
    assert type(pca) is PCAModel
    assert isinstance(pca.mean(), PointCloud)
    vector_pca = vector_model.principal_components_analysis(max_n_components=4)
    assert type(vector_pca) is PCAVectorModel
    assert_array_almost_equal(pca.eigenvalues, vector_pca.eigenvalues)
    # (a component is one up to its sign)
    assert_array_almost_equal(np.abs(pca.components), np.abs(vector_pca.components))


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


@pytest.mark.parametrize("mode", ["concatenation", "subtraction"])
def test_an_incremental_gmrf_of_data_far_from_the_origin_is_the_batch_one(mode):
    # the covariance update must not subtract large raw moments
    k, n_vertices = 2, 4
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    graph = UndirectedGraph.init_from_edges(edges, n_vertices)
    X = _tree_samples(k=k, n_vertices=n_vertices) * 1e-3 + 1e6
    batch = GMRFVectorModel(X, graph, mode=mode, sparse=False)
    incremental = GMRFVectorModel(
        X[:120], graph, mode=mode, sparse=False, incremental=True
    )
    incremental.increment_inplace(X[120:])
    assert_allclose(
        _dense(incremental.precision),
        _dense(batch.precision),
        rtol=1e-6,
        atol=1e-6 * np.abs(batch.precision).max(),
    )


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "edges", [[[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 1], [1, 2], [2, 3]]]
)
def test_a_gmrf_of_fewer_samples_than_features_is_positive_semi_definite(
    sparse, dtype, edges
):
    # 20 samples of 30 features per vertex (like the patches of a parts-based
    # appearance model): every edge covariance is singular. Inverting them
    # outright gave precisions with eigenvalues of +-1e17
    k, n_vertices, n_samples = 30, 4, 20
    graph = UndirectedGraph.init_from_edges(np.array(edges), n_vertices)
    X = np.random.RandomState(0).standard_normal((n_samples, n_vertices * k))
    gmrf = GMRFVectorModel(X, graph, mode="concatenation", sparse=sparse, dtype=dtype)
    Q = _dense(gmrf.precision).astype(np.float64)
    eigenvalues = np.linalg.eigvalsh((Q + Q.T) / 2)
    tolerance = 1e-10 if dtype == np.float64 else 1e-5
    assert eigenvalues[0] > -tolerance * eigenvalues[-1]
    # each edge term is the pseudo-inverse of its sample covariance, which
    # inverts it on the samples' span: for a cycle the precision is their sum
    if len(edges) == n_vertices:
        S = np.cov(X, rowvar=False)
        expected = np.zeros_like(S)
        for v1, v2 in edges:
            idx = np.r_[_block(v1, k), _block(v2, k)]
            expected[np.ix_(idx, idx)] += np.linalg.pinv(S[np.ix_(idx, idx)])
        assert_allclose(Q, expected, atol=tolerance * np.abs(expected).max())
