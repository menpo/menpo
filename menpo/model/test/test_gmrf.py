import numpy as np
from numpy.testing import assert_almost_equal, assert_array_almost_equal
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


def test_sparse_mahalanobis_matches_individual_quadratic_forms():
    data = np.random.default_rng(21).normal(size=(32, 4))
    graph = UndirectedGraph(np.array([[0, 1], [1, 0]]))
    model = GMRFVectorModel(data, graph)
    centered = data - model.mean_vector
    expected = [row @ (model.precision @ row) for row in centered]
    np.testing.assert_allclose(model.mahalanobis_distance(data), expected)
    assert np.isscalar(model.mahalanobis_distance(data[:1]))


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


def test_sample_limit_matches_explicit_slice():
    data = np.random.default_rng(10).normal(size=(20, 4))
    graph = UndirectedGraph(np.array([[0, 1], [1, 0]]))
    expected = GMRFVectorModel(data[:10], graph)
    for samples in (data, list(data)):
        model = GMRFVectorModel(samples, graph, n_samples=10)
        assert model.n_samples == 10
        np.testing.assert_allclose(model.mean_vector, expected.mean_vector)
        np.testing.assert_allclose(
            model.mahalanobis_distance(data), expected.mahalanobis_distance(data)
        )
        with np.testing.assert_raises(ValueError):
            GMRFVectorModel(samples, graph, n_samples=21)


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
