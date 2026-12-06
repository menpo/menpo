import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.model import GMRFVectorModel
from menpo.shape import UndirectedGraph


@pytest.mark.parametrize("mode", ["concatenation", "subtraction"])
def test_an_incremental_gmrf_of_data_far_from_the_origin_is_the_batch_one(mode):
    # the covariance update must not subtract large raw moments
    k, n_vertices = 2, 4
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    graph = UndirectedGraph.init_from_edges(edges, n_vertices)
    rng = np.random.RandomState(0)
    d = n_vertices * k
    X = (rng.standard_normal((200, d)) @ rng.standard_normal((d, d)) + 5) * 1e-3 + 1e6
    batch = GMRFVectorModel(X, graph, mode=mode, sparse=False)
    incremental = GMRFVectorModel(
        X[:120], graph, mode=mode, sparse=False, incremental=True
    )
    incremental.increment_inplace(X[120:])
    Q = np.asarray(batch.precision)
    assert_allclose(
        np.asarray(incremental.precision), Q, rtol=1e-6, atol=1e-6 * np.abs(Q).max()
    )


def test_failed_increment_preserves_model_for_retry():
    graph = UndirectedGraph.init_from_edges(np.array([[0, 1], [1, 2]]), 3)
    data = np.random.default_rng(4).normal(size=(24, 6))
    for sparse in (True, False):
        model = GMRFVectorModel(data[:12], graph, incremental=True, sparse=sparse)
        scores = model.mahalanobis_distance(data)
        invalid = data[12:].copy()
        invalid[:, -1] = np.nan  # the second edge fails after the first has updated
        with pytest.raises(np.linalg.LinAlgError):
            model.increment_inplace(invalid)
        with pytest.raises(ValueError):
            model.increment_inplace(data[:, :2])
        np.testing.assert_allclose(model.mahalanobis_distance(data), scores)
        model.increment_inplace(data[12:])
        batch = GMRFVectorModel(data, graph, sparse=sparse)
        np.testing.assert_allclose(
            model.mahalanobis_distance(data), batch.mahalanobis_distance(data)
        )
