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
