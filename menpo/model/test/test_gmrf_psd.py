import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import bsr_matrix

from menpo.model import GMRFVectorModel
from menpo.shape import UndirectedGraph


def _block(v, k):
    return slice(v * k, (v + 1) * k)


def _dense(Q: bsr_matrix | np.ndarray) -> np.ndarray:
    return Q.toarray() if isinstance(Q, bsr_matrix) else Q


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
