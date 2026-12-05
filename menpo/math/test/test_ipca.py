import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.math import ipca, pca


def _weighted_pca(X, w, centre=True):
    # PCA of samples with frequency weights w: the eigenvalues of the weighted
    # scatter about the weighted mean, over sum(w) - 1
    m = (w[:, None] * X).sum(axis=0) / w.sum() if centre else np.zeros(X.shape[1])
    Xc = X - m
    C = (w[:, None] * Xc).T @ Xc / (w.sum() - 1)
    l, U = np.linalg.eigh(C)
    keep = l > l.max() * 1e-10
    return U[:, keep][:, ::-1].T, l[keep][::-1], m


def _ipca_data(seed=4, n=40, d=6):
    rng = np.random.RandomState(seed)
    return rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) + 3


@pytest.mark.parametrize("centre", [True, False])
@pytest.mark.parametrize("f", [1.0, 0.7, 0.25])
def test_ipca_with_forgetting_is_the_weighted_batch_pca(centre, f):
    X = _ipca_data()
    A, B = X[:15], X[15:]
    U_a, l_a, m_a = pca(A, centre=centre)
    U, l, m = ipca(B, U_a, l_a, 15, m_a=m_a if centre else None, f=f)
    w = np.hstack((np.full(15, f), np.ones(25)))
    b_U, b_l, b_m = _weighted_pca(X, w, centre=centre)
    assert_allclose(l, b_l, rtol=1e-10)
    assert_allclose(m, b_m, atol=1e-12)
    assert_allclose(np.abs(U), np.abs(b_U), atol=1e-8)
    if f == 1.0:
        p_U, p_l, p_m = pca(X, centre=centre)
        assert_allclose(l, p_l, rtol=1e-10)
        assert_allclose(m, p_m, atol=1e-12)


def test_ipca_keeps_the_components_of_tiny_data_as_batch_pca_does():
    for scale in (1.0, 1e-4, 1e-6):
        X = _ipca_data() * scale
        U_a, l_a, m_a = pca(X[:15])
        U, l, m = ipca(X[15:], U_a, l_a, 15, m_a=m_a)
        b_U, b_l, b_m = pca(X)
        assert len(l) == len(b_l) == 6
        assert_allclose(l, b_l, rtol=1e-8)


def test_ipca_centres_a_model_whose_mean_is_exactly_zero():
    X = _ipca_data()
    X -= X[:15].mean(axis=0)
    U_a, l_a, _ = pca(X[:15])
    U, l, m = ipca(X[15:], U_a, l_a, 15, m_a=np.zeros(X.shape[1]))
    b_U, b_l, b_m = pca(X)
    assert_allclose(m, b_m, atol=1e-12)
    assert_allclose(l, b_l, rtol=1e-10)
