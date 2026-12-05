import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.math import pca
from menpo.model import LinearVectorModel, PCAVectorModel


@pytest.mark.parametrize("n_other", [2, 5])
def test_pca_orthonormalized_against_is_the_pca_with_that_span_projected_out(n_other):
    rng = np.random.RandomState(7)
    d = 8
    X = rng.standard_normal((40, d)) @ rng.standard_normal((d, d))
    model = PCAVectorModel(X.copy())
    other = LinearVectorModel(rng.standard_normal((n_other, d)))
    model.orthonormalize_against_inplace(other)
    L = other.components
    assert_allclose(L @ L.T, np.eye(n_other), atol=1e-12)
    assert_allclose(model.components @ L.T, 0, atol=1e-12)
    b_U, b_l, _ = pca(X - X @ L.T @ L)
    assert model.n_components == len(b_l) == d - n_other
    assert_allclose(model.eigenvalues, b_l, rtol=1e-10)
    assert_allclose(np.abs(model.components), np.abs(b_U), atol=1e-8)
    # the eigenvalues are the variances of the samples along the components
    w = model.project_vectors(X)
    assert_allclose(np.var(w, axis=0, ddof=1), model.eigenvalues, rtol=1e-10)
