import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.model import PCAVectorModel


@pytest.mark.parametrize("f", [1.0, 0.5])
def test_pca_increment_of_a_trimmed_model_keeps_the_original_variance(f):
    rng = np.random.RandomState(6)
    d = 12
    X = rng.standard_normal((40, d)) @ rng.standard_normal((d, d)) + 1
    model = PCAVectorModel(X[:30].copy())
    model.trim_components_inplace(3)
    model.increment_inplace(X[30:], forgetting_factor=f)
    w = np.hstack((np.full(30, f), np.ones(10)))
    m = (w[:, None] * X).sum(axis=0) / w.sum()
    Xc = X - m
    total = np.trace((w[:, None] * Xc).T @ Xc) / (w.sum() - 1)
    assert_allclose(model.original_variance(), total, rtol=1e-10)
