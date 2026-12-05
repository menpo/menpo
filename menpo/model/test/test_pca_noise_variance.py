import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.model import PCAVectorModel


@pytest.mark.parametrize("n, d", [(40, 12), (10, 50)])
def test_pca_noise_variance_is_the_probabilistic_pca_maximum_likelihood(n, d):
    rng = np.random.RandomState(3)
    X = rng.standard_normal((n, d)) * np.linspace(4, 1, d)
    # every eigenvalue of the (d, d) covariance, zeros included
    all_eigenvalues = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    model = PCAVectorModel(X.copy())
    assert_allclose(model.original_variance(), all_eigenvalues.sum())
    for q in (1, 3, 7):
        trimmed = model.trim_components(q)
        noise = all_eigenvalues[q:].sum() / (d - q)
        assert_allclose(trimmed.noise_variance(), noise)
        assert_allclose(trimmed.noise_variance_ratio(), noise / all_eigenvalues.sum())
        assert_allclose(trimmed.original_variance(), all_eigenvalues.sum())
        assert_allclose(trimmed.variance(), all_eigenvalues[:q].sum())
        inplace = model.copy()
        inplace.trim_components_inplace(q)
        assert_allclose(inplace.noise_variance(), noise)
        # trimming twice is trimming once
        assert_allclose(
            model.trim_components(q + 2).trim_components(q).noise_variance(), noise
        )


def test_pca_noise_variance_is_zero_when_the_components_span_every_dimension():
    # an increment can bring a trimmed model to span all n_features dimensions
    # while it keeps the variance of the components it trimmed
    rng = np.random.RandomState(6)
    d = 12
    X = rng.standard_normal((40, d)) @ rng.standard_normal((d, d)) + 1
    model = PCAVectorModel(X[:30].copy())
    model.trim_components_inplace(3)
    model.increment_inplace(X[30:])
    assert model.n_components == d
    assert model.noise_variance() == 0.0
