import numpy as np
from numpy.testing import assert_allclose

from menpo.model import PCAVectorModel


def _anisotropic_samples(n=200, d=10, seed=2):
    rng = np.random.RandomState(seed)
    return rng.standard_normal((n, d)) * np.linspace(5, 0.5, d)


def test_pca_whitened_projections_of_the_training_data_have_unit_variance():
    X = _anisotropic_samples()
    model = PCAVectorModel(X.copy())
    for m in (model, model.trim_components(3)):
        w = np.array([m.project_whitened_vector(x) for x in X])
        assert_allclose(w.mean(axis=0), 0, atol=1e-12)
        assert_allclose(np.cov(w.T), np.eye(m.n_components), atol=1e-10)
        assert_allclose(
            X @ m.whitened_components().T - m.mean() @ m.whitened_components().T, w
        )


def test_pca_whitened_projection_does_not_depend_on_where_the_data_is():
    X = _anisotropic_samples()
    model = PCAVectorModel(X.copy())
    shifted = PCAVectorModel(X + 100)
    w = model.project_whitened_vector(X[0])
    w_shifted = shifted.project_whitened_vector(X[0] + 100)
    # the components are only defined up to sign
    assert_allclose(np.abs(w_shifted), np.abs(w), rtol=1e-8)
    assert_allclose(model.project_whitened(X[0]), w)
