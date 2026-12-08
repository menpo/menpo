import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.model import PCAVectorModel


@pytest.mark.parametrize("centre", [True, False])
def test_pca_increments_with_forgetting_are_the_weighted_batch_pca(centre):
    rng = np.random.RandomState(5)
    X = rng.standard_normal((30, 6)) @ rng.standard_normal((6, 6)) + 2
    f = 0.5
    model = PCAVectorModel(X[:10].copy(), centre=centre)
    model.increment_inplace(X[10:20], forgetting_factor=f)
    model.increment_inplace(X[20:], forgetting_factor=f)
    # the first ten samples have been forgotten twice
    w = np.hstack((np.full(10, f * f), np.full(10, f), np.ones(10)))
    assert_allclose(model.n_samples, w.sum())
    m = (w[:, None] * X).sum(axis=0) / w.sum() if centre else np.zeros(6)
    Xc = X - m
    eigenvalues = np.linalg.eigvalsh((w[:, None] * Xc).T @ Xc / (w.sum() - 1))
    assert_allclose(model.mean(), m, atol=1e-12)
    assert_allclose(model.eigenvalues, eigenvalues[::-1], rtol=1e-10)


def test_a_model_rebuilds_from_its_parts_after_a_weighted_increment() -> None:
    # with a forgetting factor the number of samples is a weighted count, a float, which the constructors take
    rng = np.random.RandomState(0)
    model = PCAVectorModel(rng.randn(10, 6))
    model.increment_inplace(rng.randn(4, 6), forgetting_factor=0.5)
    assert model.n_samples == 0.5 * 10 + 4
    rebuilt = PCAVectorModel.init_from_components(
        model.components,
        model.eigenvalues,
        model.mean_vector,
        model.n_samples,
        model.centred,
    )
    assert rebuilt.n_samples == model.n_samples
    np.testing.assert_allclose(rebuilt.components, model.components)


@pytest.mark.parametrize("n_samples", [0.5, 0.0, -3.0, float("nan")])
def test_the_constructors_refuse_fewer_than_one_sample(n_samples) -> None:
    # below one sample the next increment's weight on the covariance, n_samples - 1, is negative
    model = PCAVectorModel(np.random.RandomState(0).randn(10, 6))
    with pytest.raises(ValueError, match="at least one sample"):
        PCAVectorModel.init_from_components(
            model.components, model.eigenvalues, model.mean_vector, n_samples, True
        )
    C = np.cov(np.random.RandomState(1).randn(10, 6), rowvar=False)
    with pytest.raises(ValueError, match="at least one sample"):
        PCAVectorModel.init_from_covariance_matrix(C, np.zeros(6), n_samples)


@pytest.mark.parametrize("n_samples", [1, 1.0, 1.5, np.int64(10)])
def test_the_constructors_take_counts_of_one_sample_or_more(n_samples) -> None:
    model = PCAVectorModel(np.random.RandomState(0).randn(10, 6))
    rebuilt = PCAVectorModel.init_from_components(
        model.components, model.eigenvalues, model.mean_vector, n_samples, True
    )
    assert rebuilt.n_samples == n_samples and type(rebuilt.n_samples) is float


def test_n_samples_is_a_float_however_the_model_was_made() -> None:
    from menpo.model import PCAModel
    from menpo.shape import PointCloud

    rng = np.random.RandomState(0)
    built = PCAVectorModel(rng.randn(10, 6))
    assert built.n_samples == 10 and type(built.n_samples) is float
    built.increment_inplace(
        rng.randn(4, 6)
    )  # the default forgetting factor, 1: nothing forgotten
    assert built.n_samples == 14 and type(built.n_samples) is float
    of_instances = PCAModel([PointCloud(rng.randn(3, 2)) for _ in range(5)])
    assert of_instances.n_samples == 5 and type(of_instances.n_samples) is float
    C = np.cov(rng.randn(10, 6), rowvar=False)
    from_covariance = PCAVectorModel.init_from_covariance_matrix(C, np.zeros(6), 10)
    assert type(from_covariance.n_samples) is float
