import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_almost_equal,
    assert_equal,
)
from pytest import raises

from menpo.math import as_matrix, pca
from menpo.model import LinearVectorModel, PCAModel, PCAVectorModel
from menpo.shape import PointCloud


def test_linear_model_creation():
    data = np.zeros((3, 120))
    LinearVectorModel(data)


def test_linear_model_basics():
    data = np.random.random((3, 120))
    linear_model = LinearVectorModel(data)
    assert linear_model.n_components == 3
    assert linear_model.n_components == 3
    assert linear_model.n_features == 120


def test_linear_model_project_vector():
    data = np.zeros((3, 120))
    data[0, 0] = 1
    data[1, 1] = 1
    data[2, 2] = 1
    linear_model = LinearVectorModel(data)
    sample = np.random.random(120)
    weights = linear_model.project(sample)
    assert_allclose(weights, sample[:3])


def test_linear_model_component():
    data = np.random.random((3, 120))
    linear_model = LinearVectorModel(data)
    assert_equal(linear_model.component(2), data[2])


def test_linear_model_instance_vector():
    data = np.zeros((3, 120))
    data[0, 0] = 1
    data[1, 1] = 1
    data[2, 2] = 1
    linear_model = LinearVectorModel(data)
    weights = np.array([0.263, 7, 41.2])
    projected = linear_model.instance(weights)
    # only the first 3 features are non zero...
    assert_allclose(projected[:3], weights)
    # rest should be nil
    assert_allclose(projected[3:], 0)


def test_pca_trim_components():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    # integer
    small = model.trim_components(5)
    assert_equal(small.n_components, 5)
    # the model it came from is as it was
    assert_equal(model.n_components, 9)


def test_pca_trim_components_too_many():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    # too many components: all of them
    assert_equal(model.trim_components(100).n_components, 9)
    # a smaller number of components, then too many again
    small = model.trim_components(5)
    assert_equal(small.n_components, 5)
    assert_equal(small.trim_components(100).n_components, 5)


def test_pca_trim_components_negative():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    with raises(ValueError):
        model.trim_components(-5)


def test_pca_trim():
    samples = [PointCloud(np.random.randn(10)) for _ in range(10)]
    model = PCAModel(samples)
    # trim components
    model.trim_components_inplace(5)
    assert_equal(model.n_components, 5)


def test_pca_trim_variance_limit():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    with raises(ValueError):
        # impossible to keep more than 1.0 ratio variance
        model.trim_components_inplace(2.5)


def test_pca_trim_negative_integers():
    samples = [PointCloud(np.random.randn(10)) for _ in range(10)]
    model = PCAModel(samples)
    with raises(ValueError):
        # no negative number of components
        model.trim_components_inplace(-2)


def test_pca_trim_negative_float():
    samples = [PointCloud(np.random.randn(10)) for _ in range(10)]
    model = PCAModel(samples)
    with raises(ValueError):
        # no negative number of components
        model.trim_components_inplace(-2)


def test_pca_variance():
    samples = [PointCloud(np.random.randn(10)) for _ in range(10)]
    model = PCAModel(samples)
    # kept variance must be equal to total variance
    assert_equal(model.variance(), model.original_variance())
    # kept variance ratio must be 1.0
    assert_equal(model.variance_ratio(), 1.0)
    # noise variance must be 0.0
    assert_equal(model.noise_variance(), 0.0)
    # noise variance ratio must be also 0.0
    assert_equal(model.noise_variance_ratio(), 0.0)


def test_pca_inverse_noise_variance():
    samples = [PointCloud(np.random.randn(10)) for _ in range(10)]
    model = PCAModel(samples)
    with raises(ValueError):
        # inverse noise_variance it's not computable
        model.inverse_noise_variance()


def test_pca_variance_after_trim_components():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    # use fewer components
    model = model.trim_components(5)
    # kept variance must be smaller than total variance
    assert model.variance() < model.original_variance()
    # kept variance ratio must be smaller than 1.0
    assert model.variance_ratio() < 1.0
    # noise variance must be bigger than 0.0
    assert model.noise_variance() > 0.0
    # noise variance ratio must also be bigger than 0.0
    assert model.noise_variance_ratio() > 0.0
    # inverse noise variance is computable
    assert model.inverse_noise_variance() == 1 / model.noise_variance()


def test_pca_variance_after_trim():
    samples = [np.random.randn(10) for _ in range(10)]
    model = PCAVectorModel(samples)
    # set number of active components
    model.trim_components_inplace(5)
    # kept variance must be smaller than total variance
    assert model.variance() < model.original_variance()
    # kept variance ratio must be smaller than 1.0
    assert model.variance_ratio() < 1.0
    # noise variance must be bigger than 0.0
    assert model.noise_variance() > 0.0
    # noise variance ratio must also be bigger than 0.0
    assert model.noise_variance_ratio() > 0.0
    # inverse noise variance is computable
    assert model.inverse_noise_variance() == 1 / model.noise_variance()


def test_pca_orthogonalize_against():
    pca_samples = np.random.randn(10, 10)
    pca_model = PCAVectorModel(pca_samples)
    lm_samples = np.asarray([np.random.randn(10) for _ in range(4)])
    lm_model = LinearVectorModel(np.asarray(lm_samples))
    # orthogonalize
    pca_model.orthonormalize_against_inplace(lm_model)
    # number of active components must remain the same
    assert_equal(pca_model.n_components, 6)


def test_pca_increment_centred():
    pca_samples = [PointCloud(np.random.randn(10, 2)) for _ in range(10)]
    ipca_model = PCAModel(pca_samples[:3])
    ipca_model.increment_inplace(pca_samples[3:6])
    ipca_model.increment_inplace(pca_samples[6:])

    bpca_model = PCAModel(pca_samples)

    assert_almost_equal(np.abs(ipca_model.components), np.abs(bpca_model.components))
    assert_almost_equal(ipca_model.eigenvalues, bpca_model.eigenvalues)
    assert_almost_equal(ipca_model.mean().as_vector(), bpca_model.mean().as_vector())


def test_pca_increment_noncentred():
    pca_samples = [np.random.randn(10) for _ in range(10)]
    ipca_model = PCAVectorModel(pca_samples[:3], centre=False)
    ipca_model.increment_inplace(pca_samples[3:6])
    ipca_model.increment_inplace(pca_samples[6:])

    bpca_model = PCAVectorModel(pca_samples, centre=False)

    assert_almost_equal(np.abs(ipca_model.components), np.abs(bpca_model.components))
    assert_almost_equal(ipca_model.eigenvalues, bpca_model.eigenvalues)
    assert_almost_equal(ipca_model.mean(), bpca_model.mean())


def test_pca_vector_init_from_covariance():
    n_samples = 30
    n_features = 10
    centre_values = [True, False]
    for centre in centre_values:
        # generate samples matrix and mean vector
        samples = np.random.randn(n_samples, n_features)
        mean = np.mean(samples, axis=0)
        # compute covariance matrix
        if centre:
            X = samples - mean
            C = np.dot(X.T, X) / (n_samples - 1)
        else:
            C = np.dot(samples.T, samples) / (n_samples - 1)
        # create the 2 pca models
        pca1 = PCAVectorModel.init_from_covariance_matrix(
            C, mean, centred=centre, n_samples=n_samples
        )
        pca2 = PCAVectorModel(samples, centre=centre, inplace=False)
        # compare them
        assert_array_almost_equal(pca1.mean(), pca2.mean())
        assert_array_almost_equal(
            pca1.component(0, with_mean=False), pca2.component(0, with_mean=False)
        )
        assert_array_almost_equal(pca1.component(7), pca2.component(7))
        assert_array_almost_equal(pca1.components, pca2.components)
        assert_array_almost_equal(pca1.eigenvalues, pca2.eigenvalues)
        assert_array_almost_equal(
            pca1.eigenvalues_cumulative_ratio(), pca2.eigenvalues_cumulative_ratio()
        )
        assert_array_almost_equal(pca1.eigenvalues_ratio(), pca2.eigenvalues_ratio())
        weights = np.random.randn(pca1.n_components - 4)
        assert_array_almost_equal(pca1.instance(weights), pca2.instance(weights))
        assert pca1.n_components == pca2.n_components
        assert pca1.n_components == pca2.n_components
        assert pca1.n_features == pca2.n_features
        assert pca1.n_samples == pca2.n_samples
        assert pca1.noise_variance() == pca2.noise_variance()
        assert pca1.noise_variance_ratio() == pca2.noise_variance_ratio()
        assert_allclose(pca1.variance(), pca2.variance())
        assert pca1.variance_ratio() == pca2.variance_ratio()
        assert_array_almost_equal(
            pca1.whitened_components(), pca2.whitened_components()
        )


def test_pca_init_from_covariance():
    n_samples = 30
    n_features = 10
    n_dims = 2
    centre_values = [True, False]
    for centre in centre_values:
        # generate samples list and convert it to nd.array
        samples = [
            PointCloud(np.random.randn(n_features, n_dims)) for _ in range(n_samples)
        ]
        data, template = as_matrix(samples, return_template=True)
        # compute covariance matrix and mean
        if centre:
            mean_vector = np.mean(data, axis=0)
            mean = template.from_vector(mean_vector)
            X = data - mean_vector
            C = np.dot(X.T, X) / (n_samples - 1)
        else:
            mean = samples[0]
            C = np.dot(data.T, data) / (n_samples - 1)
        # create the 2 pca models
        pca1 = PCAModel.init_from_covariance_matrix(
            C, mean, centred=centre, n_samples=n_samples
        )
        pca2 = PCAModel(samples, centre=centre)
        # compare them
        assert_array_almost_equal(
            pca1.component_vector(0, with_mean=False),
            pca2.component_vector(0, with_mean=False),
        )
        assert_array_almost_equal(
            pca1.component(7).as_vector(), pca2.component(7).as_vector()
        )
        assert_array_almost_equal(pca1.components, pca2.components)
        assert_array_almost_equal(pca1.eigenvalues, pca2.eigenvalues)
        assert_array_almost_equal(
            pca1.eigenvalues_cumulative_ratio(), pca2.eigenvalues_cumulative_ratio()
        )
        assert_array_almost_equal(pca1.eigenvalues_ratio(), pca2.eigenvalues_ratio())
        weights = np.random.randn(pca1.n_components)
        assert_array_almost_equal(
            pca1.instance(weights).as_vector(), pca2.instance(weights).as_vector()
        )
        weights2 = np.random.randn(pca1.n_components - 4)
        assert_array_almost_equal(
            pca1.instance_vector(weights2), pca2.instance_vector(weights2)
        )
        assert_array_almost_equal(pca1.mean().as_vector(), pca2.mean().as_vector())
        assert_array_almost_equal(pca1.mean_vector, pca2.mean_vector)
        assert pca1.n_components == pca2.n_components
        assert pca1.n_components == pca2.n_components
        assert pca1.n_features == pca2.n_features
        assert pca1.n_samples == pca2.n_samples
        assert pca1.noise_variance() == pca2.noise_variance()
        assert pca1.noise_variance_ratio() == pca2.noise_variance_ratio()
        assert_almost_equal(pca1.variance(), pca2.variance())
        assert_almost_equal(pca1.variance_ratio(), pca2.variance_ratio())
        assert_array_almost_equal(
            pca1.whitened_components(), pca2.whitened_components()
        )


def test_pca_project():
    pca_samples = [PointCloud(np.random.randn(10, 2)) for _ in range(10)]
    pca_model = PCAModel(pca_samples)
    projected = pca_model.project(pca_samples[0])
    assert projected.shape[0] == 9


# ---- imputation: the missing features are taken to be the mean (zero without one)
def _pca_vector_model(n_samples=20, n_features=12, seed=0):
    rng = np.random.RandomState(seed)
    return PCAVectorModel(rng.rand(n_samples, n_features))


def _mask(n_features, missing):
    mask = np.ones(n_features, dtype=bool)
    mask[list(missing)] = False
    return mask


def test_linear_model_impute_fills_missing_with_zero_then_reconstructs():
    rng = np.random.RandomState(1)
    model = LinearVectorModel(np.linalg.qr(rng.rand(12, 4))[0].T)  # 4 orthonormal rows
    mask = _mask(12, [1, 5, 6])
    full = rng.rand(12)
    filled = np.where(mask, full, 0.0)
    assert_allclose(model.impute(full[mask], mask), model.reconstruct(filled))


def test_pca_vector_model_impute_fills_missing_with_the_mean_then_reconstructs():
    model = _pca_vector_model()
    mask = _mask(12, [0, 3, 4, 11])
    full = np.random.RandomState(2).rand(12)
    filled = np.where(mask, full, model.mean())
    assert_allclose(model.impute(full[mask], mask), model.reconstruct(filled))


def test_impute_with_nothing_missing_is_reconstruct():
    model = _pca_vector_model()
    full = np.random.RandomState(3).rand(12)
    mask = np.ones(12, dtype=bool)
    assert_allclose(model.impute(full, mask), model.reconstruct(full))


def test_impute_vectors_matches_impute_one_vector_at_a_time():
    model = _pca_vector_model()
    mask = _mask(12, [2, 7])
    vectors = np.random.RandomState(4).rand(5, mask.sum())
    imputed = model.impute_vectors(vectors, mask)
    assert imputed.shape == (5, 12)
    for v, row in zip(vectors, imputed):
        assert_allclose(model.impute(v, mask), row)


def test_impute_returns_a_vector_in_the_span_of_the_active_components():
    model = _pca_vector_model().trim_components(3)
    mask = _mask(12, [0, 1])
    imputed = model.impute(np.random.RandomState(5).rand(10), mask)
    weights = model.project(imputed)
    assert weights.shape == (3,)
    assert_allclose(model.instance(weights), imputed)


def test_impute_recovers_a_missing_feature_that_the_model_ties_to_the_others():
    # every sample has x[1] == 2 * x[0]: PCA finds the single direction (1, 2) / sqrt(5)
    t = np.linspace(-1, 1, 30)
    model = PCAVectorModel(np.c_[t, 2 * t])
    assert model.n_components == 1
    imputed = model.impute(np.array([0.5]), np.array([True, False]))
    # the missing feature is the mean (0) in the projection, so the weight is 0.5 / sqrt(5)
    # onto the direction (1, 2) / sqrt(5): the imputed vector is (0.1, 0.2) away from a
    # perfect (0.5, 1.0) but points along the correct direction
    assert_allclose(imputed[1] / imputed[0], 2.0)


def test_impute_checks_the_mask_and_the_vectors():
    model = _pca_vector_model()
    mask = _mask(12, [0])
    with raises(ValueError):
        model.impute(np.zeros(11), np.ones(12, dtype=int))  # not a boolean mask
    with raises(ValueError):
        model.impute(np.zeros(11), mask[:-1])  # wrong length
    with raises(ValueError):
        model.impute(np.zeros(10), mask)  # 10 features, mask has 11 True
    with raises(ValueError):
        model.impute_vectors(np.zeros((2, 3, 11)), mask)  # not 2D


def test_pca_model_impute_a_partial_instance():
    rng = np.random.RandomState(6)
    shapes = [PointCloud(rng.rand(4, 2)) for _ in range(15)]
    model = PCAModel(shapes)
    # the last point is missing: features are (x0, y0, x1, y1, ...)
    mask = np.array([True] * 6 + [False] * 2)
    partial = PointCloud(rng.rand(3, 2))
    imputed = model.impute(partial, mask)
    assert isinstance(imputed, PointCloud) and imputed.n_points == 4
    filled = np.concatenate([partial.as_vector(), model.mean().as_vector()[~mask]])
    assert_allclose(imputed.as_vector(), model.reconstruct_vector(filled))


def test_the_instances_of_a_model_of_instances_are_the_callers():
    # the mean and a component without the mean are made from the memory of the model: what is given out has its
    # own (the mean shared it, and changing it changed the model; the component could not be changed)
    rng = np.random.RandomState(2)
    model = PCAModel([PointCloud(rng.rand(4, 2)) for _ in range(5)])
    mean_before = np.array(model.mean_vector)
    component_before = np.array(model.components[0])
    mean = model.mean()
    mean.points[0, 0] += 1
    component = model.component(0, with_mean=False)
    component.points[0, 0] += 1
    assert_allclose(model.mean_vector, mean_before)
    assert_allclose(model.components[0], component_before)


def test_a_vector_model_gives_its_memory_read_only():
    model = PCAVectorModel(np.random.RandomState(3).rand(5, 3))
    assert not model.mean().flags.writeable
    assert not model.component(0, with_mean=False).flags.writeable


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
    # the three old components, the ten new samples about their mean (9
    # directions) and the change of mean span all d = 12 dimensions: no noise
    # is left
    assert model.n_components == d
    assert model.noise_variance() == 0.0
    # a model with dimensions left over spreads the trimmed variance over them
    small = PCAVectorModel(X[:30].copy())
    small.trim_components_inplace(3)
    small.increment_inplace(X[30:33], forgetting_factor=f)
    assert small.n_components == 3 + 2 + 1
    assert_allclose(
        small.noise_variance(),
        (small.original_variance() - small.variance()) / (d - small.n_components),
    )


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
