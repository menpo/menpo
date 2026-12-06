"""PCA models pickled by older menpo load as the models they were, with what that menpo said about them
(data/make_old_pickles.py wrote the files). Before 0.13 a model had "active" components, a view of the first
n_active_components of the ones it kept, which menpofit's fitters set; a model loads trimmed to them."""

import pickle
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.image import MaskedImage
from menpo.model import PCAModel, PCAVectorModel
from menpo.shape import PointCloud

DATA = Path(__file__).with_name("data")
VERSIONS = ["0.11.0", "0.12.1"]


def _load(version):
    with open(DATA / "old_models_{}.pkl".format(version), "rb") as f:
        return pickle.load(f)


def _vector(x):
    return x if isinstance(x, np.ndarray) else x.as_vector()


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "name, cls, instance_cls",
    [
        ("vectors", PCAVectorModel, np.ndarray),
        ("shapes", PCAModel, PointCloud),
        ("images", PCAModel, MaskedImage),
    ],
)
def test_an_old_model_loads_as_the_model_it_was(version, name, cls, instance_cls):
    loaded = _load(version)
    model, expected = loaded["models"][name], loaded["expected"][name]
    assert type(model) is cls
    assert model.n_components == expected["n_components"]
    assert_allclose(model.components, expected["components"])
    assert_allclose(model.eigenvalues, expected["eigenvalues"])
    # the old menpo's noise variance was the mean of the eigenvalues of the components that were not active; it
    # is now the Probabilistic PCA estimate, their sum over the n_features - n_components dimensions not spanned
    n_left_out = model._trimmed_eigenvalues.size
    assert_allclose(
        model.noise_variance(),
        expected["noise_variance"]
        * n_left_out
        / (model.n_features - model.n_components),
    )
    mean = model.mean()
    assert isinstance(mean, instance_cls)
    assert_allclose(_vector(mean), expected["mean"])
    instance = model.instance([1.0, -1.0])
    assert isinstance(instance, instance_cls)
    assert_allclose(_vector(instance), expected["instance"])


@pytest.mark.parametrize("version", VERSIONS)
def test_an_old_model_has_no_state_of_the_old_api(version):
    for model in _load(version)["models"].values():
        assert "_n_active_components" not in model.__dict__


@pytest.mark.parametrize("version", VERSIONS)
def test_an_old_model_keeps_the_rules_of_a_model(version):
    # it gives its arrays out read-only, and its instances are the caller's, as a model built now does
    model = _load(version)["models"]["shapes"]
    for array in (model.components, model.eigenvalues, model.mean_vector):
        assert not array.flags.writeable
    mean = model.mean()
    mean.points[0, 0] += 1  # the mean is the caller's
    assert_allclose(
        model.mean().as_vector(), _load(version)["expected"]["shapes"]["mean"]
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_an_old_model_pickles_again_as_a_model_of_now(version):
    model = _load(version)["models"]["shapes"]
    again = pickle.loads(pickle.dumps(model))
    assert "_n_active_components" not in again.__dict__
    assert again.n_components == model.n_components
    assert_allclose(
        again.instance([1.0, -1.0]).as_vector(), model.instance([1.0, -1.0]).as_vector()
    )
