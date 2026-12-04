"""Writes old_models_<version>.pkl: PCA models pickled by an older menpo, with what that menpo said about them, for
test_old_pickles.py. Run it with the old menpo installed (it is not a test):

    python make_old_pickles.py

The answers are plain arrays and numbers, so the test needs no menpo of that version to read them.
"""

import pickle
from pathlib import Path

import numpy as np

import menpo
from menpo.image import MaskedImage
from menpo.model import PCAModel, PCAVectorModel
from menpo.shape import PointCloud


def answers(model, weights, vector_model=False):
    instance = model.instance(weights)
    return {
        "n_components": model.n_active_components,
        "components": np.array(model.components),
        "eigenvalues": np.array(model.eigenvalues),
        "mean": np.array(model.mean() if vector_model else model.mean().as_vector()),
        "noise_variance": float(model.noise_variance()),
        "instance": np.array(instance if vector_model else instance.as_vector()),
    }


rng = np.random.RandomState(0)
vectors = PCAVectorModel(rng.rand(6, 5))
# what menpofit's fitters did to the models they were given
vectors.n_active_components = 2
shapes = PCAModel([PointCloud(rng.rand(4, 2)) for _ in range(6)])
shapes.n_active_components = 2
# all components active
images = PCAModel([MaskedImage(rng.rand(1, 4, 4)) for _ in range(6)])

models = {"vectors": vectors, "shapes": shapes, "images": images}
expected = {
    "vectors": answers(vectors, [1.0, -1.0], vector_model=True),
    "shapes": answers(shapes, [1.0, -1.0]),
    "images": answers(images, [1.0, -1.0]),
}
path = Path(__file__).with_name("old_models_{}.pkl".format(menpo.__version__))
with open(path, "wb") as f:
    pickle.dump({"models": models, "expected": expected}, f, protocol=4)
print("wrote", path)
