from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from typing_extensions import TypeVar

    #: What the instances of a model are: ``ndarray`` for the vector models (the default, so a bare
    #: ``LinearVectorModel`` is a model of vectors), the class of its template for a model of :map:`Vectorizable`
    #: objects (a ``PCAModel[PointCloud]`` is a ``PCAVectorModel[PointCloud]``).
    InstanceT = TypeVar("InstanceT", default=NDArray[Any])
else:
    from typing import TypeVar

    InstanceT = TypeVar("InstanceT")


class InstanceConversions(Generic[InstanceT]):
    # How a model turns its vectors into its instances and back. The instances of a vector model (the linear, PCA
    # and GMRF vector models) are its vectors; VectorizableBackedModel, which goes before the vector model in the
    # bases of a model of Vectorizable objects, overrides these to build objects like its template.

    def _as_instance(
        self, vector: NDArray[Any], like: InstanceT | None = None
    ) -> InstanceT:
        # An instance of the model from one of its vectors (`like`, if given, is the instance it was made from).
        return cast("InstanceT", vector)

    def _as_vector(self, instance: InstanceT) -> NDArray[Any]:
        # The vector of an instance of the model: the inverse of _as_instance.
        return np.asarray(instance)

    def _adopt_template(self, instance: InstanceT) -> None:
        # Told the instance a constructor was given (a mean), for a model of instances to build its own from: a
        # vector model has nothing to keep.
        pass
