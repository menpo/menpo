from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.base import Vectorizable

#: The class of the instances of a model of :map:`Vectorizable` objects (``PointCloud`` for a model of shapes). A bare
#: ``PCAModel`` means ``PCAModel[Any]``, a model of any of them.
VectorizableT = TypeVar("VectorizableT", bound="Vectorizable")


class VectorizableBackedModel(Generic[VectorizableT]):
    r"""
    Mixin that makes a vector model (a linear, PCA or GMRF model) a model of
    :map:`Vectorizable` objects: its methods that take or give an instance
    (``instance``, ``component``, ``mean``, ``project``, ``reconstruct``,
    ``mahalanobis_distance``...) take and give objects like its template rather
    than vectors. It goes before the vector model in the bases, which it shares
    its type parameter with::

        class PCAModel(VectorizableBackedModel[T], PCAVectorModel[T]): ...
        class GMRFModel(VectorizableBackedModel[T], GMRFVectorModel[T]): ...

    The constructor takes an instance of :map:`Vectorizable`. This is used for
    all conversions to and from numpy vectors and instances.

    Parameters
    ----------
    template_instance : :map:`Vectorizable`
        The template instance.

    Notes
    -----
    .. versionchanged:: 0.13
        The methods that take or give instances belong to the linear models
        (:map:`LinearVectorModel` and its subclasses), which this mixin turns
        into models of instances. Before this release the mixin had them
        itself, and a model had to override the ones of the linear model.
    """

    def __init__(self, template_instance: VectorizableT) -> None:
        self.template_instance = template_instance

    def _as_instance(
        self, vector: NDArray[Any], like: VectorizableT | None = None
    ) -> VectorizableT:
        # An object like `like` (else the template) from a vector of the model. A read-only vector is the memory of
        # the model (its mean, a component): the object gets a copy, as it may share the vector it is built from.
        if not vector.flags.writeable:
            vector = vector.copy()
        return (self.template_instance if like is None else like).from_vector(vector)

    def _as_vector(self, instance: VectorizableT) -> NDArray[Any]:
        return instance.as_vector()

    def _adopt_template(self, instance: VectorizableT) -> None:
        # the classmethod constructors of the linear models hand over the instance they were given (the mean)
        self.template_instance = instance
