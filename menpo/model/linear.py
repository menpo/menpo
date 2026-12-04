from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, cast

import numpy as np

from menpo.base import Copyable, describe

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from typing_extensions import TypeVar

    #: What the instances of a linear model are: ``ndarray`` for the vector models (the default, so a bare
    #: ``LinearVectorModel`` is a model of vectors), the class of its template for a model of :map:`Vectorizable`
    #: objects (a ``PCAModel[PointCloud]`` is a ``PCAVectorModel[PointCloud]``).
    InstanceT = TypeVar("InstanceT", default=NDArray[Any])
else:
    from typing import TypeVar

    InstanceT = TypeVar("InstanceT")

# The arrays of a model are never written to: the methods that change a model
# (the ones whose names end in _inplace) give it new arrays. So a model made by
# PCAVectorModel.trim_components(), which shares the arrays of the model it came from,
# can not change it and is not changed by it.


def _read_only(array: NDArray[Any]) -> NDArray[Any]:
    # A view of `array` that can not be written to: for handing out the memory of
    # a model (or sharing it with another model) without it being changed by
    # accident. The array itself is untouched.
    view = array.view()
    view.flags.writeable = False
    return view


def _as_components(array: NDArray[Any], like: NDArray[Any]) -> NDArray[Any]:
    # New components from a result (e.g. of a QR decomposition): C-contiguous,
    # as the components are everywhere else, and of the dtype of the old ones
    return np.ascontiguousarray(array, dtype=like.dtype)


class LinearVectorModel(Copyable, Generic[InstanceT]):
    r"""
    A Linear Model contains a matrix of vector components, each component
    vector being made up of `features`.

    The methods that take or give an instance of the model (:meth:`instance`,
    :meth:`component`, :meth:`project`, :meth:`reconstruct`, :meth:`impute`,
    :meth:`project_out`) work on vectors here; each has a ``*_vector``
    twin that always does. A model of :map:`Vectorizable` objects (see
    :map:`VectorizableBackedModel`) gives and takes those objects instead, which
    the type parameter says: a ``PCAModel[PointCloud]`` is a
    ``LinearVectorModel[PointCloud]``.

    Parameters
    ----------
    components : ``(n_components, n_features)`` `ndarray`
        The components array.
    """

    def _as_instance(
        self, vector: NDArray[Any], like: InstanceT | None = None
    ) -> InstanceT:
        # An instance of the model from one of its vectors (`like`, if given, is the instance it was made from).
        # The instances of a vector model are its vectors; the models of Vectorizable objects build objects.
        return cast("InstanceT", vector)

    def _as_vector(self, instance: InstanceT) -> NDArray[Any]:
        # The vector of an instance of the model: the inverse of _as_instance.
        return np.asarray(instance)

    def _adopt_template(self, instance: InstanceT) -> None:
        # Told the instance a constructor was given (a mean), for a model of instances to build its own from: a
        # vector model has nothing to keep.
        pass

    def __str__(self) -> str:
        return describe(
            self, {"n_components": self.n_components, "n_features": self.n_features}
        )

    def __init__(self, components: NDArray[Any]) -> None:
        self._components = components  # getter/setter variable

    @property
    def n_components(self) -> int:
        r"""
        The number of bases of the model.

        :type: `int`
        """
        return self._components.shape[0]

    @property
    def n_features(self) -> int:
        r"""
        The number of elements in each linear component.

        :type: `int`
        """
        return self.components.shape[-1]

    @property
    def components(self) -> NDArray[Any]:
        r"""
        The components matrix of the linear model. This is a read-only view
        of the memory of the model, not a copy: it can not be written to (to
        change the components see :meth:`orthonormalize_inplace`), and it shows
        any change that is made to the model.

        :type: ``(n_available_components, n_features)`` `ndarray`
        """
        return _read_only(self._components)

    def component(self, index: int) -> InstanceT:
        r"""
        A particular component of the model.

        Parameters
        ----------
        index : `int`
            The component that is to be returned.

        Returns
        -------
        component : ``(n_features,)`` `ndarray` or instance
            The component (an instance, for a model of instances).
        """
        return self._as_instance(self.component_vector(index))

    def component_vector(self, index: int) -> NDArray[Any]:
        r"""
        A particular component of the model, in vectorized form.

        Parameters
        ----------
        index : `int`
            The component that is to be returned.

        Returns
        -------
        component_vector : ``(n_features,)`` `ndarray`
            The component vector.
        """
        return self.components[index]

    def instance(self, weights: NDArray[Any] | list[Any]) -> InstanceT:
        r"""
        Creates a new instance of the model by weighting together the
        components.

        Parameters
        ----------
        weights : ``(n_weights,)`` `ndarray` or `list`
            The weightings for the first `n_weights` components that should be
            used.

            ``weights[j]`` is the linear contribution of the j'th principal
            component to the instance vector.

        Returns
        -------
        instance : ``(n_features,)`` `ndarray` or instance
            The instance for the weighting provided.
        """
        return self._as_instance(self.instance_vector(weights))

    def instance_vector(self, weights: NDArray[Any] | list[Any]) -> NDArray[Any]:
        r"""
        Creates a new vector instance of the model by weighting together the
        components. See :meth:`instance`.

        Parameters
        ----------
        weights : ``(n_weights,)`` `ndarray` or `list`
            The weightings for the first `n_weights` components that should be
            used.

        Returns
        -------
        vector : ``(n_features,)`` `ndarray`
            The instance vector for the weighting provided.
        """
        # just call the plural version and adapt
        weights = np.asarray(weights)  # if eg a list is provided
        return self.instance_vectors(weights[None, :]).flatten()

    def instance_vectors(self, weights: NDArray[Any]) -> NDArray[Any]:
        """
        Creates new vectorized instances of the model using all the components
        of the linear model.

        Parameters
        ----------
        weights : ``(n_vectors, n_weights)`` `ndarray` or `list` of `lists`
            The weightings for all components of the linear model. All
            components will be used to produce the instance.

            ``weights[i, j]`` is the linear contribution of the j'th
            principal component to the i'th instance vector produced.

        Raises
        ------
        ValueError
            If n_weights > n_available_components

        Returns
        -------
        vectors : ``(n_vectors, n_features)`` `ndarray`
            The instance vectors for the weighting provided.
        """
        weights = np.asarray(weights)  # if eg a list is provided
        n_instances, n_weights = weights.shape
        if not n_weights == self.n_components:
            raise ValueError(
                "Number of weightings has to match number of available "
                "components = {}".format(self.n_components)
            )
        return self._instance_vectors_for_full_weights(weights)

    def _instance_vectors_for_full_weights(
        self, full_weights: NDArray[Any]
    ) -> NDArray[Any]:
        return np.dot(full_weights, self.components)

    def project(self, instance: InstanceT) -> NDArray[Any]:
        """
        Projects the `instance` onto the model, retrieving the optimal
        linear reconstruction weights.

        Parameters
        ----------
        instance : ``(n_features,)`` `ndarray` or instance
            A novel instance.

        Returns
        -------
        weights : ``(n_components,)`` `ndarray`
            A vector of optimal linear weights.
        """
        return self.project_vector(self._as_vector(instance))

    def project_vector(self, vector: NDArray[Any]) -> NDArray[Any]:
        """
        Projects the `vector` onto the model, retrieving the optimal
        linear reconstruction weights. See :meth:`project`.

        Parameters
        ----------
        vector : ``(n_features,)`` `ndarray`
            A vectorized novel instance.

        Returns
        -------
        weights : ``(n_components,)`` `ndarray`
            A vector of optimal linear weights.
        """
        return self.project_vectors(vector[None, :]).flatten()

    def project_vectors(self, vectors: NDArray[Any]) -> NDArray[Any]:
        """
        Projects each of the `vectors` onto the model, retrieving
        the optimal linear reconstruction weights for each instance.

        Parameters
        ----------
        vectors : ``(n_samples, n_features)`` `ndarray`
            Array of vectorized novel instances.

        Returns
        -------
        weights : ``(n_samples, n_components)`` `ndarray`
            The matrix of optimal linear weights.
        """
        return np.dot(vectors, self.components.T)

    def reconstruct(self, instance: InstanceT) -> InstanceT:
        """
        Project an `instance` onto the linear space and rebuild from the weights
        found.

        Parameters
        ----------
        instance : ``(n_features, )`` `ndarray` or instance
            A novel instance to project.

        Returns
        -------
        reconstructed : ``(n_features,)`` `ndarray` or instance
            The reconstruction (an instance like `instance`, for a model of
            instances).
        """
        vector = self.reconstruct_vector(self._as_vector(instance))
        return self._as_instance(vector, like=instance)

    def reconstruct_vector(self, vector: NDArray[Any]) -> NDArray[Any]:
        """
        Project a `vector` onto the linear space and rebuild from the weights
        found. See :meth:`reconstruct`.

        Parameters
        ----------
        vector : ``(n_features, )`` `ndarray`
            A vectorized novel instance to project.

        Returns
        -------
        reconstructed : ``(n_features,)`` `ndarray`
            The reconstructed vector.
        """
        return self.reconstruct_vectors(vector[None, :]).flatten()

    def reconstruct_vectors(self, vectors: NDArray[Any]) -> NDArray[Any]:
        """
        Projects the `vectors` onto the linear space and rebuilds vectors from
        the weights found.

        Parameters
        ----------
        vectors : ``(n_vectors, n_features)`` `ndarray`
            A set of vectors to project.

        Returns
        -------
        reconstructed : ``(n_vectors, n_features)`` `ndarray`
            The reconstructed vectors.
        """
        return self.instance_vectors(self.project_vectors(vectors))

    def _check_impute_args(
        self, vectors: NDArray[Any], mask: NDArray[Any]
    ) -> tuple[Any, ...]:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (self.n_features,):
            raise ValueError(
                "mask must be a boolean array of shape (n_features,) = "
                "({},), got dtype {} and shape {}".format(
                    self.n_features, mask.dtype, mask.shape
                )
            )
        vectors = np.asarray(vectors)
        n_available = int(mask.sum())
        if vectors.ndim != 2 or vectors.shape[1] != n_available:
            raise ValueError(
                "vectors must have shape (n_vectors, n_available_features) = "
                "(n_vectors, {}) where mask is True, got {}".format(
                    n_available, vectors.shape
                )
            )
        return vectors, mask

    def impute(self, instance: InstanceT, mask: NDArray[Any]) -> InstanceT:
        """
        Imputes the features of `instance` that are missing: the weights are
        found from the features that are available, and the whole instance is
        rebuilt from them.

        The missing features are taken to be zero (the mean, for a model with
        a mean), so this is the same as filling them in with that value and
        calling :meth:`reconstruct`. It is a simple method: the weights are
        biased towards zero by the missing features.

        Parameters
        ----------
        instance : ``(n_available_features,)`` `ndarray` or instance
            The available features of an instance (the vector of an instance
            that has only those), in the order of the ``True`` entries of
            `mask`.
        mask : ``(n_features,)`` `bool ndarray`
            ``True`` where a feature is available in `instance`.

        Returns
        -------
        imputed : ``(n_features,)`` `ndarray` or instance
            The imputed instance, with all the features of the model.

        Raises
        ------
        ValueError
            If `mask` is not a boolean array of length ``n_features``, or
            `instance` does not have as many features as `mask` has ``True``
            entries.
        """
        return self._as_instance(self.impute_vector(self._as_vector(instance), mask))

    def impute_vector(self, vector: NDArray[Any], mask: NDArray[Any]) -> NDArray[Any]:
        """
        Imputes the features of `vector` that are missing. See :meth:`impute`.

        Parameters
        ----------
        vector : ``(n_available_features,)`` `ndarray`
            The available features of a vector, in the order of the ``True``
            entries of `mask`.
        mask : ``(n_features,)`` `bool ndarray`
            ``True`` where a feature is available in `vector`.

        Returns
        -------
        imputed : ``(n_features,)`` `ndarray`
            The imputed vector.
        """
        return self.impute_vectors(np.asarray(vector)[None, :], mask).flatten()

    def impute_vectors(self, vectors: NDArray[Any], mask: NDArray[Any]) -> NDArray[Any]:
        """
        Imputes the missing features of each of the `vectors`. See
        :meth:`impute`.

        Parameters
        ----------
        vectors : ``(n_vectors, n_available_features)`` `ndarray`
            The available features of each vector, in the order of the
            ``True`` entries of `mask`.
        mask : ``(n_features,)`` `bool ndarray`
            ``True`` where a feature is available in `vectors`.

        Returns
        -------
        imputed : ``(n_vectors, n_features)`` `ndarray`
            The imputed vectors.

        Raises
        ------
        ValueError
            If `mask` is not a boolean array of length ``n_features``, or
            `vectors` does not have as many columns as `mask` has ``True``
            entries.
        """
        vectors, mask = self._check_impute_args(vectors, mask)
        weights = np.dot(vectors, self.components[:, mask].T)
        return self.instance_vectors(weights)

    def project_out(self, instance: InstanceT) -> InstanceT:
        """
        Returns a version of `instance` where all the basis of the model have
        been projected out.

        Parameters
        ----------
        instance : ``(n_features,)`` `ndarray` or instance
            A novel instance.

        Returns
        -------
        projected_out : ``(n_features,)`` `ndarray` or instance
            A copy of `instance` with all basis of the model projected out.
        """
        vector = self.project_out_vector(self._as_vector(instance))
        return self._as_instance(vector, like=instance)

    def project_out_vector(self, vector: NDArray[Any]) -> NDArray[Any]:
        """
        Returns a version of `vector` where all the basis of the model have
        been projected out. See :meth:`project_out`.

        Parameters
        ----------
        vector : ``(n_features,)`` `ndarray`
            A novel vector.

        Returns
        -------
        projected_out : ``(1, n_features)`` `ndarray`
            A copy of `vector` with all basis of the model projected out.
        """
        return self.project_out_vectors(vector[None, :])

    def project_out_vectors(self, vectors: NDArray[Any]) -> NDArray[Any]:
        """
        Returns a version of `vectors` where all the basis of the model have
        been projected out.

        Parameters
        ----------
        vectors : ``(n_vectors, n_features)`` `ndarray`
            A matrix of novel vectors.

        Returns
        -------
        projected_out : ``(n_vectors, n_features)`` `ndarray`
            A copy of `vectors` with all basis of the model projected out.
        """
        weights = self.project_vectors(vectors)
        return vectors - self._instance_vectors_for_full_weights(weights)

    def orthonormalize_inplace(self) -> None:
        r"""
        Enforces that this model's components are orthonormalized,
        s.t. ``component_vector(i).dot(component_vector(j) = dirac_delta``.

        This model gets new components; the array it had is not written to.
        The QR decomposition needs several times the memory of the components
        while it runs.
        """
        Q = np.linalg.qr(self.components.T)[0].T
        self._components = _as_components(Q, like=self._components)

    # TODO: Investigate the meaning and consequences of trying to
    # orthonormalize two identical vectors
    def orthonormalize_against_inplace(
        self, linear_model: LinearVectorModel[Any]
    ) -> None:
        r"""
        Enforces that the union of this model's components and another are
        both mutually orthonormal.

        Both models keep its number of components unchanged or else a value
        error is raised.

        Both models get new components; the arrays they had are not written to.

        Parameters
        ----------
        linear_model : :class:`LinearVectorModel`
            A second linear model to orthonormalize this against.

        Raises
        ------
        ValueError
            The number of features must be greater or equal than the sum of the
            number of components in both linear models ({} < {})
        """
        n_components_sum = self.n_components + linear_model.n_components
        if not self.n_features >= n_components_sum:
            raise ValueError(
                "The number of features must be greater or equal than the "
                "sum of the number of components in both linear models ({} < "
                "{})".format(self.n_features, n_components_sum)
            )
        # take the QR decomposition of the model components
        Q = (
            np.linalg.qr(np.hstack((linear_model._components.T, self._components.T)))[0]
        ).T
        # set the orthonormalized components of the model being passed
        linear_model._components = _as_components(
            Q[: linear_model.n_components, :], like=linear_model._components
        )
        # set the orthonormalized components of this model
        self._components = _as_components(
            Q[linear_model.n_components :, :], like=self._components
        )


class MeanLinearVectorModel(LinearVectorModel[InstanceT]):
    r"""
    A Linear Model containing a matrix of vector components, each component
    vector being made up of `features`. The model additionally has a mean
    component which is handled accordingly when either:

    1. A component of the model is selected
    2. A projection operation is performed

    Parameters
    ----------
    components : ``(n_components, n_features)`` `ndarray`
        The components array.
    mean : ``(n_features,)`` `ndarray`
        The mean vector.
    """

    def __init__(self, components: NDArray[Any], mean: NDArray[Any]) -> None:
        super(MeanLinearVectorModel, self).__init__(components)
        self._mean = mean

    def mean(self) -> InstanceT:
        r"""
        Return the mean of the model. For a vector model it is a read-only
        view of the memory of the model, not a copy; an instance of a model of
        instances has memory of its own.

        :type: `ndarray` or instance
        """
        return self._as_instance(self.mean_vector)

    @property
    def mean_vector(self) -> NDArray[Any]:
        r"""
        Return the mean of the model as a 1D vector: a read-only view of the
        memory of the model, not a copy.

        :type: `ndarray`
        """
        return _read_only(self._mean)

    def component(
        self, index: int, with_mean: bool = True, scale: float = 1.0
    ) -> InstanceT:
        r"""
        A particular component of the model.

        Parameters
        ----------
        index : `int`
            The component that is to be returned
        with_mean : `bool`, optional
            If ``True``, the component will be blended with the mean before
            being returned. If not, the component is returned on it's own.
        scale : `float`, optional
            A scale factor that should be directly applied to the component.
            Only valid in the case where ``with_mean == True``.

        Returns
        -------
        component : ``(n_features,)`` `ndarray` or instance
            The component.
        """
        return self._as_instance(
            self.component_vector(index, with_mean=with_mean, scale=scale)
        )

    def component_vector(
        self, index: int, with_mean: bool = True, scale: float = 1.0
    ) -> NDArray[Any]:
        r"""
        A particular component of the model, in vectorized form.

        Parameters
        ----------
        index : `int`
            The component that is to be returned
        with_mean : `bool`, optional
            If ``True``, the component will be blended with the mean vector
            before being returned. If not, the component is returned on it's
            own.
        scale : `float`, optional
            A scale factor that should be directly applied to the component.
            Only valid in the case where ``with_mean == True``.

        Returns
        -------
        component_vector : ``(n_features,)`` `ndarray`
            The component vector.
        """
        if with_mean:
            return (scale * self.components[index]) + self._mean
        else:
            return self.components[index]

    def project_vectors(self, vectors: NDArray[Any]) -> NDArray[Any]:
        """
        Projects each of the `vectors` onto the model, retrieving
        the optimal linear reconstruction weights for each instance.

        Parameters
        ----------
        vectors : ``(n_samples, n_features)`` `ndarray`
            Array of vectorized novel instances.

        Returns
        -------
        projected : ``(n_samples, n_components)`` `ndarray`
            The matrix of optimal linear weights.
        """
        X = vectors - self._mean
        return np.dot(X, self.components.T)

    def impute_vectors(self, vectors: NDArray[Any], mask: NDArray[Any]) -> NDArray[Any]:
        """
        Imputes the missing features of each of the `vectors`. The missing
        features are taken to be the mean, so this is the same as filling them
        in with the mean and calling :meth:`reconstruct_vectors`. See
        :meth:`LinearVectorModel.impute`.

        Parameters
        ----------
        vectors : ``(n_vectors, n_available_features)`` `ndarray`
            The available features of each vector, in the order of the
            ``True`` entries of `mask`.
        mask : ``(n_features,)`` `bool ndarray`
            ``True`` where a feature is available in `vectors`.

        Returns
        -------
        imputed : ``(n_vectors, n_features)`` `ndarray`
            The imputed vectors.

        Raises
        ------
        ValueError
            If `mask` is not a boolean array of length ``n_features``, or
            `vectors` does not have as many columns as `mask` has ``True``
            entries.
        """
        vectors, mask = self._check_impute_args(vectors, mask)
        weights = np.dot(vectors - self._mean[mask], self.components[:, mask].T)
        return self.instance_vectors(weights)

    def project_out_vectors(self, vectors: NDArray[Any]) -> NDArray[Any]:
        """
        Returns a version of `vectors` where all the bases of the model have
        been projected out.

        Parameters
        ----------
        vectors : ``(n_vectors, n_features)`` `ndarray`
            A matrix of novel vectors.

        Returns
        -------
        projected_out : ``(n_vectors, n_features)`` `ndarray`
            A copy of `vectors` with all bases of the model projected out.
        """
        weights = self.project_vectors(vectors)
        # We don't add the mean back, in fact the residual is defined as
        # the mean subtracted.
        return (vectors - self._mean[None, ...]) - np.dot(weights, self.components)

    def _instance_vectors_for_full_weights(
        self, full_weights: NDArray[Any]
    ) -> NDArray[Any]:
        # the instances of the components (LinearVectorModel's), plus the mean
        return np.dot(full_weights, self.components) + self._mean


# TODO: Deprecate in 0.7.0
# These have been maintained for backwards compatibility
LinearModel = LinearVectorModel
MeanLinearModel = MeanLinearVectorModel
