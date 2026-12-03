from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from menpo.base import Vectorizable, describe, doc_inherit, name_of_callable
from menpo.math import as_matrix, ipca, pca, pcacov
from menpo.visualize import print_progress

from .linear import MeanLinearVectorModel, _as_components, _read_only
from .vectorizable import VectorizableBackedModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

    from menpo.base import LazyList
    from menpo.model.linear import LinearVectorModel
    from menpo.visualize.base import Renderer
    from menpo.visualize.types import (
        Colours,
        FigureId,
        FigureSize,
        FontName,
        FontWeight,
        MarkerStyle,
    )


class PCAVectorModel(MeanLinearVectorModel):
    r"""
    A :map:`MeanLinearModel` where components are Principal Components.

    Principal Component Analysis (PCA) by eigenvalue decomposition of the
    data's scatter matrix. For details of the implementation of PCA, see
    :map:`pca`.

    Parameters
    ----------
    samples : `ndarray` or `list` or `iterable` of `ndarray`
        List or iterable of numpy arrays to build the model from, or an
        existing data matrix.
    centre : `bool`, optional
        When ``True`` (default) PCA is performed after mean centering the data.
        If ``False`` the data is assumed to be centred, and the mean will be
        ``0``.
    n_samples : `int`, optional
        If provided then ``samples`` must be an iterator that yields
        ``n_samples``. If not provided then samples has to be a `list` (so we
        know how large the data matrix needs to be).
    max_n_components : `int`, optional
        The maximum number of components to keep in the model. Any components
        above and beyond this one are discarded.
    inplace : `bool`, optional
        If ``True`` the data matrix is modified in place. Otherwise, the data
        matrix is copied.

    Notes
    -----
    The arrays of a model (components, eigenvalues, mean) are never written
    to. The methods whose names end in ``_inplace`` change the model by giving
    it new arrays, and return ``None``; every other method leaves the model as
    it is. So :meth:`trim_components`, which returns a model that shares the arrays
    of this one, is free, and the two can never change each other.
    """

    def __init__(
        self,
        samples: NDArray[Any] | Sequence[Any] | LazyList,
        centre: bool = True,
        n_samples: int | None = None,
        max_n_components: int | None = None,
        inplace: bool = True,
        verbose: bool = False,
    ) -> None:
        # Generate data matrix
        data, self.n_samples = self._data_to_matrix(samples, n_samples, verbose)

        # Compute pca
        e_vectors, e_values, mean = pca(data, centre=centre, inplace=inplace)

        # The call to __init__ of MeanLinearModel is done in here
        self._constructor_helper(
            eigenvalues=e_values,
            eigenvectors=e_vectors,
            mean=mean,
            centred=centre,
            max_n_components=max_n_components,
        )

    @classmethod
    def init_from_covariance_matrix(
        cls,
        C: NDArray[Any],
        mean: NDArray[Any],
        n_samples: int,
        centred: bool = True,
        is_inverse: bool = False,
        max_n_components: int | None = None,
    ) -> PCAVectorModel:
        r"""
        Build the Principal Component Analysis (PCA) by eigenvalue
        decomposition of the provided covariance/scatter matrix. For details
        of the implementation of PCA, see :map:`pcacov`.

        Parameters
        ----------
        C : ``(n_features, n_features)`` `ndarray` or `scipy.sparse`
            The Covariance/Scatter matrix. If it is a precision matrix (inverse
            covariance), then set `is_inverse=True`.
        mean : ``(n_features, )`` `ndarray`
            The mean vector.
        n_samples : `int`
            The number of samples used to generate the covariance matrix.
        centred : `bool`, optional
            When ``True`` we assume that the data were centered before
            computing the covariance matrix.
        is_inverse : `bool`, optional
            It ``True``, then it is assumed that `C` is a precision matrix (
            inverse covariance). Thus, the eigenvalues will be inverted. If
            ``False``, then it is assumed that `C` is a covariance matrix.
        max_n_components : `int`, optional
            The maximum number of components to keep in the model. Any
            components above and beyond this one are discarded.
        """
        # Compute pca on covariance
        e_vectors, e_values = pcacov(C, is_inverse=is_inverse)

        # Create new pca instance
        model = cls.__new__(cls)
        model.n_samples = n_samples

        # The call to __init__ of MeanLinearModel is done in here
        model._constructor_helper(
            eigenvalues=e_values,
            eigenvectors=e_vectors,
            mean=mean,
            centred=centred,
            max_n_components=max_n_components,
        )
        return model

    @classmethod
    def init_from_components(
        cls,
        components: NDArray[Any],
        eigenvalues: NDArray[Any],
        mean: NDArray[Any],
        n_samples: int,
        centred: bool,
        max_n_components: int | None = None,
    ) -> PCAVectorModel:
        r"""
        Build the Principal Component Analysis (PCA) using the provided
        components (eigenvectors) and eigenvalues.

        Parameters
        ----------
        components : ``(n_components, n_features)`` `ndarray`
            The eigenvectors to be used.
        eigenvalues : ``(n_components, )`` `ndarray`
            The corresponding eigenvalues.
        mean : ``(n_features, )`` `ndarray`
            The mean vector.
        n_samples : `int`
            The number of samples used to generate the eigenvectors.
        centred : `bool`
            When ``True`` we assume that the data were centered before
            computing the eigenvectors.
        max_n_components : `int`, optional
            The maximum number of components to keep in the model. Any
            components above and beyond this one are discarded.
        """
        # This is a bit of a filthy trick that by rights should not be done,
        # but we want to have these nice static constructors so we are living
        # with the shame (create an empty object instance which we fill in).
        model = cls.__new__(cls)
        model.n_samples = n_samples

        # The call to __init__ of MeanLinearModel is done in here
        model._constructor_helper(
            eigenvalues=eigenvalues,
            eigenvectors=components,
            mean=mean,
            centred=centred,
            max_n_components=max_n_components,
        )
        return model

    def _constructor_helper(
        self,
        eigenvalues: NDArray[Any],
        eigenvectors: NDArray[Any],
        mean: NDArray[Any],
        centred: bool,
        max_n_components: float | None,
    ) -> None:
        # if covariance is not centred, mean must be zeros.
        if centred:
            MeanLinearVectorModel.__init__(self, eigenvectors, mean)
        else:
            MeanLinearVectorModel.__init__(
                self, eigenvectors, np.zeros(mean.shape, dtype=mean.dtype)
            )
        self.centred = centred
        self._eigenvalues = eigenvalues
        self._trimmed_eigenvalues = np.array([])
        if max_n_components is not None:
            self.trim_components_inplace(max_n_components)

    def _data_to_matrix(
        self,
        data: NDArray[Any] | Sequence[NDArray[Any]],
        n_samples: int | None,
        verbose: bool = False,
    ) -> tuple[NDArray[Any], int]:
        # data is an ndarray of (n_samples, n_features), or a list or LazyList
        # of vectors of (n_features,). The vectors are copied once, straight
        # into a matrix allocated up front, so that a LazyList is never held
        # in memory twice (as np.array(data) would).
        available: int
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError(
                    "samples must be a 2D array of (n_samples, n_features), got "
                    "an array of shape {}".format(data.shape)
                )
            available = data.shape[0]
        else:
            available = len(data)
        if n_samples is None:
            n_samples = available
        elif n_samples > available:
            raise ValueError(
                "n_samples is {} but there are only {} samples".format(
                    n_samples, available
                )
            )
        if isinstance(data, np.ndarray):
            return data[:n_samples], n_samples

        first = np.asarray(data[0])
        matrix = np.empty((n_samples, first.shape[0]), dtype=first.dtype)
        matrix[0] = first  # already loaded to learn the shape: do not load it again
        samples: Iterable[NDArray[Any]] = (data[i] for i in range(1, n_samples))
        if verbose:
            samples = print_progress(
                samples,
                n_items=n_samples,
                offset=1,
                prefix="Building data matrix",
                end_with_newline=False,
            )
        for i, sample in enumerate(samples, 1):
            matrix[i] = sample
        return matrix, n_samples

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "mean_vector" in state:
            state["_mean"] = state["mean_vector"]
            del state["mean_vector"]

        self.__dict__ = state

    def _parse_n_components(self, value: float) -> int:
        # The number of components that `value` (an int, or the ratio of the
        # variance to keep as a float) asks for, from 1 to self.n_components
        # (more than there are means all of them). Raises ValueError if it can not
        # be.
        err_str = (
            "Tried to use {} as a number of components - "
            "value needs to be a float "
            "0.0 < n_components < self._total_kept_variance_ratio "
            "({}) or an integer 1 < n_components < "
            "self.n_components ({})".format(
                value, self._total_variance_ratio(), self.n_components
            )
        )

        # check value
        if isinstance(value, float):
            if 0.0 < value <= self._total_variance_ratio():
                # value needed to capture desired variance
                value = (
                    np.sum(
                        [r < value for r in self._total_eigenvalues_cumulative_ratio()]
                    )
                    + 1
                )
            else:
                # variance must be bigger than 0.0
                raise ValueError(err_str)
        if isinstance(value, int):
            if value < 1:
                # at least 1 value must be kept
                raise ValueError(err_str)
            elif value >= self.n_components:
                # more than there are: all of them
                value = self.n_components
        if 0 < value <= self.n_components:
            return int(value)
        else:
            raise ValueError(err_str)

    @property
    def components(self) -> NDArray[Any]:
        r"""
        Returns the active components of the model: a read-only view of the
        memory of the model, not a copy. It can not be written to (to change
        the components see :meth:`orthonormalize_inplace`) and it shows any
        change that is made to the model.

        :type: ``(n_components, n_features)`` `ndarray`
        """
        return _read_only(self._components)

    @property
    def eigenvalues(self) -> NDArray[Any]:
        r"""
        Returns the eigenvalues associated with the active components of the
        model, i.e. the amount of variance captured by each active component,
        sorted form largest to smallest.

        This is a read-only view of the memory of the model, not a copy.

        :type: ``(n_components,)`` `ndarray`
        """
        return _read_only(self._eigenvalues)

    def whitened_components(self) -> NDArray[Any]:
        r"""
        Returns the active components of the model, whitened.

        Returns
        -------
        whitened_components : ``(n_components, n_features)`` `ndarray`
            The whitened components.
        """
        return (
            self.components
            / (
                np.sqrt(self.eigenvalues * self.n_samples + self.noise_variance())[
                    :, None
                ]
            )
        )

    def original_variance(self) -> float:
        r"""
        Returns the total amount of variance captured by the original model,
        i.e. the amount of variance present on the original samples.

        Returns
        -------
        optional_variance : `float`
            The variance captured by the model.
        """
        return float(self._eigenvalues.sum() + self._trimmed_eigenvalues.sum())

    def variance(self) -> float:
        r"""
        Returns the total amount of variance retained by the active
        components.

        Returns
        -------
        variance : `float`
            Total variance captured by the active components.
        """
        return float(self.eigenvalues.sum())

    def _total_variance(self) -> float:
        r"""
        Returns the total amount of variance retained by all components
        (active and inactive). Useful when the model has been trimmed.

        Returns
        -------
        total_variance : `float`
            Total variance captured by all components.
        """
        return float(self._eigenvalues.sum())

    def variance_ratio(self) -> float:
        r"""
        Returns the ratio between the amount of variance retained by the
        active components and the total amount of variance present on the
        original samples.

        Returns
        -------
        variance_ratio : `float`
            Ratio of active components variance and total variance present
            in original samples.
        """
        return self.variance() / self.original_variance()

    def _total_variance_ratio(self) -> float:
        r"""
        Returns the ratio between the total amount of variance retained by
        all components (active and inactive) and the total amount of variance
        present on the original samples.

        Returns
        -------
        total_variance_ratio : `float`
            Ratio of total variance over the original variance.
        """
        return self._total_variance() / self.original_variance()

    def eigenvalues_ratio(self) -> NDArray[Any]:
        r"""
        Returns the ratio between the variance captured by each active
        component and the total amount of variance present on the original
        samples.

        Returns
        -------
        eigenvalues_ratio : ``(n_components,)`` `ndarray`
            The active eigenvalues array scaled by the original variance.
        """
        return self.eigenvalues / self.original_variance()

    def _total_eigenvalues_ratio(self) -> NDArray[Any]:
        r"""
        Returns the ratio between the variance captured by each active
        component and the total amount of variance present on the original
        samples.

        Returns
        -------
        total_eigenvalues_ratio : ``(n_components,)`` `ndarray`
            Array of eigenvalues scaled by the original variance.
        """
        return self._eigenvalues / self.original_variance()

    def eigenvalues_cumulative_ratio(self) -> NDArray[Any]:
        r"""
        Returns the cumulative ratio between the variance captured by the
        active components and the total amount of variance present on the
        original samples.

        Returns
        -------
        eigenvalues_cumulative_ratio : ``(n_components,)`` `ndarray`
            Array of cumulative eigenvalues.
        """
        return np.cumsum(self.eigenvalues_ratio())

    def _total_eigenvalues_cumulative_ratio(self) -> NDArray[Any]:
        r"""
        Returns the cumulative ratio between the variance captured by the
        active components and the total amount of variance present on the
        original samples.

        Returns
        -------
        total_eigenvalues_cumulative_ratio : ``(n_components,)`` `ndarray`
            Array of total cumulative eigenvalues.
        """
        return np.cumsum(self._total_eigenvalues_ratio())

    def noise_variance(self) -> float:
        r"""
        Returns the average variance captured by the inactive components,
        i.e. the sample noise assumed in a Probabilistic PCA formulation.

        If all components are active, then ``noise_variance == 0.0``.

        Returns
        -------
        noise_variance : `float`
            The mean variance of the inactive components.
        """
        if self._trimmed_eigenvalues.size != 0:
            return self._trimmed_eigenvalues.mean()
        return 0.0

    def noise_variance_ratio(self) -> float:
        r"""
        Returns the ratio between the noise variance and the total amount of
        variance present on the original samples.

        Returns
        -------
        noise_variance_ratio : `float`
            The ratio between the noise variance and the variance present
            in the original samples.
        """
        return self.noise_variance() / self.original_variance()

    def inverse_noise_variance(self) -> float:
        r"""
        Returns the inverse of the noise variance.

        Returns
        -------
        inverse_noise_variance : `float`
            Inverse of the noise variance.

        Raises
        ------
        ValueError
            If ``noise_variance() == 0``
        """
        noise_variance = self.noise_variance()
        if np.allclose(noise_variance, 0):
            raise ValueError(
                "noise variance is effectively 0 - cannot take the inverse"
            )
        return 1.0 / noise_variance

    def component(
        self, index: int, with_mean: bool = True, scale: float = 1.0
    ) -> NDArray[Any]:
        r"""
        A particular component of the model, in vectorized form.

        Parameters
        ----------
        index : `int`
            The component that is to be returned
        with_mean: `bool`, optional
            If ``True``, the component will be blended with the mean vector
            before being returned. If not, the component is returned on it's
            own.
        scale : `float`, optional
            A scale factor that should be applied to the component. Only
            valid in the case where with_mean is ``True``. The scale is applied
            in units of standard deviations (so a scale of ``1.0``
            `with_mean` visualizes the mean plus ``1`` std. dev of the component
            in question).

        Returns
        -------
        component_vector : ``(n_features,)`` `ndarray`
            The component vector of the given index.
        """
        if with_mean:
            # on PCA, scale is in units of std. deviations...
            scaled_eigval = scale * np.sqrt(self.eigenvalues[index])
            return (scaled_eigval * self.components[index]) + self._mean
        else:
            return self.components[index]

    def instance_vectors(
        self, weights: NDArray[Any], normalized_weights: bool = False
    ) -> NDArray[Any]:
        """
        Creates new vectorized instances of the model using the first
        components in a particular weighting.

        Parameters
        ----------
        weights : ``(n_vectors, n_weights)`` `ndarray` or `list` of `lists`
            The weightings for the first `n_weights` components that
            should be used per instance that is to be produced

            ``weights[i, j]`` is the linear contribution of the j'th
            principal component to the i'th instance vector produced. Note
            that if ``n_weights < n_components``, only the first ``n_weight``
            components are used in the reconstruction (i.e. unspecified
            weights are implicitly ``0``).
        normalized_weights : `bool`, optional
            If ``True``, the weights are assumed to be normalized w.r.t the
            eigenvalues. This can be easier to create unique instances by
            making the weights more interpretable.

        Returns
        -------
        vectors : ``(n_vectors, n_features)`` `ndarray`
            The instance vectors for the weighting provided.

        Raises
        ------
        ValueError
            If n_weights > n_components
        """
        weights = np.asarray(weights)  # if eg a list is provided
        n_instances, n_weights = weights.shape
        if n_weights > self.n_components:
            raise ValueError(
                "Number of weightings cannot be greater than {}".format(
                    self.n_components
                )
            )
        else:
            full_weights = np.zeros(
                (n_instances, self.n_components), dtype=self._components.dtype
            )
            full_weights[..., :n_weights] = weights
            weights = full_weights

        if normalized_weights:
            # If the weights were normalized, then they are all relative to
            # to the scale of the eigenvalues and thus must be multiplied by
            # the sqrt of the eigenvalues.
            weights *= self.eigenvalues**0.5
        return self._instance_vectors_for_full_weights(weights)

    def instance(
        self, weights: NDArray[Any] | list[Any], normalized_weights: bool = False
    ) -> NDArray[Any]:
        r"""
        Creates a new vector instance of the model by weighting together the
        components.

        Parameters
        ----------
        weights : ``(n_weights,)`` `ndarray` or `list`
            The weightings for the first `n_weights` components that should be
            used.

            ``weights[j]`` is the linear contribution of the j'th principal
            component to the instance vector.
        normalized_weights : `bool`, optional
            If ``True``, the weights are assumed to be normalized w.r.t the
            eigenvalues. This can be easier to create unique instances by
            making the weights more interpretable.

        Returns
        -------
        vector : ``(n_features,)`` `ndarray`
            The instance vector for the weighting provided.
        """
        weights = np.asarray(weights)
        return self.instance_vectors(
            weights[None, :], normalized_weights=normalized_weights
        ).flatten()

    def trim_components(self, n_components: float) -> Self:
        r"""
        Returns a new model with only the first ``n_components`` components,
        leaving this model as it is. (To trim this model itself, use
        :meth:`trim_components_inplace`.) The new model **shares its memory** with
        this one: nothing is copied, so it is instant and free however large
        the model is, and any number of trimmed models cost no more than the
        one they came from. The components of what is left out are kept as
        noise (see :meth:`noise_variance`), as with :meth:`trim_components_inplace`.

        .. code-block:: python

            small = model.trim_components(5)
            small.n_components  # 5
            model.n_components  # unchanged

        Parameters
        ----------
        n_components : `int` >= ``1`` or `float` > ``0.0``
            The number of components that are kept or else the amount (ratio)
            of variance that is kept. More than the model has means all of
            them.

        Returns
        -------
        model : ``type(self)``
            The trimmed model.

        Raises
        ------
        ValueError
            ``n_components`` is not a number of components this model has, or a
            ratio of variance it has.

        Notes
        -----
        .. versionchanged:: 0.13
            Before this release ``trim_components`` trimmed this model in place
            and returned ``None``: that is now :meth:`trim_components_inplace`.
            Code that calls ``trim_components`` and ignores what it returns now
            trims nothing.

        The new model shares the arrays of this one (its components,
        eigenvalues and mean are views of them), and neither can change the
        other: the arrays of a model are never written to, and the methods that
        change a model (``*_inplace``) give it new arrays.

        Memory: a trimmed model keeps the arrays of the full model alive, and
        if the model it came from is changed by an ``*_inplace`` method while
        it is alive, the old arrays stay in memory until it is gone. To give a
        trimmed model arrays of its own, the size of what it has, use
        :meth:`copy`.
        """
        n = self._parse_n_components(n_components)
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new._components = _read_only(self._components[:n])
        new._eigenvalues = _read_only(self._eigenvalues[:n])
        new._mean = _read_only(self._mean)
        # the variance of what is left out, that noise_variance() needs
        new._trimmed_eigenvalues = np.hstack(
            (self._trimmed_eigenvalues, self._eigenvalues[n:])
        )
        return new

    def trim_components_inplace(self, n_components: float) -> None:
        r"""
        Permanently trims the components down to ``n_components``, in place,
        freeing up memory in the process: the components that are kept are
        copied into arrays of their own, so the result does not share its
        memory with any other model. (For a model that shares the memory
        instead, and leaves this one as it is, see :meth:`trim_components`.)

        Once the model is trimmed, the trimmed components cannot be recovered
        (their variance is kept as noise, see :meth:`noise_variance`).

        Parameters
        ----------
        n_components: `int` >= ``1`` or `float` > ``0.0``
            The number of components that are kept or else the amount (ratio)
            of variance that is kept.

        Notes
        -----
        In case `n_components` is greater than the total number of components or
        greater than the amount of variance currently kept, this method does
        not perform any action.
        """
        n = self._parse_n_components(n_components)
        if n < self.n_components:
            # copy, to ensure that the data is actually removed: otherwise a
            # view is kept, and with it all the memory
            # store the eigenvalues of the discarded components
            self._trimmed_eigenvalues = np.hstack(
                (self._trimmed_eigenvalues, self._eigenvalues[n:])
            )
            self._components = self._components[:n].copy()
            self._eigenvalues = self._eigenvalues[:n].copy()

    def project_whitened(self, vector_instance: NDArray[Any]) -> NDArray[Any]:
        """
        Projects the `vector_instance` onto the whitened components,
        retrieving the whitened linear weightings.

        Parameters
        ----------
        vector_instance : ``(n_features,)`` `ndarray`
            A novel vector.

        Returns
        -------
        projected : ``(n_features,)`` `ndarray`
            A vector of whitened linear weightings
        """
        whitened_components = self.whitened_components()
        return np.dot(vector_instance, whitened_components.T)

    def orthonormalize_against_inplace(self, linear_model: LinearVectorModel) -> None:
        r"""
        Enforces that the union of this model's components and another are
        both mutually orthonormal.

        Note that the model passed in is guaranteed to not have it's number
        of available components changed. This model, however, may loose some
        dimensionality due to reaching a degenerate state.

        The removed components will always be trimmed from the end of
        components (i.e. the components which capture the least variance).
        If trimming is performed, `n_components` and `n_available_components`
        would be altered - see :meth:`trim_components_inplace` for details.

        Both models get new components; the arrays they had are not written
        to.

        Parameters
        ----------
        linear_model : :map:`LinearModel`
            A second linear model to orthonormalize this against.
        """
        # take the QR decomposition of the model components
        Q = (
            np.linalg.qr(np.hstack((linear_model._components.T, self._components.T)))[0]
        ).T
        # the model passed to us went first, so all it's components will
        # survive. Pull them off, and update the other model.
        linear_model._components = _as_components(
            Q[: linear_model.n_components, :], like=linear_model._components
        )
        # it's possible that all of our components didn't survive due to
        # degeneracy. We need to trim our components down before replacing
        # them to ensure the number of components is consistent (otherwise
        # the components setter will complain at us)
        n_available_components = Q.shape[0] - linear_model.n_components
        if n_available_components < self.n_components:
            # oh dear, we've lost some components from the end of our model.
            self.trim_components_inplace(n_available_components)

        # now we can set our own components with the updated orthogonal ones
        self._components = _as_components(
            Q[linear_model.n_components :, :], like=self._components
        )

    def increment_inplace(
        self,
        data: NDArray[Any] | Sequence[NDArray[Any]],
        n_samples: int | None = None,
        forgetting_factor: float = 1.0,
        verbose: bool = False,
    ) -> None:
        r"""
        Update the eigenvectors, eigenvalues and mean vector of this model,
        in place, by performing incremental PCA on the given samples.

        The model gets new arrays of its own (it does not write into the old
        ones), so a model that shares the memory of the old ones (see
        :meth:`trim_components`) is not changed and keeps them alive.

        Parameters
        ----------
        samples : `list` of :map:`Vectorizable`
            List of new samples to update the model from.
        n_samples : `int`, optional
            If provided then ``samples``  must be an iterator that yields
            ``n_samples``. If not provided then samples has to be a
            list (so we know how large the data matrix needs to be).
        forgetting_factor : ``[0.0, 1.0]`` `float`, optional
            Forgetting factor that weights the relative contribution of new
            samples vs old samples. If 1.0, all samples are weighted equally
            and, hence, the results is the exact same as performing batch
            PCA on the concatenated list of old and new simples. If <1.0,
            more emphasis is put on the new samples. See [1] for details.

        References
        ----------
        .. [1] David Ross, Jongwoo Lim, Ruei-Sung Lin, Ming-Hsuan Yang.
           "Incremental Learning for Robust Visual Tracking". IJCV, 2007.
        """
        data, n_new_samples = self._data_to_matrix(data, n_samples)

        # compute incremental pca
        e_vectors, e_values, m_vector = ipca(
            data,
            self._components,
            self._eigenvalues,
            self.n_samples,
            m_a=self._mean,
            f=forgetting_factor,
        )

        # update mean, components, eigenvalues and number of samples
        self._mean = m_vector
        self._components = e_vectors
        self._eigenvalues = e_values
        self.n_samples += n_new_samples

    def plot_eigenvalues(
        self,
        figure_id: FigureId = None,
        new_figure: bool = False,
        render_lines: bool = True,
        line_colour: Colours = "b",
        line_style: str = "-",
        line_width: float = 2,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: int = 6,
        marker_face_colour: Colours = "b",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: int = 10,
        axes_font_style: str = "normal",
        axes_font_weight: FontWeight = "normal",
        figure_size: FigureSize = (10, 6),
        render_grid: bool = True,
        grid_line_style: str = "--",
        grid_line_width: float = 0.5,
    ) -> Renderer:
        r"""
        Plot of the eigenvalues.

        Parameters
        ----------
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        render_lines : `bool`, optional
            If ``True``, the line will be rendered.
        line_colour : See Below, optional
            The colour of the lines.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the lines.
        line_width : `float`, optional
            The width of the lines.
        render_markers : `bool`, optional
            If ``True``, the markers will be rendered.
        marker_style : See Below, optional
            The style of the markers.
            Example options ::

                {``.``, ``,``, ``o``, ``v``, ``^``, ``<``, ``>``, ``+``,
                 ``x``, ``D``, ``d``, ``s``, ``p``, ``*``, ``h``, ``H``,
                 ``1``, ``2``, ``3``, ``4``, ``8``}

        marker_size : `int`, optional
            The size of the markers in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_colour : See Below, optional
            The edge colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_width : `float`, optional
            The width of the markers' edge.
        render_axes : `bool`, optional
            If ``True``, the axes will be rendered.
        axes_font_name : See Below, optional
            The font of the axes.
            Example options ::

                {``serif``, ``sans-serif``, ``cursive``, ``fantasy``,
                 ``monospace``}

        axes_font_size : `int`, optional
            The font size of the axes.
        axes_font_style : {``normal``, ``italic``, ``oblique``}, optional
            The font style of the axes.
        axes_font_weight : See Below, optional
            The font weight of the axes.
            Example options ::

                {``ultralight``, ``light``, ``normal``, ``regular``,
                 ``book``, ``medium``, ``roman``, ``semibold``,
                 ``demibold``, ``demi``, ``bold``, ``heavy``,
                 ``extra bold``, ``black``}

        figure_size : (`float`, `float`) or ``None``, optional
            The size of the figure in inches.
        render_grid : `bool`, optional
            If ``True``, the grid will be rendered.
        grid_line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the grid lines.
        grid_line_width : `float`, optional
            The width of the grid lines.

        Returns
        -------
        viewer : :map:`MatplotlibRenderer`
            The viewer object.
        """
        from menpo.visualize import plot_curve

        return plot_curve(
            range(self.n_components),
            [self.eigenvalues],
            figure_id=figure_id,
            new_figure=new_figure,
            legend_entries=None,
            title="Eigenvalues",
            x_label="Component Number",
            y_label="Eigenvalue",
            axes_x_limits=[0, self.n_components - 1],
            axes_y_limits=None,
            axes_x_ticks=None,
            axes_y_ticks=None,
            render_lines=render_lines,
            line_colour=line_colour,
            line_style=line_style,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_face_colour=marker_face_colour,
            marker_edge_colour=marker_edge_colour,
            marker_edge_width=marker_edge_width,
            render_legend=False,
            render_axes=render_axes,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            figure_size=figure_size,
            render_grid=render_grid,
            grid_line_style=grid_line_style,
            grid_line_width=grid_line_width,
        )

    def plot_eigenvalues_ratio(
        self,
        figure_id: FigureId = None,
        new_figure: bool = False,
        render_lines: bool = True,
        line_colour: Colours = "b",
        line_style: str = "-",
        line_width: float = 2,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: int = 6,
        marker_face_colour: Colours = "b",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: int = 10,
        axes_font_style: str = "normal",
        axes_font_weight: FontWeight = "normal",
        figure_size: FigureSize = (10, 6),
        render_grid: bool = True,
        grid_line_style: str = "--",
        grid_line_width: float = 0.5,
    ) -> Renderer:
        r"""
        Plot of the variance ratio captured by the eigenvalues.

        Parameters
        ----------
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        render_lines : `bool`, optional
            If ``True``, the line will be rendered.
        line_colour : See Below, optional
            The colour of the lines.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the lines.
        line_width : `float`, optional
            The width of the lines.
        render_markers : `bool`, optional
            If ``True``, the markers will be rendered.
        marker_style : See Below, optional
            The style of the markers.
            Example options ::

                {``.``, ``,``, ``o``, ``v``, ``^``, ``<``, ``>``, ``+``,
                 ``x``, ``D``, ``d``, ``s``, ``p``, ``*``, ``h``, ``H``,
                 ``1``, ``2``, ``3``, ``4``, ``8``}

        marker_size : `int`, optional
            The size of the markers in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_colour : See Below, optional
            The edge colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_width : `float`, optional
            The width of the markers' edge.
        render_axes : `bool`, optional
            If ``True``, the axes will be rendered.
        axes_font_name : See Below, optional
            The font of the axes.
            Example options ::

                {``serif``, ``sans-serif``, ``cursive``, ``fantasy``,
                 ``monospace``}

        axes_font_size : `int`, optional
            The font size of the axes.
        axes_font_style : {``normal``, ``italic``, ``oblique``}, optional
            The font style of the axes.
        axes_font_weight : See Below, optional
            The font weight of the axes.
            Example options ::

                {``ultralight``, ``light``, ``normal``, ``regular``,
                 ``book``, ``medium``, ``roman``, ``semibold``,
                 ``demibold``, ``demi``, ``bold``, ``heavy``,
                 ``extra bold``, ``black``}

        figure_size : (`float`, `float`) or `None`, optional
            The size of the figure in inches.
        render_grid : `bool`, optional
            If ``True``, the grid will be rendered.
        grid_line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the grid lines.
        grid_line_width : `float`, optional
            The width of the grid lines.

        Returns
        -------
        viewer : :map:`MatplotlibRenderer`
            The viewer object.
        """
        from menpo.visualize import plot_curve

        return plot_curve(
            range(self.n_components),
            [self.eigenvalues_ratio()],
            figure_id=figure_id,
            new_figure=new_figure,
            legend_entries=None,
            title="Variance Ratio of Eigenvalues",
            x_label="Component Number",
            y_label="Variance Ratio",
            axes_x_limits=[0, self.n_components - 1],
            axes_y_limits=None,
            axes_x_ticks=None,
            axes_y_ticks=None,
            render_lines=render_lines,
            line_colour=line_colour,
            line_style=line_style,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_face_colour=marker_face_colour,
            marker_edge_colour=marker_edge_colour,
            marker_edge_width=marker_edge_width,
            render_legend=False,
            render_axes=render_axes,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            figure_size=figure_size,
            render_grid=render_grid,
            grid_line_style=grid_line_style,
            grid_line_width=grid_line_width,
        )

    def plot_eigenvalues_cumulative_ratio(
        self,
        figure_id: FigureId = None,
        new_figure: bool = False,
        render_lines: bool = True,
        line_colour: Colours = "b",
        line_style: str = "-",
        line_width: float = 2,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: int = 6,
        marker_face_colour: Colours = "b",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: int = 10,
        axes_font_style: str = "normal",
        axes_font_weight: FontWeight = "normal",
        figure_size: FigureSize = (10, 6),
        render_grid: bool = True,
        grid_line_style: str = "--",
        grid_line_width: float = 0.5,
    ) -> Renderer:
        r"""
        Plot of the cumulative variance ratio captured by the eigenvalues.

        Parameters
        ----------
        figure_id : `object`, optional
            The id of the figure to be used.
        new_figure : `bool`, optional
            If ``True``, a new figure is created.
        render_lines : `bool`, optional
            If ``True``, the line will be rendered.
        line_colour : See Below, optional
            The colour of the lines.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the lines.
        line_width : `float`, optional
            The width of the lines.
        render_markers : `bool`, optional
            If ``True``, the markers will be rendered.
        marker_style : See Below, optional
            The style of the markers.
            Example options ::

                {``.``, ``,``, ``o``, ``v``, ``^``, ``<``, ``>``, ``+``,
                 ``x``, ``D``, ``d``, ``s``, ``p``, ``*``, ``h``, ``H``,
                 ``1``, ``2``, ``3``, ``4``, ``8``}

        marker_size : `int`, optional
            The size of the markers in points.
        marker_face_colour : See Below, optional
            The face (filling) colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_colour : See Below, optional
            The edge colour of the markers.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of length ``3``

        marker_edge_width : `float`, optional
            The width of the markers' edge.
        render_axes : `bool`, optional
            If ``True``, the axes will be rendered.
        axes_font_name : See Below, optional
            The font of the axes.
            Example options ::

                {``serif``, ``sans-serif``, ``cursive``, ``fantasy``,
                 ``monospace``}

        axes_font_size : `int`, optional
            The font size of the axes.
        axes_font_style : {``normal``, ``italic``, ``oblique``}, optional
            The font style of the axes.
        axes_font_weight : See Below, optional
            The font weight of the axes.
            Example options ::

                {``ultralight``, ``light``, ``normal``, ``regular``,
                 ``book``, ``medium``, ``roman``, ``semibold``,
                 ``demibold``, ``demi``, ``bold``, ``heavy``,
                 ``extra bold``, ``black``}

        figure_size : (`float`, `float`) or `None`, optional
            The size of the figure in inches.
        render_grid : `bool`, optional
            If ``True``, the grid will be rendered.
        grid_line_style : {``-``, ``--``, ``-.``, ``:``}, optional
            The style of the grid lines.
        grid_line_width : `float`, optional
            The width of the grid lines.

        Returns
        -------
        viewer : :map:`MatplotlibRenderer`
            The viewer object.
        """
        from menpo.visualize import plot_curve

        return plot_curve(
            range(self.n_components),
            [self.eigenvalues_cumulative_ratio()],
            figure_id=figure_id,
            new_figure=new_figure,
            legend_entries=None,
            title="Cumulative Variance Ratio of Eigenvalues",
            x_label="Component Number",
            y_label="Cumulative Variance Ratio",
            axes_x_limits=[0, self.n_components - 1],
            axes_y_limits=None,
            axes_x_ticks=None,
            axes_y_ticks=None,
            render_lines=render_lines,
            line_colour=line_colour,
            line_style=line_style,
            line_width=line_width,
            render_markers=render_markers,
            marker_style=marker_style,
            marker_size=marker_size,
            marker_face_colour=marker_face_colour,
            marker_edge_colour=marker_edge_colour,
            marker_edge_width=marker_edge_width,
            render_legend=False,
            render_axes=render_axes,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            figure_size=figure_size,
            render_grid=render_grid,
            grid_line_style=grid_line_style,
            grid_line_width=grid_line_width,
        )

    def _str_details(self) -> list[Any]:
        # the lines that follow the summary in str(): shared by PCAModel
        return [
            ("centred", self.centred),
            (
                "kept_variance",
                "{:.2} ({:.1%})".format(self.variance(), self.variance_ratio()),
            ),
            (
                "noise_variance",
                "{:.2} ({:.1%})".format(
                    self.noise_variance(), self.noise_variance_ratio()
                ),
            ),
            ("components_shape", self.components.shape),
        ]

    def __str__(self) -> str:
        return describe(
            self,
            {
                "n_components": self.n_components,
                "n_features": self.n_features,
            },
            self._str_details(),
        )


class PCAModel(VectorizableBackedModel, PCAVectorModel):  # type: ignore[misc]  # the instance and vector models differ on purpose  # ty: ignore[incompatible-method-override]
    r"""
    A :map:`MeanLinearModel` where components are Principal Components
    and the components are vectorized instances.

    Principal Component Analysis (PCA) by eigenvalue decomposition of the
    data's scatter matrix. For details of the implementation of PCA, see
    :map:`pca`.

    Parameters
    ----------
    samples : `list` or `iterable` of :map:`Vectorizable`
        List or iterable of samples to build the model from.
    centre : `bool`, optional
        When ``True`` (default) PCA is performed after mean centering the data.
        If ``False`` the data is assumed to be centred, and the mean will be
        ``0``.
    n_samples : `int`, optional
        If provided then ``samples``  must be an iterator that yields
        ``n_samples``. If not provided then samples has to be a `list` (so we
        know how large the data matrix needs to be).
    max_n_components : `int`, optional
        The maximum number of components to keep in the model. Any components
        above and beyond this one are discarded.
    inplace : `bool`, optional
        If ``True`` the data matrix is modified in place. Otherwise, the data
        matrix is copied.
    verbose : `bool`, optional
        Whether to print building information or not.
    """

    def __init__(
        self,
        samples: Sequence[Any],
        centre: bool = True,
        n_samples: int | None = None,
        max_n_components: int | None = None,
        inplace: bool = True,
        verbose: bool = False,
    ) -> None:
        # build a data matrix from all the samples
        data, template = as_matrix(
            samples, length=n_samples, return_template=True, verbose=verbose
        )
        n_samples = data.shape[0]

        PCAVectorModel.__init__(
            self,
            data,
            centre=centre,
            max_n_components=max_n_components,
            n_samples=n_samples,
            inplace=inplace,
        )
        VectorizableBackedModel.__init__(self, template)

    @classmethod
    def init_from_data_matrix(
        cls,
        data: NDArray[Any],
        template: Vectorizable,
        centre: bool = True,
        max_n_components: int | None = None,
        inplace: bool = True,
        verbose: bool = False,
    ) -> PCAModel:
        r"""
        Build the model from a data matrix that already exists, and a template
        instance that says what a row means. This is for data that arrives as
        a matrix, where building a list of objects only to turn them back into
        a matrix (what the constructor does) would be wasteful. For details of
        the implementation of PCA, see :map:`pca`.

        Parameters
        ----------
        data : ``(n_samples, n_features)`` `ndarray`
            The data matrix, one sample per row: what :map:`as_matrix` returns
            for a list of :map:`Vectorizable`.
        template : :map:`Vectorizable`
            An instance whose vector has ``n_features`` entries. It must be a
            :map:`Vectorizable` and *not* an `ndarray`.
        centre : `bool`, optional
            When ``True`` (default) PCA is performed after mean centering the
            data. If ``False`` the data is assumed to be centred, and the mean
            will be ``0``.
        max_n_components : `int`, optional
            The maximum number of components to keep in the model. Any
            components above and beyond this one are discarded.
        inplace : `bool`, optional
            If ``True`` (default) the data matrix is modified in place.
            Otherwise, the data matrix is copied.
        verbose : `bool`, optional
            Whether to print building information or not.

        Raises
        ------
        ValueError
            If `data` is not a 2D array, or its rows do not have as many
            features as `template`.
        TypeError
            If `template` is not a :map:`Vectorizable`.
        """
        if not isinstance(template, Vectorizable):
            raise TypeError(
                "template must be a Vectorizable, got {}".format(type(template))
            )
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("data must be a 2D array of (n_samples, n_features)")
        if data.shape[1] != template.n_parameters:
            raise ValueError(
                "data has {} features per sample but the template has {}".format(
                    data.shape[1], template.n_parameters
                )
            )
        self = PCAVectorModel.__new__(cls)
        PCAVectorModel.__init__(
            self,
            data,
            centre=centre,
            max_n_components=max_n_components,
            n_samples=data.shape[0],
            inplace=inplace,
            verbose=verbose,
        )
        VectorizableBackedModel.__init__(self, template)
        return self

    @classmethod
    def init_from_covariance_matrix(  # ty: ignore[incompatible-method-override]  # the instance model takes and gives instances where the vector model uses arrays
        cls,
        C: NDArray[Any],
        mean: Vectorizable,  # type: ignore[override]  # PCAModel takes instances where the vector model takes arrays
        n_samples: int,
        centred: bool = True,
        is_inverse: bool = False,
        max_n_components: int | None = None,
    ) -> PCAModel:
        r"""
        Build the Principal Component Analysis (PCA) by eigenvalue
        decomposition of the provided covariance/scatter matrix. For details
        of the implementation of PCA, see :map:`pcacov`.

        Parameters
        ----------
        C : ``(n_features, n_features)`` `ndarray` or `scipy.sparse`
            The Covariance/Scatter matrix. If it is a precision matrix (inverse
            covariance), then set `is_inverse=True`.
        mean : :map:`Vectorizable`
            The mean instance. It must be a :map:`Vectorizable` and *not* an
            `ndarray`.
        n_samples : `int`
            The number of samples used to generate the covariance matrix.
        centred : `bool`, optional
            When ``True`` we assume that the data were centered before
            computing the covariance matrix.
        is_inverse : `bool`, optional
            It ``True``, then it is assumed that `C` is a precision matrix (
            inverse covariance). Thus, the eigenvalues will be inverted. If
            ``False``, then it is assumed that `C` is a covariance matrix.
        max_n_components : `int`, optional
            The maximum number of components to keep in the model. Any
            components above and beyond this one are discarded.
        """
        # Create new pca instance
        self_model = PCAVectorModel.__new__(cls)
        self_model.n_samples = n_samples

        # Compute pca on covariance
        e_vectors, e_values = pcacov(C, is_inverse=is_inverse)

        # The call to __init__ of MeanLinearModel is done in here
        self_model._constructor_helper(
            eigenvalues=e_values,
            eigenvectors=e_vectors,
            mean=mean.as_vector(),
            centred=centred,
            max_n_components=max_n_components,
        )
        VectorizableBackedModel.__init__(self_model, mean)
        return self_model

    @classmethod
    def init_from_components(  # ty: ignore[incompatible-method-override]  # the instance model takes and gives instances where the vector model uses arrays
        cls,
        components: NDArray[Any],
        eigenvalues: NDArray[Any],
        mean: Vectorizable,  # type: ignore[override]  # PCAModel takes instances where the vector model takes arrays
        n_samples: int,
        centred: bool,
        max_n_components: int | None = None,
    ) -> PCAModel:
        r"""
        Build the Principal Component Analysis (PCA) using the provided
        components (eigenvectors) and eigenvalues.

        Parameters
        ----------
        components : ``(n_components, n_features)`` `ndarray`
            The eigenvectors to be used.
        eigenvalues : ``(n_components, )`` `ndarray`
            The corresponding eigenvalues.
        mean : :map:`Vectorizable`
            The mean instance. It must be a :map:`Vectorizable` and *not* an
            `ndarray`.
        n_samples : `int`
            The number of samples used to generate the eigenvectors.
        centred : `bool`, optional
            When ``True`` we assume that the data were centered before
            computing the eigenvectors.
        max_n_components : `int`, optional
            The maximum number of components to keep in the model. Any
            components above and beyond this one are discarded.
        """
        # Create new pca instance
        self_model = PCAVectorModel.__new__(cls)
        self_model.n_samples = n_samples

        # The call to __init__ of MeanLinearModel is done in here
        self_model._constructor_helper(
            eigenvalues=eigenvalues,
            eigenvectors=components,
            mean=mean.as_vector(),
            centred=centred,
            max_n_components=max_n_components,
        )
        VectorizableBackedModel.__init__(self_model, mean)
        return self_model

    def mean(self) -> Vectorizable:  # type: ignore[override]  # the model of the instances, not the vector model  # ty: ignore[incompatible-method-override]
        r"""
        Return the mean of the model.

        :type: :map:`Vectorizable`
        """
        return self.template_instance.from_vector(self._mean)

    @property
    def mean_vector(self) -> NDArray[Any]:
        r"""
        Return the mean of the model as a 1D vector: a read-only view of the
        memory of the model, not a copy.

        :type: `ndarray`
        """
        return _read_only(self._mean)

    @doc_inherit(name="project_out")
    def project_out_vector(self, instance_vector: NDArray[Any]) -> NDArray[Any]:
        return PCAVectorModel.project_out(self, instance_vector)

    @doc_inherit(name="reconstruct")
    def reconstruct_vector(self, instance_vector: NDArray[Any]) -> NDArray[Any]:
        return PCAVectorModel.reconstruct(self, instance_vector)

    @doc_inherit(name="project")
    def project_vector(self, instance_vector: NDArray[Any]) -> NDArray[Any]:
        return PCAVectorModel.project(self, instance_vector)

    @doc_inherit(name="impute")
    def impute_vector(
        self, instance_vector: NDArray[Any], mask: NDArray[Any]
    ) -> NDArray[Any]:
        return PCAVectorModel.impute(self, instance_vector, mask)

    @doc_inherit(name="instance")
    def instance_vector(
        self, weights: NDArray[Any] | list[Any], normalized_weights: bool = False
    ) -> NDArray[Any]:
        return PCAVectorModel.instance(
            self, weights, normalized_weights=normalized_weights
        )

    @doc_inherit(name="component")
    def component_vector(
        self, index: int, with_mean: bool = True, scale: float = 1.0
    ) -> NDArray[Any]:
        return PCAVectorModel.component(self, index, with_mean=with_mean, scale=scale)

    @doc_inherit(name="project_whitened")
    def project_whitened_vector(self, vector_instance: NDArray[Any]) -> NDArray[Any]:
        return PCAVectorModel.project_whitened(self, vector_instance)

    def component(  # type: ignore[override]  # the model of the instances, not the vector model  # ty: ignore[incompatible-method-override]
        self, index: int, with_mean: bool = True, scale: float = 1.0
    ) -> Vectorizable:
        r"""
        Return a particular component of the linear model.

        Parameters
        ----------
        index : `int`
            The component that is to be returned
        with_mean: `bool`, optional
            If ``True``, the component will be blended with the mean vector
            before being returned. If not, the component is returned on it's
            own.
        scale : `float`, optional
            A scale factor that should be applied to the component. Only
            valid in the case where ``with_mean == True``. See
            :meth:`component_vector` for how this scale factor is interpreted.

        Returns
        -------
        component : `type(self.template_instance)`
            The requested component instance.
        """
        return self.template_instance.from_vector(
            self.component_vector(index, with_mean=with_mean, scale=scale)
        )

    def instance(  # type: ignore[override]  # the model of the instances, not the vector model  # ty: ignore[incompatible-method-override]
        self, weights: NDArray[Any] | list[Any], normalized_weights: bool = False
    ) -> Vectorizable:
        """
        Creates a new instance of the model using the first ``len(weights)``
        components.

        Parameters
        ----------
        weights : ``(n_weights,)`` `ndarray` or `list`
            ``weights[i]`` is the linear contribution of the i'th component
            to the instance vector.
        normalized_weights : `bool`, optional
            If ``True``, the weights are assumed to be normalized w.r.t the
            eigenvalues. This can be easier to create unique instances by
            making the weights more interpretable.
        Raises
        ------
        ValueError
            If n_weights > n_components

        Returns
        -------
        instance : `type(self.template_instance)`
            An instance of the model.
        """
        v = self.instance_vector(weights, normalized_weights=normalized_weights)
        return self.template_instance.from_vector(v)

    def project_whitened(self, instance: Vectorizable) -> NDArray[Any]:  # type: ignore[override]  # PCAModel takes instances where the vector model takes arrays  # ty: ignore[incompatible-method-override]
        """
        Projects the `instance` onto the whitened components, retrieving the
        whitened linear weightings.

        Parameters
        ----------
        instance : :map:`Vectorizable`
            A novel instance.

        Returns
        -------
        projected : (n_components,)
            A vector of whitened linear weightings
        """
        return self.project_whitened_vector(instance.as_vector())

    def increment_inplace(  # type: ignore[override]  # the model of the instances, not the vector model  # ty: ignore[incompatible-method-override]
        self,
        samples: Sequence[Vectorizable],
        n_samples: int | None = None,
        forgetting_factor: float = 1.0,
        verbose: bool = False,
    ) -> None:
        r"""
        Update the eigenvectors, eigenvalues and mean vector of this model
        by performing incremental PCA on the given samples.

        Parameters
        ----------
        samples : `list` of :map:`Vectorizable`
            List of new samples to update the model from.
        n_samples : `int`, optional
            If provided then ``samples``  must be an iterator that yields
            ``n_samples``. If not provided then samples has to be a
            list (so we know how large the data matrix needs to be).
        forgetting_factor : ``[0.0, 1.0]`` `float`, optional
            Forgetting factor that weights the relative contribution of new
            samples vs old samples. If 1.0, all samples are weighted equally
            and, hence, the results is the exact same as performing batch
            PCA on the concatenated list of old and new simples. If <1.0,
            more emphasis is put on the new samples. See [1] for details.

        References
        ----------
        .. [1] David Ross, Jongwoo Lim, Ruei-Sung Lin, Ming-Hsuan Yang.
           "Incremental Learning for Robust Visual Tracking". IJCV, 2007.
        """
        # build a data matrix from the new samples
        data = as_matrix(samples, length=n_samples, verbose=verbose)
        n_new_samples = data.shape[0]
        PCAVectorModel.increment_inplace(
            self,
            data,
            n_samples=n_new_samples,
            forgetting_factor=forgetting_factor,
            verbose=verbose,
        )

    def __str__(self) -> str:
        return describe(
            self,
            {
                "n_components": self.n_components,
                "n_features": self.n_features,
            },
            [("instance_class", name_of_callable(self.template_instance))]
            + self._str_details(),
        )
