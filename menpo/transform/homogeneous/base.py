from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, overload
from warnings import warn

import numpy as np

from menpo.base import MenpoDeprecationWarning, Vectorizable, describe
from menpo.transform.base import (
    Alignment,
    ComposableTransform,
    Transform,
    VComposable,
    VInvertible,
)


class HomogFamilyAlignment(Alignment):
    r"""
    Simple subclass of Alignment that adds the ability to create a copy of an
    alignment class without the alignment behavior.

    Note that subclasses should inherit from :map:`HomogFamilyAlignment` first
    to have the correct copy behavior.
    """

    if TYPE_CHECKING:
        # the Homogeneous transform this is mixed into has these (the same types as there)
        _h_matrix: NDArray[Any]

        def _h_matrix_pseudoinverse(self) -> NDArray[Any]: ...

    def as_non_alignment(self) -> Homogeneous:
        r"""
        Returns a copy of this transform without its alignment nature.

        Returns
        -------
        transform : :map:`Homogeneous` but not :map:`Alignment` subclass
            A version of this transform with the same transform behavior but
            without the alignment logic.
        """
        raise NotImplementedError()

    def copy(self) -> Self:
        r"""
        Generate an efficient copy of this :map:`HomogFamilyAlignment`.

        Returns
        -------
        new_transform : ``type(self)``
            A copy of this object
        """
        new = self.__class__.__new__(self.__class__)
        # Shallow copy everything except the h_matrix
        new.__dict__ = self.__dict__.copy()
        new._h_matrix = new._h_matrix.copy()
        return new

    def pseudoinverse(self) -> Self:
        r"""
        The pseudoinverse of the transform - that is, the transform that
        results from swapping source and target, or more formally, negating
        the transforms parameters. If the transform has a true inverse this
        is returned instead.

        Returns
        -------
        transform : ``type(self)``
            The inverse of this transform.
        """
        selfcopy = self.copy()
        selfcopy._h_matrix = self._h_matrix_pseudoinverse()
        selfcopy._source, selfcopy._target = selfcopy._target, selfcopy._source
        return selfcopy


class Homogeneous(ComposableTransform, Vectorizable, VComposable, VInvertible):
    r"""
    A simple ``n``-dimensional homogeneous transformation.

    Adds a unit homogeneous coordinate to points, performs the dot
    product, re-normalizes by division by the homogeneous coordinate,
    and returns the result.

    Can be composed with another :map:`Homogeneous`, so long as the
    dimensionality matches.

    Parameters
    ----------
    h_matrix : ``(n_dims + 1, n_dims + 1)`` `ndarray`
        The homogeneous matrix defining this transform.
    copy : `bool`, optional
        If ``False``, avoid copying ``h_matrix``. Useful for performance.
    skip_checks : `bool`, optional
        If ``True``, avoid sanity checks on the ``h_matrix``. Useful for
        performance.
    """

    def __init__(
        self, h_matrix: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        # None until the first _set_h_matrix, which checks for it (a later set must keep the size)
        self._h_matrix: np.ndarray = None  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
        # Delegate setting to the most specialized setter method possible
        self._set_h_matrix(h_matrix, copy=copy, skip_checks=skip_checks)

    @classmethod
    def init_identity(cls, n_dims: int) -> Homogeneous:
        r"""
        Creates an identity matrix Homogeneous transform.

        Parameters
        ----------
        n_dims : `int`
            The number of dimensions.

        Returns
        -------
        identity : :class:`Homogeneous`
            The identity matrix transform.
        """
        return Homogeneous(np.eye(n_dims + 1))

    @property
    def h_matrix_is_mutable(self) -> bool:
        r"""Deprecated
        ``True`` iff :meth:`set_h_matrix` is permitted on this type of
        transform.

        If this returns ``False`` calls to :meth:`set_h_matrix` will raise
        a ``NotImplementedError``.

        :type: `bool`
        """
        warn(
            "the public API for mutable operations is deprecated "
            "and will be removed in a future version of Menpo. "
            "Create a new transform instead.",
            MenpoDeprecationWarning,
        )
        return False

    def from_vector(self, vector: NDArray[Any]) -> Self:
        """
        Build a new instance of the object from its vectorized state.

        ``self`` is used to fill out the missing state required to rebuild a
        full object from it's standardized flattened state. This is the default
        implementation, which is a ``deepcopy`` of the object followed by a call
        to :meth:`from_vector_inplace()`. This method can be overridden for a
        performance benefit if desired.

        Parameters
        ----------
        vector : ``(n_parameters,)`` `ndarray`
           Flattened representation of the object.

        Returns
        -------
        transform : :class:`Homogeneous`
           An new instance of this class.
        """
        # avoid the deepcopy with an efficient copy
        self_copy = self.copy()
        self_copy._from_vector_inplace(vector)
        return self_copy

    def __str__(self) -> str:
        return describe(
            self,
            {"n_dims": self.n_dims},
            {"description": self._transform_str(), "h_matrix": self.h_matrix},
        )

    def _transform_str(self) -> str:
        r"""
        A string representation explaining what this homogeneous transform
        does. Has to be implemented by base classes.

        Returns
        -------
        string : `str`
            String representation of transform.
        """
        return "Homogeneous"

    @property
    def h_matrix(self) -> NDArray[Any]:
        r"""
        The homogeneous matrix defining this transform.

        :type: ``(n_dims + 1, n_dims + 1)`` `ndarray`
        """
        return self._h_matrix

    def set_h_matrix(
        self, value: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        r"""Deprecated
        Deprecated - do not use this method - you are better off just creating
        a new transform!

        Updates ``h_matrix``, optionally performing sanity checks.

        Note that it won't always be possible to manually specify the
        ``h_matrix`` through this method, specifically if changing the
        ``h_matrix`` could change the nature of the transform. See
        :attr:`h_matrix_is_mutable` for how you can discover if the
        ``h_matrix`` is allowed to be set for a given class.

        Parameters
        ----------
        value : `ndarray`
            The new homogeneous matrix to set.
        copy : `bool`, optional
            If ``False``, do not copy the h_matrix. Useful for performance.
        skip_checks : `bool`, optional
            If ``True``, skip checking. Useful for performance.

        Raises
        ------
        NotImplementedError
            If :attr:`h_matrix_is_mutable` returns ``False``.
        """
        warn(
            "the public API for mutable operations is deprecated "
            "and will be removed in a future version of Menpo. "
            "Create a new transform instead.",
            MenpoDeprecationWarning,
        )
        if self.h_matrix_is_mutable:
            self._set_h_matrix(value, copy=copy, skip_checks=skip_checks)
        else:
            raise NotImplementedError(
                "h_matrix cannot be set on {}".format(self._transform_str())
            )

    def _set_h_matrix(
        self, value: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        r"""
        Actually updates the ``h_matrix``, optionally performing sanity checks.

        Called by :meth:`set_h_matrix` on classes that have
        :attr:`h_matrix_is_mutable` as ``True``.

        Every subclass should invoke this method internally when the
        ``h_matrix`` needs to be set in order to get the most sanity checking
        possible.

        Parameters
        ----------
        value : `ndarray`
            The new homogeneous matrix to set
        copy : `bool`, optional
            If ``False``, do not copy the h_matrix. Useful for performance.
        skip_checks : `bool`, optional
            If ``True``, skip checking. Useful for performance.
        """
        if copy:
            value = value.copy()
        self._h_matrix = value

    @property
    def n_dims(self) -> int:
        r"""
        The dimensionality of the data the transform operates on.

        :type: `int`
        """
        return self.h_matrix.shape[1] - 1

    @property
    def n_dims_output(self) -> int:
        r"""
        The output of the data from the transform.

        :type: `int`
        """
        # doesn't have to be a square homogeneous matrix...
        return self.h_matrix.shape[0] - 1

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        # convert to homogeneous
        h_x = np.hstack([x, np.ones([x.shape[0], 1])])
        # apply the transform
        h_y = h_x.dot(self.h_matrix.T)
        # normalize and return
        return (h_y / h_y[:, -1][:, None])[:, :-1]

    def _as_vector(self) -> NDArray[Any]:
        return self.h_matrix.ravel()

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        """
        Update the state of this object from a vector form.

        Parameters
        ----------
        vector : ``(n_parameters,)`` `ndarray`
            Flattened representation of this object
        """
        self._set_h_matrix(
            vector.reshape(self.h_matrix.shape), copy=True, skip_checks=True
        )

    @property
    def composes_inplace_with(self) -> type | tuple[type, ...]:
        r"""
        :class:`Homogeneous` can swallow composition with any other
        :class:`Homogeneous`, subclasses will have to override and be more
        specific.
        """
        return Homogeneous

    def compose_after_from_vector_inplace(self, vector: NDArray[Any]) -> None:
        self.compose_after_inplace(self.from_vector(vector))

    @property
    def composes_with(self) -> type | tuple[type, ...]:
        r"""
        Any Homogeneous can compose with any other Homogeneous.
        """
        return Homogeneous

    @overload
    def compose_before(self, transform: Homogeneous) -> Homogeneous: ...
    @overload
    def compose_before(self, transform: Transform) -> ComposableTransform: ...
    def compose_before(self, transform: Transform) -> ComposableTransform:
        # only for the type checkers: composing with another Homogeneous gives a Homogeneous (the first class the two
        # share), anything else a TransformChain
        return ComposableTransform.compose_before(self, transform)

    @overload
    def compose_after(self, transform: Homogeneous) -> Homogeneous: ...
    @overload
    def compose_after(self, transform: Transform) -> ComposableTransform: ...
    def compose_after(self, transform: Transform) -> ComposableTransform:
        return ComposableTransform.compose_after(self, transform)

    # noinspection PyProtectedMember
    def _compose_before(self, transform: Transform) -> Homogeneous:
        r"""
        Chains an Homogeneous family transform with another transform of the
        same family, producing a new transform that is the composition of
        the two.

        .. note::

            The type of the returned transform is always the first common
            ancestor between self and transform.

            Any Alignment will be lost.

        Parameters
        ----------
        transform : :class:`Homogeneous`
            Transform to be applied **after** self

        Returns
        -------
        transform : :class:`Homogeneous`
            The resulting homogeneous transform.
        """
        # these subclass Homogeneous: imported when composing, not when this module loads
        from .affine import Affine
        from .similarity import Similarity

        # note that this overload of the basic _compose_before is just to
        # deal with the complexities of maintaining the correct class of
        # transform upon composition
        transform = _as_homogeneous(transform)
        if isinstance(transform, type(self)):
            # He is a subclass of me - I can swallow him.
            # What if I'm an Alignment though? Rules of composition state we
            # have to produce a non-Alignment result. Nasty, but we check
            # here to save a lot of repetition.
            if isinstance(self, HomogFamilyAlignment):
                new_self = self.as_non_alignment()
            else:
                new_self = self.copy()
            new_self._compose_before_inplace(transform)
        elif isinstance(self, type(transform)):
            # I am a subclass of him - he can swallow me
            new_self = transform._compose_after(self)
        elif isinstance(self, Similarity) and isinstance(transform, Similarity):
            # we're both in the Similarity family
            new_self = Similarity(self.h_matrix)
            new_self._compose_before_inplace(transform)
        elif isinstance(self, Affine) and isinstance(transform, Affine):
            # we're both in the Affine family
            new_self = Affine(self.h_matrix)
            new_self._compose_before_inplace(transform)
        else:
            # at least one of us is Homogeneous
            new_self = Homogeneous(self.h_matrix)
            new_self._compose_before_inplace(transform)
        return new_self

    # noinspection PyProtectedMember
    def _compose_after(self, transform: Transform) -> Homogeneous:
        r"""
        Chains an Homogeneous family transform with another transform of the
        same family, producing a new transform that is the composition of
        the two.

        .. note::

            The type of the returned transform is always the first common
            ancestor between self and transform.

            Any Alignment will be lost.


        Parameters
        ----------
        transform : :class:`Homogeneous`
            Transform to be applied **before** self

        Returns
        -------
        transform : :class:`Homogeneous`
            The resulting homogeneous transform.
        """
        # these subclass Homogeneous: imported when composing, not when this module loads
        from .affine import Affine
        from .similarity import Similarity

        # note that this overload of the basic _compose_after is just to
        # deal with the complexities of maintaining the correct class of
        # transform upon composition
        transform = _as_homogeneous(transform)
        if isinstance(transform, type(self)):
            # He is a subclass of me - I can swallow him.
            # What if I'm an Alignment though? Rules of composition state we
            # have to produce a non-Alignment result. Nasty, but we check
            # here to save a lot of repetition.
            if isinstance(self, HomogFamilyAlignment):
                new_self = self.as_non_alignment()
            else:
                new_self = self.copy()
            new_self._compose_after_inplace(transform)
        elif isinstance(self, type(transform)):
            # I am a subclass of him - he can swallow me
            new_self = transform._compose_before(self)
        elif isinstance(self, Similarity) and isinstance(transform, Similarity):
            # we're both in the Similarity family
            new_self = Similarity(self.h_matrix)
            new_self._compose_after_inplace(transform)
        elif isinstance(self, Affine) and isinstance(transform, Affine):
            # we're both in the Affine family
            new_self = Affine(self.h_matrix)
            new_self._compose_after_inplace(transform)
        else:
            # at least one of us is Homogeneous
            new_self = Homogeneous(self.h_matrix)
            new_self._compose_after_inplace(transform)
        return new_self

    def _compose_before_inplace(self, transform: Transform) -> None:
        # Compose machinery will guarantee this is only invoked in the right
        # circumstances (e.g. the types will match) so we don't need to block
        # the setting of the matrix
        self._set_h_matrix(
            np.dot(_as_homogeneous(transform).h_matrix, self.h_matrix),
            copy=False,
            skip_checks=True,
        )

    def _compose_after_inplace(self, transform: Transform) -> None:
        # Compose machinery will guarantee this is only invoked in the right
        # circumstances (e.g. the types will match) so we don't need to block
        # the setting of the matrix
        self._set_h_matrix(
            np.dot(self.h_matrix, _as_homogeneous(transform).h_matrix),
            copy=False,
            skip_checks=True,
        )

    @property
    def has_true_inverse(self) -> bool:
        r"""
        The pseudoinverse is an exact inverse.

        :type: ``True``
        """
        return True

    def pseudoinverse(self) -> Self:
        r"""
        The pseudoinverse of the transform - that is, the transform that
        results from swapping `source` and `target`, or more formally, negating
        the transforms parameters. If the transform has a true inverse this
        is returned instead.

        :type: :class:`Homogeneous`
        """
        # Skip the checks as we know inverse of a homogeneous is a homogeneous
        return self.__class__(
            self._h_matrix_pseudoinverse(), copy=False, skip_checks=True
        )

    def _h_matrix_pseudoinverse(self) -> NDArray[Any]:
        return np.linalg.inv(self.h_matrix)


def _as_homogeneous(transform: Transform) -> Homogeneous:
    # a Homogeneous composes (in place too) only with what its composes_with and composes_inplace_with allow, all of
    # them Homogeneous, so its composition hooks are only given those
    if not isinstance(transform, Homogeneous):
        raise TypeError(
            f"a Homogeneous transform composes only with Homogeneous transforms, not {type(transform).__name__}"
        )
    return transform


if TYPE_CHECKING:
    from numpy.typing import NDArray
