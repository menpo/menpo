from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, Self, cast

if TYPE_CHECKING:
    from numpy.typing import NDArray


class _Vectorized(Protocol):
    def as_vector(self) -> NDArray[Any]: ...


class _InvertibleVectorized(Protocol):
    def pseudoinverse(self) -> _Vectorized: ...


class _VectorizableInvertible(Protocol):
    """What a VInvertible is mixed into: a Vectorizable that is Invertible."""

    def from_vector(self, vector: NDArray[Any]) -> _InvertibleVectorized: ...


class Invertible(object):
    r"""
    Mix-in for invertible transforms. Provides an interface for taking the
    `pseudo` or true inverse of a transform.

    Has to be implemented in conjunction with :map:`Transform`.
    """

    @property
    def has_true_inverse(self) -> bool:
        r"""
        ``True`` if the pseudoinverse is an exact inverse.

        :type: `bool`
        """
        raise NotImplementedError()

    def pseudoinverse(self) -> Self:
        r"""
        The pseudoinverse of the transform - that is, the transform that
        results from swapping `source` and `target`, or more formally, negating
        the transforms parameters. If the transform has a true inverse this
        is returned instead.

        :type: ``type(self)``
        """
        raise NotImplementedError()


class VInvertible(Invertible):
    r"""
    Mix-in for :map:`Vectorizable` :map:`Invertible` :map:`Transform` s.

    Prefer this mix-in over :map:`Invertible` if the :map:`Transform` in
    question is :map:`Vectorizable` as this adds :meth:`from_vector` variants
    to the :map:`Invertible` interface. These can be tuned for performance,
    and are, for instance, needed by some of the machinery of fit.
    """

    def pseudoinverse_vector(self, vector: NDArray[Any]) -> NDArray[Any]:
        r"""
        The vectorized pseudoinverse of a provided vector instance.
        Syntactic sugar for::

            self.from_vector(vector).pseudoinverse().as_vector()

        Can be much faster than the explict call as object creation can be
        entirely avoided in some cases.

        Parameters
        ----------
        vector :  ``(n_parameters,)`` `ndarray`
            A vectorized version of ``self``

        Returns
        -------
        pseudoinverse_vector : ``(n_parameters,)`` `ndarray`
            The pseudoinverse of the vector provided
        """
        # from_vector comes from the Vectorizable this is mixed into
        host = cast(_VectorizableInvertible, self)
        return host.from_vector(vector).pseudoinverse().as_vector()
