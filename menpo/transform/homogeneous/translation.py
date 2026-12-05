from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .affine import DiscreteAffine
from .base import HomogFamilyAlignment
from .similarity import Similarity

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from menpo.shape.pointcloud import PointCloud


class Translation(DiscreteAffine, Similarity):
    r"""
    An ``n_dims``-dimensional translation transform.

    Parameters
    ----------
    translation : ``(n_dims,)`` `ndarray`
        The translation in each axis.
    skip_checks : `bool`, optional
        If ``True`` avoid sanity checks on ``h_matrix`` for performance.
    """

    def __init__(self, translation: ArrayLike, skip_checks: bool = False) -> None:
        shift = np.asarray(translation)
        h_matrix = np.eye(shift.shape[0] + 1)
        h_matrix[:-1, -1] = shift
        Similarity.__init__(self, h_matrix, copy=False, skip_checks=skip_checks)

    @classmethod
    def init_identity(cls, n_dims: int) -> Translation:
        r"""
        Creates an identity transform.

        Parameters
        ----------
        n_dims : `int`
            The number of dimensions.

        Returns
        -------
        identity : :class:`Translation`
            The identity matrix transform.
        """
        return Translation(np.zeros(n_dims))

    def _transform_str(self) -> str:
        message = "Translation by {}".format(self.translation_component)
        return message

    @property
    def n_parameters(self) -> int:
        r"""
        The number of parameters: ``n_dims``

        :type: `int`
        """
        return self.n_dims

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the parameters of the transform as a 1D array. These parameters
        are parametrised as deltas from the identity warp. The parameters
        are output in the order ``[t0, t1, ...]``.

        +-----------+--------------------------------------------+
        |parameter | definition                                  |
        +==========+=============================================+
        |t0        | The translation in the first axis           |
        |t1        | The translation in the second axis          |
        |...       | ...                                         |
        |tn        | The translation in the nth axis             |
        +----------+---------------------------------------------+

        Returns
        -------
        ts : ``(n_dims,)`` `ndarray`
            The translation in each axis.
        """
        return self.h_matrix[:-1, -1]

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        r"""
        Updates the :class:`Translation` inplace.

        Parameters
        ----------
        vector : ``(n_dims,)`` `ndarray`
            The array of parameters.
        """
        self.h_matrix[:-1, -1] = vector

    def pseudoinverse(self) -> Translation:
        r"""
        The inverse translation (negated).

        :type: :class:`Translation`
        """
        return Translation(-self.translation_component, skip_checks=True)


class AlignmentTranslation(HomogFamilyAlignment, Translation):
    r"""
    Constructs a :class:`Translation` by finding the optimal translation
    transform to align `source` to `target`.

    Parameters
    ----------
    source : :map:`PointCloud`
        The source pointcloud instance used in the alignment
    target : :map:`PointCloud`
        The target pointcloud instance used in the alignment
    """

    def __init__(self, source: PointCloud, target: PointCloud) -> None:
        HomogFamilyAlignment.__init__(self, source, target)
        Translation.__init__(self, target.centre() - source.centre())

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        r"""
        Updates the :class:`Translation` inplace.

        Parameters
        ----------
        vector : ``(n_dims,)`` `ndarray`
            The array of parameters.
        """
        Translation._from_vector_inplace(self, vector)
        self._sync_target_from_state()

    def _set_h_matrix(
        self, value: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        r"""
        Updates ``h_matrix``, optionally performing sanity checks.

        .. note::

            Updating the ``h_matrix`` of an :map:`AlignmentTranslation` (by
            composing it) after it is made moves the target to the aligned
            source.

        Parameters
        ----------
        value : `ndarray`
            The new homogeneous matrix to set
        copy : `bool`, optional
            If ``False`` do not copy the h_matrix. Useful for performance.
        skip_checks : `bool`, optional
            If ``True`` skip checking. Useful for performance.
        """
        made = self._h_matrix is not None
        Translation._set_h_matrix(self, value, copy=copy, skip_checks=skip_checks)
        if made:
            self._sync_target_from_state()

    def _sync_state_from_target(self) -> None:
        translation = self.target.centre() - self.source.centre()
        self.h_matrix[:-1, -1] = translation

    def as_non_alignment(self) -> Translation:
        r"""
        Returns a copy of this translation without its alignment nature.

        Returns
        -------
        transform : :map:`Translation`
            A version of this transform with the same transform behavior but
            without the alignment logic.
        """
        return Translation(self.translation_component)
