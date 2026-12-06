from __future__ import annotations

import math
from functools import reduce
from typing import TYPE_CHECKING, Any

import numpy as np

from .affine import Affine
from .base import HomogFamilyAlignment

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.shape.pointcloud import PointCloud


class Similarity(Affine):
    r"""
    Specialist version of an :map:`Affine` that is guaranteed to be a
    Similarity transform.

    Parameters
    ----------
    h_matrix : ``(n_dims + 1, n_dims + 1)`` `ndarray`
        The homogeneous matrix of the affine transformation.
    copy : `bool`, optional
        If ``False`` avoid copying ``h_matrix`` for performance.
    skip_checks : `bool`, optional
        If ``True`` avoid sanity checks on ``h_matrix`` for performance.
    """

    def __init__(
        self, h_matrix: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        Affine.__init__(self, h_matrix, copy=copy, skip_checks=skip_checks)

    @classmethod
    def init_identity(cls, n_dims: int) -> Similarity:
        r"""
        Creates an identity transform.

        Parameters
        ----------
        n_dims : `int`
            The number of dimensions.

        Returns
        -------
        identity : :class:`Similarity`
            The identity matrix transform.
        """
        return cls(np.eye(n_dims + 1), copy=False, skip_checks=True)

    def _transform_str(self) -> str:
        r"""
        A string representation explaining what this similarity transform does.

        Returns
        -------
        string : `str`
            String representation of transform.
        """
        header = "Similarity decomposing into:"
        list_str = [t._transform_str() for t in self.decompose()]
        return header + reduce(lambda x, y: x + "\n" + "  " + y, list_str, "  ")

    @property
    def n_parameters(self) -> int:
        r"""Number of parameters of Similarity

        2D Similarity - 4 parameters ::

            [(1 + a), -b,      tx]
            [b,       (1 + a), ty]

        3D Similarity: Currently not supported

        Returns
        -------
        n_parameters : `int`
            The transform parameters

        Raises
        ------
        DimensionalityError, NotImplementedError
            Only 2D transforms are supported.
        """
        if self.n_dims == 2:
            return 4
        elif self.n_dims == 3:
            raise NotImplementedError(
                "3D similarity transforms cannot be vectorized yet."
            )
        else:
            raise ValueError(
                "Only 2D and 3D Similarity transforms are currently supported."
            )

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the parameters of the transform as a 1D array. These parameters
        are parametrised as deltas from the identity warp. The parameters
        are output in the order ``[a, b, tx, ty]``, given that
        ``a = k cos(theta) - 1`` and ``b = k sin(theta)`` where ``k`` is a
        uniform scale and `theta` is a clockwise rotation in radians.

        **2D**

        ========= ===========================================
        parameter definition
        ========= ===========================================
        a         `a = k cos(theta) - 1`
        b         `b = k sin(theta)`
        tx        Translation in `x`
        ty        Translation in `y`
        ========= ===========================================

        .. note::

            Only 2D transforms are currently supported.

        Returns
        -------
        params : ``(P,)`` `ndarray`
            The values that parameterise the transform.

        Raises
        ------
        DimensionalityError, NotImplementedError
            If the transform is not 2D
        """
        n_dims = self.n_dims
        if n_dims == 2:
            params = self.h_matrix - np.eye(n_dims + 1)
            # Pick off a, b, tx, ty
            params = params[:n_dims, :].ravel(order="F")
            # Pick out a, b, tx, ty
            return params[[0, 1, 4, 5]]
        elif n_dims == 3:
            raise NotImplementedError(
                "3D similarity transforms cannot be vectorized yet."
            )
        else:
            raise ValueError(
                "Only 2D and 3D Similarity transforms are currently supported."
            )

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        r"""
        Returns an instance of the transform from the given parameters,
        expected to be in Fortran ordering.

        Supports rebuilding from 2D parameter sets.

        2D Similarity: 4 parameters ::

            [a, b, tx, ty]

        Parameters
        ----------
        vector : ``(P,)`` `ndarray`
            The array of parameters.

        Raises
        ------
        DimensionalityError, NotImplementedError
            Only 2D transforms are supported.
        """
        if vector.shape[0] == 4:
            homog = np.eye(3)
            homog[0, 0] += vector[0]
            homog[1, 1] += vector[0]
            homog[0, 1] = -vector[1]
            homog[1, 0] = vector[1]
            homog[:2, 2] = vector[2:]
            self._set_h_matrix(homog, skip_checks=True, copy=False)
        elif vector.shape[0] == 7:
            raise NotImplementedError(
                "3D similarity transforms cannot be vectorized yet."
            )
        else:
            raise ValueError(
                "Only 2D and 3D Similarity transforms are currently supported."
            )


class AlignmentSimilarity(HomogFamilyAlignment, Similarity):
    """
    Infers the similarity transform relating two vectors with the same
    dimensionality. This is the least-squares Procrustes alignment of the
    `source` to the `target`, as in :func:`procrustes_alignment`.

    Parameters
    ----------
    source : :map:`PointCloud`
        The source pointcloud instance used in the alignment
    target : :map:`PointCloud`
        The target pointcloud instance used in the alignment
    rotation: `bool`, optional
        If ``False``, the rotation component of the similarity transform is not
        inferred.
    allow_mirror : `bool`, optional
        If ``True``, the Kabsch algorithm check is not performed, and mirroring
        of the Rotation matrix is permitted.
    """

    def __init__(
        self,
        source: PointCloud,
        target: PointCloud,
        rotation: bool = True,
        allow_mirror: bool = False,
    ) -> None:
        HomogFamilyAlignment.__init__(self, source, target)
        self.rotation = rotation
        self.allow_mirror = allow_mirror
        h_matrix = _procrustes_h_matrix(
            source.points, target.points, rotation=rotation, allow_mirror=allow_mirror
        )
        Similarity.__init__(self, h_matrix, copy=False, skip_checks=True)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # older menpo did not keep `rotation`: its alignments aligned with rotation when their target was set
        state.setdefault("rotation", True)
        self.__dict__.update(state)

    def _set_h_matrix(
        self, value: NDArray[Any], copy: bool = True, skip_checks: bool = False
    ) -> None:
        r"""
        Updates ``h_matrix``, optionally performing sanity checks.

        .. note::

            Updating the ``h_matrix`` of an :map:`AlignmentSimilarity` (by
            composing it, or from a vector) after it is made moves the target
            to the aligned source.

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
        Similarity._set_h_matrix(self, value, copy=copy, skip_checks=skip_checks)
        if made:
            self._sync_target_from_state()

    def _sync_state_from_target(self) -> None:
        h_matrix = _procrustes_h_matrix(
            self.source.points,
            self.target.points,
            rotation=self.rotation,
            allow_mirror=self.allow_mirror,
        )
        # the plain setter, which does not move the target
        Similarity._set_h_matrix(self, h_matrix, copy=False, skip_checks=True)

    def as_non_alignment(self) -> Similarity:
        r"""
        Returns a copy of this similarity without it's alignment nature.

        Returns
        -------
        transform : :map:`Similarity`
            A version of this similarity with the same transform behavior but
            without the alignment logic.
        """
        return Similarity(self.h_matrix, skip_checks=True)


def procrustes_alignment(
    source: PointCloud,
    target: PointCloud,
    rotation: bool = True,
    allow_mirror: bool = False,
) -> Similarity:
    r"""
    Returns the similarity transform that aligns the `source` to the `target`.

    Parameters
    ----------
    source : :map:`PointCloud`
        The source pointcloud
    target : :map:`PointCloud`
        The target pointcloud
    rotation : `bool`, optional
        If ``True``, rotation is allowed in the Procrustes calculation. If
        ``False``, only scale and translation effects are allowed in the
        returned transform.
    allow_mirror : `bool`, optional
        If ``True``, the Kabsch algorithm check is not performed, and mirroring
        of the Rotation matrix is permitted.

    Returns
    -------
    transform : :map:`Similarity`
        A :map:`Similarity` transform that optimally aligns the `source` to
        `target`.

    Notes
    -----
    The alignment minimizes the sum of squared distances between the aligned
    source and the target (Umeyama, 1991). With :math:`X` and :math:`Y` the
    centred source and target and :math:`R` the optimal rotation (the identity
    without rotation), the scale is

    .. math::

        s = \frac{\operatorname{tr}(R^T Y^T X)}{\|X\|^2},

    the sum of the singular values of the correlation :math:`Y^T X` (the last
    one negated when a reflection would be better but is not allowed) over the
    squared norm of the centred source. Without rotation it is
    :math:`\langle X, Y \rangle / \|X\|^2`, which is negative if the target
    is nearer a half turn of the source.
    """
    return Similarity(
        _procrustes_h_matrix(
            source.points, target.points, rotation=rotation, allow_mirror=allow_mirror
        ),
        copy=False,
        skip_checks=True,
    )


def _procrustes_h_matrix_2d(
    source: NDArray[Any], target: NDArray[Any], rotation: bool, allow_mirror: bool
) -> NDArray[Any]:
    # The 2D similarity that aligns the source to the target, in closed form. With the correlation
    # [[a, b], [c, d]] of the centred target and source, the optimal rotation is by atan2(c - b, a + d) and the
    # optimal reflection (when mirroring is allowed and it is better: a larger trace of R^T times the correlation)
    # about atan2(c + b, a - d); that trace, hypot(a + d, c - b) or hypot(a - d, c + b), is the sum of the signed
    # singular values of the correlation, and over the squared norm of the centred source is the least-squares
    # scale. The same as the SVD of the correlation to rounding, about three times faster.
    source_centre = source.mean(axis=0)
    target_centre = target.mean(axis=0)
    centred_source = source - source_centre
    centred_target = target - target_centre
    source_norm2 = float((centred_source * centred_source).sum())
    (a, b), (c, d) = centred_target.T.dot(centred_source)
    if rotation:
        if allow_mirror and math.hypot(a - d, c + b) > math.hypot(a + d, c - b):
            angle = math.atan2(c + b, a - d)
            cos, sin = math.cos(angle), math.sin(angle)
            scale = math.hypot(a - d, c + b) / source_norm2
            linear = scale * np.array([[cos, sin], [sin, -cos]])
        else:
            angle = math.atan2(c - b, a + d)
            cos, sin = math.cos(angle), math.sin(angle)
            scale = math.hypot(a + d, c - b) / source_norm2
            linear = scale * np.array([[cos, -sin], [sin, cos]])
    else:
        linear = (a + d) / source_norm2 * np.eye(2)
    h_matrix = np.eye(3)
    h_matrix[:2, :2] = linear
    h_matrix[:2, 2] = target_centre - linear.dot(source_centre)
    return h_matrix


def _procrustes_h_matrix(
    source: NDArray[Any],
    target: NDArray[Any],
    rotation: bool = True,
    allow_mirror: bool = False,
) -> NDArray[Any]:
    # The homogeneous matrix of procrustes_alignment, of the points of the source and the target. In 2D in closed
    # form.
    if source.shape[1] == 2:
        return _procrustes_h_matrix_2d(source, target, rotation, allow_mirror)
    return _procrustes_h_matrix_nd(source, target, rotation, allow_mirror)


def _procrustes_h_matrix_nd(
    source: NDArray[Any], target: NDArray[Any], rotation: bool, allow_mirror: bool
) -> NDArray[Any]:
    # The similarity that aligns the source to the target in any dimension (Umeyama, 1991): the optimal rotation R
    # of the centred points (the identity without rotation), then the least-squares scale
    # trace(R^T C) / ||centred source||^2 of their correlation C, and the translation that takes the source's
    # centre to the target's.
    from .rotation import _optimal_rotation_matrix

    n_dims = source.shape[1]
    source_centre = source.mean(axis=0)
    target_centre = target.mean(axis=0)
    centred_source = source - source_centre
    centred_target = target - target_centre
    if rotation:
        rotating = _optimal_rotation_matrix(
            centred_source, centred_target, allow_mirror=allow_mirror
        )
    else:
        rotating = np.eye(n_dims)
    source_norm2 = float((centred_source * centred_source).sum())
    scale = (
        float((centred_source.dot(rotating.T) * centred_target).sum()) / source_norm2
    )
    h_matrix = np.eye(n_dims + 1)
    h_matrix[:-1, :-1] = scale * rotating
    h_matrix[:-1, -1] = target_centre - h_matrix[:-1, :-1].dot(source_centre)
    return h_matrix
