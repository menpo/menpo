from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np
import scipy.linalg

from menpo.base import describe

from .base import Alignment, Invertible, Transform
from .rbf import R2LogR2RBF

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.shape import PointCloud
    from menpo.transform.rbf import R2LogRRBF


# Note we inherit from Alignment first to get it's n_dims behavior
class ThinPlateSplines(Alignment, Transform, Invertible):
    r"""
    The thin plate splines (TPS) alignment between 2D `source` and `target`
    landmarks.

    ``kernel`` can be used to specify an alternative kernel function. If
    ``None`` is supplied, the :class:`R2LogR2RBF` kernel will be used.

    Parameters
    ----------
    source : ``(N, 2)`` `ndarray`
        The source points to apply the tps from
    target : ``(N, 2)`` `ndarray`
        The target points to apply the tps to
    kernel : :class:`menpo.transform.rbf.RadialBasisFunction`, optional
        The kernel to apply.

    Notes
    -----
    The coefficients solve the TPS system exactly,

    .. math::

        \begin{bmatrix} K & P \\ P^T & 0 \end{bmatrix}
        \begin{bmatrix} w \\ a \end{bmatrix} =
        \begin{bmatrix} v \\ 0 \end{bmatrix},

    where :math:`K` is the kernel between the source points, :math:`P` the
    homogeneous source points and :math:`v` the target points, so the
    transform interpolates the target and its kernel weights satisfy
    :math:`P^T w = 0`. The matrix is factorized once per source and reused
    when only the target changes. Source points that coincide are one
    control point, mapped to the mean of their targets.

    Raises
    ------
    ValueError
        TPS is only with on 2-dimensional data
    """

    def __str__(self) -> str:
        return describe(self, {"n_dims": self.n_dims, "n_points": self.n_points})

    def __init__(
        self,
        source: PointCloud,
        target: PointCloud,
        kernel: R2LogR2RBF | R2LogRRBF | None = None,
    ) -> None:
        Alignment.__init__(self, source, target)
        if self.n_dims != 2:
            raise ValueError("TPS can only be used on 2D data.")
        if kernel is None:
            kernel = R2LogR2RBF(source.points)
        self.kernel = kernel
        # k[i, j] is the rbf weighting between source i and j
        # (of course, k is thus symmetrical and it's diagonal nil)
        self.k = self.kernel.apply(self.source.points)
        # p is a homogeneous version of the source points
        self.p = np.concatenate(
            [np.ones([self.n_points, 1]), self.source.points], axis=1
        )
        o = np.zeros([3, 3])
        top_l = np.concatenate([self.k, self.p], axis=1)
        bot_l = np.concatenate([self.p.T, o], axis=1)
        self.l = np.concatenate([top_l, bot_l], axis=0)
        # coincident source points are one control point (their rows of l are equal, so l is singular): solve with the
        # first of each and give the others no weight
        _, first, control_of_point = np.unique(
            self.source.points, axis=0, return_index=True, return_inverse=True
        )
        self._control_points = first
        self._control_of_point = control_of_point.ravel()
        affine = np.arange(self.n_points, self.n_points + 3)
        rows = np.concatenate([first, affine])
        self._lu = scipy.linalg.lu_factor(self.l[np.ix_(rows, rows)])
        self.v: np.ndarray  # set right after, before anything reads it
        self.y: np.ndarray  # set right after, before anything reads it
        self.coefficients: np.ndarray  # set right after, before anything reads it
        self._build_coefficients()

    def _build_coefficients(self) -> None:
        self.v = self.target.points.T.copy()
        self.y = np.hstack([self.v, np.zeros([2, 3])])
        n_controls = self._control_points.shape[0]
        # the mean target of each control point
        targets = np.zeros([n_controls, 2])
        np.add.at(targets, self._control_of_point, self.target.points)
        targets /= np.bincount(self._control_of_point, minlength=n_controls)[:, None]
        solution = scipy.linalg.lu_solve(
            self._lu, np.concatenate([targets, np.zeros([3, 2])])
        )
        self.coefficients = np.zeros([self.n_points + 3, 2])
        self.coefficients[self._control_points] = solution[:n_controls]
        self.coefficients[-3:] = solution[n_controls:]

    def _sync_state_from_target(self) -> None:
        # now the target is updated, we only have to rebuild the
        # coefficients.
        self._build_coefficients()

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        r"""
        Performs a TPS transform on the given points.

        Parameters
        ----------
        x : ``(N, D)`` `ndarray`
            The points to transform.

        Returns
        -------
        f : ``(N, D)`` `ndarray`
            The transformed points

        Raises
        ------
        ValueError
            TPS can only be applied to 2D data.
        """
        points = x
        if points.shape[1] != self.n_dims:
            raise ValueError("TPS can only be applied to 2D data.")
        x = points[..., 0][:, None]
        y = points[..., 1][:, None]
        # calculate the affine coefficients of the warp
        # (C = Constant component, then X, Y respectively)
        c_affine_c = self.coefficients[-3]
        c_affine_x = self.coefficients[-2]
        c_affine_y = self.coefficients[-1]
        # the affine warp component
        f_affine = c_affine_c + c_affine_x * x + c_affine_y * y
        # calculate a distance matrix (for L2 Norm) between every source
        # and the target
        kernel_dist = self.kernel.apply(points)
        # grab the affine free components of the warp
        c_affine_free = self.coefficients[:-3]
        # build the affine free warp component
        f_affine_free = kernel_dist.dot(c_affine_free)
        return f_affine + f_affine_free

    @property
    def has_true_inverse(self) -> bool:
        r"""
        :type: ``False``
        """
        return False

    def pseudoinverse(self) -> Self:
        r"""
        The pseudoinverse of the transform - that is, the transform that
        results from swapping `source` and `target`, or more formally, negating
        the transforms parameters. If the transform has a true inverse this
        is returned instead.

        :type: ``type(self)``
        """
        # of the same class (e.g. a differentiable TPS), built by the initialiser of the TPS, which subclasses with
        # other parameters do not take
        inverse = type(self).__new__(type(self))
        ThinPlateSplines.__init__(
            inverse,
            self.target,
            self.source,
            kernel=type(self.kernel)(self.target.points),
        )
        return inverse
