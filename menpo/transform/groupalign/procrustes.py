from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from menpo.base import describe

from ..homogeneous import AlignmentSimilarity
from .base import MultipleAlignment

if TYPE_CHECKING:
    from menpo.shape.pointcloud import PointCloud


class GeneralizedProcrustesAnalysis(MultipleAlignment):
    r"""
    Class for aligning multiple source shapes between them.

    After construction, the :map:`AlignmentSimilarity` transforms used to map
    each `source` optimally to the `target` can be found at `transforms`.

    Parameters
    ----------
    sources : `list` of :map:`PointCloud`
        List of pointclouds to be aligned.
    target : :map:`PointCloud`, optional
        The target :map:`PointCloud` to align the sources to first. If
        ``None``, the first source, scaled about its centre to the mean size
        (:meth:`PointCloud.norm`) of the sources. Each iteration then aligns
        the sources to their mean, scaled to the size of this first target.
    allow_mirror : `bool`, optional
        If ``True``, the Kabsch algorithm check is not performed, and mirroring
        of the Rotation matrix is permitted.
    orientation : ``{'mean', 'first'}``, optional
        With no `target`, the orientation the sources are aligned in. The
        alignment starts from the first source, so it would leave them in its
        orientation (upside down, if it is). With ``'mean'`` the aligned sources
        are turned, about the target's centre, to the sources' mean
        orientation: the inverse of the rotation nearest to the mean of the
        rotations that align them, which does not depend on their order. With
        ``'first'`` they stay in the first source's. A given `target` is
        always kept.

    Raises
    ------
    ValueError
        Need at least two sources to align
    """

    def __init__(
        self,
        sources: list[PointCloud],
        target: PointCloud | None = None,
        allow_mirror: bool = False,
        orientation: Literal["mean", "first"] = "mean",
    ) -> None:
        if orientation not in ("mean", "first"):
            raise ValueError(
                "orientation must be 'mean' or 'first', not {!r}".format(orientation)
            )
        super(GeneralizedProcrustesAnalysis, self).__init__(sources, target=target)
        initial_target = self.target
        if target is None:
            # the first source at the mean size of the sources (the mean of the unaligned sources can be anything,
            # down to a single point when a source is a half turn of another)
            from ..compositions import scale_about_centre

            size = sum(source.norm() for source in self.sources) / self.n_sources
            self.target = scale_about_centre(
                self.target, size / self.target.norm()
            ).apply(self.target)
        self.transforms = [
            AlignmentSimilarity(source, self.target, allow_mirror=allow_mirror)
            for source in self.sources
        ]
        self.initial_target_scale = self.target.norm()
        self.n_iterations = 1
        self.max_iterations = 100
        self.converged = self._recursive_procrustes()
        if target is not None:
            self.target = initial_target
        elif orientation == "mean":
            self._turn_to_the_mean_orientation(allow_mirror)

    def _turn_to_the_mean_orientation(self, allow_mirror: bool) -> None:
        # the linear part of each alignment less its uniform scale: the rotation that aligns its source
        from menpo.shape import PointCloud

        n_dims = self.target.n_dims
        rotations = []
        for t in self.transforms:
            linear = t.h_matrix[:n_dims, :n_dims]
            rotations.append(linear / np.abs(np.linalg.det(linear)) ** (1.0 / n_dims))
        # the rotation nearest to their mean (the chordal mean): it turned the sources on average
        u, _, vt = np.linalg.svd(np.mean(rotations, axis=0))
        signs = np.ones(n_dims)
        if not allow_mirror:
            signs[-1] = np.sign(np.linalg.det(u @ vt))
        mean_rotation = u @ np.diag(signs) @ vt
        # turn the target back by it, about its centre (points are rows: p R turns by R's inverse)
        centre = self.target.centre()
        turned = PointCloud((self.target.points - centre) @ mean_rotation + centre)
        for t in self.transforms:
            t.set_target(turned)
        self.target = turned

    def _recursive_procrustes(self) -> bool:
        r"""
        Recursively calculates a procrustes alignment.
        """
        # Avoid circular imports
        from menpo.shape import PointCloud, mean_pointcloud

        from ..compositions import scale_about_centre

        if self.n_iterations > self.max_iterations:
            return False
        new_tgt = mean_pointcloud(
            [PointCloud(t.aligned_source().points, copy=False) for t in self.transforms]
        )
        # rescale the new_target to be the same size as the original about
        # it's centre
        rescale = scale_about_centre(
            new_tgt, self.initial_target_scale / new_tgt.norm()
        )
        rescale._apply_inplace(new_tgt)
        # check to see if we have converged yet
        delta_target = np.linalg.norm(self.target.points - new_tgt.points)
        if delta_target < 1e-6:
            return True
        else:
            self.n_iterations += 1
            for t in self.transforms:
                t.set_target(new_tgt)
            self.target = new_tgt
            return self._recursive_procrustes()

    def mean_aligned_shape(self) -> PointCloud:
        r"""
        Returns the mean of the aligned shapes.

        :type: :map:`PointCloud`
        """
        from menpo.shape import PointCloud

        return PointCloud(np.mean([t.target.points for t in self.transforms], axis=0))

    def mean_alignment_error(self) -> float:
        r"""
        Returns the average error of the recursive procrustes alignment.

        :type: `float`
        """
        return sum([t.alignment_error() for t in self.transforms]) / self.n_sources

    def __str__(self) -> str:
        return describe(
            self,
            {
                "n_sources": self.n_sources,
                "converged": self.converged,
                "n_iterations": self.n_iterations,
                "mean_alignment_error": "{:.6f}".format(self.mean_alignment_error()),
            },
        )
