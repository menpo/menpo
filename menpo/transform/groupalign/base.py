from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from menpo.shape.pointcloud import PointCloud


class MultipleAlignment(object):
    r"""
    Abstract base class for aligning multiple `source` shapes to a `target`
    shape.

    Parameters
    ----------
    sources : `list` of :map:`PointCloud`
        List of pointclouds to be aligned.
    target : :map:`PointCloud`, optional
        The target :map:`PointCloud` to align each source to.
        If ``None``, then the first source is used.

    Raises
    ------
    ValueError
        Need at least two sources to align
    """

    def __repr__(self) -> str:
        # as for the other Menpo objects: the notebook shows str (see issue #752)
        return self.__str__()

    def __init__(
        self, sources: list[PointCloud], target: PointCloud | None = None
    ) -> None:
        from menpo.shape import PointCloud

        if len(sources) < 2 and target is None:
            raise ValueError("Need at least two sources to align")
        self.n_sources = len(sources)
        self.n_points, self.n_dims = sources[0].n_points, sources[0].n_dims
        self.sources = sources
        if target is None:
            # the first source is the reference, as in Gower (1975), and not the mean of the unaligned sources: that
            # mean mixes their poses, so it can be far from any of them or degenerate. Rotated copies of one shape
            # average to a shrunken copy (by the mean of their cosines), and copies at opposite rotations to a point,
            # which every alignment then collapses onto
            self.target = PointCloud(self.sources[0].points)
        else:
            if (target.n_points, target.n_dims) != (self.n_points, self.n_dims):
                raise ValueError(
                    "The target has {} points in {}D, the sources have {} in {}D.".format(
                        target.n_points, target.n_dims, self.n_points, self.n_dims
                    )
                )
            self.target = target
