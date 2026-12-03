from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, Self, overload
from warnings import warn

import numpy as np

from menpo.base import MenpoDeprecationWarning
from menpo.transform import Translation

from .base import Image, round_image_shape

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray
    from typing_extensions import deprecated

    from menpo.shape.pointcloud import PointCloud
else:

    def deprecated(message: str) -> Any:
        # typing_extensions.deprecated for type checkers only: the shim warns by itself at run time
        return lambda cls: cls


class PointInPointcloud(Protocol):
    """The ``point_in_pointcloud`` of :meth:`Image.constrain_to_pointcloud` and friends: given the
    boundary and the ``(n, n_dims)`` indices of the pixels to test, say which of them are inside."""

    def __call__(
        self, pcloud: PointCloud, indices: NDArray[Any], /
    ) -> NDArray[Any]: ...


def pwa_point_in_pointcloud(
    pcloud: PointCloud, indices: NDArray[Any], batch_size: int | None = None
) -> NDArray[Any]:
    """
    Make sure that the decision of whether a point is inside or outside
    the PointCloud is exactly the same as how PWA calculates triangle
    containment. Then, we use the trick of setting the mask to all the
    points that were NOT outside the triangulation. Otherwise, all points
    were inside and we just return those as ``True``. In general, points
    on the boundary are counted as inside the polygon.

    Parameters
    ----------
    pcloud : :map:`PointCloud`
        The pointcloud to use for the containment test.
    indices : (d, n_dims) `ndarray`
        The list of pixel indices to test.
    batch_size : `int` or ``None``, optional
        See constrain_to_pointcloud for more information about the batch_size
        parameter.

    Returns
    -------
    mask : (d,) `bool ndarray`
        Whether each pixel index was in inside the convex hull of the
        pointcloud or not.
    """
    from menpo.transform.piecewiseaffine import (
        PiecewiseAffine,
        TriangleContainmentError,
    )

    try:
        pwa = PiecewiseAffine(pcloud, pcloud)
        pwa.apply(indices, batch_size=batch_size)
        return np.ones(indices.shape[0], dtype=bool)
    except TriangleContainmentError as e:
        return ~e.points_outside_source_domain


def convex_hull_point_in_pointcloud(
    pcloud: PointCloud, indices: NDArray[Any]
) -> NDArray[Any]:
    """
    Uses the matplotlib ``contains_points`` method, which in turn uses:

        "Crossings Multiply algorithm of InsideTest"
        By Eric Haines, 3D/Eye Inc, erich@eye.com
        http://erich.realtimerendering.com/ptinpoly/

    This algorithm uses a per-pixel test and thus tends to produce smoother
    edges. We also guarantee that all points inside PointCloud will be
    included by calculating the **convex hull** of the pointcloud before
    doing the point inside test.

    Points on the boundary are counted as **outside** the polygon.

    Parameters
    ----------
    pcloud : :map:`PointCloud`
        The pointcloud to use for the containment test.
    indices : (d, n_dims) `ndarray`
        The list of pixel indices to test.

    Returns
    -------
    mask : (d,) `bool ndarray`
        Whether each pixel index was in inside the convex hull of the
        pointcloud or not.
    """
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull

    c_hull = ConvexHull(pcloud.points)
    polygon = pcloud.points[c_hull.vertices, :]

    return Path(polygon).contains_points(indices)


def mask_from_array(mask_data: NDArray[Any], copy: bool = True) -> Image[np.bool_]:
    r"""
    A mask (an :map:`Image` of one channel of `bool` pixels) from an array of
    any number of dimensions **without** a channel axis, coerced to `bool`: what
    ``BooleanImage(mask_data)`` built. For a 2D array of bools, ``Image(mask_data)``
    is the same.

    Parameters
    ----------
    mask_data : ``(M, N, ..., L)`` `ndarray`
        The values of the mask, without a channel axis.
    copy : `bool`, optional
        If ``False``, the data is not copied when it can be avoided (it is if it
        is not `bool` already).

    Returns
    -------
    mask : :map:`Image`
        The mask, with a channel axis of one.
    """
    # Add a channel dimension. This reshape keeps the data C-contiguous
    mask_data = np.asarray(mask_data)
    mask_data = mask_data.reshape((1,) + mask_data.shape)
    # If we are trying not to copy, but the data we have isn't boolean,
    # then unfortunately, we forced to copy anyway!
    if mask_data.dtype != bool:
        mask_data = np.array(mask_data, dtype=bool, copy=True, order="C")
        if not copy:
            warn(
                "The copy flag was NOT honoured. A copy HAS been made. "
                "Please ensure the data you pass is C-contiguous."
            )
    return Image(mask_data, copy=copy)


def _mask_from_pointcloud(
    pointcloud: PointCloud,
    group: str | None = None,
    boundary: float = 0,
    constrain: bool = True,
    fill: bool = True,
) -> Image[np.bool_]:
    # a mask big enough for the pointcloud (moved to the origin, boundary added on every side): with constrain,
    # the pointcloud's hull (fill does not matter: an all-True mask is constrained), else fill everywhere; with
    # the moved pointcloud as landmarks `group`
    minimum = pointcloud.bounds(boundary=boundary)[0]
    origin_pc = Translation(-minimum).apply(pointcloud)
    shape = round_image_shape(origin_pc.range(boundary=boundary), "ceil")
    values = (
        np.ones(shape, dtype=bool)
        if (fill or constrain)
        else np.zeros(shape, dtype=bool)
    )
    new_image = mask_from_array(values, copy=False)
    if constrain:
        new_image = new_image.constrain_to_pointcloud(origin_pc)
    if group is not None:
        new_image.landmarks[group] = origin_pc
    return new_image


def _warn_deprecated(what: str, instead: str) -> None:
    warn(
        "{} is deprecated: a mask is an Image of one channel of bool pixels. "
        "Use {} instead.".format(what, instead),
        MenpoDeprecationWarning,
        stacklevel=3,
    )


class _BooleanImageMeta(type):
    # isinstance(x, BooleanImage) asks whether x is a mask: an Image (not a MaskedImage) of one channel of bools
    def __instancecheck__(cls, obj: object) -> bool:
        from .masked import MaskedImage

        return (
            isinstance(obj, Image)
            and not isinstance(obj, MaskedImage)
            and getattr(obj, "pixels", None) is not None
            and obj.pixels.dtype == bool
            and obj.n_channels == 1
        )


@deprecated(
    "BooleanImage is deprecated: a mask is an Image of one channel of bool pixels, built with Image(...) or "
    "Image.init_blank(..., dtype=bool)"
)
class BooleanImage(Image[np.bool_], metaclass=_BooleanImageMeta):
    r"""
    **Deprecated**: a mask is an :map:`Image` of one channel of `bool`
    pixels, and :map:`Image` has the mask methods (``n_true``,
    ``true_indices``, ``invert``, ``constrain_to_pointcloud``...).

    ``BooleanImage(mask_data)`` and its constructors still work, with a
    :class:`~menpo.base.MenpoDeprecationWarning`, and give an :map:`Image`:

    - ``BooleanImage(mask_data)``: ``Image(mask_data)`` for a 2D `bool`
      array, :func:`mask_from_array` for any other;
    - ``BooleanImage.init_blank(shape, fill=True)``:
      ``Image.init_blank(shape, fill=True, dtype=bool)``;
    - ``BooleanImage.init_from_pointcloud(pointcloud, ...)``:
      ``Image.init_from_pointcloud(pointcloud, fill=True, dtype=bool)``, then
      ``constrain_to_pointcloud``.

    ``isinstance(x, BooleanImage)`` is ``True`` for any such mask, and a
    pickled ``BooleanImage`` loads as one.
    """

    if TYPE_CHECKING:
        # what BooleanImage(mask_data, copy) takes; it gives an Image (see __new__)
        def __init__(self, mask_data: ArrayLike, copy: bool = True) -> None: ...

    else:

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            if not args and not kwargs:
                # unpickling (copyreg.__newobj__ calls cls.__new__(cls)): __setstate__ makes it an Image
                return super().__new__(cls)
            _warn_deprecated("BooleanImage(mask_data)", "Image(mask_data)")
            return mask_from_array(*args, **kwargs)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # a BooleanImage pickled by an older menpo loads as the mask it was
        self.__dict__.update(state)
        self.__class__ = Image  # type: ignore[assignment]  # ty: ignore[invalid-assignment]

    @property
    def mask(self) -> NDArray[np.bool_]:
        r"""
        **Deprecated**: use ``.pixels[0]``. The values of this mask without the
        channel axis (a view: writes go through). For type checkers: at run time
        a mask is an :map:`Image`, whose ``.mask`` warns and gives the same.
        """
        return self.pixels[0]

    @classmethod
    def init_blank(  # ty: ignore[incompatible-method-override]  # the deprecated signature
        cls,
        shape: Sequence[float] | NDArray[Any],
        fill: bool = True,  # type: ignore[override]  # the deprecated signature
        round: str = "ceil",  # type: ignore[override]  # the deprecated signature
        **kwargs: Any,
    ) -> Image[np.bool_]:
        r"""
        **Deprecated**: use ``Image.init_blank(shape, fill=fill, dtype=bool)``.

        A mask of the requested shape, ``fill`` everywhere. Floating point
        values of ``shape`` are rounded by ``round``
        (``{ceil, floor, round}``).
        """
        _warn_deprecated(
            "BooleanImage.init_blank",
            "Image.init_blank(shape, fill=fill, dtype=bool)",
        )
        shape = round_image_shape(shape, round)
        values = np.ones(shape, dtype=bool) if fill else np.zeros(shape, dtype=bool)
        return mask_from_array(values, copy=False)

    @classmethod
    def init_from_channels_at_back(  # type: ignore[override]  # the deprecated signature  # ty: ignore[incompatible-method-override]
        cls, pixels: NDArray[Any]
    ) -> Image[np.bool_]:
        r"""
        **Deprecated**: use :func:`mask_from_array` (a mask has no channel
        axis to move).
        """
        _warn_deprecated(
            "BooleanImage.init_from_channels_at_back", "mask_from_array(pixels)"
        )
        return mask_from_array(pixels)

    @classmethod
    def init_from_pointcloud(  # type: ignore[override]  # the deprecated signature  # ty: ignore[incompatible-method-override]
        cls,
        pointcloud: PointCloud,
        group: str | None = None,
        boundary: float = 0,
        constrain: bool = True,
        fill: bool = True,
    ) -> Image[np.bool_]:
        r"""
        **Deprecated**: use ``Image.init_from_pointcloud(pointcloud,
        group=group, boundary=boundary, fill=fill, dtype=bool)``, then
        ``constrain_to_landmarks(group)``.

        A mask big enough to contain ``pointcloud`` (moved to the origin,
        with ``boundary`` added on every side), ``fill`` everywhere, and by
        default constrained to the convex hull of the pointcloud. With a
        ``group``, the moved pointcloud is attached as landmarks.
        """
        _warn_deprecated(
            "BooleanImage.init_from_pointcloud",
            "Image.init_from_pointcloud(..., dtype=bool).constrain_to_landmarks(group)",
        )
        return _mask_from_pointcloud(
            pointcloud,
            group=group,
            boundary=boundary,
            constrain=constrain,
            fill=fill,
        )
