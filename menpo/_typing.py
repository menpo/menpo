"""Names that annotations across Menpo share."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from typing_extensions import override

#: the corners and points that are passed around as tuples, lists or arrays.
Coordinates: TypeAlias = Sequence[float] | NDArray[np.generic]
#: ``(n_points, n_dims)`` floats: the points of a shape.
Points: TypeAlias = NDArray[np.float64]
#: ``(n_channels, *shape)`` pixels of an image.
Pixels: TypeAlias = NDArray[np.generic]
#: the scale of the pixels of an image, as it is passed to ``normalize``: a function of the pixels and the ``axis`` to reduce.
ScaleFunc: TypeAlias = Callable[..., float | NDArray[Any]]
#: what is passed to ``_transform``: a function from the spatial data of an object to its transformed data.
TransformFunc: TypeAlias = Callable[[NDArray[Any]], NDArray[Any]]

__all__ = ["Coordinates", "Pixels", "Points", "ScaleFunc", "TransformFunc", "override"]
