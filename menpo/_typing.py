"""Names that annotations across Menpo share."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from typing_extensions import override
else:

    def override(method):
        """``typing.override`` (Python 3.12) for the checker only: it does nothing when the code runs."""
        return method


#: the corners and points that are passed around as tuples, lists or arrays.
Coordinates: TypeAlias = Sequence[float] | NDArray[np.generic]
#: ``(n_points, n_dims)`` floats: the points of a shape.
Points: TypeAlias = NDArray[np.float64]
#: ``(n_channels, *shape)`` pixels of an image.
Pixels: TypeAlias = NDArray[np.generic]

__all__ = ["Coordinates", "Pixels", "Points", "override"]
