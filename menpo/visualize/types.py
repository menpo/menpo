"""Types of the options of the viewers (``view``, ``view_widget``, ``plot_*``), so that they can be annotated."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

from numpy.typing import NDArray

#: a colour for matplotlib: a name or a letter (``"r"``), or the (r, g, b) or (r, g, b, a) values in [0, 1]
Colour: TypeAlias = str | Sequence[float] | NDArray[Any]
#: a colour, or one per item (per line, per group of landmarks, ...)
Colours: TypeAlias = Colour | Sequence[Colour]
#: ``float``: the padding around the shape as a fraction of its size; two values: the limits of the axis;
#: ``None``: set automatically
Limits: TypeAlias = float | Sequence[float] | None
#: the ticks of an axis (``None``: matplotlib's)
Ticks: TypeAlias = Sequence[float] | NDArray[Any] | None
#: the values of a curve
Curve: TypeAlias = Sequence[float] | NDArray[Any]
#: one curve, or a list of curves
Curves: TypeAlias = Curve | Sequence[Curve]
#: the figure to draw on: a matplotlib figure number or name (``None``: the current figure)
FigureId: TypeAlias = int | str | None
#: the size of the figure in inches (width, height)
FigureSize: TypeAlias = tuple[float, float] | NDArray[Any] | None
#: the weight of a font: a name (``"bold"``) or a number from 0 to 1000
FontWeight: TypeAlias = str | int
#: the name of a font family (``"sans-serif"``)
FontName: TypeAlias = str
#: ``"normal"``, ``"italic"`` or ``"oblique"``
FontStyle: TypeAlias = str
#: the matplotlib marker: ``"o"``, ``"s"``, ``"."``, ...
MarkerStyle: TypeAlias = str
#: ``"-"``, ``"--"``, ``"-."`` or ``":"``
LineStyle: TypeAlias = str

__all__ = [
    "Colour",
    "Colours",
    "Curve",
    "Curves",
    "FigureId",
    "FigureSize",
    "FontName",
    "FontStyle",
    "FontWeight",
    "Limits",
    "LineStyle",
    "MarkerStyle",
    "Ticks",
]
