from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np

from menpo.visualize.renderer import Renderer

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import IO

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from menpo.shape import LabelledPointUndirectedGraph, PointCloud
    from menpo.transform.base import Alignment, Transform
    from menpo.visualize.types import (
        Colours,
        Curve,
        FigureId,
        FigureSize,
        FontName,
        FontStyle,
        FontWeight,
        Limits,
        LineStyle,
        MarkerStyle,
        Ticks,
    )

# The colour map used for all lines and markers
GLOBAL_CMAP = "jet"


class MatplotlibRenderer(Renderer):
    r"""
    Abstract class for rendering visualizations using Matplotlib.

    Parameters
    ----------
    figure_id : `int` or ``None``
        A figure id or ``None``. ``None`` assumes we maintain the Matplotlib
        state machine and use `plt.gcf()`.
    new_figure : `bool`
        If ``True``, it creates a new figure to render on.
    """

    def __init__(self, figure_id: FigureId, new_figure: bool) -> None:
        super(MatplotlibRenderer, self).__init__(figure_id, new_figure)

        # Set up data for saving
        self._supported_ext = self.figure.canvas.get_supported_filetypes().keys()
        # Create the extensions map, have to add . in front of the extensions
        # and map every extension to the savefig method
        n_ext = len(self._supported_ext)
        func_list = [lambda obj, fp, **kwargs: self.figure.savefig(fp, **obj)] * n_ext
        self._extensions_map = dict(
            zip(["." + s for s in self._supported_ext], func_list)
        )

    def get_figure(self) -> Figure:
        r"""
        Gets the figure specified by the combination of ``self.figure_id`` and
        ``self.new_figure``. If ``self.figure_id == None`` then ``plt.gcf()``
        is used. ``self.figure_id`` is also set to the correct id of the figure
        if a new figure is created.

        Returns
        -------
        figure : Matplotlib figure object
            The figure we will be rendering on.
        """
        import matplotlib.pyplot as plt

        if self.new_figure or self.figure_id is not None:
            self.figure = plt.figure(self.figure_id)
        else:
            self.figure = plt.gcf()

        self.figure_id = self.figure.number

        return self.figure

    def save_figure(
        self,
        filename: Path | str | IO[bytes],
        format: str = "png",
        dpi: int | None = None,
        face_colour: Colours = "w",
        edge_colour: Colours = "w",
        orientation: str = "portrait",
        paper_type: str = "letter",
        transparent: bool = False,
        pad_inches: float = 0.1,
        overwrite: bool = False,
    ) -> None:
        r"""
        Method for saving the figure of the current `figure_id` to file.

        Parameters
        ----------
        filename : `str` or `file`-like object
            The string path or file-like object to save the figure at/into.
        format : `str`
            The format to use. This must match the file path if the file path is
            a `str`.
        dpi : `int` > 0 or ``None``, optional
            The resolution in dots per inch.
        face_colour : See Below, optional
            The face colour of the figure rectangle.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of len 3

        edge_colour : See Below, optional
            The edge colour of the figure rectangle.
            Example options ::

                {``r``, ``g``, ``b``, ``c``, ``m``, ``k``, ``w``}
                or
                ``(3, )`` `ndarray`
                or
                `list` of len 3

        orientation : {``portrait``, ``landscape``}, optional
            The page orientation.
        paper_type : See Below, optional
            The type of the paper. Ignored: Matplotlib removed it in 3.6.
            Example options ::

                {``letter``, ``legal``, ``executive``, ``ledger``,
                 ``a0`` through ``a10``, ``b0` through ``b10``}

        transparent : `bool`, optional
            If ``True``, the axes patches will all be transparent; the figure
            patch will also be transparent unless `face_colour` and/or
            `edge_colour` are specified. This is useful, for example, for
            displaying a plot on top of a coloured background on a web page.
            The transparency of these patches will be restored to their original
            values upon exit of this function.
        pad_inches : `float`, optional
            Amount of padding around the figure.
        overwrite : `bool`, optional
            If ``True``, the file will be overwritten if it already exists.
        """
        from menpo.io.output.base import _export

        # Matplotlib spells the colours "facecolor" and "edgecolor", and it
        # removed the "papertype" and "frameon" arguments in 3.6 (``paper_type``
        # is therefore ignored)
        save_fig_args = {
            "dpi": dpi,
            "facecolor": face_colour,
            "edgecolor": edge_colour,
            "orientation": orientation,
            "format": format,
            "transparent": transparent,
            "pad_inches": pad_inches,
            "bbox_inches": "tight",
        }
        # Use the export code so that we have a consistent interface
        _export(
            save_fig_args, filename, self._extensions_map, format, overwrite=overwrite
        )

    def clear_figure(self) -> None:
        r"""
        Method for clearing the current figure.
        """
        self.figure.clf()

    def force_draw(self) -> None:
        r"""
        Method for forcing the current figure to render.
        """
        import matplotlib.pyplot as plt

        plt.show()


class MatplotlibSubplots(object):
    def _subplot_layout(self, num_subplots: int) -> list[int]:
        if num_subplots < 2:
            return [1, 1]
        while self._is_prime(num_subplots) and num_subplots > 4:
            num_subplots += 1
        p = self._factor(num_subplots)
        if len(p) == 1:
            p.insert(0, 1)
            return p
        while len(p) > 2:
            if len(p) >= 4:
                p[0] = p[0] * p[-2]
                p[1] = p[1] * p[-1]
                del p[-2:]
            else:
                p[0] = p[0] * p[1]
                del p[1]
            p.sort()
            # Reformat if the column/row ratio is too large: we want a roughly
        # square design
        while (p[1] / p[0]) > 2.5:
            p = self._subplot_layout(num_subplots + 1)
        return p

    def _factor(self, n: int) -> list[int]:
        gaps = [1, 2, 2, 4, 2, 4, 2, 4, 6, 2, 6]
        length, cycle = 11, 3
        f, fs, next_ind = 2, [], 0
        while f * f <= n:
            while n % f == 0:
                fs.append(f)
                n //= f
            f += gaps[next_ind]
            next_ind += 1
            if next_ind == length:
                next_ind = cycle
        if n > 1:
            fs.append(n)
        return fs

    def _is_prime(self, n: int) -> bool:
        if n == 2 or n == 3:
            return True
        if n < 2 or n % 2 == 0:
            return False
        if n < 9:
            return True
        if n % 3 == 0:
            return False
        r = int(n**0.5)
        f = 5
        while f <= r:
            if n % f == 0:
                return False
            if n % (f + 2) == 0:
                return False
            f += 6
        return True


def _parse_cmap(
    cmap_name: str | None = None, image_shape_len: int = 3
) -> Colormap | None:
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt

    if cmap_name is not None:
        # cm.get_cmap was removed in Matplotlib 3.9, plt.get_cmap exists in all versions
        return plt.get_cmap(cmap_name)
    else:
        if image_shape_len == 2:
            # Single channels are viewed in Gray by default
            return cm.gray
        else:
            return None


def _parse_axes_limits(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    axes_x_limits: Limits,
    axes_y_limits: Limits,
) -> tuple[Limits, Limits]:
    if isinstance(axes_x_limits, int):
        axes_x_limits = float(axes_x_limits)
    if isinstance(axes_y_limits, int):
        axes_y_limits = float(axes_y_limits)
    if isinstance(axes_x_limits, float):
        pad = (max_x - min_x) * axes_x_limits
        axes_x_limits = [min_x - pad, max_x + pad]
    if isinstance(axes_y_limits, float):
        pad = (max_y - min_y) * axes_y_limits
        axes_y_limits = [min_y - pad, max_y + pad]
    return axes_x_limits, axes_y_limits


def _set_axes_options(
    ax: Axes,
    render_axes: bool = True,
    inverted_y_axis: bool = False,
    axes_font_name: FontName = "sans-serif",
    axes_font_size: float = 10,
    axes_font_style: FontStyle = "normal",
    axes_font_weight: FontWeight = "normal",
    axes_x_limits: Limits | None = None,
    axes_y_limits: Limits | None = None,
    axes_x_ticks: Ticks | None = None,
    axes_y_ticks: Ticks | None = None,
    axes_x_label: str | None = None,
    axes_y_label: str | None = None,
    title: str | None = None,
) -> None:
    if render_axes:
        # render axes
        ax.set_axis_on()
        # set font options
        for l in ax.get_xticklabels() + ax.get_yticklabels():
            l.set_fontsize(axes_font_size)
            l.set_fontname(axes_font_name)
            l.set_fontstyle(axes_font_style)  # type: ignore[arg-type]  # 'normal', 'italic' or 'oblique'  # ty: ignore[invalid-argument-type]
            l.set_fontweight(axes_font_weight)
        # set ticks
        if axes_x_ticks is not None:
            ax.set_xticks(axes_x_ticks)
        if axes_y_ticks is not None:
            ax.set_yticks(axes_y_ticks)
        # set labels and title
        if axes_x_label is None:
            axes_x_label = ""
        if axes_y_label is None:
            axes_y_label = ""
        if title is None:
            title = ""
        ax.set_xlabel(
            axes_x_label,
            fontsize=axes_font_size,
            fontname=axes_font_name,
            fontstyle=axes_font_style,
            fontweight=axes_font_weight,
        )
        ax.set_ylabel(
            axes_y_label,
            fontsize=axes_font_size,
            fontname=axes_font_name,
            fontstyle=axes_font_style,
            fontweight=axes_font_weight,
        )
        ax.set_title(
            title,
            fontsize=axes_font_size,
            fontname=axes_font_name,
            fontstyle=axes_font_style,
            fontweight=axes_font_weight,
        )
    else:
        # do not render axes
        ax.set_axis_off()
        # also remove the ticks to get rid of the white area
        ax.set_xticks([])
        ax.set_yticks([])

    # set axes limits
    if axes_x_limits is not None:
        ax.set_xlim(*_sorted_limits(axes_x_limits))
    if axes_y_limits is None:
        axes_y_limits = ax.get_ylim()
    if inverted_y_axis:
        ax.set_ylim(*_sorted_limits(axes_y_limits, inverted=True))
    else:
        ax.set_ylim(*_sorted_limits(axes_y_limits))


def _set_grid_options(
    render_grid: bool = True,
    grid_line_style: LineStyle = "--",
    grid_line_width: float = 2,
) -> None:
    import matplotlib.pyplot as plt

    if render_grid:
        plt.grid(True, linestyle=grid_line_style, linewidth=grid_line_width)
    else:
        plt.grid(False)


def _sorted_limits(
    limits: float | Sequence[float] | NDArray[Any], inverted: bool = False
) -> tuple[float, float]:
    low, high = (float(v) for v in np.sort(limits))
    return (high, low) if inverted else (low, high)


def _set_figure_size(fig: Figure, figure_size: FigureSize = (7, 7)) -> None:
    if figure_size is not None:
        width, height = np.asarray(figure_size)
        fig.set_size_inches(float(width), float(height))


def _set_numbering(
    ax: Axes,
    centers: NDArray[Any],
    render_numbering: bool = True,
    numbers_horizontal_align: str = "center",
    numbers_vertical_align: str = "bottom",
    numbers_font_name: FontName = "sans-serif",
    numbers_font_size: float = 10,
    numbers_font_style: FontStyle = "normal",
    numbers_font_weight: FontWeight = "normal",
    numbers_font_colour: Colours = "k",
) -> None:
    if render_numbering:
        for k, p in enumerate(centers):
            ax.annotate(
                str(k),
                xy=(p[0], p[1]),
                horizontalalignment=numbers_horizontal_align,
                verticalalignment=numbers_vertical_align,
                size=numbers_font_size,
                family=numbers_font_name,
                fontstyle=numbers_font_style,
                fontweight=numbers_font_weight,
                color=numbers_font_colour,
            )


def _set_legend(
    ax: Axes,
    legend_handles: Sequence[Artist] | None,
    render_legend: bool = True,
    legend_title: str = "",
    legend_font_name: FontName = "sans-serif",
    legend_font_style: FontStyle = "normal",
    legend_font_size: float = 10,
    legend_font_weight: FontWeight = "normal",
    legend_marker_scale: float | None = None,
    legend_location: int | str = 2,
    legend_bbox_to_anchor: tuple[float, float] = (1.05, 1.0),
    legend_border_axes_pad: float | None = None,
    legend_n_columns: int = 1,
    legend_horizontal_spacing: float | None = None,
    legend_vertical_spacing: float | None = None,
    legend_border: bool = True,
    legend_border_padding: float | None = None,
    legend_shadow: bool = False,
    legend_rounded_corners: bool = False,
) -> None:
    if render_legend:
        # Options related to legend's font
        prop = {
            "family": legend_font_name,
            "size": legend_font_size,
            "style": legend_font_style,
            "weight": legend_font_weight,
        }

        # Render legend
        ax.legend(  # type: ignore[misc]  # matplotlib's overloads of legend  # ty: ignore[no-matching-overload]
            handles=legend_handles,  # type: ignore[arg-type]  # None: the artists of the axes
            title=legend_title,
            prop=prop,
            loc=legend_location,  # type: ignore[arg-type]  # a number or a name that matplotlib knows
            bbox_to_anchor=legend_bbox_to_anchor,
            borderaxespad=legend_border_axes_pad,
            ncol=legend_n_columns,
            columnspacing=legend_horizontal_spacing,
            labelspacing=legend_vertical_spacing,
            frameon=legend_border,
            borderpad=legend_border_padding,
            shadow=legend_shadow,
            fancybox=legend_rounded_corners,
            markerscale=legend_marker_scale,
        )


class MatplotlibImageViewer2d(MatplotlibRenderer):
    def __init__(
        self, figure_id: FigureId, new_figure: bool, image: NDArray[Any]
    ) -> None:
        super(MatplotlibImageViewer2d, self).__init__(figure_id, new_figure)
        self.image = image
        self.axes_list: list[Any] = []

    def render(
        self,
        interpolation: str = "bilinear",
        cmap_name: str | None = None,
        alpha: float = 1.0,
        render_axes: bool = False,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
    ) -> Self:
        import matplotlib.pyplot as plt

        # parse colour map argument
        cmap = _parse_cmap(cmap_name=cmap_name, image_shape_len=len(self.image.shape))

        # parse axes limits
        axes_x_limits, axes_y_limits = _parse_axes_limits(
            0.0,
            self.image.shape[1],
            0.0,
            self.image.shape[0],
            axes_x_limits,
            axes_y_limits,
        )

        # render image
        plt.imshow(self.image, cmap=cmap, interpolation=interpolation, alpha=alpha)

        # store axes object
        ax = plt.gca()
        self.axes_list = [ax]

        # set axes options
        _set_axes_options(
            ax,
            render_axes=render_axes,
            inverted_y_axis=True,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            axes_x_limits=axes_x_limits,
            axes_y_limits=axes_y_limits,
            axes_x_ticks=axes_x_ticks,
            axes_y_ticks=axes_y_ticks,
        )

        # set figure size
        _set_figure_size(self.figure, figure_size)

        return self


class MatplotlibImageSubplotsViewer2d(MatplotlibRenderer, MatplotlibSubplots):
    def __init__(
        self, figure_id: FigureId, new_figure: bool, image: NDArray[Any]
    ) -> None:
        super(MatplotlibImageSubplotsViewer2d, self).__init__(figure_id, new_figure)
        self.image = image
        self.num_subplots = self.image.shape[2]
        self.plot_layout = self._subplot_layout(self.num_subplots)
        self.axes_list: list[Any] = []

    def render(
        self,
        interpolation: str = "bilinear",
        cmap_name: str | None = None,
        alpha: float = 1.0,
        render_axes: bool = False,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
    ) -> Self:
        import matplotlib.pyplot as plt

        # parse colour map argument
        cmap = _parse_cmap(cmap_name=cmap_name, image_shape_len=2)

        # parse axes limits
        axes_x_limits, axes_y_limits = _parse_axes_limits(
            0.0,
            self.image.shape[1],
            0.0,
            self.image.shape[0],
            axes_x_limits,
            axes_y_limits,
        )

        p = self.plot_layout
        for i in range(self.image.shape[2]):
            # create subplot and append the axes object
            ax = plt.subplot(p[0], p[1], 1 + i)
            self.axes_list.append(ax)

            # render image
            plt.imshow(
                self.image[:, :, i], cmap=cmap, interpolation=interpolation, alpha=alpha
            )

            # set axes options
            _set_axes_options(
                ax,
                render_axes=render_axes,
                inverted_y_axis=True,
                axes_font_name=axes_font_name,
                axes_font_size=axes_font_size,
                axes_font_style=axes_font_style,
                axes_font_weight=axes_font_weight,
                axes_x_limits=axes_x_limits,
                axes_y_limits=axes_y_limits,
                axes_x_ticks=axes_x_ticks,
                axes_y_ticks=axes_y_ticks,
            )

        # set figure size
        _set_figure_size(self.figure, figure_size)

        return self


class MatplotlibPointGraphViewer2d(MatplotlibRenderer):
    def __init__(
        self,
        figure_id: FigureId,
        new_figure: bool,
        points: NDArray[Any],
        edges: NDArray[Any],
    ) -> None:
        super(MatplotlibPointGraphViewer2d, self).__init__(figure_id, new_figure)
        self.points = points
        self.edges = edges

    def render(
        self,
        image_view: bool = False,
        render_lines: bool = True,
        line_colour: Colours = "r",
        line_style: LineStyle = "-",
        line_width: float = 1,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: float = 5,
        marker_face_colour: Colours = "r",
        marker_edge_colour: Colours = "k",
        marker_edge_width: float = 1.0,
        render_numbering: bool = False,
        numbers_horizontal_align: str = "center",
        numbers_vertical_align: str = "bottom",
        numbers_font_name: FontName = "sans-serif",
        numbers_font_size: float = 10,
        numbers_font_style: FontStyle = "normal",
        numbers_font_weight: FontWeight = "normal",
        numbers_font_colour: Colours = "k",
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
        label: str | None = None,
    ) -> Self:
        import matplotlib.pyplot as plt
        from matplotlib import collections as mc

        # Flip x and y for viewing if points are tied to an image
        points = self.points[:, ::-1] if image_view else self.points

        # parse axes limits
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        axes_x_limits, axes_y_limits = _parse_axes_limits(
            min_x, max_x, min_y, max_y, axes_x_limits, axes_y_limits
        )

        # get current axes object
        ax = plt.gca()

        # Check if graph has edges to be rendered (for example a PointCloud
        # won't have any edges)
        if render_lines and np.array(self.edges).shape[0] > 0:
            # Get edges to be rendered
            lines = list(zip(points[self.edges[:, 0], :], points[self.edges[:, 1], :]))

            # Draw line objects
            lc = mc.LineCollection(
                lines,
                colors=line_colour,
                linestyles=line_style,
                linewidths=line_width,
                cmap=GLOBAL_CMAP,
                label=label,
            )
            ax.add_collection(lc)

            # If a label is defined, it should only be applied to the lines, of
            # a PointGraph, which represent each one of the labels, unless a
            # PointCloud is passed in.
            label = None
            ax.autoscale()

        if render_markers:
            plt.plot(
                points[:, 0],
                points[:, 1],
                linewidth=0,
                markersize=marker_size,
                marker=marker_style,
                markeredgewidth=marker_edge_width,
                markeredgecolor=marker_edge_colour,
                markerfacecolor=marker_face_colour,
                label=label,
            )

        # set numbering
        _set_numbering(
            ax,
            points,
            render_numbering=render_numbering,
            numbers_horizontal_align=numbers_horizontal_align,
            numbers_vertical_align=numbers_vertical_align,
            numbers_font_name=numbers_font_name,
            numbers_font_size=numbers_font_size,
            numbers_font_style=numbers_font_style,
            numbers_font_weight=numbers_font_weight,
            numbers_font_colour=numbers_font_colour,
        )

        # set axes options
        _set_axes_options(
            ax,
            render_axes=render_axes,
            inverted_y_axis=image_view,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            axes_x_limits=axes_x_limits,
            axes_y_limits=axes_y_limits,
            axes_x_ticks=axes_x_ticks,
            axes_y_ticks=axes_y_ticks,
        )

        # set equal aspect ratio
        ax.set_aspect("equal", adjustable="box")

        # set figure size
        _set_figure_size(self.figure, figure_size)

        return self


class MatplotlibLandmarkViewer2d(MatplotlibRenderer):
    def __init__(
        self,
        figure_id: FigureId,
        new_figure: bool,
        group: str | None,
        landmark_group: LabelledPointUndirectedGraph,
    ) -> None:
        super(MatplotlibLandmarkViewer2d, self).__init__(figure_id, new_figure)
        self.group = group
        self.landmark_group = landmark_group

    def render(
        self,
        image_view: bool = False,
        render_lines: bool = True,
        line_colour: Colours | None = "r",
        line_style: LineStyle = "-",
        line_width: float = 1,
        render_markers: bool = True,
        marker_style: MarkerStyle = "o",
        marker_size: float = 5,
        marker_face_colour: Colours | None = "r",
        marker_edge_colour: Colours | None = "k",
        marker_edge_width: float = 1.0,
        render_numbering: bool = False,
        numbers_horizontal_align: str = "center",
        numbers_vertical_align: str = "bottom",
        numbers_font_name: FontName = "sans-serif",
        numbers_font_size: float = 10,
        numbers_font_style: FontStyle = "normal",
        numbers_font_weight: FontWeight = "normal",
        numbers_font_colour: Colours | None = "k",
        render_legend: bool = True,
        legend_title: str = "",
        legend_font_name: FontName = "sans-serif",
        legend_font_style: FontStyle = "normal",
        legend_font_size: float = 10,
        legend_font_weight: FontWeight = "normal",
        legend_marker_scale: float | None = None,
        legend_location: int | str = 2,
        legend_bbox_to_anchor: tuple[float, float] = (1.05, 1.0),
        legend_border_axes_pad: float | None = None,
        legend_n_columns: int = 1,
        legend_horizontal_spacing: float | None = None,
        legend_vertical_spacing: float | None = None,
        legend_border: bool = True,
        legend_border_padding: float | None = None,
        legend_shadow: bool = False,
        legend_rounded_corners: bool = False,
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        axes_x_limits: Limits | None = None,
        axes_y_limits: Limits | None = None,
        axes_x_ticks: Ticks | None = None,
        axes_y_ticks: Ticks | None = None,
        figure_size: FigureSize = (7, 7),
    ) -> Self:
        import matplotlib.lines as mlines
        import matplotlib.pyplot as plt

        # Regarding the labels colours, we may get passed either no colours (in
        # which case we generate random colours) or a single colour to colour
        # all the labels with
        # TODO: All marker and line options could be defined as lists...
        n_labels = self.landmark_group.n_labels
        line_colour = _check_colours_list(
            render_lines,
            line_colour,
            n_labels,
            "Must pass a list of line colours with length n_labels or a single "
            "line colour for all labels.",
        )
        marker_face_colour = _check_colours_list(
            render_markers,
            marker_face_colour,
            n_labels,
            "Must pass a list of marker face colours with length n_labels or "
            "a single marker face colour for all labels.",
        )
        marker_edge_colour = _check_colours_list(
            render_markers,
            marker_edge_colour,
            n_labels,
            "Must pass a list of marker edge colours with length n_labels or "
            "a single marker edge colour for all labels.",
        )

        # check axes limits
        points = self.landmark_group.points
        if image_view:
            min_y, min_x = np.min(points, axis=0)
            max_y, max_x = np.max(points, axis=0)
        else:
            min_x, min_y = np.min(points, axis=0)
            max_x, max_y = np.max(points, axis=0)
        axes_x_limits, axes_y_limits = _parse_axes_limits(
            min_x, max_x, min_y, max_y, axes_x_limits, axes_y_limits
        )

        # get pointcloud of each label
        sub_pointclouds = self._build_sub_pointclouds()

        # initialize legend_handles list
        legend_handles = []

        # for each pointcloud
        for i, (label, pc) in enumerate(sub_pointclouds):
            # render pointcloud
            pc.view(
                figure_id=self.figure_id,
                image_view=image_view,
                render_lines=render_lines,
                line_colour=line_colour[i],
                line_style=line_style,
                line_width=line_width,
                render_markers=render_markers,
                marker_style=marker_style,
                marker_size=marker_size,
                marker_face_colour=marker_face_colour[i],
                marker_edge_colour=marker_edge_colour[i],
                marker_edge_width=marker_edge_width,
                render_numbering=render_numbering,
                numbers_horizontal_align=numbers_horizontal_align,
                numbers_vertical_align=numbers_vertical_align,
                numbers_font_name=numbers_font_name,
                numbers_font_size=numbers_font_size,
                numbers_font_style=numbers_font_style,
                numbers_font_weight=numbers_font_weight,
                numbers_font_colour=numbers_font_colour,
                render_axes=render_axes,
                axes_font_name=axes_font_name,
                axes_font_size=axes_font_size,
                axes_font_style=axes_font_style,
                axes_font_weight=axes_font_weight,
                axes_x_limits=axes_x_limits,
                axes_y_limits=axes_y_limits,
                axes_x_ticks=axes_x_ticks,
                axes_y_ticks=axes_y_ticks,
                figure_size=None,
            )

            # set legend entry
            if render_legend:
                tmp_line = line_style
                tmp_marker = marker_style if render_markers else "None"
                legend_handles.append(
                    mlines.Line2D(
                        [],
                        [],
                        linewidth=line_width,
                        linestyle=tmp_line,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                        color=line_colour[i],
                        marker=tmp_marker,
                        markersize=marker_size**0.5,
                        markeredgewidth=marker_edge_width,
                        markeredgecolor=marker_edge_colour[i],
                        markerfacecolor=marker_face_colour[i],
                        label="{0}: {1}".format(self.group, label),
                    )
                )
        # set legend
        _set_legend(
            plt.gca(),
            legend_handles,
            render_legend=render_legend,
            legend_title=legend_title,
            legend_font_name=legend_font_name,
            legend_font_style=legend_font_style,
            legend_font_size=legend_font_size,
            legend_font_weight=legend_font_weight,
            legend_marker_scale=legend_marker_scale,
            legend_location=legend_location,
            legend_bbox_to_anchor=legend_bbox_to_anchor,
            legend_border_axes_pad=legend_border_axes_pad,
            legend_n_columns=legend_n_columns,
            legend_horizontal_spacing=legend_horizontal_spacing,
            legend_vertical_spacing=legend_vertical_spacing,
            legend_border=legend_border,
            legend_border_padding=legend_border_padding,
            legend_shadow=legend_shadow,
            legend_rounded_corners=legend_rounded_corners,
        )

        # set figure size
        _set_figure_size(self.figure, figure_size)
        # If no limits are set then ensure that all sub-pointclouds fit in the
        # view
        if axes_x_limits is None and axes_y_limits is None:
            plt.autoscale()

        return self

    def _build_sub_pointclouds(self) -> list[tuple[str, PointCloud]]:
        return [
            (label, self.landmark_group.get_label(label))
            for label in self.landmark_group.labels
        ]


class MatplotlibAlignmentViewer2d(MatplotlibRenderer):
    def __init__(
        self, figure_id: FigureId, new_figure: bool, alignment_transform: Alignment
    ) -> None:
        super(MatplotlibAlignmentViewer2d, self).__init__(figure_id, new_figure)
        self.alignment_transform = alignment_transform

    def render(self, image: bool = False, **kwargs: Any) -> Self:
        r"""
        Visualize how points are affected by the warp in 2 dimensions.
        """
        import matplotlib.pyplot as plt

        source = self.alignment_transform.source.points
        target = self.alignment_transform.target.points
        # a factor by which the minimum and maximum x and y values of the warp
        # will be increased by.
        x_margin_factor, y_margin_factor = 0.5, 0.5
        # the number of x and y samples to take
        n_x, n_y = 50, 50
        # {x y}_{min max} is the actual bounds on either source or target
        # landmarks
        x_min, y_min = np.vstack([target.min(0), source.min(0)]).min(0)
        x_max, y_max = np.vstack([target.max(0), source.max(0)]).max(0)
        x_margin = x_margin_factor * (x_max - x_min)
        y_margin = y_margin_factor * (y_max - y_min)
        # {x y}_{min max}_m is the bound once it has been grown by the factor
        # of the spread in that dimension
        x_min_m = x_min - x_margin
        x_max_m = x_max + x_margin
        y_min_m = y_min - y_margin
        y_max_m = y_max + y_margin
        # build sample points for the selected region
        x = np.linspace(x_min_m, x_max_m, n_x)
        y = np.linspace(y_min_m, y_max_m, n_y)
        xx, yy = np.meshgrid(x, y)
        sample_points = np.concatenate(
            [xx.reshape([-1, 1]), yy.reshape([-1, 1])], axis=1
        )
        warped_points = cast("Transform", self.alignment_transform).apply(sample_points)
        delta = warped_points - sample_points
        # plot the sample points result
        x_dim, y_dim = 0, 1
        if image:
            # if we are overlaying points onto an image,
            # we have to account for the fact that axis 0 is typically
            # called 'y' and axis 1 is typically called 'x'. Flip them here
            x_dim, y_dim = y_dim, x_dim
        plt.quiver(
            sample_points[:, x_dim],
            sample_points[:, y_dim],
            delta[:, x_dim],
            delta[:, y_dim],
        )
        delta = target - source
        # plot how the landmarks move from source to target
        plt.quiver(
            source[:, x_dim],
            source[:, y_dim],
            delta[:, x_dim],
            delta[:, y_dim],
            angles="xy",
            scale_units="xy",
            scale=1,
        )
        # rescale to the bounds
        plt.xlim((x_min_m, x_max_m))
        plt.ylim((y_min_m, y_max_m))
        if image:
            # if we are overlaying points on an image, axis0 (the 'y' axis)
            # is flipped.
            plt.gca().invert_yaxis()
        return self


class MatplotlibGraphPlotter(MatplotlibRenderer):
    def __init__(
        self,
        figure_id: FigureId,
        new_figure: bool,
        x_axis: Curve,
        y_axis: list[Curve],
        title: str | None = None,
        legend_entries: Sequence[str] | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        x_axis_limits: Limits = None,
        y_axis_limits: Limits = None,
        x_axis_ticks: Ticks | None = None,
        y_axis_ticks: Ticks | None = None,
    ) -> None:
        super(MatplotlibGraphPlotter, self).__init__(figure_id, new_figure)
        self.x_axis = x_axis
        self.y_axis = y_axis
        if legend_entries is None:
            legend_entries = ["Curve {}".format(i) for i in range(len(y_axis))]
        self.legend_entries = legend_entries
        self.title = title
        self.x_label = x_label
        self.y_label = y_label
        self.x_axis_ticks = x_axis_ticks
        self.y_axis_ticks = y_axis_ticks
        # parse axes limits
        min_x = np.min(x_axis)
        max_x = np.max(x_axis)
        min_y = np.min([np.min(l) for l in y_axis])
        max_y = np.max([np.max(l) for l in y_axis])
        self.x_axis_limits, self.y_axis_limits = _parse_axes_limits(
            min_x, max_x, min_y, max_y, x_axis_limits, y_axis_limits
        )

    def render(
        self,
        render_lines: bool | Sequence[bool] = True,
        line_colour: Colours | None = "r",
        line_style: LineStyle | Sequence[LineStyle] = "-",
        line_width: float | Sequence[float] = 1,
        render_markers: bool | Sequence[bool] = True,
        marker_style: MarkerStyle | Sequence[MarkerStyle] = "o",
        marker_size: float | Sequence[float] = 6,
        marker_face_colour: Colours | None = "r",
        marker_edge_colour: Colours | None = "k",
        marker_edge_width: float | Sequence[float] = 1.0,
        render_legend: bool = True,
        legend_title: str = "",
        legend_font_name: FontName = "sans-serif",
        legend_font_style: FontStyle = "normal",
        legend_font_size: float = 10,
        legend_font_weight: FontWeight = "normal",
        legend_marker_scale: float | None = None,
        legend_location: int | str = 2,
        legend_bbox_to_anchor: tuple[float, float] = (1.05, 1.0),
        legend_border_axes_pad: float | None = None,
        legend_n_columns: int = 1,
        legend_horizontal_spacing: float | None = None,
        legend_vertical_spacing: float | None = None,
        legend_border: bool = True,
        legend_border_padding: float | None = None,
        legend_shadow: bool = False,
        legend_rounded_corners: bool = False,
        render_axes: bool = True,
        axes_font_name: FontName = "sans-serif",
        axes_font_size: float = 10,
        axes_font_style: FontStyle = "normal",
        axes_font_weight: FontWeight = "normal",
        figure_size: FigureSize = (7, 7),
        render_grid: bool = True,
        grid_line_style: LineStyle = "--",
        grid_line_width: float = 1,
    ) -> Self:
        import matplotlib.pyplot as plt

        # Check the viewer options that can be different for each plotted curve
        n_curves = len(self.y_axis)
        render_lines = _check_render_flag(
            render_lines,
            n_curves,
            "Must pass a list of different "
            "render_lines flag for each curve or "
            "a single render_lines flag for all "
            "curves.",
        )
        render_markers = _check_render_flag(
            render_markers,
            n_curves,
            "Must pass a list of different "
            "render_markers flag for each "
            "curve or a single render_markers "
            "flag for all curves.",
        )
        line_colour = _check_colours_list(
            True,
            line_colour,
            n_curves,
            "Must pass a list of line colours with length n_curves or a single "
            "line colour for all curves.",
        )
        line_style = _check_colours_list(
            True,
            line_style,
            n_curves,
            "Must pass a list of line styles with length n_curves or a single "
            "line style for all curves.",
        )
        line_width = _check_colours_list(
            True,
            line_width,
            n_curves,
            "Must pass a list of line widths with length n_curves or a single "
            "line width for all curves.",
        )
        marker_style = _check_colours_list(
            True,
            marker_style,
            n_curves,
            "Must pass a list of marker styles with length n_curves or a "
            "single marker style for all curves.",
        )
        marker_size = _check_colours_list(
            True,
            marker_size,
            n_curves,
            "Must pass a list of marker sizes with length n_curves or a single "
            "marker size for all curves.",
        )
        marker_face_colour = _check_colours_list(
            True,
            marker_face_colour,
            n_curves,
            "Must pass a list of marker face colours with length n_curves or a "
            "single marker face colour for all curves.",
        )
        marker_edge_colour = _check_colours_list(
            True,
            marker_edge_colour,
            n_curves,
            "Must pass a list of marker edge colours with length n_curves or a "
            "single marker edge colour for all curves.",
        )
        marker_edge_width = _check_colours_list(
            True,
            marker_edge_width,
            n_curves,
            "Must pass a list of marker edge widths with length n_curves or a "
            "single marker edge width for all curves.",
        )

        # plot all curves
        ax = plt.gca()
        for i, y in enumerate(self.y_axis):
            linestyle = line_style[i]
            if not render_lines[i]:
                linestyle = "None"
            marker = marker_style[i]
            if not render_markers[i]:
                marker = "None"
            plt.plot(
                self.x_axis,
                y,
                color=line_colour[i],
                linestyle=linestyle,
                linewidth=line_width[i],
                marker=marker,
                markeredgecolor=marker_edge_colour[i],
                markerfacecolor=marker_face_colour[i],
                markeredgewidth=marker_edge_width[i],
                markersize=marker_size[i],
                label=self.legend_entries[i],
            )

        # set legend
        _set_legend(
            ax,
            legend_handles=None,
            render_legend=render_legend,
            legend_title=legend_title,
            legend_font_name=legend_font_name,
            legend_font_style=legend_font_style,
            legend_font_size=legend_font_size,
            legend_font_weight=legend_font_weight,
            legend_marker_scale=legend_marker_scale,
            legend_location=legend_location,
            legend_bbox_to_anchor=legend_bbox_to_anchor,
            legend_border_axes_pad=legend_border_axes_pad,
            legend_n_columns=legend_n_columns,
            legend_horizontal_spacing=legend_horizontal_spacing,
            legend_vertical_spacing=legend_vertical_spacing,
            legend_border=legend_border,
            legend_border_padding=legend_border_padding,
            legend_shadow=legend_shadow,
            legend_rounded_corners=legend_rounded_corners,
        )

        # set axes options
        _set_axes_options(
            ax,
            render_axes=render_axes,
            inverted_y_axis=False,
            axes_font_name=axes_font_name,
            axes_font_size=axes_font_size,
            axes_font_style=axes_font_style,
            axes_font_weight=axes_font_weight,
            axes_x_limits=self.x_axis_limits,
            axes_y_limits=self.y_axis_limits,
            axes_x_ticks=self.x_axis_ticks,
            axes_y_ticks=self.y_axis_ticks,
            axes_x_label=self.x_label,
            axes_y_label=self.y_label,
            title=self.title,
        )

        # set grid options
        _set_grid_options(
            render_grid=render_grid,
            grid_line_style=grid_line_style,
            grid_line_width=grid_line_width,
        )

        # set figure size
        _set_figure_size(self.figure, figure_size)

        return self


class MatplotlibMultiImageViewer2d(MatplotlibRenderer):
    def __init__(
        self, figure_id: FigureId, new_figure: bool, image_list: Sequence[NDArray[Any]]
    ) -> None:
        super(MatplotlibMultiImageViewer2d, self).__init__(figure_id, new_figure)
        self.image_list = image_list

    def render(self, interval: float = 50, **kwargs: Any) -> Self:
        import matplotlib.animation as animation
        import matplotlib.cm as cm
        import matplotlib.pyplot as plt

        if len(self.image_list[0].shape) == 2:
            # Single channels are viewed in Gray
            _ax = plt.imshow(self.image_list[0], cmap=cm.Greys_r, **kwargs)
        else:
            _ax = plt.imshow(self.image_list[0], **kwargs)

        def init() -> tuple[Any, ...]:
            return (_ax,)

        def animate(j: int) -> tuple[Any, ...]:
            _ax.set_data(self.image_list[j])
            return (_ax,)

        self._ani = animation.FuncAnimation(
            self.figure,
            animate,
            init_func=init,
            frames=len(self.image_list),
            interval=interval,
            blit=True,
        )
        return self


class MatplotlibMultiImageSubplotsViewer2d(MatplotlibRenderer, MatplotlibSubplots):
    def __init__(
        self, figure_id: FigureId, new_figure: bool, image_list: Sequence[NDArray[Any]]
    ) -> None:
        super(MatplotlibMultiImageSubplotsViewer2d, self).__init__(
            figure_id, new_figure
        )
        self.image_list = image_list
        self.num_subplots = self.image_list[0].shape[2]
        self.plot_layout = self._subplot_layout(self.num_subplots)

    def render(self, interval: float = 50, **kwargs: Any) -> Self:
        import matplotlib.animation as animation
        import matplotlib.cm as cm
        import matplotlib.pyplot as plt

        p = self.plot_layout
        _axs = []
        for i in range(self.image_list[0].shape[2]):
            plt.subplot(p[0], p[1], 1 + i)
            # Hide the x and y labels
            plt.axis("off")
            _ax = plt.imshow(self.image_list[0][:, :, i], cmap=cm.Greys_r, **kwargs)
            _axs.append(_ax)

        def init() -> list[Any]:
            return _axs

        def animate(j: int) -> list[Any]:
            for k, _ax in enumerate(_axs):
                _ax.set_data(self.image_list[j][:, :, k])
            return _axs

        self._ani = animation.FuncAnimation(
            self.figure,
            animate,
            init_func=init,
            frames=len(self.image_list),
            interval=interval,
            blit=True,
        )
        return self


def sample_colours_from_colourmap(
    n_colours: int, colour_map: str | Colormap
) -> list[tuple[float, ...]]:
    import matplotlib.pyplot as plt

    cm = plt.get_cmap(colour_map)
    return [cm(1.0 * i / n_colours)[:3] for i in range(n_colours)]


def _check_colours_list(
    render_flag: bool, colours_list: object, n_objects: int, error_str: str
) -> list[Any]:
    if render_flag:
        if colours_list is None:
            # sample colours from jet colour map
            colours_list = sample_colours_from_colourmap(n_objects, GLOBAL_CMAP)
        if isinstance(colours_list, list):
            if len(colours_list) == 1:
                colours_list *= n_objects
            elif len(colours_list) != n_objects:
                raise ValueError(error_str)
        else:
            colours_list = [colours_list] * n_objects
    else:
        colours_list = [None] * n_objects
    return colours_list


def _check_render_flag(
    render_flag: bool | Sequence[bool], n_objects: int, error_str: str
) -> list[bool]:
    if isinstance(render_flag, bool):
        render_flag = [render_flag] * n_objects
    elif isinstance(render_flag, list):
        if len(render_flag) == 1:
            render_flag *= n_objects
        elif len(render_flag) != n_objects:
            raise ValueError(error_str)
    else:
        raise ValueError(error_str)
    return render_flag
