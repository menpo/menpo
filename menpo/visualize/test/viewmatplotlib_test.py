import matplotlib

matplotlib.use("Agg")

import pytest

import menpo.io as mio
from menpo.visualize.viewmatplotlib import _parse_cmap


def test_parse_cmap_by_name():
    # cm.get_cmap, which this used, was removed in Matplotlib 3.9
    cmap = _parse_cmap("viridis")
    assert cmap is not None and cmap.name == "viridis"


def test_parse_cmap_default_is_gray_for_one_channel():
    cmap = _parse_cmap(None, image_shape_len=2)
    assert cmap is not None and cmap.name == "gray"
    assert _parse_cmap(None, image_shape_len=3) is None


def test_unknown_cmap_raises():
    with pytest.raises(ValueError):
        _parse_cmap("not-a-colour-map")


@pytest.mark.parametrize("cmap", ["viridis", "hot", "gray"])
def test_view_image_with_a_colour_map(cmap):
    image = mio.import_builtin_asset.takeo_ppm().as_greyscale()
    image.view(cmap_name=cmap)


@pytest.mark.parametrize("n", range(1, 31))
def test_subplot_layout_is_integral_and_big_enough(n):
    # the factors were floats (n /= f), and Matplotlib rejects float grid sizes in plt.subplot
    from menpo.visualize.viewmatplotlib import MatplotlibSubplots

    rows, cols = MatplotlibSubplots()._subplot_layout(n)
    assert isinstance(rows, int) and isinstance(cols, int)
    assert rows * cols >= n


def test_subplot_layout_can_be_used_by_matplotlib():
    import matplotlib.pyplot as plt

    from menpo.visualize.viewmatplotlib import MatplotlibSubplots

    rows, cols = MatplotlibSubplots()._subplot_layout(3)
    plt.figure()
    plt.subplot(rows, cols, 1)
    plt.close("all")


@pytest.mark.parametrize("format", ["png", "pdf", "svg"])
def test_save_figure(tmp_path, format):
    # savefig was given facecolour, edgecolour, papertype and frameon, which
    # Matplotlib does not accept (any more)
    image = mio.import_builtin_asset.takeo_ppm()
    renderer = image.view()
    path = tmp_path / f"figure.{format}"
    renderer.save_figure(path, format=format, face_colour="k", transparent=False)
    assert path.stat().st_size > 0


def test_set_grid_options_turns_the_grid_on_and_off():
    import matplotlib.pyplot as plt

    from menpo.visualize.viewmatplotlib import _set_grid_options

    for render_grid in (True, False):
        plt.figure()
        plt.plot([0, 1])
        _set_grid_options(render_grid=render_grid)
        # a string such as "off" is truthy, so the grid would have stayed on
        assert plt.gca().xaxis.get_gridlines()[0].get_visible() is render_grid
        plt.close()
