"""The options of the views: every shape takes those of the shapes it extends, and nothing else."""

import matplotlib

matplotlib.use("Agg")

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection

import menpo.io as mio
from menpo.image import Image, MaskedImage
from menpo.shape import (
    ColouredTriMesh,
    LabelledPointUndirectedGraph,
    PointCloud,
    PointDirectedGraph,
    PointTree,
    PointUndirectedGraph,
    TexturedTriMesh,
    TriMesh,
)
from menpo.shape.labelled import labelled_view_options

PARENTS = [
    (PointCloud, PointUndirectedGraph),
    (PointCloud, PointDirectedGraph),
    (PointCloud, PointTree),
    (PointUndirectedGraph, LabelledPointUndirectedGraph),
    (PointCloud, TriMesh),
    (TriMesh, ColouredTriMesh),
    (TriMesh, TexturedTriMesh),
    (Image, MaskedImage),
]
HOOKS = ["_view_2d", "_view_3d", "_view_landmarks_2d", "_view_landmarks_3d"]


def options(cls: type, hook: str) -> set[str] | None:
    method = getattr(cls, hook, None)
    if method is None:
        return None
    parameters = inspect.signature(method).parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None  # the abstract hooks of Viewable
    return {p.name for p in parameters if p.name != "self"}


@pytest.mark.parametrize("parent, child", PARENTS)
@pytest.mark.parametrize("hook", HOOKS)
def test_a_shape_takes_every_option_of_the_shape_it_extends(parent, child, hook):
    parent_options, child_options = options(parent, hook), options(child, hook)
    if parent_options is None or child_options is None:
        return
    assert parent_options <= child_options


@pytest.mark.parametrize("cls", [c for pair in PARENTS for c in pair])
@pytest.mark.parametrize("hook", HOOKS)
def test_the_options_are_keyword_only(cls, hook):
    method = getattr(cls, hook, None)
    if method is None:
        return
    for p in list(inspect.signature(method).parameters.values())[1:]:
        assert p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL, p.VAR_KEYWORD), (
            cls,
            hook,
            p,
        )


def test_a_misspelt_option_is_an_error():
    # the views took and dropped any option they did not know
    with pytest.raises(TypeError, match="rendr_markers"):
        PointCloud(np.random.rand(5, 2)).view(rendr_markers=False)
    plt.close("all")


def test_a_point_cloud_takes_the_line_options_and_draws_no_lines():
    view = PointCloud(np.random.rand(5, 2)).view(
        render_lines=True, line_colour="g", line_style="--", line_width=3
    )
    assert view is not None
    lines = [c for c in plt.gca().collections if isinstance(c, LineCollection)]
    assert all(len(c.get_segments()) == 0 for c in lines)
    plt.close("all")


def test_the_label_of_a_labelled_graph_names_it_in_the_legend():
    graph = LabelledPointUndirectedGraph.init_with_all_label(
        np.random.rand(4, 2), np.eye(4, k=1) + np.eye(4, k=-1)
    )
    graph.view(label="face", render_legend=True)
    legend = plt.gca().get_legend()
    assert legend is not None
    texts = [t.get_text() for t in legend.get_texts()]
    assert any("face" in t for t in texts), texts
    plt.close("all")


def test_the_labelled_options_are_only_for_a_labelled_graph():
    graph = LabelledPointUndirectedGraph.init_with_all_label(
        np.random.rand(3, 2), np.eye(3, k=1) + np.eye(3, k=-1)
    )
    assert labelled_view_options(graph, with_labels="all") == {"with_labels": "all"}
    assert (
        labelled_view_options(PointCloud(np.random.rand(3, 2)), with_labels="all") == {}
    )


def test_an_image_views_a_point_cloud_landmark_group_with_the_labelled_options():
    image = mio.import_builtin_asset.takeo_ppm()
    image.landmarks["points"] = PointCloud(image.landmarks["PTS"].points)
    image.view_landmarks(group="points", with_labels=None, render_legend=True)
    plt.close("all")
