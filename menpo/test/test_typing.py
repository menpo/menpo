"""What the type checker is told about the public API: mypy checks the `assert_type` calls (they do nothing
when the tests run), so a change that loosens a type to `Any` or narrows it wrongly fails the lint job."""

from collections.abc import Iterator
from typing import Any, assert_type

import numpy as np

from menpo.base import LazyList
from menpo.image import Image, MaskedImage
from menpo.io.types import LandmarkGroups
from menpo.shape import PointCloud
from menpo.transform import Homogeneous
from menpo.transform.base import Transform


def test_return_transform_decides_the_type_of_the_result() -> None:
    image = Image(np.zeros((1, 8, 8)))
    assert_type(image.rescale(0.5), Image)
    assert_type(image.rescale(0.5, return_transform=False), Image)
    assert_type(image.rescale(0.5, return_transform=True), tuple[Image, Homogeneous])
    flag = bool(np.random.rand() > 2)
    assert_type(
        image.rescale(0.5, return_transform=flag),
        Image | tuple[Image, Homogeneous],
    )
    masked = MaskedImage(np.zeros((1, 8, 8)))
    assert_type(masked.rescale(0.5), MaskedImage)
    assert_type(masked.crop_to_true_mask(), MaskedImage)


def test_copy_and_from_vector_keep_the_class() -> None:
    cloud = PointCloud(np.zeros((3, 2)))
    assert_type(cloud.copy(), PointCloud)
    assert_type(cloud.from_vector(cloud.as_vector()), PointCloud)


def test_a_lazylist_gives_items_and_lazylists() -> None:
    from menpo.base import LazyList

    items: LazyList[int] = LazyList([lambda: 1, lambda: 2, lambda: 3])
    assert_type(items[0], int)
    assert_type(items[1:], LazyList[int])
    assert_type(items[[0, 2]], LazyList[int])
    assert items[0] == 1 and len(items[1:]) == 2


def test_a_landmark_resolver_of_your_own_can_be_annotated() -> None:
    from pathlib import Path

    import menpo.io as mio

    def resolver(path: Path) -> dict[str, PointCloud] | None:
        return None

    image_resolver: mio.ImageLandmarkResolver = resolver
    assert image_resolver(Path("x")) is None
    image = mio.import_image(mio.data_path_to("lenna.png"), landmark_resolver=resolver)
    assert image.n_landmark_groups == 0


def test_flags_decide_what_the_importers_and_labellers_give() -> None:
    import menpo.io as mio
    from menpo.landmark import face_ibug_68_to_face_ibug_68
    from menpo.math.linalg import as_matrix

    paths = mio.data_dir_path()
    images = mio.import_images(paths / "lenna.*", max_images=1)
    assert_type(images, LazyList[Image])
    generated = mio.import_images(paths / "lenna.*", as_generator=True)
    assert_type(generated, Iterator[Image])
    assert len(images) == 1 and len(list(generated)) == 1

    face = PointCloud(np.random.rand(68, 2))
    assert_type(face_ibug_68_to_face_ibug_68(face), PointCloud)
    labelled, mapping = face_ibug_68_to_face_ibug_68(face, return_mapping=True)
    assert_type(labelled, PointCloud)
    assert "jaw" in mapping

    matrix = as_matrix([face, face])
    assert matrix.shape == (2, 136)
    assert as_matrix([face], return_template=True)[1] is not None


def test_a_transform_gives_back_what_it_is_given() -> None:
    from menpo.transform import Translation

    shift = Translation([1.0, 2.0])
    cloud = PointCloud(np.zeros((3, 2)))
    assert_type(shift.apply(cloud), PointCloud)
    assert shift.apply(np.zeros((3, 2))).shape == (3, 2)


def test_predefined_graphs_have_the_type_of_their_class() -> None:
    from menpo.shape import PointDirectedGraph, PointTree, PointUndirectedGraph, Tree
    from menpo.shape.graph_predefined import chain_graph, complete_graph, star_graph

    pc = PointCloud(np.random.rand(4, 2))
    assert_type(star_graph(pc, 0), PointTree)
    assert_type(star_graph(pc, 0, graph_cls=Tree), Tree)
    assert_type(complete_graph(pc), PointUndirectedGraph)
    assert_type(chain_graph(pc, closed=True), PointDirectedGraph)


def test_builtin_assets_are_typed_by_kind() -> None:
    import menpo.io as mio

    assert_type(mio.import_builtin_asset("lenna.png"), Image)
    assert_type(mio.import_builtin_asset.lenna_png(), Image)
    assert_type(mio.import_builtin_asset("takeo.pts"), LandmarkGroups)
    assert_type(mio.import_builtin_asset.takeo_pts(), LandmarkGroups)


def test_doc_inherit_keeps_the_signature_of_the_method() -> None:
    from menpo.model import PCAModel

    model = PCAModel([PointCloud(np.random.rand(4, 2)) for _ in range(3)])
    assert_type(
        model.project_vector(np.zeros(8)), np.ndarray[tuple[Any, ...], np.dtype[Any]]
    )
    assert model.project_vector.__doc__ is not None
