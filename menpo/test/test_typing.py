"""What the type checker is told about the public API: mypy checks the `assert_type` calls (they do nothing
when the tests run), so a change that loosens a type to `Any` or narrows it wrongly fails the lint job."""

from collections.abc import Iterator
from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray

from menpo.base import LazyList
from menpo.image import Image, MaskedImage
from menpo.io.types import LandmarkGroups
from menpo.model import GMRFModel, GMRFVectorModel, PCAModel, PCAVectorModel
from menpo.shape import DirectedGraph, PointCloud, TriMesh
from menpo.transform import Affine, Homogeneous, PiecewiseAffine, Similarity
from menpo.transform.base import ComposableTransform, Transform


def test_return_transform_decides_the_type_of_the_result() -> None:
    image = Image(np.zeros((1, 8, 8)))
    assert_type(image.rescale(0.5), Image[np.float64])
    assert_type(image.rescale(0.5, return_transform=False), Image[np.float64])
    assert_type(
        image.rescale(0.5, return_transform=True), tuple[Image[np.float64], Homogeneous]
    )
    flag = bool(np.random.rand() > 2)
    assert_type(
        image.rescale(0.5, return_transform=flag),
        Image[np.float64] | tuple[Image[np.float64], Homogeneous],
    )
    masked = MaskedImage(np.zeros((1, 8, 8)))
    assert_type(masked.rescale(0.5), MaskedImage[np.float64])
    assert_type(masked.crop_to_true_mask(), MaskedImage[np.float64])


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


def test_homogeneous_transforms_compose_to_a_homogeneous_one() -> None:
    from menpo.transform import Rotation, Scale, ThinPlateSplines, Translation
    from menpo.transform.base.composable import TransformChain

    shift = Translation([1.0, 2.0])
    rotate = Rotation.init_from_2d_ccw_angle(30.0)
    composed = shift.compose_before(rotate).compose_after(Scale(2.0, n_dims=2))
    assert_type(composed, Homogeneous)
    assert isinstance(composed, Homogeneous)
    assert_type(composed.h_matrix, NDArray[Any])
    # anything else makes a chain, which is all the type checker is told
    cloud = PointCloud(np.random.RandomState(0).rand(4, 2))
    chain = shift.compose_before(ThinPlateSplines(cloud, cloud))
    assert_type(chain, ComposableTransform)
    assert isinstance(chain, TransformChain)


def test_a_feature_gives_what_it_is_given() -> None:
    from menpo.feature import double_igo, gradient, igo, normalize_std

    pixels = np.random.RandomState(0).rand(1, 8, 8)
    image = Image(pixels)
    masked = MaskedImage(pixels)
    assert_type(igo(pixels), NDArray[Any])
    assert_type(igo(image, double_angles=True), Image)
    # a masked image keeps its mask, so it is a masked image of features
    assert_type(gradient(masked), MaskedImage)
    assert isinstance(gradient(masked), MaskedImage)
    assert_type(normalize_std(masked), MaskedImage)
    assert isinstance(normalize_std(masked), MaskedImage)
    assert_type(double_igo(masked), MaskedImage)
    assert isinstance(double_igo(masked), MaskedImage)

    def misspelt() -> None:  # only for the type checkers: it would fail when run
        igo(image, double_angle=True)  # type: ignore[call-overload]  # ty: ignore[no-matching-overload]


def test_the_barycentric_methods_are_methods_of_the_meshes() -> None:
    from menpo.shape import ColouredTriMesh, TriMesh

    grid = TriMesh.init_2d_grid((4, 4))
    mesh = ColouredTriMesh(
        np.column_stack([grid.points, np.zeros(grid.n_points)]),
        trilist=grid.trilist,
        colours=np.ones((grid.n_points, 3)),
    )
    snapped, tri_indices = mesh.snap_pointcloud_to_surface(PointCloud(mesh.points[:3]))
    assert_type(snapped, PointCloud)
    bcoords, tri_indices = mesh.barycentric_coordinates_of_pointcloud(snapped)
    assert_type(mesh.project_barycentric_coordinates(bcoords, tri_indices), PointCloud)
    assert_type(
        mesh.sample_texture_with_barycentric_coordinates(bcoords, tri_indices),
        NDArray[Any],
    )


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


def _takes_floating(image: Image[np.floating[Any]]) -> None:
    pass


def _takes_mask(image: Image[np.bool_]) -> None:
    pass


def test_an_image_is_typed_by_its_pixel_dtype() -> None:
    from menpo.transform import Translation

    grey = Image(np.arange(64, dtype=np.uint8).reshape(8, 8))
    grey.landmarks["pts"] = PointCloud(np.array([[1.0, 1.0], [5.0, 5.0]]))
    assert_type(grey, Image[np.uint8])
    # the dtype-keeping methods keep it, the class too
    assert_type(grey.resize((4, 4)), Image[np.uint8])
    assert_type(grey.as_masked(), MaskedImage[np.uint8])
    mask = Image.init_blank((8, 8), fill=True, dtype=bool)
    assert_type(grey.warp_to_mask(mask, Translation([0.0, 0.0])), MaskedImage[np.uint8])
    # the two that change it say so
    assert_type(grey.normalize_std(), Image[np.floating[Any]])
    assert_type(grey.as_masked().normalize_norm(), MaskedImage[np.floating[Any]])
    assert_type(grey.rasterize_landmarks(), Image[np.uint8])
    # a mask is an Image of bools
    assert_type(MaskedImage(np.zeros((1, 8, 8))).mask, Image[np.bool_])
    _takes_mask(mask)
    # covariant: a narrower dtype is accepted where a wider one is expected
    _takes_floating(Image(np.zeros((1, 8, 8))))
    _takes_floating(Image(np.zeros((1, 8, 8), dtype=np.float32)))
    # ... and a different dtype is not
    _takes_mask(Image(np.zeros((1, 8, 8))))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    _takes_floating(grey)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    # an image whose dtype the checker can't see is Image[Any], and accepted anywhere
    _takes_mask(Image(np.asarray(np.zeros((1, 8, 8)), dtype=bool)))


def _takes_any_pca_model(model: PCAModel) -> None:
    pass


def _takes_a_vector_model(model: PCAVectorModel) -> None:
    pass


def test_a_pca_model_is_typed_by_its_samples() -> None:
    rng = np.random.RandomState(0)
    shapes = [PointCloud(rng.rand(4, 2)) for _ in range(5)]
    model = PCAModel(shapes)
    assert_type(model, PCAModel[PointCloud])
    # what takes or gives an instance takes or gives a shape, its *_vector twin a vector
    assert_type(model.mean(), PointCloud)
    assert_type(model.instance([1.0]), PointCloud)
    assert_type(model.component(0), PointCloud)
    assert_type(model.reconstruct(shapes[0]), PointCloud)
    assert_type(model.project(shapes[0]), NDArray[Any])
    assert_type(model.instance_vector([1.0]), NDArray[Any])
    assert_type(model.trim_components(2), PCAModel[PointCloud])
    model.project(Image(np.zeros((1, 2, 4))))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    # a classmethod is told the class of its instances (ty does not infer it from the mean)
    built = PCAModel[PointCloud].init_from_components(
        model.components, model.eigenvalues, model.mean(), 5, True
    )
    assert_type(built.mean(), PointCloud)
    # a vector model's instances are vectors
    vectors = PCAVectorModel(rng.rand(5, 3))
    assert_type(vectors.mean(), NDArray[Any])
    assert_type(vectors.instance([1.0]), NDArray[Any])
    # a bare PCAModel is any of them; a PCA model of shapes is a vector model of shapes, not of vectors
    _takes_any_pca_model(model)
    shapes_vector_model: PCAVectorModel[PointCloud] = model
    _takes_a_vector_model(vectors)
    _takes_a_vector_model(model)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_a_gmrf_is_typed_by_its_samples() -> None:
    rng = np.random.RandomState(0)
    shapes = [PointCloud(rng.rand(3, 2)) for _ in range(5)]
    graph = DirectedGraph.init_from_edges(np.array([[0, 1], [1, 2]]), 3)
    model = GMRFModel(shapes, graph)
    assert_type(model, GMRFModel[PointCloud])
    assert_type(model.mean(), PointCloud)
    assert_type(model.mahalanobis_distance(shapes[0]), np.floating[Any] | NDArray[Any])
    assert_type(model.principal_components_analysis(), PCAModel[PointCloud])
    model.mahalanobis_distance(Image(np.zeros((1, 2, 3))))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    vectors = GMRFVectorModel(rng.rand(5, 6), graph)
    assert_type(vectors.mean(), NDArray[Any])
    assert_type(vectors.principal_components_analysis(), PCAVectorModel[NDArray[Any]])


def test_the_source_of_a_piecewise_affine_is_a_mesh() -> None:
    # a PointCloud source is triangulated
    points = PointCloud(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    pwa = PiecewiseAffine(points, points)
    assert_type(pwa.source, TriMesh)
    assert isinstance(pwa.source, TriMesh)
    assert pwa.n_tris == pwa.source.n_tris == 2


def test_the_pseudoinverse_of_a_homogeneous_transform_is_of_its_class() -> None:
    affine = Affine.init_identity(2)
    assert_type(affine.pseudoinverse(), Affine)
    similarity = Similarity.init_identity(2)
    assert_type(similarity.pseudoinverse(), Similarity)
    assert type(similarity.pseudoinverse()) is Similarity


def test_rescale_pixels_promotes_integer_images() -> None:
    pixels = np.arange(4, dtype=np.uint8).reshape(2, 2)
    scaled = Image(pixels).rescale_pixels(0.0, 1.0)
    assert_type(scaled, Image[np.floating[Any]])
    assert np.issubdtype(scaled.pixels.dtype, np.floating)
    masked = MaskedImage(pixels).rescale_pixels(0.0, 1.0)
    assert_type(masked, MaskedImage[np.floating[Any]])
    assert isinstance(masked, MaskedImage)
