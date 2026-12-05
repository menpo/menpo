from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose
from pytest import raises

from menpo.image import Image, MaskedImage
from menpo.shape import ColouredTriMesh, PointCloud, TexturedTriMesh, TriMesh
from menpo.shape.mesh.barycentric import (
    barycentric_coordinates,
    barycentric_coordinates_for_indices,
)
from menpo.shape.mesh.test.test_closest_point import bumpy_grid


def test_barycentric_rebuild_returns_same_as_snapped_points() -> None:
    mesh = bumpy_grid()
    rng = np.random.RandomState(0)
    lms = PointCloud(
        mesh.points[rng.choice(mesh.n_points, 20)] + rng.randn(20, 3) * 0.1
    )
    bc = mesh.barycentric_coordinates_of_pointcloud(lms)
    recon_lms = mesh.project_barycentric_coordinates(*bc)
    direct_recon_lms = mesh.snap_pointcloud_to_surface(lms)[0]
    assert_allclose(recon_lms.points, direct_recon_lms.points, atol=1e-12)


def test_barycentric_coordinates_of_a_point_in_a_triangle() -> None:
    mesh = TriMesh(
        np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]), trilist=np.array([[0, 1, 2]])
    )
    a, b, c = mesh.points
    point = 0.2 * a + 0.3 * b + 0.5 * c
    assert_allclose(barycentric_coordinates(point, a, b, c), [0.2, 0.3])
    assert_allclose(barycentric_coordinates_for_indices(mesh, 0, point), [0.2, 0.3])


def test_interpolation_at_a_vertex_is_the_value_of_the_vertex() -> None:
    mesh = bumpy_grid()
    values = np.random.RandomState(0).rand(mesh.n_points, 2)
    tri_indices = np.arange(mesh.n_tris)
    at_first_vertex = np.tile([1.0, 0.0, 0.0], (mesh.n_tris, 1))
    assert_allclose(
        mesh.barycentric_coordinate_interpolation(values, at_first_vertex, tri_indices),
        values[mesh.trilist[:, 0]],
    )
    with raises(ValueError):
        mesh.barycentric_coordinate_interpolation(
            values[1:], at_first_vertex, tri_indices
        )


def test_a_coloured_mesh_samples_its_colours() -> None:
    grid = bumpy_grid()
    colours = np.random.RandomState(0).rand(grid.n_points, 3)
    mesh = ColouredTriMesh(grid.points, trilist=grid.trilist, colours=colours)
    bcoords = np.array([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
    tri_indices = np.array([3, 7])
    v = mesh.trilist[tri_indices]
    assert_allclose(
        mesh.sample_texture_with_barycentric_coordinates(bcoords, tri_indices),
        [colours[v[0, 1]], (colours[v[1, 0]] + colours[v[1, 1]]) / 2],
    )


def test_a_textured_mesh_samples_its_texture() -> None:
    grid = bumpy_grid()
    # a texture whose one channel is its row index, so the sample says where in the texture it was taken
    texture_pixels = np.repeat(np.arange(32.0)[:, None], 32, axis=1)[None]
    tcoords = PointCloud(np.random.RandomState(0).rand(grid.n_points, 2))
    for texture in (Image(texture_pixels), MaskedImage(texture_pixels)):
        mesh = TexturedTriMesh(
            grid.points, tcoords.points, texture, trilist=grid.trilist
        )
        bcoords = np.tile([0.0, 0.0, 1.0], (5, 1))
        tri_indices = np.arange(5)
        sampled = mesh.sample_texture_with_barycentric_coordinates(bcoords, tri_indices)
        rows = mesh.tcoords_pixel_scaled().points[mesh.trilist[tri_indices, 2], 0]
        # with OpenCV installed the sampling quantizes positions to 1/32 of a pixel, and the texture changes by 1 a row
        assert_allclose(sampled[:, 0], rows, atol=1 / 32)
