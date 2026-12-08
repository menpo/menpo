.. _api-shape-index:

:mod:`menpo.shape`
==================


Base Class
----------

.. toctree::
  :maxdepth: 2

  Shape


PointCloud
----------

.. toctree::
  :maxdepth: 2

  PointCloud


Graphs
------

.. toctree::
  :maxdepth: 2

  UndirectedGraph
  DirectedGraph
  Tree


PointGraphs
-----------

Mix-ins of Graphs and :map:`PointCloud` for graphs with geometry.

.. toctree::
  :maxdepth: 2

  PointGraph
  PointUndirectedGraph
  PointDirectedGraph
  PointTree


LabelledPointGraph
------------------

A subclass of :map:`PointUndirectedGraph` that allows the attaching of
`labels` associated with semantic parts of the object.

.. toctree::
  :maxdepth: 2

  LabelledPointUndirectedGraph


Curves
------

The interface of a curve through points, and a Catmull-Rom spline, to resample a contour so that its points are evenly
spaced. :meth:`menpo.shape.PointUndirectedGraph.resampled` does it for every
chain and loop of a graph.

.. toctree::
  :maxdepth: 2

  Spline
  CatmullRom


Predefined Graphs
-----------------

.. toctree::
  :maxdepth: 2

  empty_graph
  star_graph
  complete_graph
  chain_graph
  delaunay_graph
  stencil_grid


Triangular Meshes
-----------------

.. toctree::
  :maxdepth: 2

  TriMesh
  ColouredTriMesh
  TexturedTriMesh

The closest point on a mesh, and barycentric coordinates on its triangles (the methods of :map:`TriMesh` use them):

.. toctree::
  :maxdepth: 2

  ClosestPointLocator
  closest_points_on_triangles
  barycentric_coordinates
  barycentric_coordinates_for_indices
  barycentric_points_from_contained_points


Group Operations
----------------

.. toctree::
  :maxdepth: 2

  mean_pointcloud


Shape Building
--------------

.. toctree::
  :maxdepth: 2

  bounding_box
  bounding_cuboid
