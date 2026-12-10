.. _changelog:

Changelog
#########

0.13.0 (2026/12/10)
-------------------

**Upgrading from 0.12.** Every change that can break your code or change your
results, in one line each; the details follow.

*Requirements:*

- **Python 3.11 or newer** (it was 3.10) (`#908`_).
- **menpofit 0.9, menpo3d 0.11 and menpowidgets 0.6.1.** menpofit 0.8, menpo3d 0.10
  and menpowidgets 0.6.0 (and older) use the PCA API that this release changes, and
  do not work with it.

*Code that stops working, or does something else:*

- ``trim_components(n)`` **returns a trimmed copy** and leaves the model as it is:
  code that ignores its result now does nothing, without a warning. To trim in
  place, ``trim_components_inplace(n)`` (`#901`_).
- ``n_active_components`` and the ``components`` setter are removed, and
  ``components``, ``eigenvalues`` and ``mean`` are read-only (`#901`_).
- ``increment()`` of the PCA and GMRF models is ``increment_inplace()`` (`#901`_).
- Renamed parameters, for calls by keyword: ``project``, ``reconstruct``,
  ``impute`` and ``project_out`` take ``instance`` (was ``vector``), and
  ``increment_inplace`` takes ``samples`` (was ``data``) (`#925`_).
- A subclass of ``VectorizableBackedModel`` that overrides the ``*_vector``
  methods, or calls its own ``instance``, ``component`` or ``project``, needs
  changing (`#925`_).
- ``ThinPlateSplines`` no longer takes ``min_singular_val`` (`#938`_).
- The options of ``view()`` and ``view_landmarks()`` are keyword-only, and an
  unknown or misspelt option raises a ``TypeError`` (`#932`_).
- ``BooleanImage.from_vector`` and ``MaskedImage.from_vector`` take
  ``(vector, n_channels, copy)``: the second positional argument was ``copy``
  (`#915`_).
- An image of ``bool`` pixels (a mask) is interpolated with order 0 only: any
  other ``order`` raises a ``ValueError`` (`#915`_).
- ``.gif`` files are videos: ``import_image`` raises a ``ValueError``, and
  ``import_images`` and ``image_paths`` leave them out (`#899`_).
- ``str()`` of every object has a new format (`#892`_).
- ``as_vector()`` of a 2D ``Rotation`` gives its angle (it raised
  ``NotImplementedError``) (`#895`_).
- A ``TriMesh`` checks its triangles when it is made: a bad triangle list raises a
  ``ValueError`` (`#896`_).
- A PCA model's ``n_samples`` is a ``float`` (`#976`_).
- Asking a ``PCAVectorModel`` or a ``GMRFModel`` for more ``n_samples`` than there
  are raises a ``ValueError`` (`#888`_, `#960`_).
- ``AlignmentAffine`` of a source that does not span every dimension raises a
  ``LinAlgError`` (`#943`_).
- Masks are ``Image``\ s (`#923`_): ``constrain_to_landmarks`` and
  ``constrain_to_pointcloud`` set the pixels outside the shape to ``False`` and keep
  the ones inside, holes included (they set the whole mask to the hull);
  normalizing a mask raises a ``TypeError``; ``isinstance(x, BooleanImage)`` is
  ``True`` for any image of one channel of bools that is not a ``MaskedImage``; and a mask pickled by this
  release loads in an older menpo as a plain ``Image``.

*Results that change* (the **maths fixes** below say by how much):
similarity alignment and generalised Procrustes (scale, start and orientation:
`#940`_, `#945`_, `#974`_), PCA ``noise_variance()``, whitening, incremental
PCA and orthonormalisation (`#946`_ to `#949`_, `#955`_), the GMRF of a tree and
of few samples (`#952`_, `#956`_), ``ThinPlateSplines`` (`#938`_), ``dsift`` of a
colour image (`#944`_), the sign of a 2D rotation's angle (`#942`_), the
alignments' targets after composing (`#939`_), and, with OpenCV installed,
linear interpolation in ``Image.sample`` and the warps, which differs from
SciPy's by up to 1/32 of a pixel step (`#934`_).

*Deprecated, still working with a* ``MenpoDeprecationWarning``: ``BooleanImage``
and ``.mask`` of a mask (`#923`_).

*Type checkers only:* the models, features and transforms are generic and more
precisely typed (`#911`_, `#921`_, `#925`_ to `#928`_, `#930`_, `#931`_), so code that type-checked
may not, while it runs as before.

**PCA models never write to their own arrays** (`#901`_). A method that changes a
model has ``_inplace`` in its name and gives the model new arrays; everything
else leaves it alone.

- ``PCAVectorModel.trim_components(n)`` now **returns a new model** with the
  first ``n`` components (or that ratio of the variance) and leaves the model
  as it is. The new model is made of read-only views of the arrays of the one
  it came from, so it costs no memory however large the model is. It used to
  trim in place and return ``None``: that is now ``trim_components_inplace(n)``,
  which needs its number. Code that calls ``trim_components`` and ignores the
  result now does nothing, with no warning.
- ``n_active_components`` is removed (the setter and the property): a model has
  ``n_components`` components, and to use fewer you ``trim_components(n)``.
- The ``components`` setter is removed, and ``components``, ``eigenvalues`` and
  ``mean`` are read-only views. ``increment()`` of the PCA and GMRF models is
  ``increment_inplace()``.
- ``orthonormalize_inplace``, ``orthonormalize_against_inplace`` and
  ``increment_inplace`` give the model new arrays. ``orthonormalize_against_inplace``
  used to write into the components of the other model too.

The linear and PCA models are generic in their instances (`#925`_), so a type
checker knows what a model gives: ``PCAModel(shapes)`` is a
``PCAModel[PointCloud]``, whose ``mean()``, ``instance()``, ``component()``,
``reconstruct()`` and ``project_out()`` are ``PointCloud`` and whose
``project()`` takes one. A vector model's instances are ``ndarray``. These
change what a type checker sees; the ``VectorizableBackedModel`` methods and the
parameter names also change code when it runs:

- A ``PCAModel`` is a ``PCAVectorModel`` of its instances, not of vectors: a
  ``PCAModel`` passed where a bare ``PCAVectorModel`` (of vectors) is annotated
  is a type error. A bare ``PCAModel`` is a model of anything.
- ``VectorizableBackedModel`` is the mixin that makes a linear model a model of
  instances, and goes first in the bases
  (``class M(VectorizableBackedModel[T], MeanLinearVectorModel[T])``). Its own
  ``instance``, ``component``, ``project``... are gone (they are the linear
  model's), and a subclass needs none of the ``*_vector`` overrides it used to
  write: one that has them, like menpofit 0.8's similarity model, needs its next
  release (menpofit 0.9).
- The GMRF models are generic the same way (`#926`_): ``GMRFModel(shapes, graph)``
  is a ``GMRFModel[PointCloud]``, whose ``mean()`` is a ``PointCloud``,
  ``mahalanobis_distance()`` takes shapes and ``principal_components_analysis()``
  is a ``PCAModel[PointCloud]``.
- Composing two ``Homogeneous`` transforms with ``compose_before`` or
  ``compose_after`` gives a ``Homogeneous`` to a type checker (`#927`_), as it
  does when the code runs: composing with any other transform is still a
  ``ComposableTransform`` (a ``TransformChain``).
- A feature (``igo``, ``gradient``, ``normalize_std``, ``double_igo``... and
  any function decorated with ``ndfeature``, ``imgfeature`` or
  ``winitfeature``) is a ``menpo.feature.base.Feature`` (`#928`_): given a
  ``MaskedImage`` it gives a ``MaskedImage`` to a type checker (it was an
  ``Image``), given an ``Image`` an ``Image`` and given an array an array, and
  its other arguments are checked. ``partial_feature`` fixes some of them and
  keeps that, which ``functools.partial`` does not.
- The ``source`` of a ``PiecewiseAffine`` is a ``TriMesh`` to a type checker
  (`#930`_), as it is when the code runs (a ``PointCloud`` source is
  triangulated). The composition hooks of a ``ComposableTransform``
  (``_compose_before`` and the others) take any ``Transform``, as a
  ``TransformChain`` is given one.
- An ``Alignment`` is a ``Transform`` (`#931`_): every alignment was one
  already, mixed in, and its methods use ``apply``. The method resolution order
  is unchanged for every class in menpo. ``pseudoinverse()`` of a
  ``Homogeneous`` (an ``Affine``, a ``Similarity``...) is typed as its own class,
  which it always was when the code ran, and the pseudoinverse of a subclass of
  ``ThinPlateSplines`` (such as menpofit's differentiable one) is of that
  subclass: it was a plain ``ThinPlateSplines``.
- The parameters of ``project``, ``reconstruct``, ``impute`` and ``project_out``
  of the linear models are named ``instance`` (they were ``vector``), as they
  were in ``PCAModel``, and ``PCAVectorModel.increment_inplace`` takes
  ``samples`` (it was ``data``).

**Other breaking changes:**

- The options of ``view()`` and ``view_landmarks()`` are keyword-only and the
  same across the shapes (`#932`_): each shape takes every option of the shape it
  extends, so a ``TriMesh`` takes those of a ``PointCloud``, and nothing else. A
  misspelt or unknown option raises a ``TypeError``: several views took and
  dropped any option (``PointCloud``, ``PointGraph``, ``TriMesh`` and the coloured
  and textured meshes). A ``PointCloud`` takes the line options of a
  ``PointGraph`` (it has no edges, so it draws no lines). The 3D view of a
  ``TriMesh`` (and of a coloured or textured one) can draw its edges, points and
  numbers over it (``render_lines``, ``render_markers``, ``render_numbering``,
  off by default), and without its texture takes the marker options of a
  ``TriMesh``. A ``LabelledPointUndirectedGraph`` takes ``label``, its name in the
  legend as for a ``PointGraph``. The landmark views give the label and legend
  options only to a labelled landmark group (``labelled_view_options``). The
  options with the same name have the same type in every view.
- ``BooleanImage`` and ``MaskedImage`` take the arguments of ``Image`` where they overrode a method with fewer (`#915`_):
  ``BooleanImage.from_vector(vector, n_channels, copy)`` (the second positional argument was ``copy``; only ``1`` or ``None``
  channels are accepted), ``MaskedImage.from_vector(vector, n_channels, copy)``, ``MaskedImage.normalize_std(mode,
  limit_to_mask, **kwargs)``, and ``BooleanImage.sample``, ``warp_to_shape`` and ``warp_to_mask`` with ``order`` where ``Image``
  has it (before ``mode``).
- The ``order`` of the interpolation of ``Image`` methods defaults to ``None`` (`#915`_): 1, and 0 for an image of bool pixels,
  which takes no other order: a ``ValueError`` if it is given one (before, an ``Image`` with bool pixels interpolated them at
  order 1 and gave pixels that differ from order 0; ``BooleanImage.warp_to_shape`` and ``sample`` ignored an order and
  ``warp_to_mask`` raised a ``TypeError``). So ``mask.rescale(0.5, order=3)`` is an error instead of being quietly sampled with 0.
- **Python 3.11 or newer is required** (it was 3.10). Python 3.10 reached end of life in
  October 2026. Menpo 0.12 keeps working on Python 3.10 (`#908`_).
- ``.gif`` is no longer an image type (`#899`_). It is a video: ``import_image``
  of a GIF raises a ``ValueError`` that says to use ``import_video``, and
  ``import_images`` and ``image_paths`` no longer include GIFs (a folder with a
  GIF in it used to crash when a landmark file was next to the GIF).
- ``str()`` of every Menpo object follows one standard, written down in
  ``menpo.base.describe``: a summary line ``ClassName: key: value, ...``, then
  optional detail lines (`#892`_). Anything that matched on the old text
  changes. The default for a ``Copyable`` is now the class name; it used to dump
  its state.
- A 2D ``Rotation`` is vectorizable (`#895`_): its parameter is the
  counter-clockwise angle in radians, in ``(-pi, pi]``. Code that expected
  ``NotImplementedError`` from ``as_vector()`` gets the angle.
- A ``TriMesh`` checks its triangle list when it is made (`#896`_): a wrong
  shape, an index that does not exist (also a negative one, which used to give
  wrong results quietly), or non-integer values raise a ``ValueError``. A float
  array of whole numbers is converted. ``skip_checks=True`` skips the check.
- A PCA model's ``n_samples`` is always a ``float`` (`#976`_), a weighted count
  after an increment with a forgetting factor. It was an ``int`` for a model
  built from samples, so code such as ``range(model.n_samples)`` needs
  ``int(model.n_samples)``. ``init_from_components`` and
  ``init_from_covariance_matrix`` raise a ``ValueError`` for an ``n_samples``
  below 1 (an increment of such a model failed in its SVD). ``GMRFModel``'s
  ``n_samples`` is still an ``int``.

**Maths fixes that change results.** An audit of the maths found these;
each now does what its documentation says, and its results change:

- Similarity alignments use the least-squares scale (`#940`_):
  ``procrustes_alignment``, ``AlignmentSimilarity`` and generalised Procrustes
  scale by :math:`\operatorname{tr}(R^T Y^T X)/\|X\|^2` (Umeyama, 1991) for the
  centred source :math:`X` and target :math:`Y`. They used
  :math:`\|Y\|/\|X\|`, which is larger by one over the correlation of the
  aligned shapes, so every aligned shape overshot. On the 811 LFPW training
  shapes each aligned shape is smaller by a median of 1.0% (at most 6.1%).
  Without rotation the scale is :math:`\langle X, Y \rangle/\|X\|^2`, which is
  negative if the target is nearer a half turn of the source.
- Generalised Procrustes with no target starts from the first source, scaled
  to the mean size of the sources (`#945`_), not from the mean of the unaligned
  sources, which can be degenerate: for a shape and its half turn it was a
  point, and the result NaN. ``MultipleAlignment`` with no target takes the
  first source as its target. On 300 Helen shapes the mean is the same shape,
  2.3% larger.
- Generalised Procrustes with no target aligns the sources in their mean
  orientation (`#974`_): starting from the first source left them in its
  orientation, upside down if it was. Once aligned they are turned, about the
  target's centre, by the inverse of the rotation nearest to the mean of the
  rotations that align them, which does not depend on their order.
  ``orientation='first'`` keeps the first source's orientation.
- ``PCAModel.noise_variance()`` is the maximum likelihood estimate of
  probabilistic PCA (Tipping and Bishop), the variance the components leave out
  over the :math:`d - q` dimensions they do not span (`#947`_). It was the mean
  of the trimmed eigenvalues that had been computed, which is far too large
  when there are fewer samples than dimensions (3.83 instead of 0.49 for 10
  samples in 50 dimensions, trimmed to 3). menpofit 0.8's MAP fitters weigh
  their priors by it and need menpofit 0.9.
- PCA whitening divides each component by its standard deviation
  :math:`\sqrt{\lambda_i}` (`#946`_): ``whitened_components`` divided by
  :math:`\sqrt{\lambda_i n + \sigma^2}`, so whitened training data had variance
  :math:`1/n`, and ``project_whitened`` did not subtract the mean.
- ``orthonormalize_against_inplace`` re-diagonalises the model it changes
  (`#949`_): its components and eigenvalues are the principal axes and
  variances of its covariance with the other model's span projected out. It
  kept the old eigenvalues, up to 38% off the variance along the new
  components. Components with no variance left are dropped. menpofit's
  ``OrthoPDM`` does this against the similarity model, so its eigenvalues
  change slightly.
- Incremental PCA is the weighted batch PCA (`#948`_): the old samples are
  weighted by the forgetting factor ``f`` in the mean and the scatter alike
  (the scatter was weighted by :math:`f^2`), and ``n_samples`` becomes the
  weighted count. It keeps eigenvalues above a fraction of the largest, as the
  batch PCA does (it used an absolute 1e-10), and a centred model whose mean is
  0 is updated as centred.
- Incrementing a trimmed PCA model rescales the variance it trimmed as it
  rescales the eigenvalues (`#955`_), so ``original_variance`` stays the total
  variance of the samples (it was 8% high in the test).
- A GMRF of a tree (``'concatenation'`` mode) is the maximum likelihood GMRF
  (`#952`_): its covariance has the sample covariance of every edge and
  vertex. The sum of the edges' precisions counted a vertex shared by several
  edges once per edge, so it was over-confident (by about 4 times for a chain
  of 68 landmarks). With the default ``bias=0`` the covariances are normalised
  by :math:`N - 1`, which scales it by :math:`(N - 1)/N`. A graph with cycles
  keeps the sum.
- A GMRF of fewer samples than features is positive semi-definite (`#956`_):
  each singular covariance was "inverted" with ``np.linalg.inv``, which gave
  precisions with eigenvalues of :math:`\pm 10^{18}` (menpofit's APS
  diverged on them). The covariances are inverted over their numerical range,
  and a tree whose edge covariances are singular or truncated keeps the sum of
  the edges' precisions.
- ``ThinPlateSplines`` solves its system exactly, with an LU factorisation
  (`#938`_). The truncated pseudo-inverse it used dropped singular values below
  ``min_singular_val`` (1e-4), which at ordinary coordinates includes real
  ones: the warp was 2 pixels off inside the hull, and at small scales missed
  its control points by 9%. ``min_singular_val`` is removed; coincident source
  points are merged and map to the mean of their targets. menpofit 0.8's
  differentiable thin plate splines use ``min_singular_val`` and need
  menpofit 0.9.
- ``dsift`` of a colour image is computed on its greyscale, as
  ``Image.as_greyscale`` makes it (`#944`_). It used only the first channel.
- The angle of a 2D ``Rotation`` is signed (`#942`_): a rotation by -30
  degrees reported +30 (also in its ``str()``). Its ``pseudoinverse()`` is the
  transpose.

New:

- A cached ``PiecewiseAffine`` keeps the barycentric weights of the last
  points it was applied to as a sparse matrix, ``barycentric_weights(points)``,
  and applies itself to them again as one product (`#935`_): 119 instead of
  409 microseconds for the 8,112 points of an AAM template. The cache compares
  the points exactly against a copy (it kept a reference, so points changed in
  place were mapped with stale coordinates).
- ``menpo.math.decomposition.EIGENVALUE_TOLERANCE`` is the fraction of the
  largest eigenvalue below which an eigenvalue counts as zero, the default of
  ``eigenvalue_decomposition`` and ``pca`` (`#949`_).
- ``procrustes_alignment`` and the ``AlignmentSimilarity`` that it keeps in
  sync with its target compute their matrix directly (`#933`_), without
  building the transforms it is composed of: in 2D in closed form (the optimal
  rotation, or reflection when mirroring is allowed, from the 2 x 2
  correlation, without an SVD), the same to rounding; in 3D with the same
  operations in the same order, so the same matrix. In 2D about three times
  faster (117 to 36 microseconds for 68 points). Fitting an AAM aligns a
  similarity at every iteration.
- With OpenCV installed (``pip install menpo[opencv]``), ``Image.sample`` uses
  OpenCV's ``remap`` (`#934`_), as ``warp_to_shape`` already used it for
  homogeneous warps: for 2D images of ``uint8``, ``uint16``, ``int16``,
  ``float32``, ``float64`` or ``bool`` pixels, ``order`` 0 or 1 and the
  ``constant`` or ``nearest`` mode, which ``warp_to_mask`` and every other
  sampling go through. About 4 times faster (100,000 points in 0.8 ms instead
  of 3.3 ms); building an AAM is about 1.3 times faster. Nearest neighbour
  sampling gives what scipy gives; linear interpolation differs by up to 1/32
  of the step between neighbouring pixels, as OpenCV quantizes sub-pixel
  positions to 1/32 of a pixel. Points beyond the edge pixels are ``cval``, as
  with scipy. Without OpenCV nothing changes.
- ``menpo.feature.gradient`` differentiates every channel at once (`#971`_),
  with the same central differences (one-sided at the edges) written in place,
  instead of one ``np.gradient`` call per channel: bitwise the same result.
  The gradient of 68 patches of 17 x 17 takes 92 instead of 1,545 microseconds,
  36 channels of 50 x 50 215 instead of 1,030, and one channel of 1000 x 1000
  3.2 instead of 11.7 ms. menpofit's patch AAMs take it every iteration.
- ``warp_to_mask`` builds the warped image directly (`#972`_): the samples
  reshaped when the mask is all true, else scattered by flat index into zeros,
  instead of a blank image filled through the boolean mask. The same images;
  into a face-shaped mask a piecewise affine warp takes 0.354 instead of 0.390
  ms (one channel) and 0.837 instead of 0.864 ms (three). Full masks are
  unchanged: their warp is the interpolation.
- The closest point on a mesh and barycentric coordinates moved from menpo3d
  into menpo (`#929`_), now that they need only NumPy and SciPy (they needed
  VTK). ``TriMesh`` has ``snap_pointcloud_to_surface``,
  ``barycentric_coordinates_of_pointcloud``,
  ``barycentric_coordinate_interpolation`` and
  ``project_barycentric_coordinates``, and ``ColouredTriMesh`` and
  ``TexturedTriMesh`` have ``sample_texture_with_barycentric_coordinates``, as
  real methods: they no longer need ``import menpo3d``, which added them at
  import time, and type checkers know them. ``ClosestPointLocator`` and
  ``closest_points_on_triangles`` are in ``menpo.shape.mesh.closest_point``, and
  ``barycentric_coordinates``, ``barycentric_coordinates_for_indices`` and
  ``barycentric_points_from_contained_points`` in
  ``menpo.shape.mesh.barycentric``.
- The closest-point search (``ClosestPointLocator``, and so
  ``snap_pointcloud_to_surface`` and the barycentric coordinates of a point
  cloud) searches each group of similar-sized triangles with that group's own
  largest size, and processes the queries in chunks (`#975`_). It searched every
  triangle within the largest triangle's size of each query, so a few large
  triangles made every query gather most of the mesh: snapping 53,215 points to
  a 53,490-vertex face model ran out of 24 GB. It now takes 2 s and 0.4 GB,
  with the same results.
- The closest-point search is faster (`#977`_): ``closest_points_on_triangles``
  builds the point of each query once, from the barycentric weights of its
  region, instead of a candidate for every region (on its own 2 times faster),
  and ``ClosestPointLocator`` (and ``from_trimesh``) take ``workers``, as SciPy
  does: ``1`` (the default) processes the chunks in turn, ``-1`` uses every
  CPU, with the same results. Snapping those 53,215 points to a face fit takes
  2.37 s with one worker and 1.10 s with 4, instead of 2.81 s; more threads
  barely help. Where the nearest point is on an edge or vertex that two
  triangles share, rounding decides which triangle is returned, as before.
- ``impute(vector, mask)`` and ``impute_vectors`` on the linear and PCA models
  fill in the features that are missing from a vector (`#887`_).
- ``PCAModel.init_from_data_matrix`` builds a model from a data matrix and a
  template (`#888`_). Building a ``PCAVectorModel`` from a list or a
  ``LazyList`` no longer copies it twice, loads each sample once, and takes
  ``verbose``. Asking for more ``n_samples`` than there are now raises a
  ``ValueError`` (it used to keep fewer and report the larger number).
- PsychoMorph ``.tem`` templates import as landmarks, under the label ``TEM``
  (`#889`_).
- ``menpo.shape.CatmullRom``, and ``PointUndirectedGraph.resampled()`` (`#905`_):
  a centripetal Catmull-Rom spline through points (open or closed, any number of
  dimensions) and a way to move the points of a contour to equal steps along it.
  The *anchors* you name (jaw ends and chin, say) stay where they are, and
  ``spacing`` gives fractions other than equal steps, for instance the mean
  spacing of the 300-W annotators. ``resampled()`` does it to every chain and
  loop of a graph. ``Spline`` is the interface for other kinds of spline.
- ``PointCloud.as_pointcloud()`` converts any shape to a plain ``PointCloud``,
  keeping the landmarks and the path (`#894`_).
- The vector models have the ``*_vector`` methods of ``PCAModel``
  (``instance_vector``, ``component_vector``, ``project_vector``,
  ``reconstruct_vector``, ``impute_vector``, ``project_out_vector``,
  ``project_whitened_vector``) and ``mean_vector``, and
  ``PCAModel.increment_inplace`` takes a data matrix too (`#925`_).

Fixes:

- ``find_shortest_path`` between two vertices returns the solver's distance
  (`#958`_): a weighted chain with edge costs 2 and 5 returned 2. A path from a
  vertex to itself has length 0 and holds that vertex.
- A GMRF whose incremental update fails is left as it was trained (`#959`_): the
  update cleared the precision and changed covariances before it could fail.
- ``GMRFModel`` given an array and ``n_samples`` trains on that many rows
  (`#960`_): it trained on all of them and recorded ``n_samples``. Asking for
  more than there are raises a ``ValueError``.
- ``TriMesh.from_tri_mask`` keeps exactly the selected triangles (`#961`_): a
  triangle whose vertices all belonged to kept triangles came back too. An
  empty selection gives an empty mesh.
- ``TriMesh.boundary_tri_index()`` of a closed mesh is all ``False``
  (`#962`_): it raised an ``IndexError``.
- A 2D homogeneous warp that OpenCV cannot do goes through SciPy (`#963`_): the
  ``reflect`` and ``wrap`` modes, linear interpolation of ``int32`` pixels, and
  images too large for ``remap``.
- Nearest-neighbour sampling with OpenCV matches SciPy at half-pixel positions
  (`#964`_): the two broke ties differently, which could change a mask.
- The Mahalanobis distances of a sparse GMRF are computed row by row (`#965`_):
  it formed the product of every pair of samples and kept its diagonal (for
  4,000 samples of 8 features, 0.73 MiB instead of 123 MiB). For one sample
  it returns a NumPy scalar, and its annotation says so.
- Building or incrementing a GMRF reads the edges of its graph once
  (`#966`_): it rebuilt the edge array twice per edge.
- ``rescale_pixels`` is annotated with the floating pixels it returns for an
  integer image (`#967`_), and keeps ``MaskedImage`` in its type.
- ``as_matrix`` (so ``PCAModel``) takes a list with an explicit ``length``
  (`#968`_): it called ``next()`` on the list.
- The ``normalize`` features take a scale function that returns a Python
  ``float`` (`#969`_), as its type allows: it failed on the float.
- The homogeneous alignments keep their target in sync with their matrix
  (`#939`_). Composing an ``AlignmentSimilarity`` (or ``AlignmentRotation``,
  ``AlignmentUniformScale``, ``AlignmentTranslation``) in place left its target
  stale, so menpofit's compositional Lucas-Kanade fits with a similarity
  reported their initial shape; ``AlignmentAffine`` replaced the target it was
  given with the aligned source, so its ``alignment_error()`` was always 0; and
  ``AlignmentSimilarity(..., rotation=False)`` aligned with a rotation after
  ``set_target``. It keeps ``rotation`` now, and one pickled by an older menpo
  aligns with rotation, as it did.
- ``AlignmentAffine`` solves the least squares of the centred points (`#943`_):
  the same transform, without the normal equations of the homogeneous points,
  which lost every digit far from the origin (an error of 1.1 at an offset of
  1e5). A source that does not span every dimension raises a ``LinAlgError``
  that says so.
- ``PiecewiseAffine`` keeps the points on the edges of its triangles (`#941`_):
  a point on an edge could fall outside every triangle by a rounding error
  (273 of 6,050 points on the inner edges of a mesh raised
  ``TriangleContainmentError``). A point within 1e-10 of the size of a triangle
  is in it, which makes finding the triangles 2 to 4% slower.
- ``eigenvalue_decomposition`` of a sparse matrix finds every eigenpair
  (`#950`_): it dropped the smallest, which for a sparse GMRF's precision is the
  component of largest variance.
- ``log_gabor`` builds its filters on the frequencies of the FFT (`#951`_): the
  bandpass of a real image had an imaginary part, and the 3D path inverted with
  ``ifft2``.
- The incremental GMRF updates its covariances with the pairwise formula of
  Chan et al. (`#953`_), which does not cancel: data far from the origin gave a
  singular covariance.
- The ``igo`` docs give the channels in the order it returns them (`#954`_):
  :math:`\sin\phi` before :math:`\cos\phi`.
- A model pickled by an older Menpo with fewer active components
  (``n_active_components``, which menpofit's fitters set) loads as the model it
  was, trimmed to them: it loaded with all of its components (`#925`_). Tested
  on models pickled by 0.11 and 0.12.
- The mean of a ``PCAModel`` of shapes shared the memory of the model, so
  changing it changed the model, and a component without the mean could not be
  changed: what a model gives out is the caller's (`#925`_).
- ``PiecewiseAffine`` finds the triangle of each point with a KD-tree instead
  of testing every point against every triangle (`#893`_): the same results,
  and 4,000 triangles over 99,000 points take 0.26 s and 154 MB instead of 90 s
  and 22 GB. The unused ``fastpwa`` C++ source is deleted.
- Exporting a JPEG failed after a PNG had been imported (`#904`_): Pillow
  registers its image formats lazily and menpo read an incomplete list.
- ``print_progress`` no longer uses ``datetime.utcfromtimestamp``, which is
  deprecated and being removed: it warned on every run, wrapped at 24 hours and
  showed a negative time as a date in 1970 (`#900`_).
- ``MenpoMissingDependencyError`` only suggests installing a package that is
  really absent (`#897`_). It used to say ``conda install numpy.nope`` or
  ``conda install None`` for a missing submodule, a missing name or a missing
  system library, hiding the real error, which it now always includes. The
  advice is ``pip install``.
- ``ThinPlateSplines.pseudoinverse()`` is a real inverse (`#907`_). It kept the kernel centred on the old source points, so
  ``pseudoinverse().apply(target)`` missed the source (by 5.7 on random points) and
  ``warp_to_mask`` / ``warp_to_shape`` put the landmarks of a warped image in the wrong place
  (the landmarks of an AAM ``instance()`` landed outside the image for any shape but the mean).
  The warped pixels were never affected. Thanks to @chenyangsu.
- ``check_param`` (the options of ``rasterize_landmarks_2d``) used ``collections.Iterable``, which is
  gone since Python 3.10: any list of options raised ``AttributeError`` (`#909`_). ``render_grid=False``
  left the grid on, because ``plt.grid("off")`` is a truthy string (`#909`_).
- ``LazyList.map`` with a generator of callables raised ``TypeError``, and importing a video with no
  video stream raised ``AttributeError`` instead of a ``ValueError`` that names the file (`#910`_).
- The documentation says that interpolation orders above 1 can leave pixel
  values slightly outside the range of the image, and what ``clip_pixels`` does
  about it (`#898`_).

Development: the imports are sorted and checked by ``ruff`` in CI (`#890`_,
the commit is in ``.git-blame-ignore-revs``) and there is a ``CONTRIBUTING.md``
(`#891`_).
``mypy`` in CI looks inside functions without annotations (`#910`_), and ``menpo._typing``
holds the names annotations share.
Module-level imports go at the top of each file, checked by ``ruff``'s ``E402``
(`#978`_): to break import cycles, ``Transform`` and ``Transformable`` are
defined in ``menpo.transform.base.transform`` and ``Renderer`` in
``menpo.visualize.renderer``. They import from where they did before, and
pickles are unchanged.
The documentation builds without a warning, and CI builds it with ``-W``
(`#979`_): the shared sections of the labellers' docstrings render again on
Python 3.13 and newer, citations link to their references, and ``PointGraph``
and ``VectorizableBackedModel`` have API pages. ``docs/generate_rst.py``, which
no longer ran, is deleted. ``MaskedImage.constrain_mask_to_landmarks``' docstring says what it has
done since `#923`_: pixels outside the hull become ``False`` and those inside keep their mask value
(`#980`_).
The links point at https://menpo.github.io, as menpo.org no longer serves the
Menpo website, and so does the package's ``Homepage`` (`#906`_).

**Type annotations** (`#911`_). Every function of Menpo is annotated and ``mypy`` fails on one that
is not. ``copy()`` and ``from_vector()`` return ``Self`` (a ``PointCloud`` copies to a ``PointCloud``),
``LazyList`` is generic, the feature decorators keep the type of what they are given (an ``Image`` in, an
``Image`` out; an array in, an array out), and ``PointCloud`` takes anything array-like. The methods of ``Image`` that take
``return_transform`` are overloaded (an image, or an image and a transform, `#913`_), and so are the other flags that
change what a function returns (``as_generator`` of the ``import_*`` functions, ``return_mapping`` of the labellers,
``return_template`` of ``as_matrix``, ``group`` of ``import_landmark_file``); ``Transform.apply`` gives back what it is given.
``menpo.io.ImageLandmarkResolver`` and ``VideoLandmarkResolver`` are the types of the ``landmark_resolver`` hook. The options
of the viewers have types in ``menpo.visualize.types`` (`#916`_). 91% of the parameters and 88% of the return types
are typed (`#918`_ takes that to 99.8% and 99.1%; what is left is ``*args`` and ``**kwargs`` that pass through, and
the closures inside decorators). ``scipy-stubs`` is a development dependency, so ``mypy`` sees scipy. Along the way:
``import_builtin_asset`` gives an ``Image`` or the landmark groups according to the file, ``doc_inherit`` keeps the signature
of the method it wraps, the importers are an ``Importer`` protocol, ``point_in_pointcloud`` a ``PointInPointcloud`` one, and
``Image.rescale`` takes one scale or one per axis. ``Landmarkable.n_dims`` is a property in the base class too, ``LandmarkManager.n_dims`` is ``None`` with no
groups, and ``Affine.from_vector`` with a wrong number of parameters raises its ``ValueError`` (`#912`_).

The package ships ``py.typed`` (`#919`_): mypy and other type checkers use its annotations in the code that
uses it.

CI tests on Python 3.11 and 3.15, the oldest and newest supported (`#922`_).

``ty`` checks the package and its tests in CI, next to ``mypy`` (`#920`_), and both type checkers now run in every job of the
test matrix, against that job's Python and its numpy and scipy (their type stubs differ: numpy 2.5 needs Python
3.12, so 3.11 gets numpy 2.4). Fixing what they found:

- annotations that were narrower than the documentation say what is accepted: ``init_blank`` takes a float
  ``fill`` and any sequence of sizes, ``init_2d_grid`` a sequence ``shape`` and a float ``spacing``, ``crop`` and
  ``resize`` sequences, ``Scale`` a list, ``as_unmasked`` a per-channel ``fill``, ``mean_pointcloud`` any
  sequence, ``add_label`` a list of indices, ``Spline.points_at`` anything array-like, and
  ``compose_before_inplace``/``compose_after_inplace`` any ``Transform`` (they check at run time, as before);
- and the other way: the ``return_transform`` methods that only ever return a homogeneous transform
  (``crop*``, ``rescale*``, ``resize``, ``mirror``, ``rotate_ccw_about_centre``, ``zoom``) say ``Homogeneous``,
  so ``pseudoinverse()`` type-checks; ``init_from_pointcloud`` returns a ``Translation``;
  ``init_from_channels_at_back`` and ``rescale_pixels`` return the class they are called on;
  ``extract_patches*`` say an array or a list according to ``as_single_array``; ``as_histogram`` says a list per
  channel for ``keep_channels=True``; ``daisy``'s ``radius`` and ``ring_radii`` are ``int`` (as documented: a
  float never worked), and ``Image.extract_channels`` takes an ``int`` or a ``list`` of them;
- ``doc_inherit`` gives type checkers the method itself, so overrides are checked as usual;
- parameter names now match the method they override: ``TexturedTriMesh.from_vector(vector)`` (was
  ``flattened``), and the ``_from_vector_inplace``/``_compose_*`` hooks of the transforms;
- ``Transform.apply`` no longer turns an ``AttributeError`` raised inside an object's own ``_transform`` into
  an attempt to transform it as an array;
- ``Alignment.alignment_error`` and the Catmull-Rom spline times are Python floats, and an empty graph adjacency is
  built in a way both scipy-stubs versions accept;
- the ljson exporter encodes the JSON itself (the same bytes) instead of a ``JSONEncoder`` that yields bytes;
- two tests that could not fail now test something (``assert ~np.allclose(...)`` and an assert of a tuple).

The type checks in CI install menpo3d from master (`#924`_), so the 3D ``view`` methods are checked against
menpo3d's viewers. The colours of the 3D mesh, point graph and numbering views are typed as one colour, which
is what menpo3d takes (only the landmark view's lines and markers take one per label), and the 3D landmark
``step`` is an ``int``.

``Image`` is generic over the dtype of its pixels (`#921`_): ``Image(np.zeros((8, 8), dtype=np.uint8))`` is an
``Image[np.uint8]``, the methods that keep the dtype keep it, ``normalize_std``/``normalize_norm`` give
``Image[np.floating]``, ``rasterize_landmarks`` an ``Image[np.uint8]``, ``as_masked``/``warp_to_mask`` a
``MaskedImage`` of the same dtype, and ``BooleanImage`` is an ``Image[np.bool_]``. A bare ``Image`` in an
annotation means ``Image[Any]``, so existing annotations keep working. ``BooleanImage.n_true()`` returns a Python
``int``, as annotated, not a numpy integer.

**Masks are Images: BooleanImage is deprecated** (`#923`_). A mask is an ``Image`` of one channel of ``bool``
pixels, and ``Image`` has the mask methods. ``n_true``, ``n_false``, ``all_true``, ``proportion_true``,
``proportion_false``, ``true_indices``, ``false_indices``, ``bounds_true`` and ``bounds_false`` take any image of one
channel, a non-zero pixel being ``True`` (NaN included, as for numpy), so a 0/255 mask read from a file works as it
is; more channels raise a ``ValueError``. ``invert`` takes a mask only: type checkers accept it on an
``Image[np.bool_]``, and at run time it raises a ``TypeError`` on other pixels.
``constrain_to_landmarks`` and ``constrain_to_pointcloud`` work on any image: they set every pixel outside the
pointcloud to zero (``False`` in a mask) and keep the ones inside. Before, they set the whole mask to the hull, also
making ``True`` what was ``False`` inside it: to build the mask of a hull, constrain an all-``True`` mask
(``Image.init_blank(shape, fill=True, dtype=bool).constrain_to_pointcloud(pc)``). So
``MaskedImage.constrain_mask_to_landmarks``/``constrain_mask_to_pointcloud`` keep the holes the mask already had inside
the landmarks; from the usual all-``True`` mask, nothing changes. ``MaskedImage.mask``, the masks of the features, a mask
warped into a mask and a 1-bit image read from a file are all ``Image``\ s, and a ``MaskedImage`` takes any image of
one channel as its mask (an array, as before, too). Old code keeps working, with a ``MenpoDeprecationWarning``:

=============================================================  ======================================================
Before                                                         Now
=============================================================  ======================================================
``BooleanImage(mask_2d)``                                      ``Image(mask_2d)``
``BooleanImage(mask_nd)`` (no channel axis)                    ``mask_from_array(mask_nd)`` (``menpo.image.boolean``)
``BooleanImage.init_blank(shape, fill=True)``                  ``Image.init_blank(shape, fill=True, dtype=bool)``
``BooleanImage.init_from_pointcloud(pc, group=g)``             ``Image.init_from_pointcloud(pc, group=g, fill=True,
                                                               dtype=bool).constrain_to_landmarks(g)``
``mask.mask`` (the values without the channel axis)            ``mask.pixels[0]``
``isinstance(x, BooleanImage)``                                still works: ``True`` for any such mask
=============================================================  ======================================================

A ``BooleanImage`` pickled by an older menpo loads as an ``Image``. What cannot carry over: ``type(x) is BooleanImage``
and ``issubclass`` are ``False`` and subclasses of ``BooleanImage`` get an ``Image``; ``isinstance(x, BooleanImage)`` is
``True`` for every image of one channel of bools that is not a ``MaskedImage``, whatever made it; ``hasattr(x, "mask")``
is ``True`` for those too (the deprecated ``.mask``), so it does not tell a ``MaskedImage`` apart; ``str()`` of a mask
says ``Image``; ``as_masked()`` of a mask works (it raised); normalizing a mask (``normalize_std``, ``normalize_norm``,
``normalize_var``, ``normalize``) raises a ``TypeError`` (a ``BooleanImage`` gave bool pixels back); and a mask pickled
by this menpo loads in an older one as a plain ``Image``, without the mask methods.

Github Pull Requests
....................
- `#920`_ Check with ty in CI, and type check on every tested Python (@patricksnape)
- `#921`_ Make Image generic over its pixel dtype (@patricksnape)
- `#922`_ CI: test on Python 3.15 (@patricksnape)
- `#923`_ Masks are Images: deprecate BooleanImage (@patricksnape)
- `#924`_ Check menpo's types against menpo3d master (@patricksnape)
- `#919`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#886`_ Changelog: add the missing 0.12.1 entry and require an entry for every release (@patricksnape)
- `#887`_ Add impute to the linear and PCA models (@patricksnape)
- `#888`_ Build a PCAModel from a data matrix, and a PCAVectorModel from a LazyList without copying it twice (@patricksnape)
- `#889`_ Import PsychoMorph .tem templates (@patricksnape)
- `#890`_ Sort the imports and check them in CI (ruff isort rules) (@patricksnape)
- `#891`_ Add CONTRIBUTING.md (@patricksnape)
- `#892`_ One standard for the text of str(): describe() (@patricksnape)
- `#893`_ Find the triangle of each point with a KD-tree, not by testing every triangle (@patricksnape)
- `#894`_ Add PointCloud.as_pointcloud() for every shape (@patricksnape)
- `#895`_ Vectorize 2D rotations: the parameter is the counter-clockwise angle (@patricksnape)
- `#896`_ Check the triangle list of a TriMesh when it is made (skip_checks to opt out) (@patricksnape)
- `#897`_ Say what really went wrong when an optional dependency cannot be imported (@patricksnape)
- `#898`_ Document the overshoot of high-order interpolation and clip_pixels (@patricksnape)
- `#899`_ A GIF is a video: import it with import_video, not import_image (@patricksnape)
- `#900`_ Fix print_progress's time estimate (deprecated datetime, 24 hour wrap) and test the text utilities (@patricksnape)
- `#901`_ PCA models: trim_components() shares memory, arrays are never written to (breaking) (@patricksnape)
- `#904`_ Exporting a JPEG failed after importing a PNG (@patricksnape)
- `#905`_ CatmullRom, and PointUndirectedGraph.resampled to space points evenly along their curves (@patricksnape)
- `#906`_ Point the links at menpo.github.io (@patricksnape)
- `#907`_ Re-center ThinPlateSplines kernel on target in pseudoinverse (@chenyangsu)
- `#908`_ Require Python 3.11 or newer (@patricksnape)
- `#909`_ Fix check_param on Python 3.10+ and render_grid=False (@patricksnape)
- `#910`_ mypy: check inside unannotated functions, and fix what it finds (@patricksnape)
- `#911`_ Annotate Menpo: every function has type annotations (@patricksnape)
- `#912`_ Fix three argument slips the type checker found (@patricksnape)
- `#913`_ Narrow the Any annotations outside the viewers (@patricksnape)
- `#915`_ BooleanImage and MaskedImage take the arguments of Image (@patricksnape)
- `#916`_ Type the options of the viewers (@patricksnape)
- `#917`_ Type the views, the predefined graphs and ``FigureId``; ``star_graph`` and the like no longer pass ``n_vertices`` as ``copy``, and the 3D ``Rotation.from_vector`` of a zero quaternion is the identity (@patricksnape)
- `#918`_ Type the rest of Menpo: importers, exporters, viewers, rasterizers, splines, GMRF, builtin assets and decorators; ``CachedPWA`` no longer returns an unset cache, the ffmpeg code checks its pipes, ``Shape._transform_self_inplace`` and ``Renderer.render`` raise ``NotImplementedError``, and ``PCAModel.instance_vector`` takes a list (@patricksnape)
- `#925`_ The linear and PCA models are generic in their instances, and old pickles load as the models they were (@patricksnape)
- `#926`_ The GMRF models are generic in their instances, as the linear and PCA models are (@patricksnape)
- `#927`_ Homogeneous transforms compose to a Homogeneous for type checkers (@patricksnape)
- `#928`_ A feature gives a MaskedImage for a MaskedImage to type checkers (@patricksnape)
- `#929`_ Move the closest point and barycentric methods of meshes from menpo3d (@patricksnape)
- `#930`_ Type the composition hooks, GMRF precision functions and PiecewiseAffine source without casts (@patricksnape)
- `#931`_ An Alignment is a Transform, and pseudoinverse() is of the transform's own class (@patricksnape)
- `#932`_ The view options are keyword-only and consistent across the shapes (@patricksnape)
- `#933`_ Procrustes alignments compute their matrix directly: in closed form in 2D (@patricksnape)
- `#934`_ Image.sample uses OpenCV's remap when OpenCV is installed (@patricksnape)
- `#935`_ The cached piecewise affine warp applies itself as one sparse product (@patricksnape)
- `#938`_ ThinPlateSplines solves its system exactly (@patricksnape)
- `#939`_ Homogeneous alignments keep their target in sync with their matrix (@patricksnape)
- `#940`_ Procrustes alignment uses the least-squares scale (@patricksnape)
- `#941`_ PiecewiseAffine keeps points on the edges of its triangles (@patricksnape)
- `#942`_ A 2D rotation's angle is signed (@patricksnape)
- `#943`_ AlignmentAffine solves the least squares of the centred points (@patricksnape)
- `#944`_ Dense SIFT of a colour image is computed on its greyscale (@patricksnape)
- `#945`_ Generalised Procrustes starts from the first shape (@patricksnape)
- `#946`_ PCA whitening divides by the standard deviation of each component (@patricksnape)
- `#947`_ PCA noise variance is the Tipping and Bishop maximum likelihood estimate (@patricksnape)
- `#948`_ Incremental PCA matches the weighted batch PCA (@patricksnape)
- `#949`_ Orthonormalizing a PCA model against another re-diagonalises it (@patricksnape)
- `#950`_ eigenvalue_decomposition finds every eigenpair of a sparse matrix (@patricksnape)
- `#951`_ log_gabor builds its filters on the frequencies of the FFT (@patricksnape)
- `#952`_ A GMRF of a tree is the maximum likelihood GMRF (@patricksnape)
- `#953`_ The incremental GMRF covariance uses Chan et al.'s pairwise update (@patricksnape)
- `#954`_ IGO docs give the channel order the feature returns (@patricksnape)
- `#955`_ Incrementing a trimmed PCA model rescales the variance it trimmed (@patricksnape)
- `#956`_ A GMRF of fewer samples than features is positive semi-definite (@patricksnape)
- `#958`_ Return the solver's distance for single-pair shortest paths (@patricksnape)
- `#959`_ Preserve a trained GMRF when an incremental update fails (@patricksnape)
- `#960`_ Apply the GMRF sample limit to array inputs (@patricksnape)
- `#961`_ Keep exactly the selected faces when masking a triangle mesh (@patricksnape)
- `#962`_ Return an empty boundary mask for closed triangle meshes (@patricksnape)
- `#963`_ Use SciPy when a 2D warp exceeds OpenCV's capabilities (@patricksnape)
- `#964`_ Match SciPy at half-pixel coordinates in nearest-neighbour sampling (@patricksnape)
- `#965`_ Compute sparse GMRF Mahalanobis scores row by row (@patricksnape)
- `#966`_ Reuse graph edge endpoints in GMRF precision loops (@patricksnape)
- `#967`_ Describe the promoted pixel dtype returned by rescale_pixels (@patricksnape)
- `#968`_ Accept explicit lengths for sequences in as_matrix (@patricksnape)
- `#969`_ Accept scalar normalization factors in image features (@patricksnape)
- `#971`_ gradient differentiates every channel at once (@patricksnape)
- `#972`_ warp_to_mask builds its result without a blank image and a boolean scatter (@patricksnape)
- `#974`_ Generalised Procrustes aligns the sources in their mean orientation (@patricksnape)
- `#976`_ ``init_from_components`` and ``init_from_covariance_matrix`` take a model's weighted ``n_samples`` (a float), and raise a ``ValueError`` below 1; a PCA model's ``n_samples`` is always a float (@patricksnape)
- `#975`_ The closest-point search searches each size of triangle with its own radius (@patricksnape)
- `#977`_ The closest-point search is faster: one point per triangle test, and threads over the chunks (@patricksnape)
- `#978`_ Module-level imports go at the top of the file (ruff E402) (@patricksnape)
- `#979`_ The docs build without a warning, and CI fails on any (@patricksnape)
- `#980`_ constrain_mask_to_landmarks' docstring says what it does (@patricksnape)

.. _#886: https://github.com/menpo/menpo/pull/886
.. _#887: https://github.com/menpo/menpo/pull/887
.. _#888: https://github.com/menpo/menpo/pull/888
.. _#889: https://github.com/menpo/menpo/pull/889
.. _#890: https://github.com/menpo/menpo/pull/890
.. _#891: https://github.com/menpo/menpo/pull/891
.. _#892: https://github.com/menpo/menpo/pull/892
.. _#893: https://github.com/menpo/menpo/pull/893
.. _#894: https://github.com/menpo/menpo/pull/894
.. _#895: https://github.com/menpo/menpo/pull/895
.. _#896: https://github.com/menpo/menpo/pull/896
.. _#897: https://github.com/menpo/menpo/pull/897
.. _#898: https://github.com/menpo/menpo/pull/898
.. _#899: https://github.com/menpo/menpo/pull/899
.. _#900: https://github.com/menpo/menpo/pull/900
.. _#901: https://github.com/menpo/menpo/pull/901
.. _#904: https://github.com/menpo/menpo/pull/904
.. _#905: https://github.com/menpo/menpo/pull/905
.. _#906: https://github.com/menpo/menpo/pull/906
.. _#907: https://github.com/menpo/menpo/pull/907
.. _#908: https://github.com/menpo/menpo/pull/908
.. _#909: https://github.com/menpo/menpo/pull/909
.. _#910: https://github.com/menpo/menpo/pull/910
.. _#911: https://github.com/menpo/menpo/pull/911
.. _#912: https://github.com/menpo/menpo/pull/912
.. _#913: https://github.com/menpo/menpo/pull/913
.. _#915: https://github.com/menpo/menpo/pull/915
.. _#916: https://github.com/menpo/menpo/pull/916
.. _#917: https://github.com/menpo/menpo/pull/917
.. _#918: https://github.com/menpo/menpo/pull/918
.. _#919: https://github.com/menpo/menpo/pull/919
.. _#925: https://github.com/menpo/menpo/pull/925
.. _#926: https://github.com/menpo/menpo/pull/926
.. _#927: https://github.com/menpo/menpo/pull/927
.. _#928: https://github.com/menpo/menpo/pull/928
.. _#929: https://github.com/menpo/menpo/pull/929
.. _#930: https://github.com/menpo/menpo/pull/930
.. _#931: https://github.com/menpo/menpo/pull/931
.. _#932: https://github.com/menpo/menpo/pull/932
.. _#933: https://github.com/menpo/menpo/pull/933
.. _#934: https://github.com/menpo/menpo/pull/934
.. _#935: https://github.com/menpo/menpo/pull/935
.. _#938: https://github.com/menpo/menpo/pull/938
.. _#939: https://github.com/menpo/menpo/pull/939
.. _#940: https://github.com/menpo/menpo/pull/940
.. _#941: https://github.com/menpo/menpo/pull/941
.. _#942: https://github.com/menpo/menpo/pull/942
.. _#943: https://github.com/menpo/menpo/pull/943
.. _#944: https://github.com/menpo/menpo/pull/944
.. _#945: https://github.com/menpo/menpo/pull/945
.. _#946: https://github.com/menpo/menpo/pull/946
.. _#947: https://github.com/menpo/menpo/pull/947
.. _#948: https://github.com/menpo/menpo/pull/948
.. _#949: https://github.com/menpo/menpo/pull/949
.. _#950: https://github.com/menpo/menpo/pull/950
.. _#951: https://github.com/menpo/menpo/pull/951
.. _#952: https://github.com/menpo/menpo/pull/952
.. _#953: https://github.com/menpo/menpo/pull/953
.. _#954: https://github.com/menpo/menpo/pull/954
.. _#955: https://github.com/menpo/menpo/pull/955
.. _#956: https://github.com/menpo/menpo/pull/956
.. _#958: https://github.com/menpo/menpo/pull/958
.. _#959: https://github.com/menpo/menpo/pull/959
.. _#960: https://github.com/menpo/menpo/pull/960
.. _#961: https://github.com/menpo/menpo/pull/961
.. _#962: https://github.com/menpo/menpo/pull/962
.. _#963: https://github.com/menpo/menpo/pull/963
.. _#964: https://github.com/menpo/menpo/pull/964
.. _#965: https://github.com/menpo/menpo/pull/965
.. _#966: https://github.com/menpo/menpo/pull/966
.. _#967: https://github.com/menpo/menpo/pull/967
.. _#968: https://github.com/menpo/menpo/pull/968
.. _#969: https://github.com/menpo/menpo/pull/969
.. _#971: https://github.com/menpo/menpo/pull/971
.. _#972: https://github.com/menpo/menpo/pull/972
.. _#974: https://github.com/menpo/menpo/pull/974
.. _#976: https://github.com/menpo/menpo/pull/976
.. _#975: https://github.com/menpo/menpo/pull/975
.. _#924: https://github.com/menpo/menpo/pull/924
.. _#977: https://github.com/menpo/menpo/pull/977
.. _#978: https://github.com/menpo/menpo/pull/978
.. _#979: https://github.com/menpo/menpo/pull/979
.. _#980: https://github.com/menpo/menpo/pull/980
.. _#920: https://github.com/menpo/menpo/pull/920
.. _#921: https://github.com/menpo/menpo/pull/921
.. _#922: https://github.com/menpo/menpo/pull/922
.. _#923: https://github.com/menpo/menpo/pull/923

0.12.1 (2026/11/19)
-------------------

Fixes for current Matplotlib and NumPy, and the documentation builds again.

- Colour maps given by name failed with Matplotlib 3.9 or newer
  (``matplotlib.cm.get_cmap`` was removed), the subplot grid passed floats to
  ``plt.subplot``, and ``save_figure`` passed arguments Matplotlib no longer
  accepts (``papertype`` and ``frameon``). menpowidgets 0.5 and newer need
  these fixes.
- ``log_gabor`` used ``np.complex``, which NumPy 1.24 removed.
- The Read the Docs build was broken (an old Python 3.7 configuration and an
  extension that does not work with Sphinx 9). The configuration is now
  ``.readthedocs.yaml``, CI builds the docs and fails if autodoc cannot import
  something, and a release is blocked unless Read the Docs has built the commit
  as ``latest`` (and is checked again after publishing).

Github Pull Requests
....................
- `#878`_ Changelog for 0.11.1 and 0.12.0 (@patricksnape)
- `#879`_ Fix the Read the Docs build and build the docs in CI (@patricksnape)
- `#880`_ Rename the Read the Docs config to .readthedocs.yaml (@patricksnape)
- `#881`_ Check the Read the Docs build for every release (@patricksnape)
- `#882`_ RTD release check: wait up to 50 minutes (@patricksnape)
- `#883`_ Release: block publishing when Read the Docs cannot build the commit (@patricksnape)
- `#884`_ Fix Matplotlib >= 3.9 breakages: colour maps, the subplot grid and save_figure (@patricksnape)
- `#885`_ Fix log_gabor on current NumPy (np.complex was removed) (@patricksnape)

.. _#878: https://github.com/menpo/menpo/pull/878
.. _#879: https://github.com/menpo/menpo/pull/879
.. _#880: https://github.com/menpo/menpo/pull/880
.. _#881: https://github.com/menpo/menpo/pull/881
.. _#882: https://github.com/menpo/menpo/pull/882
.. _#883: https://github.com/menpo/menpo/pull/883
.. _#884: https://github.com/menpo/menpo/pull/884
.. _#885: https://github.com/menpo/menpo/pull/885

0.12.0 (2026/11/17)
-------------------

This is the first release built and published through GitHub Actions: pushing a
release tag now builds the sdist and a universal wheel and uploads them to PyPI
with trusted publishing (no stored tokens) and attestations. This replaces the
old CircleCI/condaci upload, which only ever published the sdist. A wheel
is therefore available on PyPI for the first time.

**Python 3.10 or newer is now required.** Menpo is tested with NumPy 2 and
Python 3.14, which needed a few fixes: ``np.issubclass_`` and ``np.in1d`` were
removed from NumPy 2, ``np.cross`` no longer accepts 2D vectors (used by
``TriMesh.tri_areas``) and ``pathlib.Path`` gained a ``copy(target)`` method in
Python 3.14, which broke ``Copyable.copy``.

Packaging has been modernised: ``pyproject.toml`` with ``setuptools-scm``
replaces ``setup.py`` and the vendored miniver (the version now comes from the
git tag), ``ruff`` replaces ``black`` (and the black unit test is gone), and
the in-repo conda recipe and CircleCI configuration have been removed - the
conda-forge feedstock builds from the sdist. Optional dependencies are
extras: ``menpo[imageio]``, ``menpo[opencv]`` and ``menpo[cyvlfeat]``
(``cyvlfeat`` 0.8 ships wheels with VLFeat bundled). CI now runs on Linux,
macOS and Windows.

Github Pull Requests
....................
- `#875`_ Move CI and releases to GitHub Actions with PyPI trusted publishing (@patricksnape)
- `#876`_ Mark pre-release tags as GitHub pre-releases (@patricksnape)
- `#877`_ Add the cyvlfeat extra back (@patricksnape)

.. _#875: https://github.com/menpo/menpo/pull/875
.. _#876: https://github.com/menpo/menpo/pull/876
.. _#877: https://github.com/menpo/menpo/pull/877

0.11.1 (2024/05/06)
-------------------

Fixes many usages of NumPy types that were preventing users from upgrading to
recent NumPy releases, along with a few other fixes needed to get the CI system
working again (including CircleCI on Python 3.10 and the deprecation of
Python 3.6).

Github Pull Requests
....................
- `#853`_ Only skip the black test on CI (@patricksnape)
- `#860`_ Add kwargs to mesh view method (@patricksnape)
- `#861`_ Fix listing of builtin methods (@patricksnape)
- `#862`_ Fix warnings and errors (@patricksnape)
- `#871`_ Fix edge_vectors() when dim!=2 (@patricksnape)
- `#872`_ Update CircleCI to Python 3.10 and deprecate 3.6 (@patricksnape)
- `#874`_ Fix build for v0.11.1 (@patricksnape)

.. _#853: https://github.com/menpo/menpo/pull/853
.. _#860: https://github.com/menpo/menpo/pull/860
.. _#861: https://github.com/menpo/menpo/pull/861
.. _#862: https://github.com/menpo/menpo/pull/862
.. _#871: https://github.com/menpo/menpo/pull/871
.. _#872: https://github.com/menpo/menpo/pull/872
.. _#874: https://github.com/menpo/menpo/pull/874

0.11.0 (2021/01/09)
-------------------

**Very important change!** The license text has been changed to a more generic
BSD 3-Clause. Functionally (and hopefully legally) this changes nothing as the
license a BSD 3-Clause anyway but with non-standard text -> it was based on
the Scipy license. After agreement from all copyright holders (see `#841`_)
we changed the license to make it clearer that the project is licensed in a
standard way.

Other major breaking change is the removal of the menpowidgets code as this
has been functionally broken for probably close to 2 years. Removing this
code simplifies the API and removes a common source of confusion. Examples
still need to be updated across the board.

The project now has a unit test for passing mypy and passes a clean (non-strict)
mypy check.

Python 3.9 builds are now supported by CI.

Github Pull Requests
....................
- `#841`_ Simplify the license to an unmodified BSD 3-Clause (@patricksnape)
- `#842`_ Run black on all code and add unit test (@patricksnape)
- `#847`_ Fix exporting and importing of graphs without labels (@patricksnape)
- `#849`_ Add basic mypy testing (@patricksnape)
- `#850`_ Remove python 2 future imports (@patricksnape)
- `#851`_ Remove menpowidgets and associated methods (@patricksnape)
- `#852`_ Change from Travis to CircleCI (@patricksnape)

.. _#841: https://github.com/menpo/menpo/pull/841
.. _#842: https://github.com/menpo/menpo/pull/842
.. _#847: https://github.com/menpo/menpo/pull/847
.. _#849: https://github.com/menpo/menpo/pull/849
.. _#850: https://github.com/menpo/menpo/pull/850
.. _#851: https://github.com/menpo/menpo/pull/851
.. _#852: https://github.com/menpo/menpo/pull/852

0.10.0 (2020/01/01)
-------------------

Remove the last of the Cython code. This is in an effort to make supporting the
package easier and also installing the package easier. Although we no longer
support Windows in the open source builds - installing the package using
pypi should now be trivial and thus essentially re-enable installation on
Windows.

The breaking changes are possible differences in pixel outputs due to changing
sampling methodologies.

  - **Patch extraction now uses a pure Python fallback.** In particular in the
    case where out of bounds patch extraction happens this now falls back to
    a sampling based strategy. The upside is that it is now possible to extract
    patches at subpixel locations using strategies such as cubic interpolation.
    The downside is that the nominal case of in bounds nearest neighbour
    sampling is now around 2x slower.
  - **Remove Cython based image warping.** Previously we maintained a fork of
    scikit-image's fast interpolation code for Affine transforms. Since warping
    is one of the key capabilities of Menpo, we have added a fast OpenCV based
    fallback for Homogeneous transforms (actually more general transforms than
    previously). If OpenCV is not available then a Scipy fallback is used. The
    OpenCV fast path is actually around 3 times faster for common operations
    such as rescaling an image by 2x. The scipy fallback, however, remains
    around 4 times slower so having OpenCV installed is recommended. Note that
    OpenCV does appear to have minor differences in behaviour to scikit-image
    particularly on the boundaries so this is considered a breaking change.
  - **Remove hog and lbp features.** The HoG and LBP features were difficult
    to maintain and underutilized in the package. According to
    `Antonakos et al <https://ibug.doc.ic.ac.uk/media/uploads/documents/antonakos2015feature.pdf>`_
    Dense-Sift features outperform all other features. For this reason, we have
    removed the old features as a number of bugs were identified when using them
    that could cause Python to segfault.

.. _antonakos2015feature:

Github Pull Requests
....................
- `#818`_ Pure-Python implementations of patch extraction (@jabooth, @patricksnape)
- `#822`_ remove native image features (hog/lbp) (@jabooth)
- `#839`_ Remove Cython image warping (@patricksnape)

.. _#818: https://github.com/menpo/menpo/pull/818
.. _#822: https://github.com/menpo/menpo/pull/822
.. _#839: https://github.com/menpo/menpo/pull/839

0.9.2 (2019/08/19)
------------------

Remove more Cython code, in this case the gradient computation as the per Python
code gives identical results. Fix the `Trimesh.boundary_tri_index()` method
and add a unit test checking it's behaviour. Fix was required for correct
non-rigid ICP computation.

Github Pull Requests
....................

- `#821`_ remove cython gradient implementation (@jabooth)
- `#832`_ Fix boundary_tri_index (@patricksnape)

.. _#821: https://github.com/menpo/menpo/pull/821
.. _#832: https://github.com/menpo/menpo/pull/832

0.9.1 (2019/07/12)
------------------

Remove the Cython version of the normal method and just use the Python version
as the two have similar performance. Also make the Cython interpolation module
optional.

Github Pull Requests
....................

- `#816`_ Make skimage interpolation optional (@jabooth)
- `#820`_ remove cython normals module (@jabooth)

.. _#816: https://github.com/menpo/menpo/pull/816
.. _#820: https://github.com/menpo/menpo/pull/820

0.9.0 (2019/07/10)
------------------

Remove Python 2.x from the build matrix as it is to difficult to continue
support as all major packages are sunsetting Python 2.x support in 2020. At this
time no regressions have been added but Python 2.x compatibility will not be
guaranteed from this release onwards. This release also adds Python 3.7 support
and builds.

Furthermore, the build system has moved to using conda-forge as its package
repository. This is in preparation for adding Menpo to conda-forge. Many
requirements were updated in turn and this the major version bump.

This also adds support for the LJSONv3 format
(https://github.com/menpo/landmarker.io/wiki/LEP-0001:-LJSON-v3)

Github Pull Requests
....................

- `#785`_ Migrate towards LJSONv3. (@grigorisg9gr)
- `#802`_ minor .lms fix in test (@jabooth)
- `#803`_ 3D LabelledPointUndirectedGraph visualization (@nontas)
- `#805`_ Update base.py (@georgesterpu)
- `#807`_ Fall-back to querying numpy for inc dir (@jabooth)
- `#811`_ Pytest and upgrade to Matplotlib 2.x (@patricksnape)
- `#814`_ Bump deps, fix or disable problematic tests (@jabooth)
- `#815`_ Pure-Python mesh normal calculation fallback (@jabooth)
- `#817`_ remove (unused) Cython PWA (@jabooth)
- `#829`_ Move to conda-forge, update dependencies and drop Python 2.7 from build config (@patricksnape)

.. _#785: https://github.com/menpo/menpo/pull/785
.. _#802: https://github.com/menpo/menpo/pull/802
.. _#803: https://github.com/menpo/menpo/pull/803
.. _#805: https://github.com/menpo/menpo/pull/805
.. _#807: https://github.com/menpo/menpo/pull/807
.. _#811: https://github.com/menpo/menpo/pull/811
.. _#814: https://github.com/menpo/menpo/pull/814
.. _#815: https://github.com/menpo/menpo/pull/815
.. _#817: https://github.com/menpo/menpo/pull/817
.. _#829: https://github.com/menpo/menpo/pull/829

0.8.1 (2017/05/06)
------------------

Menpo 0.8.1 includes a few new minor features, and Python 3.6 support.

Github Pull Requests
....................

- `#753`_ .view_widget() on LazyList (@jabooth)
- `#777`_ convenience constructors for 3D rotations (@jabooth)

.. _#753: https://github.com/menpo/menpo/pull/753
.. _#777: https://github.com/menpo/menpo/pull/777

0.8.0 (2017/05/04)
------------------

Menpo 0.8.0 includes a variety of minor bug fixes and a few major features:

A large simplification is made to how Menpo handles landmarks. In the past, Landmarks were a
special type in Menpo, they weren't shapes. That meant we frequently had to access the underlying
shape information (at `.lms`), which was always a litle clunky and confusing, especailly to
newcomers.

In this release, we instead change the dynamic so that any shape can be attached as a landmark
directly. If you only need to store a list of points with no groups or labels, you can now
just use a PointCloud, which is totally natural in Menpo. The traditional features of LandmarkGroup
(handling groups etc) are now available in a speciailization Shape called `LabelledPointUndirectedGraph`.

The migration is simple - just remove `.lms` anywhere from your codebase (a warning will be raised when
you do use `.lms` - this will be deprecated in the future).

A smaller set of additional features in 0.8:

1. Most menpo objects print a sensible string for their __repr__, which is helpful in the notebook.
2. you can now tab complete landmark keys in the notebook.

Github Pull Requests
....................

- `#766`_ upgrades for menpowidgets (ipywidgets 6) (@nontas)
- `#798`_ move back to making macOS builds with travis (@patricksnape)
- `#799`_ move back to making Win builds with appveyor (@patricksnape)
- `#792`_ add throttling to print_progress for fast iterations (@jabooth)
- `#790`_ fix __setstate__ for old landmarks (@jabooth)
- `#787`_ add a default __str__ implementation to avoid inf recursion on __repr__ (@jabooth)
- `#782`_ __repr__ return __str__ for all Copyable objects (@jabooth)
- `#780`_ add support for ipython tab complete landmarks (@jabooth)
- `#675`_ LandmarkGroups are now Shapes (@patricksnape, @jabooth, @nontas)
- `#778`_ Minor documentation clarification in image rasterize utility (@grigorisg9gr)
- `#761`_ Add clip_pixels to Image and automatically clip RGB visualisations (@grigorisg9gr)

.. _#766: https://github.com/menpo/menpo/pull/766
.. _#798: https://github.com/menpo/menpo/pull/798
.. _#799: https://github.com/menpo/menpo/pull/799
.. _#792: https://github.com/menpo/menpo/pull/792
.. _#790: https://github.com/menpo/menpo/pull/790
.. _#787: https://github.com/menpo/menpo/pull/787
.. _#782: https://github.com/menpo/menpo/pull/782
.. _#780: https://github.com/menpo/menpo/pull/780
.. _#675: https://github.com/menpo/menpo/pull/675
.. _#778: https://github.com/menpo/menpo/pull/778
.. _#761: https://github.com/menpo/menpo/pull/761

0.7.7 (2017/01/05)
------------------
Minor bug fixes

Github Pull Requests
....................

- `#767`_ Minor fixes (@patricksnape)
- `#774`_ Fix pip install by properly including source files (@patricksnape)
- `#775`_ Allow Pillow 4.x  (@patricksnape)
- `#776`_ Manifest includes should be recursive (@jabooth)

.. _#767: https://github.com/menpo/menpo/pull/767
.. _#774: https://github.com/menpo/menpo/pull/774
.. _#775: https://github.com/menpo/menpo/pull/775
.. _#776: https://github.com/menpo/menpo/pull/776

0.7.6 (2016/12/10)
------------------
Minor bug fixes and three new pieces of functionality:

  - 3D visualization improvements (@nontas)
  - Bounding cubiod method for 3D shapes (@nontas)
  - New transforms to change dimensionality of shapes (@jabooth)

Github Pull Requests
....................

- `#745`_ Documentation change in image gradient for int pixels dtype. (@grigorisg9gr)
- `#750`_ Copy landmarks and path (@jabooth)
- `#751`_ WithDims transform and with_dims method (@jabooth)
- `#754`_ Restrict the video channels in exports(@grigorisg9gr)
- `#755`_ fix ndarray slicing of lazylist, cleaner __add__ implementation (@jabooth)
- `#756`_ remove duplicate import_pickles def (!) (@jabooth)
- `#757`_ don't print_dynamic size report in as_matrix (@jabooth)
- `#759`_ Bounding cuboid (@nontas)
- `#760`_ Quaternions for 3D Rotations (@nontas)
- `#762`_ 3D Visualization Upgrade (@nontas)
- `#764`_ Fix NUMPY_INC_PATH detection for multiple dirs found (@jabooth)

.. _#745: https://github.com/menpo/menpo/pull/745
.. _#750: https://github.com/menpo/menpo/pull/750
.. _#751: https://github.com/menpo/menpo/pull/751
.. _#754: https://github.com/menpo/menpo/pull/754
.. _#755: https://github.com/menpo/menpo/pull/755
.. _#756: https://github.com/menpo/menpo/pull/756
.. _#757: https://github.com/menpo/menpo/pull/757
.. _#759: https://github.com/menpo/menpo/pull/759
.. _#760: https://github.com/menpo/menpo/pull/760
.. _#762: https://github.com/menpo/menpo/pull/762
.. _#764: https://github.com/menpo/menpo/pull/764

0.7.5 (2016/11/17)
------------------
Minor bug fixes and three new pieces of functionality:

  - Fix bug in video importing when importing long videos (closed pipe) (@patricksnape)
  - Update `MANIFEST.in` to include the `LICENSE.txt` and `AUTHORS.txt`
  - Add new `transform_about_centre` method on images. Allow easily performing operations such as
    rotating an image about it's centre or shearing an image about it's centre.
  - Allow path only exporters (rather than hard requiring a buffer). The exporting
    logic was also updated to support multiple kwargs to be passed through to the
    exporters easily.
  - New transforms to move between image and texture coordinates. (@jabooth).

Github Pull Requests
....................

- `#724`_ add transforms for tcoords -> image coords (@jabooth)
- `#733`_ Remove user guide as it now lives at www.menpo.org (@nontas)
- `#729`_ Fix PCA docs w.r.t `centre` parameter (@jabooth)
- `#736`_ Fix bug importing boolean images with pillow (@grigorisg9gr)
- `#739`_ Fix PointGraph printing to mention dimensionality (@nontas)
- `#737`_ Allow path only exporters. Fix landmarking exporting on Python 3. (@patricksnape)
- `#735`_ Fix `init_from_channels_at_back` to support 2D arrays. (@grigorisg9gr, @patricksnape)
- `#738`_ Add `transform_about_centre` to images (@nontas, @patricksnape)
- `#743`_ Set `nan` values to `None` in video importing (@JeanKossaifi)
- `#744`_ Fix Regression: Allow `None` for `landmark_resolver` (@grigorisg9gr, @patricksnape)

.. _#724: https://github.com/menpo/menpo/pull/724
.. _#733: https://github.com/menpo/menpo/pull/733
.. _#729: https://github.com/menpo/menpo/pull/729
.. _#736: https://github.com/menpo/menpo/pull/736
.. _#739: https://github.com/menpo/menpo/pull/739
.. _#737: https://github.com/menpo/menpo/pull/737
.. _#735: https://github.com/menpo/menpo/pull/735
.. _#738: https://github.com/menpo/menpo/pull/738
.. _#743: https://github.com/menpo/menpo/pull/743
.. _#744: https://github.com/menpo/menpo/pull/744

0.7.4 (2016/08/18)
------------------
Minor fixes and additions including improved compatibility with loading older menpo PCAModel pickles and importing Python 2 pickles in Python 3.

Github Pull Requests
....................

- `#723`_ Add optional 'encoding' argument to import_pickle. (@patricksnape)
- `#728`_ Allow for unpickling of the older PCAModel. (@patricksnape)
- `#726`_ Improve pip install. (@patricksnape)
- `#731`_ Pin setuptools to 23.x. (@jabooth)

.. _#723: https://github.com/menpo/menpo/pull/723
.. _#728: https://github.com/menpo/menpo/pull/728
.. _#726: https://github.com/menpo/menpo/pull/726
.. _#731: https://github.com/menpo/menpo/pull/731

0.7.3 (2016/08/05)
------------------
Minor fixes and additions including allowing more flexibility in FFMPEG exporting options,
supporting more types with normal calculations, and tidying up the conda build recipe.

Github Pull Requests
....................

- `#716`_ allow for forced inexact frame count in FFMpegVideoReader. (@san-bil)
- `#714`_ Utilise the kwargs in exporting video with ffmpeg. (@grigorisg9gr)
- `#720`_ Simplify the conda build. (@patricksnape)
- `#719`_ Support more types for normals. (@patricksnape)

.. _#716: https://github.com/menpo/menpo/pull/716
.. _#714: https://github.com/menpo/menpo/pull/714
.. _#720: https://github.com/menpo/menpo/pull/720
.. _#719: https://github.com/menpo/menpo/pull/719

0.7.2 (2016/06/22)
------------------
Minor fixes including allowing exporting grayscale videos and fixing a minor
bug in ``PointGraph`` masking. The Menpo logo has also been updated.

Github Pull Requests
....................

- `#709`_ Minor change in documentation of pickle, contrain_landmarks in image. (@grigorisg9gr)
- `#713`_ Remove zero edge adjacency check. (@patricksnape)
- `#711`_ Enable greyscale video to be exported. (@grigorisg9gr,@patricksnape)

.. _#709: https://github.com/menpo/menpo/pull/709
.. _#713: https://github.com/menpo/menpo/pull/713
.. _#711: https://github.com/menpo/menpo/pull/711

0.7.1 (2016/06/10)
------------------
We now ship our own FFMPEG video importer based on piping, thus removing the
dependency on imageio. A couple of further minor improvements were also
introduced:

  - Added ``register_*`` methods to the importing packages to make it simpler to
    add custom importers. For example, use
    ``menpo.io.register_image_importer('.extension', your_method)`` to register
    a new importer.
  - Fix rasterization bug for maplotlib on Python 3.x
  - ``normalise`` keyword arguments are now deprecated in favour of
    ``normalize`` to make spelling consistent across project.
  - LazyList is now copyable -> ``LazyList.copy``
  - LazyList ``map`` method now accepts a list of callables as well as a
    single callable.
  - Add ``LazyList.init_from_iterable`` for easily creating lazy lists from
    existing iterables.
  - Fix small visualisation bug for viewing of LandmarkGroup that contain
    PointClouds
  - New ``pixel_with_channels_at_back`` method for images
  - Deprecate ``init_from_rolled_channels`` in favour of new method
    ``init_from_channels_at_back``
  - Deprecate ``as_imageio``

Finally, as of this release we no longer use Appveyor, in favour of our own
Windows Jenkins build boxes.

Github Pull Requests
....................

- `#694`_ Functional IO Package. (@patricksnape)
- `#703`_ Fix the bug with rasterize landmarks with matplotlib backend. (@grigorisg9gr)
- `#700`_ Standardise the normalize spelling in importers. (@grigorisg9gr)
- `#702`_ Now reading videos using subprocess and ffmpeg. Drop ImageIO. (@JeanKossaifi,@patricksnape)
- `#706`_ Autoscale PointCloud if no limits set. (@patricksnape)
- `#707`_ LazyList init methods and are now Copyable. (@patricksnape)
- `#708`_ Remove appveyor in favour of Jenkins. (@patricksnape)

.. _#694: https://github.com/menpo/menpo/pull/694
.. _#703: https://github.com/menpo/menpo/pull/703
.. _#700: https://github.com/menpo/menpo/pull/700
.. _#702: https://github.com/menpo/menpo/pull/702
.. _#706: https://github.com/menpo/menpo/pull/706
.. _#707: https://github.com/menpo/menpo/pull/707
.. _#708: https://github.com/menpo/menpo/pull/708

0.7.0 (2016/05/20)
------------------
New release that contains some minor breaking changes. In general, the biggest
changes are:

  - Use `ImageIO <https://imageio.github.io/>`_ rather than Pillow for basic
    importing of some image types.
    The most important aspect of this change is that we now support importing
    videos! Our GIF support also became much more robust. Note that importing
    videos is still considered to be relatively experimental due to the
    underlying implementation in imageio not being 100% accurate. Therefore,
    we warn our users that importing videos for important experiments is
    not advised.
  - Change multi-asset importing to use a new type - the :map:`LazyList`. Lazy
    lists are a generic concept for a container that holds onto a list of
    callables which are invoked on indexing. This means that image importing,
    for example, returns immediately but can be **randomly indexed**. This is
    in contrast to generators, which have to be sequentially accessed. This
    is particularly important for video support, as the frames can be accessed
    randomly or sliced from the end (rather than having to pay the penalty
    of importing the entirety of a long video just to access the last frame,
    for example). A simple example of using the :map:`LazyList` to import
    images is as follows:

        .. code-block:: python

            import menpo.io as mio
            images = mio.import_images('/path/to/many/images')  # Returns immediately
            image0 = images[0]  # Loading performed at access

            # Example of much simpler preprocessing
            preprocess_func = lambda x: x.as_greyscale()
            greyscale_images = images.map(preprocess_func)  # Returns immediately
            grey_image0 = greyscale_images[0]  # Loading and as_greyscale() performed at access

            # Visualizing randomly is now much simpler too!
            % matplotlib inline
            from menpowidgets import visualize_images
            visualize_images(greyscale_images)  # Can now randomly access list

  - Move one step closer to ensuring that all image operatons are copies rather
    than inplace. This means breaking some methods as there was no 'non' inplace
    method (the break was to change them to return a copy). Likely the most
    common anti-pattern was code such as:

        .. code-block:: python

            import menpo.io as mio
            image = mio.import_builtin_asset.takeo_ppm().as_masked()
            image.constrain_landmarks_to_bounds()

    Which now requires assigning the call to ``constrain_landmarks_to_bounds``
    to a variable, as a copy is returned:

        .. code-block:: python

            import menpo.io as mio
            image = mio.import_builtin_asset.takeo_ppm().as_masked()
            image = image.constrain_landmarks_to_bounds()

Note that this release also officially supports **Python 3.5**!

Breaking Changes
................

  - ImageIO is used for importing. Therefore, the pixel values of some images
    have changed due to the difference in underlying importing code.
  - Multi-asset importers are now of type ``LazyList``.
  - HOG previously returned negative values due to rounding errors on binning.
    This has been rectified, so the output values of HOG are now slightly
    different.
  - ``set_boundary_pixels`` is no longer in place.
  - ``normalize_inplace`` has been deprecated and removed. ``normalize`` is now
    a feature that abstracts out the normalisation logic.
  - ``gaussian_pyramid`` and ``pyramid`` always return copies (before the first
    image was the original image, not copied).
  - ``constrain_to_landmarks``/``constrain_to_pointcloud``/``constrain_mask_to_landmarks``
    are no longer in place.
  - ``set_patches`` is no longer in place.
  - ``has_landmarks_outside_bounds`` is now a method.

New Features
............

  - ``from_tri_mask`` method added to ``TriMesh``
  - ``LazyList`` type that holds a list of callables that are invoked on
    indexing.
  - New rasterize methods. Given an image and a landmark group, return a new
    image with the landmarks rasterized onto the image. Useful for saving
    results to disk.
  - Python 3.5 support!
  - Better support for non ``float64`` image types. For example,
    ``as_greyscale`` can be called on a ``uint8`` image.
  - New method ``rasterize_landmarks`` that allows easy image rasterization.
    By default, MaskedImages are masked with a black background. Use
    ``as_unmasked`` to change the colour/not returned masked image.
  - Add ``bounds`` method to images. This is defined as
    ``((0, 0), (height - 1, width - 1))`` - the set of indices that are
    indexable into the image for sampling.
  - Add ``constrain_to_bounds`` to ``PointCloud``. Snaps the pointcloud exactly
    to the bounds given.
  - ``init_from_pointcloud`` method add to ``Image``. Allows the creation of an
    image that completely bounds a given pointcloud. This is useful for both
    viewing images of pointclouds and for creating 'reference frames' for
    algorithms like Active Appearance Models.
  - ``init_from_depth_image`` method on ``PointCloud`` and subclasses. Allows
    the creation of a mesh from an image that contains pixel values that
    represent depth/height values. Very useful for visualising RGB-D data.
  - ``pickle_paths`` method.
  - Overwriting images now throws ``OverwriteError`` rather than just
    ``ValueError`` (``OverwriteError`` is a subclass of ``ValueError``) so
    this is not a breaking change.

Deprecated
..........

  - The previously deprecated ``inplace`` image methods **were not removed
    in this release**.
  - ``set_h_matrix`` is deprecated for ``Homogeneous`` transforms.
  - ``set_masked_pixels`` is deprecated in favor of from_vector.
  - Deprecate ``constrain_landmarks_to_bounds`` on images.

Github Pull Requests
....................

- `#698`_ Video importing warnings. (@patricksnape)
- `#697`_ Relex version constraints on dependencies. (@jabooth)
- `#695`_ condaci fixes. (@patricksnape)
- `#692`_ new OverwriteError raised specifically for overwrite errors in io.export. (@jabooth)
- `#691`_ Add mio.pickle_paths(glob). (@jabooth)
- `#690`_ Fix init_2d_grid for TriMesh subclasses + add init_from_depth_image. (@patricksnape)
- `#687`_ WIP: BREAKING: Various release fixes. (@patricksnape)
- `#685`_ GMRF mahalanobis computation with sparse precision. (@nontas)
- `#684`_ Video importer docs and negative max_images. (@grigorisg9gr)
- `#683`_ Bugfix: Widget imports. (@nontas)
- `#682`_ Update the view_patches to show only the selected landmarks. (@grigorisg9gr)
- `#680`_ Expose file extension to exporters (Fix PIL exporter bug). (@patricksnape)
- `#678`_ Deprecate set_h_matrix and fix #677. (@patricksnape)
- `#676`_ Implement LazyList __add__. (@patricksnape)
- `#673`_ Fix the widgets in PCA. (@grigorisg9gr)
- `#672`_ Use Conda environment.yml on RTD. (@patricksnape)
- `#670`_ Rasterize 2D Landmarks Method. (@patricksnape)
- `#669`_ BREAKING: Add LazyList - default importing is now Lazy. (@patricksnape)
- `#668`_ Speedup as_greyscale. (@patricksnape)
- `#666`_ Add the protocol option in exporting pickle. (@grigorisg9gr)
- `#665`_ Fix bug with patches of different type than float64. (@patricksnape)
- `#664`_ Python 3.5 builds. (@patricksnape)
- `#661`_ Return labels - which maps to a KeysView as a list. (@patricksnape)
- `#648`_ Turn coverage checking back on. (@patricksnape)
- `#644`_ Remove label kwarg. (@patricksnape)
- `#639`_ add from_tri_mask method to TriMesh instances. (@jabooth)
- `#633`_ BREAKING: Imageio. (@patricksnape)
- `#606`_ Fix negative values in HOG calculation. (@patricksnape)

.. _#698: https://github.com/menpo/menpo/pull/698
.. _#697: https://github.com/menpo/menpo/pull/697
.. _#695: https://github.com/menpo/menpo/pull/695
.. _#692: https://github.com/menpo/menpo/pull/692
.. _#691: https://github.com/menpo/menpo/pull/691
.. _#690: https://github.com/menpo/menpo/pull/690
.. _#687: https://github.com/menpo/menpo/pull/687
.. _#685: https://github.com/menpo/menpo/pull/685
.. _#684: https://github.com/menpo/menpo/pull/684
.. _#683: https://github.com/menpo/menpo/pull/683
.. _#682: https://github.com/menpo/menpo/pull/682
.. _#680: https://github.com/menpo/menpo/pull/680
.. _#678: https://github.com/menpo/menpo/pull/678
.. _#676: https://github.com/menpo/menpo/pull/676
.. _#673: https://github.com/menpo/menpo/pull/673
.. _#672: https://github.com/menpo/menpo/pull/672
.. _#670: https://github.com/menpo/menpo/pull/670
.. _#669: https://github.com/menpo/menpo/pull/669
.. _#668: https://github.com/menpo/menpo/pull/668
.. _#666: https://github.com/menpo/menpo/pull/666
.. _#665: https://github.com/menpo/menpo/pull/665
.. _#664: https://github.com/menpo/menpo/pull/664
.. _#661: https://github.com/menpo/menpo/pull/661
.. _#648: https://github.com/menpo/menpo/pull/648
.. _#644: https://github.com/menpo/menpo/pull/644
.. _#639: https://github.com/menpo/menpo/pull/639
.. _#633: https://github.com/menpo/menpo/pull/633
.. _#606: https://github.com/menpo/menpo/pull/606


0.6.2 (2015/12/13)
------------------
Add axes ticks option to ``view_patches``.

Github Pull Requests
....................

- `#659`_ Add axes ticks options to view_patches (@nontas)

.. _#659: https://github.com/menpo/menpo/pull/659

0.6.1 (2015/12/09)
------------------
Fix a nasty bug pertaining to a Diamond inheritance problem in PCA. Add the
Gaussion Markov Random Field (GRMF) model. Also a couple of other
bugfixes for visualization.

Github Pull Requests
....................

- `#658`_ PCA Diamond problem fix (@patricksnape)
- `#655`_ Bugfix and improvements in visualize package (@nontas)
- `#656`_ print_dynamic bugfix (@nontas)
- `#635`_ Gaussian Markov Random Field (@nontas, @patricksnape)

.. _#658: https://github.com/menpo/menpo/pull/658
.. _#655: https://github.com/menpo/menpo/pull/655
.. _#656: https://github.com/menpo/menpo/pull/656
.. _#635: https://github.com/menpo/menpo/pull/635

0.6.0 (2015/11/26)
------------------
This release is another set of breaking changes for Menpo. All ``in_place``
methods have been deprecated to make the API clearer (always copy). The largest
change is the removal of all widgets into a subpackage called `menpowidgets`_.
To continue using widgets within the Jupyter notebook, you should install
menpowidgets.

Breaking Changes
................

  - Procrustes analysis now checks for mirroring and disables it by default.
    This is a change in behaviour.
  - The ``sample_offsets`` argument of
    :func:`menpo.image.Image.extract_patches` now expects a
    numpy array rather than a :map:`PointCloud`.
  - All widgets are removed and now exist as part of the `menpowidgets`_
    project. The widgets are now only compatible with Jupyter 4.0 and above.
  - Landmark labellers have been totally refactored and renamed. They have
    not been deprecated due to the changes. However, the new changes mean
    that the naming scheme of labels is now much more intuitive. Practically,
    the usage of labelling has only changed in that now it is possible to label
    not only `LandmarkGroup` but also :map:`PointCloud` and numpy arrays
    directly.
  - Landmarks are now warped by default, where previously they were not.
  - All vlfeat features have now become optional and will not appear if
    cyvlfeat is not installed.
  - All ``label`` keyword arguments have been removed. They were not found
    to be useful. For the same effect, you can always create a new landmark
    group that only contains that label and use that as the ``group`` key.

New Features
............

  - New SIFT type features that return vectors rather than dense features.
    (:func:`menpo.feature.vector_128_dsift`,
    :func:`menpo.feature.hellinger_vector_128_dsift`)
  - :func:`menpo.shape.PointCloud.init_2d_grid` static constructor for
    :map:`PointCloud` and subclasses.
  - Add :map:`PCAVectorModel` class that allows performing PCA directly on
    arrays.
  - New static constructors on PCA models for building PCA directly from
    covariance matrices or components
    (:func:`menpo.model.PCAVectorModel.init_from_components` and
    :func:`menpo.model.PCAVectorModel.init_from_covariance_matrix`).
  - New :func:`menpo.image.Image.mirror` method on images.
  - New :func:`menpo.image.Image.set_patches` methods on images.
  - New :func:`menpo.image.Image.rotate_ccw_about_centre` method on images.
  - When performing operations on images, you can now add the
    ``return_transform`` kwarg that will return both the new image **and** the
    transform that created the image. This can be very useful for processing
    landmarks after images have been cropped and rescaled for example.

.. _menpowidgets: https://github.com/menpo/menpowidgets

Github Pull Requests
....................
- `#652`_ Deprecate a number of inplace methods (@jabooth)
- `#653`_ New features (vector dsift) (@patricksnape)
- `#651`_ remove deprecations from 0.5.0 (@jabooth)
- `#650`_ PointCloud init_2d_grid (@patricksnape)
- `#646`_ Add ibug_49 -> ibug_49 labelling (@patricksnape)
- `#645`_ Add new PCAVectorModel class, refactor model package (@patricksnape, @nontas)
- `#644`_ Remove label kwarg (@patricksnape)
- `#643`_ Build fixes (@patricksnape)
- `#638`_ bugfix 2D triangle areas sign was ambiguous (@jabooth)
- `#634`_ Fixing @patricksnape and @nontas foolish errors (@yuxiang-zhou)
- `#542`_ Add mirroring check to procrustes (@nontas, @patricksnape)
- `#632`_ Widgets Migration (@patricksnape, @nontas)
- `#631`_ Optional transform return on Image methods (@nontas)
- `#628`_ Patches Visualization (@nontas)
- `#629`_ Image counter-clockwise rotation (@nontas)
- `#630`_ Mirror image (@nontas)
- `#625`_ Labellers Refactoring (@patricksnape)
- `#623`_ Fix widgets for new Jupyter/IPython 4 release (@patricksnape)
- `#620`_ Define patches offsets as ndarray (@nontas)

.. _#652: https://github.com/menpo/menpo/pull/652
.. _#653: https://github.com/menpo/menpo/pull/653
.. _#651: https://github.com/menpo/menpo/pull/651
.. _#650: https://github.com/menpo/menpo/pull/650
.. _#646: https://github.com/menpo/menpo/pull/646
.. _#645: https://github.com/menpo/menpo/pull/645
.. _#644: https://github.com/menpo/menpo/pull/644
.. _#643: https://github.com/menpo/menpo/pull/643
.. _#638: https://github.com/menpo/menpo/pull/638
.. _#634: https://github.com/menpo/menpo/pull/634
.. _#542: https://github.com/menpo/menpo/pull/542
.. _#632: https://github.com/menpo/menpo/pull/632
.. _#631: https://github.com/menpo/menpo/pull/631
.. _#628: https://github.com/menpo/menpo/pull/628
.. _#629: https://github.com/menpo/menpo/pull/629
.. _#630: https://github.com/menpo/menpo/pull/630
.. _#625: https://github.com/menpo/menpo/pull/625
.. _#623: https://github.com/menpo/menpo/pull/623
.. _#620: https://github.com/menpo/menpo/pull/620


0.5.3 (2015/08/12)
------------------
Tiny point release just fixing a typo in the ``unique_edge_indices`` method.

0.5.2 (2015/08/04)
------------------
Minor bug fixes and impovements including:

  - Menpo is now better at preserving dtypes other than np.float through common
    operations
  - Image has a new convenience constructor ``init_from_rolled_channels()`` to
    handle building images that have the channels at the back of the array.
  - There are also new ``crop_to_pointcloud()`` and
    ``crop_to_pointcloud_proportion()`` methods to round out the Image API,
    and a deprecation of ``rescale_to_reference_shape()`` in favour of
    ``rescale_to_pointcloud()`` to make things more consistent.
  - The ``gradient()`` method is deprecated (use ``menpo.feature.gradient``
    instead)
  - Propagation of the ``.path`` property when using ``as_masked()`` was fixed
  - Fix for exporting 3D LJSON landmark files
  - A new ``shuffle`` kwarg (default ``False``) is present on all multi
    importers.

Github Pull Requests
....................
- `#617`_ add shuffle kwarg to multi import generators (@jabooth)
- `#619`_ Ensure that LJSON landmarks are read in as floats (@jabooth)
- `#618`_ Small image fix (@patricksnape)
- `#613`_ Balance out rescale/crop methods (@patricksnape)
- `#615`_ Allow exporting of 3D landmarks. (@mmcauliffe)
- `#612`_ Type maintain (@patricksnape)
- `#602`_ Extract patches types (@patricksnape)
- `#608`_ Slider for selecting landmark group on widgets (@nontas)
- `#605`_ tmp move to master condaci (@jabooth)

.. _#617: https://github.com/menpo/menpo/pull/617
.. _#619: https://github.com/menpo/menpo/pull/619
.. _#618: https://github.com/menpo/menpo/pull/618
.. _#613: https://github.com/menpo/menpo/pull/613
.. _#615: https://github.com/menpo/menpo/pull/615
.. _#612: https://github.com/menpo/menpo/pull/612
.. _#602: https://github.com/menpo/menpo/pull/602
.. _#608: https://github.com/menpo/menpo/pull/608
.. _#605: https://github.com/menpo/menpo/pull/605

0.5.1 (2015/07/16)
------------------
A small point release that improves the Cython code (particularly
extracting patches) compatibility with different data types. In particular,
more floating point data types are now supported. ``print_progress``
was added and widgets were fixed after the Jupyter 4.0 release. Also,
upgrade cyvlfeat requirement to 0.4.0.

Github Pull Requests
....................
- `#604`_ print_progress enhancements (@jabooth)
- `#603`_ Fixes for new cyvlfeat (@patricksnape)
- `#599`_ Add erode and dilate methods to MaskedImage (@jalabort)
- `#601`_ Add sudo: false to turn on container builds (@patricksnape)
- `#600`_ Human3.6M labels (@nontas)

.. _#604: https://github.com/menpo/menpo/pull/604
.. _#603: https://github.com/menpo/menpo/pull/603
.. _#599: https://github.com/menpo/menpo/pull/599
.. _#601: https://github.com/menpo/menpo/pull/601
.. _#600: https://github.com/menpo/menpo/pull/600

0.5.0 (2015/06/25)
------------------
This release of Menpo makes a number of very important **BREAKING** changes
to the format of Menpo's core data types. Most importantly is `#524`_ which
swaps the position of the channels on an image from the last axis to the first.
This is to maintain row-major ordering and make iterating over the pixels
of a channel efficient. This made a huge improvement in speed in other packages
such as MenpoFit. It also makes common operations such as iterating over
the pixels in an image much simpler:

.. code-block:: python

    for channels in image.pixels:
        print(channels.shape)  # This will be a (height x width) ndarray

Other important changes include:

  - Updating all widgets to work with IPython 3
  - Incremental PCA was added.
  - non-inplace cropping methods
  - Dense SIFT features provided by vlfeat
  - The implementation of graphs was changed to use sparse matrices by default.
    **This may cause breaking changes.**
  - Many other improvements detailed in the pull requests below!

If you have serialized data using Menpo, you will likely find you have trouble
reimporting it. If this is the case, please visit the user group for advice.

Github Pull Requests
....................
- `#598`_  Visualize sum of channels in widgets (@nontas, @patricksnape)
- `#597`_  test new dev tag behavior on condaci (@jabooth)
- `#591`_  Scale around centre (@patricksnape)
- `#596`_  Update to versioneer v0.15 (@jabooth, @patricksnape)
- `#495`_  SIFT features (@nontas, @patricksnape, @jabooth, @jalabort)
- `#595`_  Update mean_pointcloud (@patricksnape, @jalabort)
- `#541`_  Add triangulation labels for ibug_face_(66/51/49) (@jalabort)
- `#590`_  Fix centre and diagonal being properties on Images (@patricksnape)
- `#592`_  Refactor out bounding_box method (@patricksnape)
- `#566`_  TriMesh utilities (@jabooth)
- `#593`_  Minor bugfix on AnimationOptionsWidget (@nontas)
- `#587`_  promote non-inplace crop methods, crop performance improvements (@jabooth, @patricksnape)
- `#586`_  fix as_matrix where the iterator finished early (@jabooth)
- `#574`_  Widgets for IPython3 (@nontas, @patricksnape, @jabooth)
- `#588`_  test condaci 0.2.1, less noisy slack notifications (@jabooth)
- `#568`_  rescale_pixels() for rescaling the range of pixels (@jabooth)
- `#585`_  Hotfix: suffix change led to double path resolution. (@patricksnape)
- `#581`_  Fix the landmark importer in case the landmark file has a '.' in its filename. (@grigorisg9gr)
- `#584`_  new print_progress visualization function (@jabooth)
- `#580`_  export_pickle now ensures pathlib.Path save as PurePath (@jabooth)
- `#582`_  New readers for Middlebury FLO and FRGC ABS files (@patricksnape)
- `#579`_  Fix the image importer in case of upper case letters in the suffix (@grigorisg9gr)
- `#575`_  Allowing expanding user paths in exporting pickle (@patricksnape)
- `#577`_  Change to using run_test.py (@patricksnape)
- `#570`_  Zoom (@jabooth, @patricksnape)
- `#569`_  Add new point_in_pointcloud kwarg to constrain (@patricksnape)
- `#563`_  TPS Updates (@patricksnape)
- `#567`_  Optional cmaps (@jalabort)
- `#559`_  Graphs with isolated vertices (@nontas)
- `#564`_  Bugfix: PCAModel print (@nontas)
- `#565`_  fixed minor typo in introduction.rst (@evanjbowling)
- `#562`_  IPython3 widgets (@patricksnape, @jalabort)
- `#558`_  Channel roll (@patricksnape)
- `#524`_  BREAKING CHANGE: Channels flip (@patricksnape, @jabooth, @jalabort)
- `#512`_  WIP: remove_all_landmarks convienience method, quick lm filter (@jabooth)
- `#554`_  Bugfix:visualize_images (@nontas)
- `#553`_  Transform docs fixes (@nontas)
- `#533`_  LandmarkGroup.init_with_all_label, init_* convenience constructors (@jabooth, @patricksnape)
- `#552`_  Many fixes for Python 3 support (@patricksnape)
- `#532`_  Incremental PCA (@patricksnape, @jabooth, @jalabort)
- `#528`_  New as_matrix and from_matrix methods (@patricksnape)

.. _#598: https://github.com/menpo/menpo/pull/598
.. _#597: https://github.com/menpo/menpo/pull/597
.. _#591: https://github.com/menpo/menpo/pull/591
.. _#596: https://github.com/menpo/menpo/pull/596
.. _#495: https://github.com/menpo/menpo/pull/495
.. _#595: https://github.com/menpo/menpo/pull/595
.. _#541: https://github.com/menpo/menpo/pull/541
.. _#590: https://github.com/menpo/menpo/pull/590
.. _#592: https://github.com/menpo/menpo/pull/592
.. _#566: https://github.com/menpo/menpo/pull/566
.. _#593: https://github.com/menpo/menpo/pull/593
.. _#587: https://github.com/menpo/menpo/pull/587
.. _#586: https://github.com/menpo/menpo/pull/586
.. _#574: https://github.com/menpo/menpo/pull/574
.. _#588: https://github.com/menpo/menpo/pull/588
.. _#568: https://github.com/menpo/menpo/pull/568
.. _#585: https://github.com/menpo/menpo/pull/585
.. _#581: https://github.com/menpo/menpo/pull/581
.. _#584: https://github.com/menpo/menpo/pull/584
.. _#580: https://github.com/menpo/menpo/pull/580
.. _#582: https://github.com/menpo/menpo/pull/582
.. _#579: https://github.com/menpo/menpo/pull/579
.. _#575: https://github.com/menpo/menpo/pull/575
.. _#577: https://github.com/menpo/menpo/pull/577
.. _#570: https://github.com/menpo/menpo/pull/570
.. _#569: https://github.com/menpo/menpo/pull/569
.. _#563: https://github.com/menpo/menpo/pull/563
.. _#567: https://github.com/menpo/menpo/pull/567
.. _#559: https://github.com/menpo/menpo/pull/559
.. _#564: https://github.com/menpo/menpo/pull/564
.. _#565: https://github.com/menpo/menpo/pull/565
.. _#562: https://github.com/menpo/menpo/pull/562
.. _#524: https://github.com/menpo/menpo/pull/524
.. _#512: https://github.com/menpo/menpo/pull/512
.. _#554: https://github.com/menpo/menpo/pull/554
.. _#553: https://github.com/menpo/menpo/pull/553
.. _#533: https://github.com/menpo/menpo/pull/533
.. _#552: https://github.com/menpo/menpo/pull/552
.. _#532: https://github.com/menpo/menpo/pull/532
.. _#528: https://github.com/menpo/menpo/pull/528
.. _#558: https://github.com/menpo/menpo/pull/558


0.4.4 (2015/03/05)
------------------
A hotfix release for properly handling nan values in the landmark formats. Also,
a few other bug fixes crept in:

 - Fix 3D Ljson importing
 - Fix trim_components on PCA
 - Fix setting None key on the landmark manager
 - Making mean_pointcloud faster

Also makes an important change to the build configuration that syncs this
version of Menpo to IPython 2.x.

Github Pull Requests
....................
- `#560`_  Assorted fixes (@patricksnape)
- `#557`_  Ljson nan fix (@patricksnape)

.. _#560: https://github.com/menpo/menpo/pull/560
.. _#557: https://github.com/menpo/menpo/pull/557


0.4.3 (2015/02/19)
------------------
Adds the concept of nan values to the landmarker format for labelling missing
landmarks.

Github Pull Requests
....................
- `#556`_  [0.4.x] Ljson nan/null fixes (@patricksnape)

.. _#556: https://github.com/menpo/menpo/pull/556

0.4.2 (2015/02/19)
------------------
A hotfix release for landmark groups that have no connectivity.

Github Pull Requests
....................
- `#555`_  don't try and build a Graph with no connectivity (@jabooth)

.. _#555: https://github.com/menpo/menpo/pull/555

0.4.1 (2015/02/07)
------------------
A hotfix release to enable compatibility with landmarker.io.

Github Pull Requests
....................
- `#551`_  HOTFIX: remove incorrect tojson() methods (@jabooth)

.. _#551: https://github.com/menpo/menpo/pull/551

0.4.0 (2015/02/04)
------------------
The 0.4.0 release (pending any currently unknown bugs), represents a very
significant overhaul of Menpo from v0.3.0. In particular, Menpo has been
broken into four distinct packages: Menpo, MenpoFit, Menpo3D and MenpoDetect.

Visualization has had major improvements for 2D viewing, in particular
through the use of IPython widgets and explicit options on the viewing methods
for common tasks (like changing the landmark marker color). This final release
is a much smaller set of changes over the alpha releases, so please check the
full changelog for the alphas to see all changes from v0.3.0 to v0.4.0.

**Summary of changes since v0.4.0a2**:

  - Lots of documentation rendering fixes and style fixes including this
    changelog.
  - Move the LJSON format to V2. V1 is now being deprecated over the next
    version.
  - More visualization customization fixes including multiple marker colors
    for landmark groups.

Github Pull Requests
....................
- `#546`_ IO doc fixes (@jabooth)
- `#545`_ Different marker colour per label (@nontas)
- `#543`_ Bug fix for importing an image, case of a dot in image name. (@grigorisg9gr)
- `#544`_ Move docs to Sphinx 1.3b2 (@patricksnape)
- `#536`_ Docs fixes (@patricksnape)
- `#530`_ Visualization and Widgets upgrade (@patricksnape, @nontas)
- `#540`_ LJSON v2 (@jabooth)
- `#537`_ fix BU3DFE connectivity, pretty JSON files (@jabooth)
- `#529`_ BU3D-FE labeller added (@jabooth)
- `#527`_ fixes paths for pickle importing (@jabooth)
- `#525`_ Fix .rst doc files, auto-generation script (@jabooth)

.. _#546: https://github.com/menpo/menpo/pull/546
.. _#545: https://github.com/menpo/menpo/pull/545
.. _#544: https://github.com/menpo/menpo/pull/544
.. _#543: https://github.com/menpo/menpo/pull/543
.. _#540: https://github.com/menpo/menpo/pull/540
.. _#536: https://github.com/menpo/menpo/pull/536
.. _#537: https://github.com/menpo/menpo/pull/537
.. _#530: https://github.com/menpo/menpo/pull/530
.. _#529: https://github.com/menpo/menpo/pull/529
.. _#527: https://github.com/menpo/menpo/pull/527
.. _#525: https://github.com/menpo/menpo/pull/525

v0.4.0a2 (2014/12/03)
---------------------
Alpha 2 moves towards extending the graphing API so that visualization is
more dependable.

**Summary:**

  - Add graph classes, :map:`PointUndirectedGraph`, :map:`PointDirectedGraph`,
    :map:`PointTree`. This makes visualization of landmarks much nicer looking.
  - Better support of pickling menpo objects
  - Add a bounding box method to :map:`PointCloud` for calculating the correctly
    oriented bounding box of point clouds.
  - Allow PCA to operate in place for large data matrices.

Github Pull Requests
....................
- `#522`_ Add bounding box method to pointclouds (@patricksnape)
- `#523`_ HOTFIX: fix export_pickle bug, add path support (@jabooth)
- `#521`_ menpo.io add pickle support, move to pathlib (@jabooth)
- `#520`_ Documentation fixes (@patricksnape, @jabooth)
- `#518`_ PCA memory improvements, inplace dot product (@jabooth)
- `#519`_ replace wrapt with functools.wraps - we can pickle (@jabooth)
- `#517`_ (@jabooth)
- `#514`_ Remove the use of triplot (@patricksnape)
- `#516`_ Fix how images are converted to PIL (@patricksnape)
- `#515`_ Show the path in the image widgets (@patricksnape)
- `#511`_ 2D Rotation convenience constructor, Image.rotate_ccw_about_centre (@jabooth)
- `#510`_ all menpo io glob operations are now always sorted (@jabooth)
- `#508`_ visualize image on MaskedImage reports Mask proportion (@jabooth)
- `#509`_ path is now preserved on image warping (@jabooth)
- `#507`_ fix rounding issue in n_components (@jabooth)
- `#506`_ is_tree update in Graph (@nontas)
- `#505`_ (@nontas)
- `#504`_ explicitly have kwarg in IO for landmark extensions (@jabooth)
- `#503`_ Update the README (@patricksnape)

.. _#523: https://github.com/menpo/menpo/pull/523
.. _#522: https://github.com/menpo/menpo/pull/522
.. _#521: https://github.com/menpo/menpo/pull/521
.. _#520: https://github.com/menpo/menpo/pull/520
.. _#519: https://github.com/menpo/menpo/pull/519
.. _#518: https://github.com/menpo/menpo/pull/518
.. _#517: https://github.com/menpo/menpo/pull/517
.. _#516: https://github.com/menpo/menpo/pull/516
.. _#515: https://github.com/menpo/menpo/pull/515
.. _#514: https://github.com/menpo/menpo/pull/514
.. _#511: https://github.com/menpo/menpo/pull/511
.. _#510: https://github.com/menpo/menpo/pull/510
.. _#509: https://github.com/menpo/menpo/pull/509
.. _#508: https://github.com/menpo/menpo/pull/508
.. _#507: https://github.com/menpo/menpo/pull/507
.. _#506: https://github.com/menpo/menpo/pull/506
.. _#505: https://github.com/menpo/menpo/pull/505
.. _#504: https://github.com/menpo/menpo/pull/504
.. _#503: https://github.com/menpo/menpo/pull/503

v0.4.0a1 (2014/10/31)
---------------------
This first alpha release makes a number of large, breaking changes to Menpo
from v0.3.0. The biggest change is that Menpo3D and MenpoFit were created
and thus all AAM and 3D visualization/rasterization code has been moved out
of the main Menpo repository. This is working towards Menpo being pip
installable.

**Summary:**

  - Fixes memory leak whereby weak references were being kept between
    landmarks and their host objects. The Landmark manager now no longer
    keeps references to its host object. This also helps with serialization.
  - Use pathlib instead of strings for paths in the ``io`` module.
  - Importing of builtin assets from a simple function
  - Improve support for image importing (including ability to import without
    normalising)
  - Add fast methods for image warping, ``warp_to_mask`` and ``warp_to_shape``
    instead of ``warp_to``
  - Allow masking of triangle meshes
  - Add IPython visualization widgets for our core types
  - All expensive properties (properties that would be worth caching in
    a variable and are not merely a lookup) are changed to methods.

Github Pull Requests
....................
- `#502`_ Fixes pseudoinverse for Alignment Transforms (@jalabort, @patricksnape)
- `#501`_ Remove menpofit widgets (@nontas)
- `#500`_ Shapes widget (@nontas)
- `#499`_ spin out AAM, CLM, SDM, ATM and related code to menpofit (@jabooth)
- `#498`_ Minimum spanning tree bug fix (@nontas)
- `#492`_ Some fixes for PIL image importing (@patricksnape)
- `#494`_ Widgets bug fix and Active Template Model widget (@nontas)
- `#491`_ Widgets fixes (@nontas)
- `#489`_ remove _view, fix up color_list -> colour_list (@jabooth)
- `#486`_ Image visualisation improvements (@patricksnape)
- `#488`_ Move expensive image properties to methods (@jabooth)
- `#487`_ Change expensive PCA properties to methods (@jabooth)
- `#485`_ MeanInstanceLinearModel.mean is now a method (@jabooth)
- `#452`_ Advanced widgets (@patricksnape, @nontas)
- `#481`_ Remove 3D (@patricksnape)
- `#480`_ Graphs functionality (@nontas)
- `#479`_ Extract patches on image (@patricksnape)
- `#469`_ Active Template Models (@nontas)
- `#478`_ Fix residuals for AAMs (@patricksnape, @jabooth)
- `#474`_ remove HDF5able making room for h5it (@jabooth)
- `#475`_ Normalize norm and std of Image object (@nontas)
- `#472`_ Daisy features (@nontas)
- `#473`_ Fix from_mask for Trimesh subclasses (@patricksnape)
- `#470`_ expensive properties should really be methods (@jabooth)
- `#467`_ get a progress bar on top level feature computation (@jabooth)
- `#466`_ Spin out rasterization and related methods to menpo3d (@jabooth)
- `#465`_ 'me_norm' error type in tests (@nontas)
- `#463`_ goodbye ioinfo, hello path (@jabooth)
- `#464`_ make mayavi an optional dependency (@jabooth)
- `#447`_ Displacements in fitting result (@nontas)
- `#451`_ AppVeyor Windows continuous builds from condaci (@jabooth)
- `#445`_ Serialize fit results (@patricksnape)
- `#444`_ remove pyramid_on_features from Menpo (@jabooth)
- `#443`_ create_pyramid now applies features even if pyramid_on_features=False, SDM uses it too (@jabooth)
- `#369`_ warp_to_mask, warp_to_shape, fast resizing of images (@nontas, @patricksnape, @jabooth)
- `#442`_ add rescale_to_diagonal, diagonal property to Image (@jabooth)
- `#441`_ adds constrain_to_landmarks on BooleanImage (@jabooth)
- `#440`_ pathlib.Path can no be used in menpo.io (@jabooth)
- `#439`_ Labelling fixes (@jabooth, @patricksnape)
- `#438`_ extract_channels (@jabooth)
- `#437`_ GLRasterizer becomes HDF5able (@jabooth)
- `#435`_ import_builtin_asset.ASSET_NAME (@jabooth)
- `#434`_ check_regression_features unified with check_features, classmethods removed from SDM (@jabooth)
- `#433`_ tidy classifiers (@jabooth)
- `#432`_ aam.fitter, clm.fitter, sdm.trainer packages (@jabooth)
- `#431`_ More fitmultilevel tidying (@jabooth)
- `#430`_ Remove classmethods from DeformableModelBuilder (@jabooth)
- `#412`_ First visualization widgets (@jalabort, @nontas)
- `#429`_ Masked image fixes (@patricksnape)
- `#426`_ rename 'feature_type' to 'features throughout Menpo (@jabooth)
- `#427`_ Adds HDF5able serialization support to Menpo (@jabooth)
- `#425`_ Faster cached piecewise affine, Cython varient demoted (@jabooth)
- `#424`_ (@nontas)
- `#378`_ Fitting result fixes (@jabooth, @nontas, @jalabort)
- `#423`_ name now displays on constrained features (@jabooth)
- `#421`_ Travis CI now makes builds, Linux/OS X Python 2.7/3.4 (@jabooth, @patricksnape)
- `#400`_ Features as functions (@nontas, @patricksnape, @jabooth)
- `#420`_ move IOInfo to use pathlib (@jabooth)
- `#405`_ import menpo is now twice as fast (@jabooth)
- `#416`_ waffle.io Badge (@waffle-iron)
- `#415`_ export_mesh with .OBJ exporter (@jabooth, @patricksnape)
- `#410`_ Fix the render_labels logic (@patricksnape)
- `#407`_ Exporters (@patricksnape)
- `#406`_ Fix greyscale PIL images (@patricksnape)
- `#404`_ LandmarkGroup tojson method and PointGraph (@patricksnape)
- `#403`_ Fixes a couple of viewing problems in fitting results (@patricksnape)
- `#402`_ Landmarks fixes (@jabooth, @patricksnape)
- `#401`_ Dogfood landmark_resolver in menpo.io (@jabooth)
- `#399`_ bunch of Python 3 compatibility fixes (@jabooth)
- `#398`_ throughout Menpo. (@jabooth)
- `#397`_ Performance improvements for Similarity family (@jabooth)
- `#396`_ More efficient initialisations of Menpo types (@jabooth)
- `#395`_ remove cyclic target reference from landmarks (@jabooth)
- `#393`_ Groundwork for dense correspondence pipeline (@jabooth)
- `#394`_ weakref to break cyclic references (@jabooth)
- `#389`_ assorted fixes (@jabooth)
- `#390`_ (@jabooth)
- `#387`_ Adds landmark label for tongues (@nontas)
- `#386`_ Adds labels for the ibug eye annotation scheme (@jalabort)
- `#382`_ BUG fixed: block element not reset if norm=0 (@dubzzz)
- `#381`_ Recursive globbing (@jabooth)
- `#384`_ Adds support for odd patch shapes in function extract_local_patches_fast (@jalabort)
- `#379`_ imported textures have ioinfo, docs improvements (@jabooth)

.. _#501: https://github.com/menpo/menpo/pull/501
.. _#500: https://github.com/menpo/menpo/pull/500
.. _#499: https://github.com/menpo/menpo/pull/499
.. _#498: https://github.com/menpo/menpo/pull/498
.. _#492: https://github.com/menpo/menpo/pull/492
.. _#494: https://github.com/menpo/menpo/pull/494
.. _#491: https://github.com/menpo/menpo/pull/491
.. _#489: https://github.com/menpo/menpo/pull/489
.. _#486: https://github.com/menpo/menpo/pull/486
.. _#488: https://github.com/menpo/menpo/pull/488
.. _#487: https://github.com/menpo/menpo/pull/487
.. _#485: https://github.com/menpo/menpo/pull/485
.. _#452: https://github.com/menpo/menpo/pull/452
.. _#481: https://github.com/menpo/menpo/pull/481
.. _#480: https://github.com/menpo/menpo/pull/480
.. _#479: https://github.com/menpo/menpo/pull/479
.. _#469: https://github.com/menpo/menpo/pull/469
.. _#478: https://github.com/menpo/menpo/pull/478
.. _#474: https://github.com/menpo/menpo/pull/474
.. _#475: https://github.com/menpo/menpo/pull/475
.. _#472: https://github.com/menpo/menpo/pull/472
.. _#473: https://github.com/menpo/menpo/pull/473
.. _#470: https://github.com/menpo/menpo/pull/470
.. _#467: https://github.com/menpo/menpo/pull/467
.. _#466: https://github.com/menpo/menpo/pull/466
.. _#465: https://github.com/menpo/menpo/pull/465
.. _#463: https://github.com/menpo/menpo/pull/463
.. _#464: https://github.com/menpo/menpo/pull/464
.. _#447: https://github.com/menpo/menpo/pull/447
.. _#451: https://github.com/menpo/menpo/pull/451
.. _#445: https://github.com/menpo/menpo/pull/445
.. _#444: https://github.com/menpo/menpo/pull/444
.. _#443: https://github.com/menpo/menpo/pull/443
.. _#369: https://github.com/menpo/menpo/pull/369
.. _#442: https://github.com/menpo/menpo/pull/442
.. _#441: https://github.com/menpo/menpo/pull/441
.. _#440: https://github.com/menpo/menpo/pull/440
.. _#439: https://github.com/menpo/menpo/pull/439
.. _#438: https://github.com/menpo/menpo/pull/438
.. _#437: https://github.com/menpo/menpo/pull/437
.. _#435: https://github.com/menpo/menpo/pull/435
.. _#434: https://github.com/menpo/menpo/pull/434
.. _#433: https://github.com/menpo/menpo/pull/433
.. _#432: https://github.com/menpo/menpo/pull/432
.. _#431: https://github.com/menpo/menpo/pull/431
.. _#430: https://github.com/menpo/menpo/pull/430
.. _#412: https://github.com/menpo/menpo/pull/412
.. _#429: https://github.com/menpo/menpo/pull/429
.. _#426: https://github.com/menpo/menpo/pull/426
.. _#427: https://github.com/menpo/menpo/pull/427
.. _#425: https://github.com/menpo/menpo/pull/425
.. _#424: https://github.com/menpo/menpo/pull/424
.. _#378: https://github.com/menpo/menpo/pull/378
.. _#423: https://github.com/menpo/menpo/pull/423
.. _#421: https://github.com/menpo/menpo/pull/421
.. _#400: https://github.com/menpo/menpo/pull/400
.. _#420: https://github.com/menpo/menpo/pull/420
.. _#405: https://github.com/menpo/menpo/pull/405
.. _#416: https://github.com/menpo/menpo/pull/416
.. _#415: https://github.com/menpo/menpo/pull/415
.. _#410: https://github.com/menpo/menpo/pull/410
.. _#407: https://github.com/menpo/menpo/pull/407
.. _#406: https://github.com/menpo/menpo/pull/406
.. _#404: https://github.com/menpo/menpo/pull/404
.. _#403: https://github.com/menpo/menpo/pull/403
.. _#402: https://github.com/menpo/menpo/pull/402
.. _#401: https://github.com/menpo/menpo/pull/401
.. _#399: https://github.com/menpo/menpo/pull/399
.. _#398: https://github.com/menpo/menpo/pull/398
.. _#397: https://github.com/menpo/menpo/pull/397
.. _#396: https://github.com/menpo/menpo/pull/396
.. _#395: https://github.com/menpo/menpo/pull/395
.. _#393: https://github.com/menpo/menpo/pull/393
.. _#394: https://github.com/menpo/menpo/pull/394
.. _#389: https://github.com/menpo/menpo/pull/389
.. _#390: https://github.com/menpo/menpo/pull/390
.. _#387: https://github.com/menpo/menpo/pull/387
.. _#386: https://github.com/menpo/menpo/pull/386
.. _#382: https://github.com/menpo/menpo/pull/382
.. _#381: https://github.com/menpo/menpo/pull/381
.. _#384: https://github.com/menpo/menpo/pull/384
.. _#502: https://github.com/menpo/menpo/pull/502
.. _#379: https://github.com/menpo/menpo/pull/379

v0.3.0 (2014/05/27)
-------------------
First public release of Menpo, this release coincided with submission
to the ACM Multimedia Open Source Software Competition 2014. This provides
the basic scaffolding for Menpo, but it is not advised to use this version
over the improvements in 0.4.0.

Github Pull Requests
....................
- `#377`_ Simple fixes (@patricksnape)
- `#375`_ improvements to importing multiple assets (@jabooth)
- `#374`_ Menpo's User guide (@jabooth)

.. _#377: https://github.com/menpo/menpo/pull/377
.. _#375: https://github.com/menpo/menpo/pull/375
.. _#374: https://github.com/menpo/menpo/pull/374
