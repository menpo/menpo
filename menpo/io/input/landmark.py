from __future__ import annotations

import itertools
import json
import warnings
from collections import OrderedDict, namedtuple
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix

from menpo.shape import LabelledPointUndirectedGraph, PointCloud, PointUndirectedGraph
from menpo.transform import Scale

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from menpo.image import Image

ASFPath = namedtuple(
    "ASFPath",
    [
        "path_num",
        "path_type",
        "xpos",
        "ypos",
        "point_num",
        "connects_from",
        "connects_to",
    ],
)


def asf_importer(
    filepath: Path, asset: Image | None = None, **kwargs: Any
) -> dict[str, Any]:
    r"""
    Importer for the ASF file format.

    For images, the `x` and `y` axes are flipped such that the first axis is
    `y` (height in the image domain).

    Currently only open and closed path types are supported.

    Landmark labels:

    +---------+
    | label   |
    +=========+
    | all     |
    +---------+

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    asset : `object`, optional
        An optional asset that may help with loading. This is unused for this
        implementation.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : `dict` {`str`: :map:`PointCloud`}
        Dictionary mapping landmark groups to menpo shapes

    References
    ----------
    .. [1] http://www2.imm.dtu.dk/~aam/datasets/datasets.html
    """
    with filepath.open("r") as f:
        text = f.read()

    # Remove comments and blank lines
    landmarks = [l for l in text.splitlines() if (l.rstrip() and not "#" in l)]

    # Pop the front of the list for the number of landmarks
    count = int(landmarks.pop(0))
    # Pop the last element of the list for the image_name
    image_name = landmarks.pop()

    xs = np.empty([count, 1])
    ys = np.empty([count, 1])
    connectivity = []

    # Only unpack the first 7 (the last 3 are always 0)
    split_landmarks = [ASFPath(*landmarks[i].split()[:7]) for i in range(count)]
    paths = [list(g) for k, g in itertools.groupby(split_landmarks, lambda x: x[0])]
    vert_index = 0
    for path in paths:
        if path:
            path_type = path[0].path_type
        for vertex in path:
            # Relative coordinates, will be scaled by the image size
            xs[vert_index, ...] = float(vertex.xpos)
            ys[vert_index, ...] = float(vertex.ypos)
            vert_index += 1
            # If True, isolated point
            if not (
                vertex.connects_from == vertex.connects_to
                and vertex.connects_to == vertex.point_num
            ):
                # Connectivity is defined by connects_from and connects_to
                # as well as the path_type:
                #   Bit 1: Outer edge point/Inside point
                #   Bit 2: Original annotated point/Artificial point
                #   Bit 3: Closed path point/Open path point
                #   Bit 4: Non-hole/Hole point
                # For now we only parse cases 0 and 4 (closed or open)
                connectivity.append((int(vertex.point_num), int(vertex.connects_to)))
        if path and path_type == "0":
            connectivity.append((int(path[-1].point_num), int(path[0].point_num)))

    connectivity_array = np.vstack(connectivity)
    points = np.hstack([ys, xs])
    if asset is not None:
        # we've been given an asset. As ASF files are normalized,
        # fix that here
        points = Scale(np.array(asset.shape)).apply(points)

    labels_to_masks = OrderedDict([("all", np.ones(points.shape[0], dtype=bool))])
    return {
        "ASF": LabelledPointUndirectedGraph.init_from_edges(
            points, connectivity_array, labels_to_masks
        )
    }


def pts_importer(
    filepath: Path, image_origin: bool = True, **kwargs: Any
) -> dict[str, Any]:
    r"""
    Importer for the PTS file format. Assumes version 1 of the format.

    Implementations of this class should override the :meth:`_build_points`
    which determines the ordering of axes. For example, for images, the
    `x` and `y` axes are flipped such that the first axis is `y` (height
    in the image domain).

    Note that PTS has a very loose format definition. Here we make the
    assumption (as is common) that PTS landmarks are 1-based. That is,
    landmarks on a 480x480 image are in the range [1-480]. As Menpo is
    consistently 0-based, we *subtract 1* off each landmark value
    automatically.

    If you want to use PTS landmarks that are 0-based, you will have to
    manually add one back on to landmarks post importing.

    Landmark set label: PTS

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    image_origin : `bool`, optional
        If ``True``, assume that the landmarks exist within an image and thus
        the origin is the image origin.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : `dict` {`str`: :map:`PointCloud`}
        Dictionary mapping landmark groups to menpo shapes
    """
    with filepath.open("r") as f:
        lines = [l.strip() for l in f.readlines()]

    line = lines[0]
    while not line.startswith("{"):
        line = lines.pop(0)

    x_strings: list[str] = []
    y_strings: list[str] = []
    for line in lines:
        if not line.strip().startswith("}"):
            xpos, ypos = line.split()[:2]
            x_strings.append(xpos)
            y_strings.append(ypos)

    xs = np.array(x_strings, dtype=float).reshape((-1, 1))
    ys = np.array(y_strings, dtype=float).reshape((-1, 1))

    # PTS landmarks are 1-based, need to convert to 0-based (subtract 1)
    if image_origin:
        points = np.hstack([ys - 1, xs - 1])
    else:
        points = np.hstack([xs - 1, ys - 1])

    return {"PTS": PointCloud(points, copy=False)}


def lm2_importer(filepath: Path, **kwargs: Any) -> dict[str, Any]:
    r"""
    Importer for the LM2 file format from the bosphorus dataset. This is a 2D
    landmark type and so it is assumed it only applies to images.

    Landmark set label: LM2

    Landmark labels:

    +------------------------+
    | label                  |
    +========================+
    | outer_left_eyebrow     |
    | middle_left_eyebrow    |
    | inner_left_eyebrow     |
    | inner_right_eyebrow    |
    | middle_right_eyebrow   |
    | outer_right_eyebrow    |
    | outer_left_eye_corner  |
    | inner_left_eye_corner  |
    | inner_right_eye_corner |
    | outer_right_eye_corner |
    | nose_saddle_left       |
    | nose_saddle_right      |
    | left_nose_peak         |
    | nose_tip               |
    | right_nose_peak        |
    | left_mouth_corner      |
    | upper_lip_outer_middle |
    | right_mouth_corner     |
    | upper_lip_inner_middle |
    | lower_lip_inner_middle |
    | lower_lip_outer_middle |
    | chin_middle            |
    +------------------------+

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : `dict` {`str`: :map:`PointCloud`}
        Dictionary mapping landmark groups to menpo shapes
    """
    with filepath.open("r") as f:
        landmarks = f.read()

    # Remove comments and blank lines
    landmark_text = [l for l in landmarks.splitlines() if (l.rstrip() and "#" not in l)]

    # First line says how many landmarks there are: 22 Landmarks
    # So pop it off the front
    num_points = int(landmark_text.pop(0).split()[0])
    labels = []

    # The next set of lines defines the labels
    labels_str = landmark_text.pop(0)
    if not labels_str == "Labels:":
        raise ValueError(
            "LM2 landmarks are incorrectly formatted. "
            "Expected a list of labels beginning with "
            "'Labels:' but found '{0}'".format(labels_str)
        )
    for i in range(num_points):
        # Lowercase, remove spaces and replace with underscores
        l = landmark_text.pop(0)
        l = "_".join(l.lower().split())
        labels.append(l)

    # The next set of lines defines the coordinates
    coords_str = landmark_text.pop(0)
    if not coords_str == "2D Image coordinates:":
        raise ValueError(
            "LM2 landmarks are incorrectly formatted. "
            "Expected a list of coordinates beginning with "
            "'2D Image coordinates:' "
            "but found '{0}'".format(coords_str)
        )
    x_values: list[float] = []
    y_values: list[float] = []
    for i in range(num_points):
        p = landmark_text.pop(0).split()
        x_values.append(float(p[0]))
        y_values.append(float(p[1]))

    xs = np.array(x_values, dtype=float).reshape((-1, 1))
    ys = np.array(y_values, dtype=float).reshape((-1, 1))

    # Flip the x and y
    points = np.hstack([ys, xs])
    # Create the mask whereby there is one landmark per label
    # (identity matrix)
    identity = np.eye(num_points).astype(bool)
    masks = [np.squeeze(m) for m in np.vsplit(identity, num_points)]
    labels_to_masks = OrderedDict(zip(labels, masks))

    empty_adj_matrix = csr_matrix((num_points, num_points))
    return {
        "LM2": LabelledPointUndirectedGraph(points, empty_adj_matrix, labels_to_masks)
    }


def _ljson_parse_null_values(points_list: Sequence[Any]) -> NDArray[Any]:
    filtered_points = [
        np.nan if x is None else x for x in itertools.chain(*points_list)
    ]
    return np.array(filtered_points, dtype=float).reshape([-1, len(points_list[0])])


def _parse_ljson_v1(lms_dict: dict[str, Any]) -> dict[str, Any]:
    all_points = []
    labels = []  # label per group
    labels_slices = []  # slices into the full pointcloud per label
    offset = 0
    connectivity = []
    for group in lms_dict["groups"]:
        lms = group["landmarks"]
        labels.append(group["label"])
        labels_slices.append(slice(offset, len(lms) + offset))
        # Create the connectivity if it exists
        conn = group.get("connectivity", [])
        if conn:
            # Offset relative connectivity according to the current index
            conn = offset + np.asarray(conn)
            connectivity += conn.tolist()
        for p in lms:
            all_points.append(p["point"])
        offset += len(lms)

    # Don't create a PointUndirectedGraph with no connectivity
    points = _ljson_parse_null_values(all_points)
    n_points = points.shape[0]

    labels_to_masks = OrderedDict()
    # go through each label and build the appropriate boolean array
    for label, l_slice in zip(labels, labels_slices):
        mask = np.zeros(n_points, dtype=bool)
        mask[l_slice] = True
        labels_to_masks[label] = mask

    lmarks = LabelledPointUndirectedGraph.init_from_edges(
        points, connectivity, labels_to_masks
    )
    return {"LJSON": lmarks}


def _parse_ljson_v2(lms_dict: dict[str, Any]) -> dict[str, Any]:
    points = _ljson_parse_null_values(lms_dict["landmarks"]["points"])
    connectivity = lms_dict["landmarks"].get("connectivity")

    if connectivity is None and len(lms_dict["labels"]) == 0:
        lmarks = PointCloud(points)
    else:
        labels_to_mask = OrderedDict()  # masks into the pointcloud per label
        n_points = points.shape[0]
        for label in lms_dict["labels"]:
            mask = np.zeros(n_points, dtype=bool)
            mask[label["mask"]] = True
            labels_to_mask[label["label"]] = mask
        # Note that we can pass connectivity as None here and the edges will be
        # empty.
        lmarks = LabelledPointUndirectedGraph.init_from_edges(
            points, connectivity, labels_to_mask
        )

    return {"LJSON": lmarks}


def _parse_ljson_v3(lms_dict: dict[str, Any]) -> dict[str, Any]:
    all_lms: dict[str, Any] = {}
    for key, lms_dict_group in lms_dict["groups"].items():
        points = _ljson_parse_null_values(lms_dict_group["landmarks"]["points"])
        connectivity = lms_dict_group["landmarks"].get("connectivity")
        labels_to_mask = OrderedDict()
        # TODO: create the metadata label!

        if len(lms_dict_group["labels"]) != 0:
            # masks into the pointcloud per label
            n_points = points.shape[0]
            for label in lms_dict_group["labels"]:
                mask = np.zeros(n_points, dtype=bool)
                mask[label["mask"]] = True
                labels_to_mask[label["label"]] = mask

        # Note that we can pass connectivity as None here and the edges will be empty.
        if labels_to_mask:
            all_lms[key] = LabelledPointUndirectedGraph.init_from_edges(
                points, connectivity, labels_to_mask
            )
        else:
            all_lms[key] = PointUndirectedGraph.init_from_edges(points, connectivity)

    return all_lms


_ljson_parser_for_version = {1: _parse_ljson_v1, 2: _parse_ljson_v2, 3: _parse_ljson_v3}


def ljson_importer(filepath: Path, **kwargs: Any) -> dict[str, Any]:
    r"""
    Importer for the Menpo JSON format. This is an n-dimensional
    landmark type for both images and meshes that encodes semantic labels in
    the format.

    Landmark set label (v1, v2): JSON
    Landmark set label (v3): As defined in the file

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : `dict` {`str`: :map:`PointCloud`}
        Dictionary mapping landmark groups to menpo shapes
    """
    with filepath.open("r") as f:
        lms_dict = json.load(f, object_pairs_hook=OrderedDict)
    version = lms_dict.get("version")
    parser = _ljson_parser_for_version.get(version)

    if parser is None:
        raise ValueError(
            "{} has unknown version {} - must be 1, or 2 or 3.".format(
                filepath, version
            )
        )
    if version != 3:
        from menpo.base import MenpoDeprecationWarning

        warnings.warn(
            "LJSON v{} is deprecated. export_landmark_file() will "
            "only save out LJSON v3 files. Please convert all LJSON "
            "files to v3 by importing into Menpo and re-exporting to "
            "overwrite the files.".format(version),
            MenpoDeprecationWarning,
        )

    return parser(lms_dict)


def tem_importer(filepath: Path, **kwargs: Any) -> dict[str, Any]:
    r"""
    Importer for the PsychoMorph ``.tem`` template (landmark) format.

    Landmark set label: TEM

    The file is text. Blank lines and lines starting with ``#`` are ignored.
    The first line is the number of points, followed by one ``x y`` line per
    point (image coordinates, x to the right and y down). Then comes the number
    of lines (the delineations that join points up), and each line is described
    by three rows: a flag that is ``1`` if the line is closed, the number of
    points on it, and their indices (starting from 0). Anything after the last
    line is ignored.

    The result is a :map:`PointUndirectedGraph` with an edge between each pair
    of consecutive points of a line, and between its last and first points when
    the line is closed. The axes are swapped to Menpo's (y, x) order.

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.

    Returns
    -------
    landmarks : `dict` {`str`: :map:`PointUndirectedGraph`}
        The landmarks, under the label ``TEM``.

    Raises
    ------
    ValueError
        If the file is not a template of this format (a count that does not
        match the rows that follow, or a point index that does not exist).
    """
    with open(str(filepath), "rt") as f:
        rows = [line.strip() for line in f]
    rows = [row for row in rows if row and not row.startswith("#")]

    def fail(reason: str) -> ValueError:
        return ValueError(
            "{} is not a PsychoMorph template: {}".format(filepath, reason)
        )

    try:
        n_points = int(rows[0])
        points = np.array(
            [[float(v) for v in row.split()] for row in rows[1 : n_points + 1]]
        )
        n_lines = int(rows[n_points + 1])
    except (ValueError, IndexError):
        raise fail("could not read the points and the number of lines")
    if points.shape != (n_points, 2):
        raise fail("expected {} rows of 'x y' coordinates".format(n_points))

    edges: list[tuple[int, int]] = []
    first_line_row = n_points + 2
    for k in range(n_lines):
        row = first_line_row + 3 * k
        try:
            closed = int(rows[row]) != 0
            n_indices = int(rows[row + 1])
            indices = [int(v) for v in rows[row + 2].split()]
        except (ValueError, IndexError):
            raise fail("could not read line {}".format(k))
        if len(indices) != n_indices:
            raise fail(
                "line {} says it has {} points but lists {}".format(
                    k, n_indices, len(indices)
                )
            )
        if indices and (min(indices) < 0 or max(indices) >= n_points):
            raise fail(
                "line {} has a point index outside 0..{}".format(k, n_points - 1)
            )
        edges.extend(zip(indices[:-1], indices[1:]))
        if closed and len(indices) > 2:
            edges.append((indices[-1], indices[0]))

    # swap x and y for Menpo's (y, x) ordering
    points = points[:, ::-1]
    if edges:
        graph = PointUndirectedGraph.init_from_edges(points, np.array(edges))
    else:
        graph = PointUndirectedGraph(points, csr_matrix((n_points, n_points)))
    return {"TEM": graph}
