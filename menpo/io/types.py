"""Types for the hooks of the importers, so that a landmark resolver of your own can be annotated."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from io import BufferedIOBase
from pathlib import Path
from typing import IO, Any, Protocol, TypeAlias

from menpo.shape import PointCloud

#: the landmarks of an asset: the name of each group, and its shape
LandmarkGroups: TypeAlias = Mapping[str, PointCloud]

#: ``landmark_resolver`` of ``import_image`` and ``import_images``: the path of the image gives its landmark groups
#: (or ``None`` for none). :func:`menpo.io.same_name` is the default.
ImageLandmarkResolver: TypeAlias = Callable[[Path], LandmarkGroups | None]

#: ``landmark_resolver`` of ``import_video`` and ``import_videos``: the path of the video and the index of the frame
#: give the landmark groups of that frame (:func:`menpo.io.input.base.same_name_video` is the default).
VideoLandmarkResolver: TypeAlias = Callable[[Path, int], LandmarkGroups | None]


class Importer(Protocol):
    """What imports a file: it gets the path and, for landmarks, the ``asset`` (an image or video frame) they
    belong to, plus the options of the importer; ``normalize`` for images, for example. What it returns is
    what the importer reads (an image, a dictionary of landmark groups, a pickled object)."""

    def __call__(
        self, filepath: Path, *, asset: Any = None, **kwargs: Any
    ) -> object: ...


#: what exports a file: it gets the object and a file
Exporter: TypeAlias = Callable[..., None]
#: the importer (or exporter) of each extension (``".jpg"``)
Importers: TypeAlias = Mapping[str, Importer]
Exporters: TypeAlias = Mapping[str, Exporter]

#: what an exporter writes to: a path, or an open binary file
ExportTarget: TypeAlias = Path | str | IO[bytes] | BufferedIOBase

__all__ = [
    "ExportTarget",
    "Exporter",
    "Exporters",
    "Importer",
    "Importers",
    "ImageLandmarkResolver",
    "LandmarkGroups",
    "VideoLandmarkResolver",
]
