from __future__ import annotations

from typing import TYPE_CHECKING

from .image import abs_importer, flo_importer, pillow_importer
from .landmark import ljson_importer, lm2_importer, tem_importer
from .landmark_image import asf_image_importer, pts_image_importer
from .pickle import pickle_gzip_importer, pickle_importer
from .video import ffmpeg_importer, ffmpeg_types

if TYPE_CHECKING:
    from menpo.io.types import Importer

# Still images only. An animated GIF is a video (it has frames, and the landmarks of an image are
# not those of a frame): it is in ffmpeg_video_types below and is imported with import_video.
image_types: dict[str, Importer] = {
    ".bmp": pillow_importer,
    ".dib": pillow_importer,
    ".dcx": pillow_importer,
    ".eps": pillow_importer,
    ".ps": pillow_importer,
    ".im": pillow_importer,
    ".jpg": pillow_importer,
    ".jpg2": pillow_importer,
    ".jpx": pillow_importer,
    ".jpe": pillow_importer,
    ".jpeg": pillow_importer,
    ".pcd": pillow_importer,
    ".pcx": pillow_importer,
    ".png": pillow_importer,
    ".pbm": pillow_importer,
    ".pgm": pillow_importer,
    ".ppm": pillow_importer,
    ".psd": pillow_importer,
    ".tif": pillow_importer,
    ".tiff": pillow_importer,
    ".xbm": pillow_importer,
    ".xpm": pillow_importer,
    ".abs": abs_importer,
    ".flo": flo_importer,
}


ffmpeg_video_types = ffmpeg_types()
ffmpeg_video_types[".gif"] = ffmpeg_importer

image_landmark_types: dict[str, Importer] = {
    ".asf": asf_image_importer,
    ".lm2": lm2_importer,
    ".pts": pts_image_importer,
    ".ptsx": pts_image_importer,
    ".ljson": ljson_importer,
    ".tem": tem_importer,
}

pickle_types: dict[str, Importer] = {
    ".pkl": pickle_importer,
    ".pkl.gz": pickle_gzip_importer,
}
