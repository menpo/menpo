from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from menpo.transform import Homogeneous

try:
    import cv2
except (
    ImportError
):  # OpenCV is optional: the cv2_* functions below are then not defined
    _HAS_CV2 = False
else:
    _HAS_CV2 = True

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Store out a transform that simply switches the x and y axis
xy_yx = Homogeneous(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))


def scipy_interpolation(
    pixels: NDArray[Any],
    points_to_sample: NDArray[Any],
    mode: str = "constant",
    order: int = 1,
    cval: float = 0.0,
) -> NDArray[Any]:
    r"""
    Interpolation utilizing scipy map_coordinates function.

    Parameters
    ----------
    pixels : ``(n_channels, M, N, ...)`` `ndarray`
        The image to be sampled from, the first axis containing channel
        information
    points_to_sample : ``(n_points, n_dims)`` `ndarray`
        The points which should be sampled from pixels
    mode : ``{constant, nearest, reflect, wrap}``, optional
        Points outside the boundaries of the input are filled according to the
        given mode
    order : `int,` optional
        The order of the spline interpolation. The order has to be in the
        range [0, 5].
    cval : `float`, optional
        The value that should be used for points that are sampled from
        outside the image bounds if mode is ``constant``.

    Returns
    -------
    sampled_image : `ndarray`
        The pixel information sampled at each of the points.
    """
    from scipy.ndimage import map_coordinates  # expensive

    sampled_pixel_values = np.empty(
        (pixels.shape[0], points_to_sample.shape[0]), dtype=pixels.dtype
    )

    # Loop over every channel in image - we know first axis is always channels
    # Note that map_coordinates uses the opposite (dims, points) convention
    # to us so we transpose
    points_to_sample_t = points_to_sample.T
    for i in range(pixels.shape[0]):
        map_coordinates(  # type: ignore[call-overload]  # a mode name that scipy knows  # ty: ignore[no-matching-overload]
            pixels[i],
            points_to_sample_t,
            mode=mode,
            order=order,
            cval=cval,
            output=sampled_pixel_values[i],
        )
    return sampled_pixel_values


if _HAS_CV2:
    # without OpenCV these are not defined, and images fall back to scipy

    def _mode_to_opencv(mode: str) -> int:
        if mode == "nearest":
            return cv2.BORDER_REPLICATE
        elif mode == "constant":
            return cv2.BORDER_CONSTANT
        else:
            raise ValueError(
                'Unknown mode "{}", must be one of (nearest, constant)'.format(mode)
            )

    def _order_to_opencv(order: float) -> int:
        if order == 0:
            return cv2.INTER_NEAREST
        elif order == 1:
            return cv2.INTER_LINEAR
        else:
            raise ValueError(
                'Unsupported order "{}", must be one of (0, 1)'.format(order)
            )

    def cv2_perspective_interpolation(
        pixels: NDArray[Any],
        template_shape: tuple[int, ...] | NDArray[Any],
        h_transform: Homogeneous,
        mode: str = "constant",
        order: int = 1,
        cval: float = 0.0,
    ) -> NDArray[Any]:
        r"""
        Interpolation utilizing OpenCV fast perspective warping. This method
        assumes that the warp takes the form of a homogeneous transform, and
        thus is much faster for operations such as scaling.

        Note less modes and orders are supported than the more generic
        interpolation methods.

        Parameters
        ----------
        pixels : ``(n_channels, M, N, ...)`` `ndarray`
            The image to be sampled from, the first axis containing channel
            information.
        template_shape : `tuple`
            The shape of the new image that will be sampled
        mode : ``{constant, nearest}``, optional
            Points outside the boundaries of the input are filled according to the
            given mode.
        order : int, optional
            The order of the spline interpolation. The order has to be in the
            range [0, 1].
        cval : `float`, optional
            The value that should be used for points that are sampled from
            outside the image bounds if mode is 'constant'

        Returns
        -------
        sampled_image : `ndarray`
            The pixel information sampled at each of the points.
        """
        matrix = xy_yx.compose_before(h_transform).compose_before(xy_yx).h_matrix
        # Ensure template shape is a tuple (as required by OpenCV)
        template_shape = tuple(template_shape)
        cv_template_shape = template_shape[::-1]  # Flip to (W, H)

        # Unfortunately, OpenCV does not seem to support the boolean numpy type
        if pixels.dtype == bool:
            in_pixels = pixels.astype(np.uint8)
        else:
            in_pixels = pixels

        warped_image = np.empty(
            (pixels.shape[0],) + template_shape, dtype=in_pixels.dtype
        )
        for i in range(pixels.shape[0]):
            cv2.warpPerspective(
                in_pixels[i],
                matrix,
                cv_template_shape,
                dst=warped_image[i],
                flags=_order_to_opencv(order) + cv2.WARP_INVERSE_MAP,
                borderMode=_mode_to_opencv(mode),
                borderValue=cval,
            )

        # As above, we may need to convert the uint8 back to bool
        if pixels.dtype == bool:
            warped_image = warped_image.astype(bool)
        return warped_image

    #: The pixel types that cv2.remap samples (OpenCV has no bool: masks go through uint8)
    _CV2_REMAP_DTYPES = (np.uint8, np.uint16, np.int16, np.float32, np.float64)
    #: OpenCV's maps are images, each side shorter than SHRT_MAX: the points are laid out in rows of this many
    _CV2_REMAP_ROW = 4096

    def cv2_remap_supports(pixels: NDArray[Any], order: int, mode: str) -> bool:
        r"""
        Whether :func:`cv2_remap_interpolation` samples these pixels in this
        way: 2D images of a type OpenCV has (or ``bool``), nearest neighbour
        or linear interpolation, and a ``constant`` or ``nearest`` mode.
        """
        return (
            pixels.ndim == 3
            and max(pixels.shape[1:]) < 32767
            and order in (0, 1)
            and mode in ("constant", "nearest")
            and (pixels.dtype == bool or pixels.dtype.type in _CV2_REMAP_DTYPES)
        )

    def cv2_remap_interpolation(
        pixels: NDArray[Any],
        points_to_sample: NDArray[Any],
        mode: str = "constant",
        order: int = 1,
        cval: float = 0.0,
    ) -> NDArray[Any]:
        r"""
        Interpolation utilizing OpenCV's ``remap``: the same as
        :func:`scipy_interpolation`, several times faster, for 2D images
        (see :func:`cv2_remap_supports`).

        Points outside the edge pixels are ``cval`` in the ``constant`` mode, as
        scipy gives. OpenCV quantizes the sub-pixel position of each point to 1/32 of a pixel
        for linear interpolation, so the values differ from scipy's by up to
        about 1/32 of the difference between neighbouring pixels.

        Parameters
        ----------
        pixels : ``(n_channels, M, N)`` `ndarray`
            The image to be sampled from, the first axis containing channel
            information.
        points_to_sample : ``(n_points, 2)`` `ndarray`
            The points which should be sampled from pixels.
        mode : ``{constant, nearest}``, optional
            Points outside the boundaries of the input are filled according to the
            given mode.
        order : int, optional
            The order of the spline interpolation: 0 or 1.
        cval : `float`, optional
            The value that should be used for points that are sampled from
            outside the image bounds if mode is ``constant``.

        Returns
        -------
        sampled_image : ``(n_channels, n_points)`` `ndarray`
            The pixel information sampled at each of the points.
        """
        n_points = points_to_sample.shape[0]
        if n_points == 0:
            return np.empty((pixels.shape[0], 0), dtype=pixels.dtype)
        width = min(n_points, _CV2_REMAP_ROW)
        n_rows = -(-n_points // width)
        # the maps: x (the column) and y (the row) of each point, in float32 as OpenCV takes them
        maps = np.zeros((2, n_rows * width), dtype=np.float32)
        if order == 0:
            # scipy chooses the upper pixel at a half-integer. Round in the
            # original precision before OpenCV converts the map to float32.
            indices = np.floor(points_to_sample + 0.5)
        else:
            indices = points_to_sample
        maps[0, :n_points] = indices[:, 1]
        maps[1, :n_points] = indices[:, 0]
        map_x = maps[0].reshape(n_rows, width)
        map_y = maps[1].reshape(n_rows, width)

        # OpenCV does not support the boolean numpy type
        in_pixels = pixels.astype(np.uint8) if pixels.dtype == bool else pixels
        sampled = np.empty((pixels.shape[0], n_points), dtype=in_pixels.dtype)
        for i in range(pixels.shape[0]):
            sampled[i] = cv2.remap(
                np.ascontiguousarray(in_pixels[i]),
                map_x,
                map_y,
                _order_to_opencv(order),
                borderMode=_mode_to_opencv(mode),
                borderValue=cval,
            ).ravel()[:n_points]
        if mode == "constant":
            # scipy does not interpolate beyond the edge pixels: a point outside them is cval (OpenCV blends the edge
            # pixel with the border value up to a pixel out)
            rows, cols = points_to_sample[:, 0], points_to_sample[:, 1]
            outside = (rows < 0) | (rows > pixels.shape[1] - 1)
            outside |= (cols < 0) | (cols > pixels.shape[2] - 1)
            sampled[:, outside] = cval
        return sampled.astype(bool) if pixels.dtype == bool else sampled
