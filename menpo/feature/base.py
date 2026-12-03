from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar, cast

import numpy as np

from menpo.image import Image, MaskedImage
from menpo.image.boolean import mask_from_array
from menpo.transform import NonUniformScale, Translation

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.transform.base.composable import ComposableTransform

P = ParamSpec("P")
#: a feature takes an Image and returns an Image, or takes an array and returns an array
ImageOrArray = TypeVar("ImageOrArray", Image, np.ndarray)


def lm_centres_correction(centres: NDArray[Any]) -> ComposableTransform:
    r"""
    Construct a transform that will correct landmarks for a window
    iterating feature calculation

    Parameters
    ----------
    centres : `ndarray` (H, W, 2)
        The location of the window centres in the features

    Returns
    -------
    :map:`Affine`
        An affine transform that performs the correction.
        Should be applied to the landmarks on the target image.
    """
    t = Translation(-centres.min(axis=0).min(axis=0), skip_checks=True)
    step_v = centres[0, 0, 0]
    if centres.shape[0] > 1:
        step_v = centres[1, 0, 0] - centres[0, 0, 0]
    step_h = centres[0, 0, 1]
    if centres.shape[1] > 1:
        step_h = centres[0, 1, 1] - centres[0, 0, 1]
    s = NonUniformScale((1.0 / step_v, 1.0 / step_h), skip_checks=True)
    return t.compose_before(s)


def sample_mask_for_centres(
    mask: NDArray[Any], centres: NDArray[Any]
) -> Image[np.bool_]:
    r"""
    Sample a mask at the centres

    Parameters
    ----------
    mask :  Either MaskedImage or Image class.
        The target image object that includes the windows_centres.

    window_centres : ndarray, optional
        If set, use these window centres to rescale the landmarks
        appropriately. If None, no scaling is applied.

    """
    return mask_from_array(mask[centres[..., 0], centres[..., 1]], copy=False)


def rebuild_feature_image(image: Image, f_pixels: NDArray[Any]) -> Image:
    shape_changed = f_pixels.shape[1:] != image.shape
    if isinstance(image, MaskedImage):
        # original image had a mask. Did the feature generate an image of the
        # same size?
        if shape_changed:
            # feature is of a different size - best we can do is rescale the
            # mask
            mask = image.mask.resize(f_pixels.shape[1:])
        else:
            # feature is same size as input
            mask = image.mask.copy()
        new_image: Image = MaskedImage(f_pixels, mask=mask, copy=False)
    else:
        new_image = Image(f_pixels, copy=False)
    if image.has_landmarks:
        if shape_changed:
            # need to adjust the landmarks
            sf = np.array(f_pixels.shape[1:]) / np.array(image.shape)
            new_image.landmarks = NonUniformScale(sf).apply(image.landmarks)
        else:
            new_image.landmarks = image.landmarks
    return new_image


def rebuild_feature_image_with_centres(
    image: Image, f_pixels: NDArray[Any], centres: NDArray[Any]
) -> Image:
    if isinstance(image, MaskedImage):
        mask = sample_mask_for_centres(image.mask.pixels[0], centres)
        new_image: Image = MaskedImage(f_pixels, mask=mask, copy=False)
    else:
        new_image = Image(f_pixels, copy=False)
    if image.has_landmarks:
        t = lm_centres_correction(centres)
        new_image.landmarks = t.apply(image.landmarks)
    return new_image


def imgfeature(
    wrapped: Callable[Concatenate[Image, P], Image],
) -> Callable[Concatenate[ImageOrArray, P], ImageOrArray]:
    @wraps(wrapped)
    def wrapper(image: ImageOrArray, *args: P.args, **kwargs: P.kwargs) -> ImageOrArray:
        if isinstance(image, np.ndarray):
            # ndarray supplied to Image feature - build a
            # temp image for it and just return the pixels
            pixels = wrapped(Image(image, copy=False), *args, **kwargs).pixels
            return cast("ImageOrArray", pixels)
        else:
            return cast("ImageOrArray", wrapped(image, *args, **kwargs))

    return wrapper


def ndfeature(
    wrapped: Callable[Concatenate[NDArray[Any], P], NDArray[Any]],
) -> Callable[Concatenate[ImageOrArray, P], ImageOrArray]:
    @wraps(wrapped)
    def wrapper(image: ImageOrArray, *args: P.args, **kwargs: P.kwargs) -> ImageOrArray:
        if not isinstance(image, np.ndarray):
            # Image supplied to ndarray feature -
            # extract pixels and go
            feature = wrapped(image.pixels, *args, **kwargs)
            return cast("ImageOrArray", rebuild_feature_image(image, feature))
        else:
            return cast("ImageOrArray", wrapped(image, *args, **kwargs))

    return wrapper


def winitfeature(
    wrapped: Callable[Concatenate[NDArray[Any], P], tuple[NDArray[Any], Any]],
) -> Callable[Concatenate[ImageOrArray, P], ImageOrArray]:
    @wraps(wrapped)
    def wrapper(image: ImageOrArray, *args: P.args, **kwargs: P.kwargs) -> ImageOrArray:
        if not isinstance(image, np.ndarray):
            # Image supplied to ndarray feature -
            # extract pixels and go
            feature, centres = wrapped(image.pixels, *args, **kwargs)
            return cast(
                "ImageOrArray",
                rebuild_feature_image_with_centres(image, feature, centres),
            )
        else:
            # user just supplied ndarray - give them ndarray back
            return cast("ImageOrArray", wrapped(image, *args, **kwargs)[0])

    return wrapper
