from __future__ import annotations

from collections.abc import Callable
from functools import update_wrapper
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, Protocol, cast, overload

import numpy as np

from menpo.base import partial_doc
from menpo.image import Image, MaskedImage
from menpo.image.boolean import mask_from_array
from menpo.transform import NonUniformScale, Translation

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from menpo.transform.base.composable import ComposableTransform

P = ParamSpec("P")


class Feature(Protocol[P]):
    r"""
    What :func:`imgfeature`, :func:`ndfeature` and :func:`winitfeature` make of a function: it takes an image and
    returns an image of the features (a :map:`MaskedImage` keeps its mask, so it is a :map:`MaskedImage` too), or takes
    an array of pixels and returns an array. The other arguments are those of the function.
    """

    @overload
    def __call__(
        self, image: NDArray[Any], *args: P.args, **kwargs: P.kwargs
    ) -> NDArray[Any]: ...
    @overload
    def __call__(
        self, image: MaskedImage, *args: P.args, **kwargs: P.kwargs
    ) -> MaskedImage: ...
    @overload
    def __call__(self, image: Image, *args: P.args, **kwargs: P.kwargs) -> Image: ...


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


def partial_feature(feature: Feature[P], **kwargs: Any) -> Feature[...]:
    r"""
    A feature with some of its keyword arguments fixed, and the documentation of ``feature``: unlike a
    :func:`functools.partial`, a type checker knows it gives what ``feature`` gives.
    """
    return cast("Feature[...]", partial_doc(feature, **kwargs))


def _as_feature(
    wrapper: Callable[Concatenate[Image | NDArray[Any], P], Image | NDArray[Any]],
    wrapped: Callable[..., Any],
) -> Feature[P]:
    # what kind of result the wrapper gives follows from what it is given (an array for an array, otherwise an image of
    # the class rebuild_feature_image makes, which keeps a mask), which is what the overloads of Feature say
    update_wrapper(wrapper, wrapped)
    return cast("Feature[P]", wrapper)


def imgfeature(wrapped: Callable[Concatenate[Image, P], Image]) -> Feature[P]:
    def wrapper(
        image: Image | NDArray[Any], *args: P.args, **kwargs: P.kwargs
    ) -> Image | NDArray[Any]:
        if isinstance(image, np.ndarray):
            # ndarray supplied to Image feature - build a
            # temp image for it and just return the pixels
            return wrapped(Image(image, copy=False), *args, **kwargs).pixels
        else:
            return wrapped(image, *args, **kwargs)

    return _as_feature(wrapper, wrapped)


def ndfeature(
    wrapped: Callable[Concatenate[NDArray[Any], P], NDArray[Any]],
) -> Feature[P]:
    def wrapper(
        image: Image | NDArray[Any], *args: P.args, **kwargs: P.kwargs
    ) -> Image | NDArray[Any]:
        if not isinstance(image, np.ndarray):
            # Image supplied to ndarray feature -
            # extract pixels and go
            feature = wrapped(image.pixels, *args, **kwargs)
            return rebuild_feature_image(image, feature)
        else:
            return wrapped(image, *args, **kwargs)

    return _as_feature(wrapper, wrapped)


def winitfeature(
    wrapped: Callable[Concatenate[NDArray[Any], P], tuple[NDArray[Any], Any]],
) -> Feature[P]:
    def wrapper(
        image: Image | NDArray[Any], *args: P.args, **kwargs: P.kwargs
    ) -> Image | NDArray[Any]:
        if not isinstance(image, np.ndarray):
            # Image supplied to ndarray feature -
            # extract pixels and go
            feature, centres = wrapped(image.pixels, *args, **kwargs)
            return rebuild_feature_image_with_centres(image, feature, centres)
        else:
            # user just supplied ndarray - give them ndarray back
            return wrapped(image, *args, **kwargs)[0]

    return _as_feature(wrapper, wrapped)
