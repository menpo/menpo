from __future__ import annotations

from collections.abc import Sized
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import numpy as np

from menpo.visualize import bytes_str, print_dynamic, print_progress

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from numpy.typing import NDArray

    from menpo.base import Vectorizable

#: the class of the objects given to as_matrix, which the template it returns is one of
V = TypeVar("V", bound="Vectorizable")


def dot_inplace_left(
    a: NDArray[Any], b: NDArray[Any], block_size: int = 1000
) -> NDArray[Any]:
    r"""
    Inplace dot product for memory efficiency. It computes ``a * b = c``, where
    ``a`` will be replaced inplace with ``c``.

    Parameters
    ----------
    a : ``(n_big, k)`` `ndarray`
        First array to dot - assumed to be large. Will be damaged by this
        function call as it is used to store the output inplace.
    b : ``(k, n_small)`` `ndarray`, ``n_small <= k``
        The second array to dot - assumed to be small. ``n_small`` must be
        smaller than ``k`` so the result can be stored within the memory space
        of ``a``.
    block_size : `int`, optional
        The size of the block of ``a`` that will be dotted against ``b`` in
        each iteration. larger block sizes increase the time performance of the
        dot product at the cost of a higher memory overhead for the operation.

    Returns
    -------
    c : ``(n_big, n_small)`` `ndarray`
        The output of the operation. Exactly the same as a memory view onto
        ``a`` (``a[:, :n_small]``) as ``a`` is modified inplace to store the
        result.
    """
    (n_big, k_a), (k_b, n_small) = a.shape, b.shape
    if k_a != k_b:
        raise ValueError("Cannot dot {} * {}".format(a.shape, b.shape))
    if n_small > k_a:
        raise ValueError(
            "Cannot dot inplace left - b.shape[1] ({}) > a.shape[1] ({})".format(
                n_small, k_a
            )
        )
    for i in range(0, n_big, block_size):
        j = i + block_size
        a[i:j, :n_small] = a[i:j].dot(b)
    return a[:, :n_small]


def dot_inplace_right(
    a: NDArray[Any], b: NDArray[Any], block_size: int = 1000
) -> NDArray[Any]:
    r"""
    Inplace dot product for memory efficiency. It computes ``a * b = c`` where
    ``b`` will be replaced inplace with ``c``.

    Parameters
    ----------
    a : ``(n_small, k)`` `ndarray`, n_small <= k
        The first array to dot - assumed to be small. ``n_small`` must be
        smaller than ``k`` so the result can be stored within the memory space
        of ``b``.
    b : ``(k, n_big)`` `ndarray`
        Second array to dot - assumed to be large. Will be damaged by this
        function call as it is used to store the output inplace.
    block_size : `int`, optional
        The size of the block of ``b`` that ``a`` will be dotted against
        in each iteration. larger block sizes increase the time performance of
        the dot product at the cost of a higher memory overhead for the
        operation.

    Returns
    -------
    c : ``(n_small, n_big)`` `ndarray`
        The output of the operation. Exactly the same as a memory view onto
        ``b`` (``b[:n_small]``) as ``b`` is modified inplace to store the
        result.
    """
    (n_small, k_a), (k_b, n_big) = a.shape, b.shape
    if k_a != k_b:
        raise ValueError("Cannot dot {} * {}".format(a.shape, b.shape))
    if n_small > k_b:
        raise ValueError(
            "Cannot dot inplace right - a.shape[1] ({}) > b.shape[0] ({})".format(
                n_small, k_b
            )
        )
    for i in range(0, n_big, block_size):
        j = i + block_size
        b[:n_small, i:j] = a.dot(b[:, i:j])
    return b[:n_small]


@overload
def as_matrix(
    vectorizables: Sequence[Vectorizable],
    length: int | None = None,
    return_template: Literal[False] = False,
    verbose: bool = False,
) -> NDArray[Any]: ...
@overload
def as_matrix(
    vectorizables: Iterable[Vectorizable],
    length: int,
    return_template: Literal[False] = False,
    verbose: bool = False,
) -> NDArray[Any]: ...
@overload
def as_matrix(
    vectorizables: Sequence[V],
    length: int | None = None,
    *,
    return_template: Literal[True],
    verbose: bool = False,
) -> tuple[NDArray[Any], V]: ...
@overload
def as_matrix(
    vectorizables: Iterable[V],
    length: int,
    *,
    return_template: Literal[True],
    verbose: bool = False,
) -> tuple[NDArray[Any], V]: ...
@overload
def as_matrix(
    vectorizables: Sequence[Vectorizable],
    length: int | None = None,
    return_template: bool = False,
    verbose: bool = False,
) -> NDArray[Any] | tuple[NDArray[Any], Vectorizable]: ...
@overload
def as_matrix(
    vectorizables: Iterable[Vectorizable],
    length: int,
    return_template: bool = False,
    verbose: bool = False,
) -> NDArray[Any] | tuple[NDArray[Any], Vectorizable]: ...


def as_matrix(
    vectorizables: Iterable[Vectorizable],
    length: int | None = None,
    return_template: bool = False,
    verbose: bool = False,
) -> Any:
    r"""
    Create a matrix from a list/generator of :map:`Vectorizable` objects.
    All the objects in the list **must** be the same size when vectorized.

    Consider using a generator if the matrix you are creating is large and
    passing the length of the generator explicitly.

    Parameters
    ----------
    vectorizables : `list` or generator if :map:`Vectorizable` objects
        A list or generator of objects that supports the vectorizable interface
    length : `int`, optional
        Length of the vectorizable list. Useful if you are passing a generator
        with a known length.
    verbose : `bool`, optional
        If ``True``, will print the progress of building the matrix.
    return_template : `bool`, optional
        If ``True``, will return the first element of the list/generator, which
        was used as the template. Useful if you need to map back from the
        matrix to a list of vectorizable objects.

    Returns
    -------
    M : (length, n_features) `ndarray`
        Every row is an element of the list.
    template : :map:`Vectorizable`, optional
        If ``return_template == True``, will return the template used to
        build the matrix `M`.

    Raises
    ------
    ValueError
        ``vectorizables`` terminates in fewer than ``length`` iterations
    """
    # get the first element as the template and use it to configure the
    # data matrix
    if length is None:
        if not isinstance(vectorizables, Sized):
            raise ValueError("An explicit length is required for an unsized iterable")
        length = len(vectorizables)
    if length < 1:
        raise ValueError("A data matrix needs at least one sample")
    iterator = iter(vectorizables)
    try:
        template = next(iterator)
    except StopIteration:
        raise ValueError("A data matrix needs at least one sample") from None
    n_features = template.n_parameters
    template_vector = template.as_vector()

    data = np.zeros((length, n_features), dtype=template_vector.dtype)
    if verbose:
        print(
            "Allocated data matrix of size {} ({} samples)".format(
                bytes_str(data.nbytes), length
            )
        )

    # now we can fill in the first element from the template
    data[0] = template_vector
    del template_vector

    # ensure we take at most the remaining length - 1 elements
    rest: Iterable[Vectorizable] = islice(iterator, length - 1)

    if verbose:
        rest = print_progress(
            rest,
            n_items=length,
            offset=1,
            prefix="Building data matrix",
            end_with_newline=False,
        )

    # 1-based as we have the template vector set already
    i = 0
    for i, sample in enumerate(rest, 1):
        data[i] = sample.as_vector()

    # we have exhausted the iterable, but did we get enough items?
    if i != length - 1:  # -1
        raise ValueError(
            "Incomplete data matrix due to early iterator "
            "termination (expected {} items, got {})".format(length, i + 1)
        )

    if return_template:
        return data, template
    else:
        return data


def from_matrix(matrix: NDArray[Any], template: Vectorizable) -> Iterator[Vectorizable]:
    r"""
    Create a generator from a matrix given a template :map:`Vectorizable`
    objects as a template. The ``from_vector`` method will be used to
    reconstruct each object.

    If you want a list, warp the returned value in ``list()``.

    Parameters
    ----------
    matrix : (n_items, n_features) `ndarray`
        A matrix whereby every *row* represents the data of a vectorizable
        object.
    template : :map:`Vectorizable`
        The template object to use to reconstruct each row of the matrix with.

    Returns
    -------
    vectorizables : generator of :map:`Vectorizable`
        Every row of the matrix becomes an element of the list.
    """
    return (template.from_vector(row) for row in matrix)
