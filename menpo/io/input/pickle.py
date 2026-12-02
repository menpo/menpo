from __future__ import annotations

import gzip
import pickle
import sys
from pathlib import Path
from typing import Any, Protocol


class _Readable(Protocol):
    r"""What ``pickle.load`` reads from."""

    def read(self, n: int, /) -> bytes: ...

    def readline(self) -> bytes: ...


def _unpickle_with_encoding(
    f: _Readable, encoding: str | None = None
) -> dict[str, Any]:
    # Support the encoding kwarg on Python 3.x only.
    if encoding is not None and sys.version_info.major > 2:
        return pickle.load(f, encoding=encoding)
    else:
        return pickle.load(f)


def pickle_importer(
    filepath: Path, asset: object | None = None, **kwargs: Any
) -> object:
    r"""Import a pickle file.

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
    object : `object`
        The pickled objects.
    """
    with filepath.open("rb") as f:
        x = _unpickle_with_encoding(f, encoding=kwargs.get("encoding"))
    return x


def pickle_gzip_importer(
    filepath: Path, asset: object | None = None, **kwargs: Any
) -> object:
    r"""Import a pickle file that has been compressed with GZip compression.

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
    object : `object`
        The pickled objects.
    """
    with gzip.open(str(filepath), "rb") as f:
        x = _unpickle_with_encoding(f, encoding=kwargs.get("encoding"))
    return x
