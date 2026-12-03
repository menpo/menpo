from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

if TYPE_CHECKING:
    from collections.abc import Generator
    from subprocess import Popen


def _norm_path(filepath: Path | str) -> Path:
    r"""
    Uses all the tricks in the book to expand a path out to an absolute one.
    """
    return Path(
        os.path.abspath(
            os.path.normpath(os.path.expandvars(os.path.expanduser(str(filepath))))
        )
    )


def _possible_extensions_from_filepath(filepath: Path) -> list[str]:
    r"""
    Generate a list of possible extensions from the given filepath. Since
    filenames can contain '.' characters and some extensions are compound
    (e.g. '.pkl.gz'), there may be many possible extensions for a given
    path. Generate a list possible extensions, preferring longer extensions.

    Parameters
    ----------
    filepath : `Path`
        A pathlib Path.

    Returns
    -------
    possible_extensions : `list` of `str`
        A list of extensions **with** leading '.' characters and converted
        to lowercase.
    """
    suffixes = filepath.suffixes
    return ["".join(suffixes[i:]).lower() for i in range(len(suffixes))]


@overload
def _normalize_extension(extension: str) -> str: ...


@overload
def _normalize_extension(extension: None) -> None: ...


def _normalize_extension(extension: str | None) -> str | None:
    r"""
    Simple function that takes a given extension string and ensures that it
    is lower case and contains the leading period e.g. ('.jpg')

    Parameters
    ----------
    extension : `str`
        The string extension.

    Returns
    -------
    norm_extension : `str`
        The normalized extension, lower case with '.' prefix.
    """
    if extension is None:
        return None
    elif extension[0] != ".":
        # Account for the fact the user may only have passed the extension
        # without the proceeding period
        extension = "." + extension
    return extension.lower()


@contextlib.contextmanager
def _call_subprocess(process: Popen[Any]) -> Generator[Popen[Any], None, None]:
    r"""
    Call a subprocess and automatically clean up/wait for the various
    pipe interfaces, {stderr, stdout, stdin}.

    Parameters
    ----------
    process : `subprocess.POpen`
        The subprocess POpen object to automatically close.

    Yields
    ------
    The ``subprocess.POpen`` object back for processing.
    """
    try:
        yield process
    finally:
        for stream in (process.stdout, process.stdin, process.stderr):
            if stream:
                stream.close()
        process.wait()
