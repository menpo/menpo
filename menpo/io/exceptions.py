from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


class MeshImportError(Exception):
    r"""
    Raised when a mesh importer finds an unexpected data format.
    """

    pass


class OverwriteError(ValueError):
    r"""
    Raised when an IO action would lead to the overwriting of an existing file
    without explit intention.
    """

    def __init__(self, message: str, path: Path, *args: Any) -> None:
        self.message = message  # without this you may get DeprecationWarning
        self.path = path
        # allow users initialize misc. arguments as any other builtin Error
        super(OverwriteError, self).__init__(message, *args)
