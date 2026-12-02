from __future__ import annotations


class LabellingError(Exception):
    """
    Raised when labelling a landmark manager and the set of landmarks does not
    match the expected semantic layout.
    """

    pass
