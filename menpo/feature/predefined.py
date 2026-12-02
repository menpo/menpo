from __future__ import annotations

from menpo.base import partial_doc

from .features import igo

double_igo = partial_doc(igo, double_angles=True)
