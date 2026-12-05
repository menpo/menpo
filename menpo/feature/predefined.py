from __future__ import annotations

from .base import partial_feature
from .features import igo

double_igo = partial_feature(igo, double_angles=True)
