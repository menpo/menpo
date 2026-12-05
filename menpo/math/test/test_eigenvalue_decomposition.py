from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.math import eigenvalue_decomposition


@pytest.mark.parametrize("is_inverse", [False, True])
def test_eigenvalue_decomposition_of_a_sparse_matrix_finds_every_eigenpair(is_inverse):
    from scipy.sparse import csr_matrix

    rng = np.random.RandomState(8)
    A = rng.standard_normal((6, 6))
    C = A @ A.T + np.eye(6)
    d_U, d_l = eigenvalue_decomposition(C, is_inverse=is_inverse)
    # typed as an ndarray, but a sparse matrix works too (as GMRF passes it)
    sparse = cast("np.ndarray", csr_matrix(C))
    s_U, s_l = eigenvalue_decomposition(sparse, is_inverse=is_inverse)
    assert len(s_l) == len(d_l) == 6
    assert_allclose(s_l, d_l, rtol=1e-12)
    assert_allclose(np.abs(s_U), np.abs(d_U), atol=1e-10)
