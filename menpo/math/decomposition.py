from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_array, issparse

from .linalg import dot_inplace_right

if TYPE_CHECKING:
    from numpy.typing import NDArray


#: The eigenvalues (variances) that count as zero: those below this fraction of the largest one. They are left out of
#: eigendecompositions and PCAs (and of what a PCA model keeps when it is orthonormalised against another).
EIGENVALUE_TOLERANCE = 1e-10


def eigenvalue_decomposition(
    C: NDArray[Any], is_inverse: bool = False, eps: float = EIGENVALUE_TOLERANCE
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""
    Eigenvalue decomposition of a given covariance (or scatter) matrix.

    Parameters
    ----------
    C : ``(N, N)`` `ndarray` or `scipy.sparse`
        The Covariance/Scatter matrix, decomposed by `numpy.linalg.eigh` (a
        `scipy.sparse` matrix is made dense first, so that all the eigenpairs
        are found). If it is a precision matrix (inverse covariance), then set
        `is_inverse=True`.
    is_inverse : `bool`, optional
        It ``True``, then it is assumed that `C` is a precision matrix (
        inverse covariance). Thus, the eigenvalues will be inverted. If
        ``False``, then it is assumed that `C` is a covariance matrix.
    eps : `float`, optional
        Tolerance value for positive eigenvalue. Those eigenvalues smaller
        than the specified eps value, together with their corresponding
        eigenvectors, will be automatically discarded. The final
        limit is computed as ::

            limit = np.max(np.abs(eigenvalues)) * eps

    Returns
    -------
    pos_eigenvectors : ``(N, p)`` `ndarray`
        The matrix with the eigenvectors corresponding to positive eigenvalues.
    pos_eigenvalues : ``(p,)`` `ndarray`
        The array of positive eigenvalues.
    """
    # compute the full eigenvalue decomposition (a sparse solver can only find
    # some of the eigenpairs, and the eigenvectors are dense anyway)
    if issparse(C):
        C = csr_array(C).toarray()
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # sort eigenvalues from largest to smallest
    index = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[index]
    eigenvectors = eigenvectors[:, index]

    # set tolerance limit
    limit = np.max(np.abs(eigenvalues)) * eps

    # select positive eigenvalues
    pos_index = eigenvalues > 0.0
    pos_eigenvalues = eigenvalues[pos_index]
    pos_eigenvectors = eigenvectors[:, pos_index]
    # check they are within the expected tolerance
    index = pos_eigenvalues > limit
    pos_eigenvalues = pos_eigenvalues[index]
    pos_eigenvectors = pos_eigenvectors[:, index]

    # if C was a precision matrix (inverse covariance), then invert and re-sort
    # the eigenvalues
    if is_inverse:
        pos_eigenvalues = pos_eigenvalues[::-1] ** -1
        pos_eigenvectors = pos_eigenvectors[:, ::-1]

    return pos_eigenvectors, pos_eigenvalues


def pca(
    X: NDArray[Any],
    centre: bool = True,
    inplace: bool = False,
    eps: float = EIGENVALUE_TOLERANCE,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Apply Principal Component Analysis (PCA) on the data matrix `X`. In the case
    where the data matrix is very large, it is advisable to set
    ``inplace = True``. However, note this destructively edits the data matrix
    by subtracting the mean inplace.

    Parameters
    ----------
    X : ``(n_samples, n_dims)`` `ndarray`
        Data matrix.
    centre : `bool`, optional
        Whether to centre the data matrix. If `False`, zero will be subtracted.
    inplace : `bool`, optional
        Whether to do the mean subtracting inplace or not. This is crucial if
        the data matrix is greater than half the available memory size.
    eps : `float`, optional
        Tolerance value for positive eigenvalue. Those eigenvalues smaller
        than the specified eps value, together with their corresponding
        eigenvectors, will be automatically discarded.

    Returns
    -------
    U (eigenvectors) : ``(``(n_components, n_dims)``)`` `ndarray`
        Eigenvectors of the data matrix.
    l (eigenvalues) : ``(n_components,)`` `ndarray`
        Positive eigenvalues of the data matrix.
    m (mean vector) : ``(n_dimensions,)`` `ndarray`
        Mean that was subtracted from the data matrix.
    """
    n, d = X.shape

    if centre:
        # centre data
        # m (mean vector): d
        m = np.mean(X, axis=0)
    else:
        m = np.zeros(d, dtype=X.dtype)

    # This is required if the data matrix is very large!
    if inplace:
        X -= m
    else:
        X = X - m

    if d < n:
        # compute covariance matrix
        # C (covariance): d x d
        C = np.dot(X.conj().T, X) / (n - 1)
        # C should be perfectly symmetrical, but numerical error can creep
        # in. Enforce symmetry here to avoid creating complex eigenvectors
        C = (C + C.conj().T) / 2.0

        # perform eigenvalue decomposition
        # U (eigenvectors): d x n
        # s (eigenvalues):  n
        U, l = eigenvalue_decomposition(C, is_inverse=False, eps=eps)

        # transpose U
        # U: n x d
        U = U.T

    else:
        # d > n
        # compute small covariance matrix
        # C (covariance): n x n
        C = np.dot(X, X.conj().T) / (n - 1)
        # C should be perfectly symmetrical, but numerical error can creep
        # in. Enforce symmetry here to avoid creating complex eigenvectors
        C = (C + C.conj().T) / 2.0

        # perform eigenvalue decomposition
        # V (eigenvectors): n x n
        # s (eigenvalues):  n
        V, l = eigenvalue_decomposition(C, is_inverse=False, eps=eps)

        # compute final eigenvectors
        # U: n x d
        w = np.sqrt(1.0 / ((n - 1) * l))
        U = dot_inplace_right(V.conj().T, X) if inplace else np.dot(V.conj().T, X)
        U *= w[:, None]

    return U, l, m


# The default value of eps tolerance is set to 1e-5 (instead of 1e-10 that used
# to be). This is done in order for pcacov to work for inverse single precision C
# i.e. is_inverse=True and dtype=np.float32. 1e-10 works perfectly when the
# covariance matrix has double precision (np.float64). However, if C has single
# precision (np.float32) and is inverse, then the first two eigenvectors end up
# having noise.
def pcacov(
    C: NDArray[Any], is_inverse: bool = False, eps: float = 1e-5
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""
    Apply Principal Component Analysis (PCA) given a covariance/scatter matrix
    `C`. In the case where the data matrix is very large, it is advisable to set
    ``inplace = True``. However, note this destructively edits the data matrix
    by subtracting the mean inplace.

    Parameters
    ----------
    C : ``(N, N)`` `ndarray` or `scipy.sparse`
        The Covariance/Scatter matrix. If it is a precision matrix (inverse
        covariance), then set `is_inverse=True`.
    is_inverse : `bool`, optional
        It ``True``, then it is assumed that `C` is a precision matrix (
        inverse covariance). Thus, the eigenvalues will be inverted. If
        ``False``, then it is assumed that `C` is a covariance matrix.
    eps : `float`, optional
        Tolerance value for positive eigenvalue. Those eigenvalues smaller
        than the specified eps value, together with their corresponding
        eigenvectors, will be automatically discarded.

    Returns
    -------
    U (eigenvectors) : ``(n_components, n_dims)`` `ndarray`
        Eigenvectors of the data matrix.
    l (eigenvalues) : ``(n_components,)`` `ndarray`
        Positive eigenvalues of the data matrix.
    """
    if C.shape[0] != C.shape[1]:
        raise ValueError("C must be square.")

    # C should be perfectly symmetrical, but numerical error can creep in.
    # Enforce symmetry here to avoid creating complex eigenvectors
    C = (C + C.conj().T) / 2.0

    # C (covariance): d x d
    # perform eigenvalue decomposition
    # U (eigenvectors): d x n
    # s (eigenvalues):  n
    U, l = eigenvalue_decomposition(C, is_inverse=is_inverse, eps=eps)

    # transpose U
    # U: n x d
    U = U.conj().T

    return U, l


def ipca(
    B: NDArray[Any],
    U_a: NDArray[Any],
    l_a: NDArray[Any],
    n_a: float,
    m_a: NDArray[Any] | None = None,
    f: float = 1.0,
    eps: float = 1e-10,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Perform Incremental PCA on the eigenvectors ``U_a``, eigenvalues ``l_a`` and
    mean vector ``m_a`` (if present) given a new data matrix ``B``.

    The result is the PCA of :func:`pca` on all the samples, old and new, with
    the old samples weighted by the forgetting factor ``f``: the mean is the
    weighted mean and the eigenvalues are those of the weighted scatter
    matrix divided by ``n - 1``, where ``n = f * n_a + n_b`` is the weighted
    number of samples (the ``n_a`` of the next increment).

    Parameters
    ----------
    B : ``(n_samples, n_dims)`` `ndarray`
        New data matrix.
    U_a : ``(n_components, n_dims)`` `ndarray`
        Eigenvectors to be updated.
    l_a : (n_components) `ndarray`
        Eigenvalues to be updated.
    n_a : `float`
        Number of samples used to produce U_a, l_a and m_a (the weighted
        number, if they come from an increment with ``f < 1``).
    m_a : ``(n_dims,)`` `ndarray`, optional
        Mean to be updated, for a centred PCA. If ``None`` the PCA is not
        centred (as :func:`pca` with ``centre=False``): the data are not
        centred and the returned mean is zero.
    f : ``[0, 1]`` `float`, optional
        Forgetting factor: the weight of each old sample relative to a new
        one, in both the mean and the scatter matrix. If 1.0, all samples are
        weighted equally and, hence, the result is the same as performing
        batch PCA on the concatenated list of old and new samples. If <1.0,
        more emphasis is put on the new samples. (Ross et al. [1]_ scale the
        singular values by ``f``, which weights the old scatter by ``f**2``
        but the old mean by ``f``; here they are scaled by ``sqrt(f)``.)
    eps : `float`, optional
        Tolerance value for positive eigenvalue. Those eigenvalues smaller
        than ``eps`` times the largest one, together with their corresponding
        eigenvectors, are discarded, as in :func:`pca`.

    Returns
    -------
    U (eigenvectors) : ``(n_components, n_dims)`` `ndarray`
        Updated eigenvectors.
    s (eigenvalues) : ``(n_components,)`` `ndarray`
        Updated positive eigenvalues.
    m (mean vector) : ``(n_dims,)`` `ndarray`
        Updated mean.

    References
    ----------
    .. [1] David Ross, Jongwoo Lim, Ruei-Sung Lin, Ming-Hsuan Yang.
       "Incremental Learning for Robust Visual Tracking". IJCV, 2007.
    """
    # the singular values of the (centred) old data: its scatter matrix is
    # (n_a - 1) times its covariance
    s_a = np.sqrt((n_a - 1) * l_a)

    # obtain number of dimensions and number of samples of new data.
    n_b, d = B.shape
    # the weighted number of old samples, and of all of them
    n_a *= f
    n = n_a + n_b

    if m_a is not None:
        # centred ipca; compute mean of new data
        m_b = np.mean(B, axis=0)
        # compute new (weighted) mean
        m = (n_a / n) * m_a + (n_b / n) * m_b
        # centre new data
        B = B - m_b
        # augment centred data with extra sample: the scatter of the two means
        # about the new one
        B = np.vstack((B, np.sqrt((n_a * n_b) / n) * (m_b - m_a)))
    else:
        m = np.zeros(d, dtype=B.dtype)

    # project out current eigenspace out of data matrix
    PB = B - B.dot(U_a.T).dot(U_a)
    # orthogonalise the previous projection using QR
    B_tilde = np.linalg.qr(PB.T)[0].T

    # form R matrix: the old scatter weighted by f is that of the singular
    # values scaled by sqrt(f)
    S_a = np.diag(np.sqrt(f) * s_a)
    R = np.hstack(
        (
            np.vstack((S_a, B.dot(U_a.T))),
            np.vstack(
                (
                    np.zeros((S_a.shape[0], B_tilde.shape[0]), dtype=B.dtype),
                    PB.dot(B_tilde.T),
                )
            ),
        )
    )

    # compute SVD of R
    U_tilde, s_tilde, Vt_tilde = np.linalg.svd(R)

    # compute new eigenvalues
    l = s_tilde**2 / (n - 1)
    # keep only positive eigenvalues within tolerance (relative to the largest
    # one, as pca does)
    l = l[l > l.max(initial=0.0) * eps]

    U = Vt_tilde.dot(np.vstack((U_a, B_tilde)))[: len(l), :]

    return U, l, m
