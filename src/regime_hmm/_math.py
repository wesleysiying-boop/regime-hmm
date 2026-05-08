"""Numerical utilities for log-space HMM computations.

Every recursion in `hmm.py` runs on log-likelihoods so that long sequences
don't underflow. The helpers here are the small set of log-space operations
the recursions need.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

FloatArray = npt.NDArray[np.float64]
NEG_INF = -np.inf


def log_normalize(log_x: FloatArray, axis: int | None = -1) -> FloatArray:
    """Return ``log(x / sum(x))`` computed in log-space along `axis`."""
    z = logsumexp(log_x, axis=axis, keepdims=True)
    out: FloatArray = log_x - z
    return out


def log_matvec(log_A: FloatArray, log_v: FloatArray) -> FloatArray:
    """Compute ``log(A @ v)`` given ``log_A`` and ``log_v`` in log-space.

    For shapes ``log_A: (K, K)`` and ``log_v: (K,)`` the result is shape
    ``(K,)`` with ``out[i] = logsumexp_j (log_A[i, j] + log_v[j])``.
    """
    # Broadcast: (K, K) + (K,) -> (K, K), then logsumexp over j.
    out: FloatArray = logsumexp(log_A + log_v[None, :], axis=1)
    return out


def gaussian_logpdf(
    X: FloatArray,
    mean: FloatArray,
    cov: FloatArray,
    *,
    cov_reg: float = 1e-8,
) -> FloatArray:
    """Log-pdf of a multivariate Gaussian, evaluated at each row of ``X``.

    Uses Cholesky factorization for numerical stability. Returns shape
    ``(T,)`` for input ``X`` of shape ``(T, d)``. A small ridge
    ``cov_reg * I`` is added to ``cov`` to keep it positive-definite during
    EM updates that produce nearly-singular covariances.
    """
    d = X.shape[1]
    cov_pd = cov + cov_reg * np.eye(d)
    try:
        L = np.linalg.cholesky(cov_pd)
    except np.linalg.LinAlgError:
        # Larger ridge as a fallback.
        cov_pd = cov + max(cov_reg * 100, 1e-4) * np.eye(d)
        L = np.linalg.cholesky(cov_pd)

    diff = X - mean
    sol = np.linalg.solve(L, diff.T).T  # (T, d), L^{-1} (x-μ)
    quad = np.einsum("ti,ti->t", sol, sol)  # (x-μ)^T Σ^{-1} (x-μ)

    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    out: FloatArray = -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)
    return out


def emission_log_likelihoods(
    X: FloatArray,
    means: FloatArray,
    covariances: FloatArray,
    *,
    cov_reg: float = 1e-8,
) -> FloatArray:
    """Compute ``log p(x_t | q_t = k)`` for all ``t, k``.

    Returns shape ``(T, K)``. Vectorized over states by stacking; each state's
    log-pdf is computed independently, which is fine for small ``K``.
    """
    K = means.shape[0]
    T = X.shape[0]
    out = np.empty((T, K), dtype=np.float64)
    for k in range(K):
        out[:, k] = gaussian_logpdf(X, means[k], covariances[k], cov_reg=cov_reg)
    return out
