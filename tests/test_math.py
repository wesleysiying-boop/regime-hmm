"""Log-space utility tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from regime_hmm._math import emission_log_likelihoods, gaussian_logpdf, log_normalize


def test_log_normalize_sums_to_one_in_linear_space() -> None:
    rng = np.random.default_rng(0)
    log_x = rng.normal(size=(5, 4))
    out = np.exp(log_normalize(log_x, axis=-1))
    assert np.allclose(out.sum(axis=-1), 1.0)


def test_log_normalize_handles_extreme_values() -> None:
    log_x = np.array([1000.0, 1001.0, 999.0])
    out = np.exp(log_normalize(log_x, axis=-1))
    # Should equal softmax([0, 1, -1]) — invariant to additive shift.
    expected = np.exp([0.0, 1.0, -1.0]) / np.exp([0.0, 1.0, -1.0]).sum()
    assert np.allclose(out, expected)


def test_gaussian_logpdf_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    d = 3
    mean = rng.normal(size=d)
    A = rng.normal(size=(d, d))
    cov = A @ A.T + np.eye(d)
    X = rng.multivariate_normal(mean, cov, size=100)

    ours = gaussian_logpdf(X, mean, cov, cov_reg=0.0)
    theirs = multivariate_normal.logpdf(X, mean=mean, cov=cov)
    assert np.allclose(ours, theirs, atol=1e-8)


def test_emission_log_likelihoods_shape() -> None:
    rng = np.random.default_rng(0)
    K, T, d = 3, 50, 2
    means = rng.normal(size=(K, d))
    covs = np.array([np.eye(d) for _ in range(K)])
    X = rng.normal(size=(T, d))
    out = emission_log_likelihoods(X, means, covs)
    assert out.shape == (T, K)
    assert np.isfinite(out).all()


def test_gaussian_logpdf_handles_singular_cov_via_ridge() -> None:
    """A near-singular covariance should not raise — the ridge should fix it."""
    d = 2
    mean = np.zeros(d)
    cov = np.zeros((d, d))  # exactly singular
    X = np.array([[1.0, 1.0], [0.5, -0.5]])
    out = gaussian_logpdf(X, mean, cov, cov_reg=1e-6)
    assert np.isfinite(out).all()
