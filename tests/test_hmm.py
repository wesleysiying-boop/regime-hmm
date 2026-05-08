"""Gaussian HMM tests — synthetic data, parameter recovery, EM correctness."""

from __future__ import annotations

import numpy as np
import pytest

from regime_hmm import GaussianHMM


@pytest.fixture
def true_2state_model() -> GaussianHMM:
    """A two-state model with very different means — easy recovery."""
    m = GaussianHMM(n_states=2, random_state=0)
    m.initial_probabilities_ = np.array([0.5, 0.5])
    m.transition_matrix_ = np.array([[0.95, 0.05], [0.05, 0.95]])
    m.means_ = np.array([[-1.0], [1.0]])
    m.covariances_ = np.array([[[0.1]], [[0.1]]])
    return m


def test_sample_shapes(true_2state_model: GaussianHMM) -> None:
    X, states = true_2state_model.sample(500, random_state=0)
    assert X.shape == (500, 1)
    assert states.shape == (500,)
    assert set(states.tolist()).issubset({0, 1})


def test_score_returns_finite_log_likelihood(true_2state_model: GaussianHMM) -> None:
    X, _ = true_2state_model.sample(500, random_state=0)
    ll = true_2state_model.score(X)
    assert np.isfinite(ll)
    assert ll < 0.0  # log-likelihood of continuous data is negative


def test_predict_proba_rows_sum_to_one(true_2state_model: GaussianHMM) -> None:
    X, _ = true_2state_model.sample(200, random_state=0)
    gamma = true_2state_model.predict_proba(X)
    assert gamma.shape == (200, 2)
    assert np.allclose(gamma.sum(axis=1), 1.0)


def test_viterbi_recovers_states_when_means_are_far_apart(
    true_2state_model: GaussianHMM,
) -> None:
    """With well-separated emissions, Viterbi should match the truth almost everywhere."""
    X, true_states = true_2state_model.sample(1000, random_state=0)
    decoded = true_2state_model.predict(X)
    accuracy = (decoded == true_states).mean()
    assert accuracy > 0.95


def test_em_recovers_parameters_from_synthetic(true_2state_model: GaussianHMM) -> None:
    """Fit a fresh model on data sampled from a known one — params should be close."""
    X, _ = true_2state_model.sample(2000, random_state=0)

    fitted = GaussianHMM(n_states=2, n_restarts=4, max_iter=100, random_state=0)
    fitted.fit(X)

    # Means should match (modulo state permutation — sort to compare).
    sorted_true = np.sort(true_2state_model.means_.flatten())
    sorted_fit = np.sort(fitted.means_.flatten())
    assert np.allclose(sorted_true, sorted_fit, atol=0.15)


def test_em_log_likelihood_monotonically_increases() -> None:
    """Baum-Welch is guaranteed to never decrease the log-likelihood."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 1))
    model = GaussianHMM(n_states=3, n_restarts=1, max_iter=30, random_state=0)
    model.fit(X)
    history = model.fit_results_[0].log_likelihood_history
    diffs = np.diff(history)
    # Allow tiny numerical decreases below 1e-6.
    assert (diffs > -1e-6).all(), f"likelihood decreased: {diffs.min()}"


def test_predict_before_fit_raises() -> None:
    model = GaussianHMM(n_states=2)
    with pytest.raises(RuntimeError, match="not been fit"):
        model.predict(np.array([[1.0], [2.0]]))


def test_invalid_input_shape_raises() -> None:
    model = GaussianHMM(n_states=2, n_restarts=1, max_iter=5, random_state=0)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        model.fit(np.zeros((2, 2, 2)))


def test_short_input_raises() -> None:
    model = GaussianHMM(n_states=2, n_restarts=1, max_iter=5, random_state=0)
    with pytest.raises(ValueError, match="at least 2"):
        model.fit(np.array([[1.0]]))


def test_non_finite_input_raises() -> None:
    model = GaussianHMM(n_states=2, n_restarts=1, max_iter=5, random_state=0)
    with pytest.raises(ValueError, match="non-finite"):
        model.fit(np.array([[1.0], [float("nan")]]))


def test_multivariate_fit_smoke() -> None:
    rng = np.random.default_rng(0)
    means = np.array([[-2.0, -2.0], [2.0, 2.0]])
    covs = np.array([np.eye(2) * 0.3, np.eye(2) * 0.3])
    X_parts = []
    state = 0
    for _ in range(800):
        if rng.random() < 0.05:
            state = 1 - state
        X_parts.append(rng.multivariate_normal(means[state], covs[state]))
    X = np.array(X_parts)

    model = GaussianHMM(n_states=2, n_restarts=3, max_iter=80, random_state=0)
    model.fit(X)
    assert model.means_.shape == (2, 2)
    assert model.covariances_.shape == (2, 2, 2)
    assert np.isfinite(model.log_likelihood_)
