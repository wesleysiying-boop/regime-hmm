"""Gaussian-emission Hidden Markov Model.

Implements forward-backward, Viterbi, and Baum-Welch EM in log-space.
sklearn-style API: ``fit``, ``predict``, ``predict_proba``, ``score``,
``sample``.

Notation throughout:
    T = sequence length
    K = number of hidden states
    d = observation dimension
    π ∈ R^K           initial state distribution
    A ∈ R^{K x K}     transition matrix, A[i,j] = P(q_{t+1}=j | q_t=i)
    μ_k ∈ R^d         emission mean for state k
    Σ_k ∈ R^{d x d}   emission covariance for state k

The log-space forward recursion (Rabiner 1989, eq. 19) is:

    log α[0, k]  = log π_k + log p(x_0 | k)
    log α[t, k]  = logsumexp_j (log α[t-1, j] + log A[j, k]) + log p(x_t | k)

The backward, Viterbi, and EM updates are derived analogously.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from regime_hmm._math import emission_log_likelihoods, log_normalize

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]


@dataclass(slots=True)
class HMMFitResult:
    """Outcome of one EM run — returned per restart for diagnostic purposes."""

    log_likelihood: float
    n_iter: int
    converged: bool
    log_likelihood_history: list[float]
    initial_probabilities: FloatArray
    transition_matrix: FloatArray
    means: FloatArray
    covariances: FloatArray


class GaussianHMM:
    """Hidden Markov Model with Gaussian emissions.

    Parameters
    ----------
    n_states
        Number of hidden states (K).
    n_restarts
        Number of random EM restarts; the fit with the highest final
        log-likelihood wins. Baum-Welch is only locally optimal, so
        ``n_restarts >= 5`` is recommended for any serious work.
    max_iter
        Maximum EM iterations per restart.
    tol
        Convergence threshold on the log-likelihood improvement.
    cov_reg
        Ridge added to each state's covariance during evaluation to keep it
        positive-definite when EM produces a near-singular update.
    random_state
        Seed for reproducibility. Each restart uses a different sub-stream.
    """

    def __init__(
        self,
        n_states: int = 2,
        *,
        n_restarts: int = 5,
        max_iter: int = 100,
        tol: float = 1e-4,
        cov_reg: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        if n_states < 1:
            raise ValueError("n_states must be >= 1")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.cov_reg = cov_reg
        self.random_state = random_state

        # Fitted parameters — populated by fit().
        self.initial_probabilities_: FloatArray | None = None
        self.transition_matrix_: FloatArray | None = None
        self.means_: FloatArray | None = None
        self.covariances_: FloatArray | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.log_likelihood_: float = -np.inf
        self.fit_results_: list[HMMFitResult] = []

    # ------------------------------------------------------------------ public
    def fit(self, X: FloatArray) -> GaussianHMM:
        """Fit the model with multi-restart Baum-Welch EM."""
        X = self._validate_X(X)
        rng = np.random.default_rng(self.random_state)
        best: HMMFitResult | None = None
        results: list[HMMFitResult] = []

        for _ in range(max(1, self.n_restarts)):
            sub_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
            try:
                result = self._em(X, sub_rng)
            except np.linalg.LinAlgError:
                # Pathological init produced a singular covariance — skip.
                continue
            results.append(result)
            if best is None or result.log_likelihood > best.log_likelihood:
                best = result

        if best is None:  # pragma: no cover - extremely unlikely
            raise RuntimeError("All EM restarts failed; check input data.")

        self.fit_results_ = results
        self.initial_probabilities_ = best.initial_probabilities
        self.transition_matrix_ = best.transition_matrix
        self.means_ = best.means
        self.covariances_ = best.covariances
        self.n_iter_ = best.n_iter
        self.converged_ = best.converged
        self.log_likelihood_ = best.log_likelihood
        return self

    def predict(self, X: FloatArray) -> IntArray:
        """Most-likely state sequence (Viterbi decoding)."""
        means, covariances, _, _ = self._fitted_params()
        X = self._validate_X(X)
        log_emit = emission_log_likelihoods(X, means, covariances, cov_reg=self.cov_reg)
        return self._viterbi(log_emit)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Posterior state probabilities ``γ[t, k] = P(q_t = k | X)``."""
        means, covariances, _, _ = self._fitted_params()
        X = self._validate_X(X)
        log_emit = emission_log_likelihoods(X, means, covariances, cov_reg=self.cov_reg)
        log_alpha = self._forward(log_emit)
        log_beta = self._backward(log_emit)
        log_gamma = log_normalize(log_alpha + log_beta, axis=1)
        return np.exp(log_gamma)

    def score(self, X: FloatArray) -> float:
        """Log-likelihood ``log P(X | θ̂)``."""
        means, covariances, _, _ = self._fitted_params()
        X = self._validate_X(X)
        log_emit = emission_log_likelihoods(X, means, covariances, cov_reg=self.cov_reg)
        log_alpha = self._forward(log_emit)
        return float(logsumexp(log_alpha[-1]))

    def sample(self, n: int, *, random_state: int | None = None) -> tuple[FloatArray, IntArray]:
        """Generate ``n`` observations from the fitted model.

        Returns ``(X, states)`` where ``states`` is the ground-truth state
        sequence used to draw each observation.
        """
        means, covariances, pi, A = self._fitted_params()
        rng = np.random.default_rng(random_state)
        K = self.n_states
        d = means.shape[1]

        states = np.empty(n, dtype=np.int_)
        X = np.empty((n, d), dtype=np.float64)

        states[0] = rng.choice(K, p=pi)
        X[0] = rng.multivariate_normal(means[states[0]], covariances[states[0]])
        for t in range(1, n):
            states[t] = rng.choice(K, p=A[states[t - 1]])
            X[t] = rng.multivariate_normal(means[states[t]], covariances[states[t]])
        return X, states

    # ----------------------------------------------------------------- private
    def _em(self, X: FloatArray, rng: np.random.Generator) -> HMMFitResult:
        K = self.n_states
        T = X.shape[0]

        log_pi, log_A, means, covariances = self._initialize(X, rng)
        log_likelihoods: list[float] = []
        prev_ll = -np.inf
        converged = False
        it = 0

        for it in range(1, self.max_iter + 1):
            log_emit = emission_log_likelihoods(X, means, covariances, cov_reg=self.cov_reg)

            # E-step.
            log_alpha = self._forward_with(log_pi, log_A, log_emit)
            log_beta = self._backward_with(log_A, log_emit)
            ll = float(logsumexp(log_alpha[-1]))
            log_likelihoods.append(ll)

            log_gamma = log_normalize(log_alpha + log_beta, axis=1)
            # ξ[t, i, j] = α[t, i] + log A[i, j] + log emit[t+1, j] + β[t+1, j] - log P(X)
            log_xi_unnorm = (
                log_alpha[:-1, :, None]
                + log_A[None, :, :]
                + log_emit[1:, None, :]
                + log_beta[1:, None, :]
            )
            # Normalize per-t over (i, j).
            log_xi = log_xi_unnorm - logsumexp(
                log_xi_unnorm.reshape(T - 1, K * K), axis=1, keepdims=True
            ).reshape(T - 1, 1, 1)

            # Convergence check.
            if it > 1 and abs(ll - prev_ll) < self.tol:
                converged = True
                break
            prev_ll = ll

            # M-step.
            gamma = np.exp(log_gamma)  # (T, K)
            xi = np.exp(log_xi)  # (T-1, K, K)

            log_pi = np.log(np.maximum(gamma[0], 1e-300))

            # Transition: A[i, j] = Σ_t ξ[t, i, j] / Σ_t γ[t, i] (excluding t=T-1).
            num = xi.sum(axis=0)  # (K, K)
            den = gamma[:-1].sum(axis=0)[:, None]  # (K, 1)
            A_new = num / np.maximum(den, 1e-300)
            A_new = A_new / A_new.sum(axis=1, keepdims=True)
            log_A = np.log(np.maximum(A_new, 1e-300))

            # Emissions: weighted by γ[t, k].
            gamma_sum = gamma.sum(axis=0)  # (K,)
            means = (gamma.T @ X) / np.maximum(gamma_sum, 1e-300)[:, None]
            for k in range(K):
                diff = X - means[k]
                covariances[k] = (gamma[:, k][:, None] * diff).T @ diff / max(gamma_sum[k], 1e-300)

        return HMMFitResult(
            log_likelihood=log_likelihoods[-1] if log_likelihoods else -np.inf,
            n_iter=it,
            converged=converged,
            log_likelihood_history=log_likelihoods,
            initial_probabilities=np.exp(log_pi),
            transition_matrix=np.exp(log_A),
            means=means,
            covariances=covariances,
        )

    def _initialize(
        self,
        X: FloatArray,
        rng: np.random.Generator,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        K = self.n_states
        T = X.shape[0]

        # Uniform initial / transition with small jitter to break symmetry.
        log_pi = np.log(np.full(K, 1.0 / K) + rng.uniform(0, 0.05, size=K))
        log_pi = log_pi - logsumexp(log_pi)
        A = np.full((K, K), 1.0 / K) + rng.uniform(0, 0.05, size=(K, K))
        A = A / A.sum(axis=1, keepdims=True)
        log_A = np.log(A)

        # Means: K random distinct rows from X.
        idx = rng.choice(T, size=K, replace=(T < K))
        means = X[idx].copy()

        # Covariances: full sample cov, scaled down a bit for each state.
        sample_cov = np.cov(X, rowvar=False, ddof=1)
        if sample_cov.ndim == 0:
            sample_cov = np.array([[float(sample_cov)]])
        covariances = np.repeat(sample_cov[None, :, :], K, axis=0).astype(np.float64)
        return log_pi, log_A, means, covariances

    def _forward(self, log_emit: FloatArray) -> FloatArray:
        _, _, pi, A = self._fitted_params()
        return self._forward_with(np.log(pi), np.log(A), log_emit)

    def _backward(self, log_emit: FloatArray) -> FloatArray:
        _, _, _, A = self._fitted_params()
        return self._backward_with(np.log(A), log_emit)

    @staticmethod
    def _forward_with(log_pi: FloatArray, log_A: FloatArray, log_emit: FloatArray) -> FloatArray:
        T, K = log_emit.shape
        log_alpha = np.empty((T, K), dtype=np.float64)
        log_alpha[0] = log_pi + log_emit[0]
        for t in range(1, T):
            # log α[t, k] = logsumexp_j (log α[t-1, j] + log A[j, k]) + log emit[t, k]
            log_alpha[t] = logsumexp(log_alpha[t - 1, :, None] + log_A, axis=0) + log_emit[t]
        return log_alpha

    @staticmethod
    def _backward_with(log_A: FloatArray, log_emit: FloatArray) -> FloatArray:
        T, K = log_emit.shape
        log_beta = np.empty((T, K), dtype=np.float64)
        log_beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(
                log_A + log_emit[t + 1, None, :] + log_beta[t + 1, None, :], axis=1
            )
        return log_beta

    def _viterbi(self, log_emit: FloatArray) -> IntArray:
        T, K = log_emit.shape
        _, _, pi, A = self._fitted_params()
        log_pi = np.log(pi)
        log_A = np.log(A)

        delta = np.empty((T, K), dtype=np.float64)
        psi = np.empty((T, K), dtype=np.int_)
        delta[0] = log_pi + log_emit[0]
        psi[0] = 0

        for t in range(1, T):
            scores = delta[t - 1, :, None] + log_A  # (K_prev, K_curr)
            psi[t] = scores.argmax(axis=0)
            delta[t] = scores.max(axis=0) + log_emit[t]

        path = np.empty(T, dtype=np.int_)
        path[-1] = int(delta[-1].argmax())
        for t in range(T - 2, -1, -1):
            path[t] = int(psi[t + 1, path[t + 1]])
        return path

    # ------------------------------------------------------------------ utils
    def _validate_X(self, X: FloatArray) -> FloatArray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim != 2:
            raise ValueError(f"X must be 1-D or 2-D; got shape {arr.shape}")
        if arr.shape[0] < 2:
            raise ValueError("Need at least 2 observations")
        if not np.isfinite(arr).all():
            raise ValueError("X contains non-finite values")
        return arr

    def _check_fitted(self) -> None:
        if self.means_ is None:
            raise RuntimeError("Model has not been fit yet — call fit(X) first.")

    def _fitted_params(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Narrow the optional fitted attributes for type checkers."""
        if (
            self.means_ is None
            or self.covariances_ is None
            or self.initial_probabilities_ is None
            or self.transition_matrix_ is None
        ):
            raise RuntimeError("Model has not been fit yet — call fit(X) first.")
        return self.means_, self.covariances_, self.initial_probabilities_, self.transition_matrix_
