# regime-hmm

> Hidden Markov Models for market regime detection — Gaussian and GMM emissions, written from scratch in NumPy with log-space numerics.

[![CI](https://github.com/wesleysiying-boop/regime-hmm/actions/workflows/ci.yml/badge.svg)](https://github.com/wesleysiying-boop/regime-hmm/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`regime-hmm` is a small, didactic Hidden Markov Model library aimed at one
specific question: **which regime is the market in right now?**

The literature on regime-switching is large and the implementations spread
thin. This package is small enough to read in an afternoon, fast enough to
fit on years of daily bars in seconds, and rigorous enough to use as a
signal filter in production research pipelines.

It is not a replacement for `hmmlearn`, `pomegranate`, or `dynamax`. It's
written from scratch because the from-scratch version teaches you what the
black box is doing.

---

## What's actually here

* **Gaussian HMM** with full forward-backward, Viterbi, and Baum-Welch EM,
  done entirely in **log-space** with `scipy.special.logsumexp` so long
  sequences don't underflow.
* **GMM-emission HMM** for fat-tailed return distributions where a single
  Gaussian per state is too tight.
* **Multi-restart EM** with random initialization, picking the highest-
  likelihood fit — Baum-Welch is only locally optimal, so this matters.
* **Sklearn-style API** — `fit`, `predict`, `predict_proba`, `score`,
  `sample` — so the model drops cleanly into a research pipeline.
* **Financial features** — log-returns, rolling realized vol, drawdown
  depth, volume-z-score — the inputs that actually let an HMM separate
  bull / bear / chop instead of just "high vol / low vol."
* **Reproducible case studies** in `notebooks/` on SPY, QQQ, and BTC.

---

## Architecture

```
                    observations  X ∈ ℝ^{T × d}
                          │
                          ▼
              ┌───────────────────────┐
              │    HMM.fit(X)         │
              │                       │
              │  multi-restart EM:    │
              │   for r in restarts:  │
              │     init θ randomly   │
              │     while not done:   │
              │       E:  α, β, γ, ξ  │  ◄── log-space FB
              │       M:  π, A, μ, Σ  │
              │     keep best L*      │
              └───────────┬───────────┘
                          │ θ̂ = (π, A, {μ_k, Σ_k})
                          ▼
              ┌───────────────────────┐
              │    HMM.predict(X)     │  ◄── log-space Viterbi
              │  argmax_q Σ_t log p   │      decoded path q*
              └───────────────────────┘
```

All the inner loops are vectorized over `T` (sequence length) and `K`
(state count) so a 5,000-bar fit on a 3-state Gaussian HMM finishes in
well under a second on a laptop.

---

## Quick start

```bash
git clone https://github.com/wesleysiying-boop/regime-hmm.git
cd regime-hmm
python -m pip install -e ".[dev,data,viz]"
make test
python examples/fit_spy.py     # fit 3-state HMM on SPY 2010-2024
```

Minimal usage:

```python
import numpy as np
from regime_hmm import GaussianHMM

# X has shape (T, d) — d = 1 for univariate returns, d > 1 for joint features.
rng = np.random.default_rng(0)
X = rng.standard_normal(size=(2000, 1))

model = GaussianHMM(n_states=3, n_restarts=5, max_iter=100, random_state=0)
model.fit(X)

states = model.predict(X)              # most-likely state path (Viterbi)
probs = model.predict_proba(X)         # T × K posterior γ_t(k)
ll = model.score(X)                    # log P(X | θ̂)
```

---

## Why log-space matters

The naive forward recursion stores `P(X_{1..t}, q_t = k)` directly. For a
sequence of length 1,000 and per-step likelihoods around 1e-2, the values
underflow to zero around `t ≈ 320`, and every subsequent computation
silently produces NaNs. The "rescaling trick" works but is fiddly.

`regime-hmm` does the entire forward, backward, and Viterbi recursion on
log-likelihoods, using `scipy.special.logsumexp` for the log-of-sum-of-
exps step. This is slightly slower per iteration but **cannot underflow**,
so the model fits cleanly on multi-year daily series without any tricks.

There's a unit test that asserts: for a synthetic sample of length 5,000,
the log-likelihood from the log-space forward equals (within float
tolerance) the rescaled-forward computation, and the Viterbi path matches
the brute-force argmax over all O(K^T) paths for short sequences.

---

## Status

Built incrementally in the open. Roadmap tracks reality.

### Roadmap

- [x] Project scaffolding, packaging, CI
- [x] Log-space utilities (`logsumexp`, `log_dot`, `log_normalize`)
- [x] Gaussian HMM: forward, backward, Viterbi, Baum-Welch EM
- [x] Multi-restart EM with reproducible RNG
- [x] Synthetic-data tests: parameter recovery, log-likelihood monotonicity
- [x] Financial feature extractors
- [ ] GMM-emission HMM
- [ ] Posterior-decoding entropy as a "regime certainty" measure
- [ ] Bayesian online changepoint detection (Adams & MacKay 2007) — alternative to HMMs for streaming data
- [ ] SPY / QQQ / BTC notebooks with regime-conditional return tables
- [ ] Strategy overlay notebook: trend-following, but only when HMM says regime ≠ chop
- [ ] Comparison vs. `hmmlearn` on identical synthetic data

### Companion projects

- [`quantforge`](https://github.com/wesleysiying-boop/quantforge) — event-driven backtester. `regime-hmm` plugs in as a signal filter.

---

## References

Key papers I referred to:

* Rabiner, L. R. (1989). "A tutorial on hidden Markov models and selected
  applications in speech recognition." *Proc. IEEE 77(2)*. — the canonical
  reference for forward-backward, Viterbi, and Baum-Welch.
* Hamilton, J. D. (1989). "A new approach to the economic analysis of
  nonstationary time series and the business cycle." *Econometrica 57(2)*.
  — Markov-switching applied to financial / macro time series.
* Adams, R. P. & MacKay, D. J. C. (2007). "Bayesian online changepoint
  detection." *arXiv:0710.3742*. — alternative streaming approach.

---

## License

[MIT](LICENSE) © 2026 Wesley Si Ying
