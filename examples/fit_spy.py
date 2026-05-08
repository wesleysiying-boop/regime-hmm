"""Fit a 3-state Gaussian HMM on SPY daily returns and print regime stats.

Run:  python examples/fit_spy.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime_hmm import GaussianHMM, build_default_features
from regime_hmm.data import load_yahoo


def main() -> None:
    df = load_yahoo("SPY", start="2010-01-01", end="2024-12-31")
    fs = build_default_features(df["close"], volume=df["volume"])

    print(f"Loaded {len(df)} bars; feature matrix: {fs.X.shape}")

    model = GaussianHMM(n_states=3, n_restarts=8, max_iter=150, random_state=0)
    model.fit(fs.X)

    print(f"\nFit complete: log-likelihood = {model.log_likelihood_:,.2f}")
    print(f"Iterations:   {model.n_iter_} (converged: {model.converged_})")
    print(f"Restarts:     {len(model.fit_results_)}")

    states = model.predict(fs.X)
    returns = pd.Series(fs.X[:, 0], index=fs.index, name="log_return")

    print("\nState diagnostics:")
    print("=" * 60)
    for k in range(model.n_states):
        mask = states == k
        ann_ret = returns[mask].mean() * 252
        ann_vol = returns[mask].std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        share = mask.mean()
        print(
            f"  State {k}: occupancy={share:.1%}  ann_ret={ann_ret:>+7.2%}  "
            f"ann_vol={ann_vol:>6.2%}  sharpe={sharpe:>+5.2f}"
        )

    print("\nTransition matrix (rows: from, cols: to):")
    A = model.transition_matrix_
    for i in range(model.n_states):
        row = "  ".join(f"{A[i, j]:.3f}" for j in range(model.n_states))
        print(f"  state {i}:  {row}")

    print("\nMost recent 5 days, regime probabilities:")
    proba = model.predict_proba(fs.X[-5:])
    last_idx = fs.index[-5:]
    for ts, p in zip(last_idx, proba, strict=False):
        bars = "  ".join(f"S{k}={p[k]:.2f}" for k in range(model.n_states))
        print(f"  {ts.date()}  {bars}")


if __name__ == "__main__":
    main()
