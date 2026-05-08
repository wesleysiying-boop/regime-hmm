"""regime-hmm — Hidden Markov Models for market regime detection."""

from regime_hmm.features import (
    FeatureSet,
    build_default_features,
    drawdown_depth,
    log_returns,
    momentum,
    realized_vol,
    volume_zscore,
)
from regime_hmm.hmm import GaussianHMM, HMMFitResult

__version__ = "0.1.0"

__all__ = [
    "FeatureSet",
    "GaussianHMM",
    "HMMFitResult",
    "__version__",
    "build_default_features",
    "drawdown_depth",
    "log_returns",
    "momentum",
    "realized_vol",
    "volume_zscore",
]
