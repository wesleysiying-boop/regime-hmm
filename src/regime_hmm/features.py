"""Financial feature extractors.

Univariate close prices alone are not enough to separate "bull" from "chop"
— both can look like flat returns. The features here are the joint inputs
that let an HMM actually distinguish regimes:

* `log_returns`            — primary signal, units of σ-per-bar.
* `realized_vol`           — rolling std of log returns; high-vol regimes
                             cluster persistently.
* `drawdown_depth`         — distance from rolling peak; bear regimes spend
                             time deep below local highs.
* `volume_zscore`          — distribution shift in attention / liquidity.
* `momentum`               — slow trend signal.

All extractors return finite-only arrays; any leading NaNs from the
windowed computations are dropped, and the function returns the index
range that survived so callers can align with their original timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FeatureSet:
    """Aligned feature matrix + the index of bars it was computed on."""

    X: FloatArray
    index: pd.DatetimeIndex
    columns: list[str]


def log_returns(close: pd.Series) -> pd.Series:
    out: pd.Series = np.log(close).diff().rename("log_return")
    return out


def realized_vol(close: pd.Series, window: int = 21, periods_per_year: int = 252) -> pd.Series:
    out: pd.Series = (log_returns(close).rolling(window).std() * np.sqrt(periods_per_year)).rename(
        "realized_vol"
    )
    return out


def drawdown_depth(close: pd.Series, window: int = 252) -> pd.Series:
    """Negative — distance below the rolling-max close."""
    rolling_max = close.rolling(window, min_periods=1).max()
    return (close / rolling_max - 1.0).rename("drawdown")


def volume_zscore(volume: pd.Series, window: int = 63) -> pd.Series:
    mu = volume.rolling(window).mean()
    sd = volume.rolling(window).std()
    return ((volume - mu) / sd).rename("volume_z")


def momentum(close: pd.Series, lookback: int = 63) -> pd.Series:
    return (close / close.shift(lookback) - 1.0).rename("momentum")


def build_default_features(
    close: pd.Series,
    volume: pd.Series | None = None,
    *,
    vol_window: int = 21,
    dd_window: int = 252,
    vol_z_window: int = 63,
    mom_window: int = 63,
) -> FeatureSet:
    """Stack the standard regime-detection features into a (T, d) matrix."""
    cols = {
        "log_return": log_returns(close),
        "realized_vol": realized_vol(close, vol_window),
        "drawdown": drawdown_depth(close, dd_window),
        "momentum": momentum(close, mom_window),
    }
    if volume is not None:
        cols["volume_z"] = volume_zscore(volume, vol_z_window)

    df = pd.concat(cols.values(), axis=1)
    df.columns = list(cols.keys())
    df = df.dropna()
    if df.empty:
        raise ValueError("Feature matrix is empty after dropping NaNs — input series too short")

    return FeatureSet(
        X=df.to_numpy(dtype=np.float64),
        index=pd.DatetimeIndex(df.index),
        columns=list(df.columns),
    )
