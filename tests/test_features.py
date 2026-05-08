"""Feature extractor tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime_hmm.features import (
    build_default_features,
    drawdown_depth,
    log_returns,
    momentum,
    realized_vol,
    volume_zscore,
)


@pytest.fixture
def synthetic_close() -> pd.Series:
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, size=500)
    prices = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    return pd.Series(prices, index=idx, name="close")


def test_log_returns_first_value_is_nan(synthetic_close: pd.Series) -> None:
    out = log_returns(synthetic_close)
    assert np.isnan(out.iloc[0])
    assert np.isfinite(out.iloc[1:]).all()


def test_realized_vol_window_introduces_leading_nans(synthetic_close: pd.Series) -> None:
    out = realized_vol(synthetic_close, window=21)
    assert out.iloc[:21].isna().any()
    assert np.isfinite(out.iloc[30:]).all()


def test_drawdown_depth_is_non_positive(synthetic_close: pd.Series) -> None:
    dd = drawdown_depth(synthetic_close, window=63)
    assert (dd.dropna() <= 1e-12).all()


def test_momentum_known_value() -> None:
    s = pd.Series([100.0, 110.0, 121.0, 133.1])
    out = momentum(s, lookback=2)
    # mom[2] = 121/100 - 1 = 0.21
    assert out.iloc[2] == pytest.approx(0.21)


def test_volume_zscore_centered_around_zero() -> None:
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(1_000_000, 100_000, size=500))
    z = volume_zscore(s, window=63).dropna()
    assert abs(z.mean()) < 0.5  # rough centering check


def test_build_default_features_returns_clean_matrix(synthetic_close: pd.Series) -> None:
    fs = build_default_features(synthetic_close)
    assert fs.X.shape[1] == 4  # log_return, realized_vol, drawdown, momentum
    assert np.isfinite(fs.X).all()
    assert len(fs.index) == fs.X.shape[0]


def test_build_default_features_with_volume(synthetic_close: pd.Series) -> None:
    rng = np.random.default_rng(0)
    volume = pd.Series(rng.normal(1e6, 1e5, size=len(synthetic_close)), index=synthetic_close.index)
    fs = build_default_features(synthetic_close, volume=volume)
    assert fs.X.shape[1] == 5
    assert "volume_z" in fs.columns
