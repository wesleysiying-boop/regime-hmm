"""Thin yfinance wrapper for case-study notebooks.

This is a convenience for the example scripts and notebooks — production
research pipelines should plug in a paid data feed.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def load_yahoo(
    symbol: str,
    start: str | datetime,
    end: str | datetime,
    interval: str = "1d",
) -> pd.DataFrame:
    """Return a DataFrame with columns: open, high, low, close, volume."""
    try:
        import yfinance as yf  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("yfinance not installed. Install via: pip install -e '.[data]'") from exc

    raw = yf.download(
        symbol,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"No data returned for {symbol}")
    df = raw if not isinstance(raw.columns, pd.MultiIndex) else raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index)
    out: pd.DataFrame = df.dropna()
    return out
