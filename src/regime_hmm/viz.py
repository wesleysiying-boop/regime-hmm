"""Regime overlay plot.

Takes a price series + decoded states and produces a price chart with the
background shaded by regime. Useful for sanity-checking "does the HMM
agree with what I'd label by eye?"
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

IntArray = npt.NDArray[np.int_]


def regime_overlay(
    price: pd.Series,
    states: IntArray,
    *,
    title: str = "Regime overlay",
    palette: list[str] | None = None,
    figsize: tuple[float, float] = (12, 4),
) -> object:
    """Plot price with regime-shaded background. Returns the matplotlib Figure.

    Requires the ``viz`` extras (``pip install -e '.[viz]'``).
    """
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from matplotlib.patches import Rectangle  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "matplotlib not installed. Install via: pip install -e '.[viz]'"
        ) from exc

    from itertools import pairwise  # noqa: PLC0415

    if len(price) != len(states):
        raise ValueError(f"price ({len(price)}) and states ({len(states)}) must align")

    if palette is None:
        palette = ["#3b82f6", "#f59e0b", "#ef4444", "#10b981", "#a855f7"]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(price.index, np.asarray(price.values), color="black", linewidth=1.0, label="price")

    n_states = int(states.max()) + 1
    # Shade contiguous runs of identical state.
    starts = [0, *(i for i in range(1, len(states)) if states[i] != states[i - 1]), len(states)]
    for s, e in pairwise(starts):
        k = int(states[s])
        ax.axvspan(price.index[s], price.index[e - 1], color=palette[k % len(palette)], alpha=0.15)

    handles = [
        Rectangle((0, 0), 1, 1, color=palette[k % len(palette)], alpha=0.4, label=f"state {k}")
        for k in range(n_states)
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9)
    ax.set_title(title)
    ax.set_ylabel("price")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    return fig
