# src/research/spread_diagnostics.py

import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Dict


def compute_spread(
    prices: pd.DataFrame,
    hedge_ratio: float,
    intercept: float,
) -> pd.Series:
    """
    Compute spread: x - (alpha + beta * y)
    """
    return prices["x"] - (intercept + hedge_ratio * prices["y"])


def estimate_half_life(spread: pd.Series) -> float:
    """
    Estimate half-life of mean reversion using AR(1):
    Δs_t = φ s_{t-1} + ε_t
    """

    spread_lag = spread.shift(1).dropna()
    spread_delta = spread.diff().dropna()

    spread_lag = spread_lag.loc[spread_delta.index]

    X = sm.add_constant(spread_lag.values)
    model = sm.OLS(spread_delta.values, X).fit()

    phi = model.params[1]

    if phi >= 0:
        half_life = np.inf
    else:
        half_life = -np.log(2) / phi

    return float(half_life)


def spread_diagnostics(
    prices: pd.DataFrame,
    hedge_ratio: float,
    intercept: float,
) -> Dict:
    """
    Compute spread diagnostics.
    """

    spread = compute_spread(prices, hedge_ratio, intercept)

    mean = spread.mean()
    std = spread.std()

    if std == 0 or np.isnan(std):
        raise ValueError("Invalid spread variance")

    zscore = (spread - mean) / std

    half_life = estimate_half_life(spread)

    return {
        "spread_mean": mean,
        "spread_std": std,
        "half_life": half_life,
        "latest_zscore": zscore.iloc[-1],
        "n_obs": len(spread),
    }
