# src/research/pair_correlation.py

import numpy as np
import pandas as pd
from itertools import combinations
from typing import List, Tuple

from src.data.price_loader import load_daily_adjusted_close


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Compute daily log returns from adjusted close prices.
    """
    return np.log(df["adj_close"]).diff().dropna()


def compute_pairwise_correlations(
    tickers: List[str],
    min_overlap_days: int = 252,
    corr_threshold: float = 0.7,
) -> List[Tuple[str, str, float]]:
    """
    Compute return correlations for all ticker pairs
    and return those exceeding the threshold.

    Returns
    -------
    List of tuples:
        (ticker_1, ticker_2, correlation)
    """

    results = []

    for t1, t2 in combinations(tickers, 2):

        df1 = load_daily_adjusted_close(t1)
        df2 = load_daily_adjusted_close(t2)

        r1 = compute_log_returns(df1)
        r2 = compute_log_returns(df2)

        # Align on common dates
        joined = pd.concat([r1, r2], axis=1, join="inner")
        joined.columns = ["r1", "r2"]

        if joined.shape[0] < min_overlap_days:
            continue

        corr = joined["r1"].corr(joined["r2"])

        if corr is None or np.isnan(corr):
            continue

        if abs(corr) >= corr_threshold:
            results.append((t1, t2, float(corr)))

    # Sort by absolute correlation descending
    results.sort(key=lambda x: abs(x[2]), reverse=True)

    return results
