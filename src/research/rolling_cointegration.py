# src/research/rolling_cointegration.py

import numpy as np
from typing import Dict, List

from src.research.cointegration import engle_granger_test, align_price_series
from src.utils.cache import load_cache, save_cache


def rolling_cointegration_test(
    ticker_x: str,
    ticker_y: str,
    window_days: int = 756,      # ~3 years
    step_days: int = 21,         # monthly step
    min_pass_ratio: float = 0.6,
    cache_days: int = 30,        # recompute monthly
) -> Dict:
    """
    Perform rolling Engle–Granger cointegration test with caching.

    Returns:
        {
          pass_ratio: float,
          is_active: bool,
          latest_p_value: float
        }
    """

    cache_key = f"rolling_coint_{ticker_x}_{ticker_y}_{window_days}_{step_days}"

    cached = load_cache(cache_key, max_age_days=cache_days)
    if cached is not None:
        return cached

    prices = align_price_series(ticker_x, ticker_y)
    n = len(prices)

    if n < window_days:
        result = {
            "pass_ratio": 0.0,
            "is_active": False,
            "latest_p_value": np.nan,
        }
        save_cache(cache_key, result)
        return result

    pass_flags: List[bool] = []
    latest_p_value = np.nan

    # ---- Rolling windows ----
    for start in range(0, n - window_days + 1, step_days):
        end = start + window_days
        window = prices.iloc[start:end]

        try:
            # IMPORTANT: use windowed data
            result = engle_granger_test(
                window["x"],
                window["y"],
                preloaded=True,          # see note below
            )
            pval = result["p_value"]
            pass_flags.append(pval < 0.05)
            latest_p_value = pval
        except Exception:
            pass_flags.append(False)

    pass_ratio = float(np.mean(pass_flags)) if pass_flags else 0.0

    result = {
        "pass_ratio": pass_ratio,
        "is_active": pass_ratio >= min_pass_ratio,
        "latest_p_value": latest_p_value,
    }

    save_cache(cache_key, result)
    return result
