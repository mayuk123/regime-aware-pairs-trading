import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from typing import Dict, Union

from src.data.price_loader import load_daily_adjusted_close


def align_price_series(
    ticker_x: str,
    ticker_y: str,
    min_overlap_days: int = 252,
) -> pd.DataFrame:
    """
    Load and align two price series on common dates.
    """

    df_x = load_daily_adjusted_close(ticker_x)
    df_y = load_daily_adjusted_close(ticker_y)

    df = pd.concat(
        [df_x["adj_close"], df_y["adj_close"]],
        axis=1,
        join="inner",
    )
    df.columns = ["x", "y"]

    if df.shape[0] < min_overlap_days:
        raise ValueError("Not enough overlapping data")

    return df


def engle_granger_test(
    x: Union[str, pd.Series],
    y: Union[str, pd.Series],
    min_overlap_days: int = 252,
    preloaded: bool = False,
) -> Dict:
    """
    Perform Engle–Granger cointegration test.

    Supports:
    - ticker inputs (full history)
    - preloaded series (rolling windows)
    """

    # ---- Load or use provided data ----
    if preloaded:
        df = pd.concat([x, y], axis=1)
        df.columns = ["x", "y"]
    else:
        df = align_price_series(x, y, min_overlap_days)

    if df.shape[0] < min_overlap_days:
        raise ValueError("Not enough data for cointegration test")

    # ---- Step 1: OLS regression (x ~ y) ----
    y_dep = df["x"]
    X = sm.add_constant(df["y"])
    model = sm.OLS(y_dep, X).fit()

    hedge_ratio = model.params["y"]
    intercept = model.params["const"]

    # ---- Step 2: residuals (spread) ----
    residuals = y_dep - (intercept + hedge_ratio * df["y"])

    # ---- Step 3: ADF test on residuals ----
    adf_stat, p_value, _, _, crit_values, _ = adfuller(residuals)

    return {
        "hedge_ratio": hedge_ratio,
        "intercept": intercept,
        "adf_stat": adf_stat,
        "p_value": p_value,
        "critical_values": crit_values,
        "n_obs": len(residuals),
    }
