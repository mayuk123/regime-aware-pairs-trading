import pandas as pd
from typing import List, Dict

from src.research.cointegration import align_price_series
from src.research.spread import compute_spread_and_zscore


def walk_forward_pairs(
    ticker_x: str,
    ticker_y: str,
    formation_days: int = 504,
    trading_days: int = 63,
    step_days: int = 63,
    z_entry: float = 2.0,
    z_exit: float = 0.5,
) -> List[Dict]:
    """
    Walk-forward simulation for a single pair.
    Returns list of trade events.
    """

    prices = align_price_series(ticker_x, ticker_y)
    dates = prices.index

    trades = []

    start = 0
    n = len(prices)

    while start + formation_days + trading_days <= n:
        # --- Formation period ---
        formation_slice = prices.iloc[start : start + formation_days]

        # Estimate hedge ratio on formation only
        y = formation_slice["x"]
        X = formation_slice["y"]

        beta = y.cov(X) / X.var()
        spread_mean = (y - beta * X).mean()
        spread_std = (y - beta * X).std()

        if spread_std == 0:
            start += step_days
            continue

        # --- Trading period ---
        trading_slice = prices.iloc[
            start + formation_days : start + formation_days + trading_days
        ]

        position = 0  # -1 short spread, +1 long spread

        for date, row in trading_slice.iterrows():
            spread = row["x"] - beta * row["y"]
            z = (spread - spread_mean) / spread_std

            if position == 0:
                if z > z_entry:
                    position = -1
                    trades.append(
                        {"date": date, "action": "SHORT", "z": z}
                    )
                elif z < -z_entry:
                    position = 1
                    trades.append(
                        {"date": date, "action": "LONG", "z": z}
                    )

            elif position == 1 and z > -z_exit:
                position = 0
                trades.append(
                    {"date": date, "action": "EXIT", "z": z}
                )

            elif position == -1 and z < z_exit:
                position = 0
                trades.append(
                    {"date": date, "action": "EXIT", "z": z}
                )

        start += step_days

    return trades
