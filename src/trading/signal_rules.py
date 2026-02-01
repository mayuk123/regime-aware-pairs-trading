# src/trading/signal_rules.py

import pandas as pd
from typing import Dict


def generate_pair_signals(
    zscore: pd.Series,
    half_life: float,
    z_entry: float = 2.0,
    z_exit: float = 0.5,
    z_stop: float = 4.0,
) -> pd.DataFrame:
    """
    Generate trading signals for a pair based on z-score.
    """

    position = 0
    entry_date = None
    signals = []

    max_holding_days = int(2 * half_life) if half_life > 0 else 0

    for date, z in zscore.items():

        # ---- No position ----
        if position == 0:
            if z <= -z_entry:
                position = 1   # long spread
                entry_date = date
            elif z >= z_entry:
                position = -1  # short spread
                entry_date = date

        # ---- Long spread ----
        elif position == 1:
            holding_days = (date - entry_date).days

            if z >= -z_exit or z <= -z_stop or holding_days > max_holding_days:
                position = 0
                entry_date = None

        # ---- Short spread ----
        elif position == -1:
            holding_days = (date - entry_date).days

            if z <= z_exit or z >= z_stop or holding_days > max_holding_days:
                position = 0
                entry_date = None

        signals.append(position)

    return pd.DataFrame(
        {
            "zscore": zscore,
            "position": signals,
        }
    )
