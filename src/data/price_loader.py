# src/data/price_loader.py

import os
import pandas as pd
import yfinance as yf
import warnings


DATA_DIR = "data/raw"


def _get_cache_path(ticker: str) -> str:
    return os.path.join(DATA_DIR, f"{ticker}.csv")


def _load_from_csv(cache_path: str) -> pd.DataFrame:
    """
    Load cached CSV assuming:
    - first column is date-like index
    - adj_close column exists
    - prices must be numeric
    """

    df = pd.read_csv(cache_path, index_col=0)

    # Parse index as datetime
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df.index = pd.to_datetime(df.index, errors="coerce")

    df = df[~df.index.isna()]
    df.index.name = "date"
    df.sort_index(inplace=True)

    # Normalize adjusted close column
    if "adj_close" not in df.columns:
        if "Adj Close" in df.columns:
            df.rename(columns={"Adj Close": "adj_close"}, inplace=True)
        else:
            raise ValueError(
                f"adj_close column not found in {cache_path}. "
                f"Found columns: {list(df.columns)}"
            )

    # 🔒 FORCE numeric prices
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
    df = df.dropna(subset=["adj_close"])

    if df.empty:
        raise ValueError(
            f"No valid numeric price data after cleaning: {cache_path}"
        )

    return df[["adj_close"]]



def load_daily_adjusted_close(
    ticker: str,
    start_date: str = "2005-01-01",
    end_date: str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load daily adjusted close prices for a single ticker.
    Disk-cached. Robust to Yahoo CSV quirks.
    """

    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = _get_cache_path(ticker)

    # ---------- Load from cache ----------
    if os.path.exists(cache_path) and not force_refresh:
        return _load_from_csv(cache_path)

    # ---------- Download ----------
    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}")

    if "Adj Close" not in data.columns:
        raise ValueError(f"Adjusted Close not found for ticker {ticker}")

    df = (
        data[["Adj Close"]]
        .rename(columns={"Adj Close": "adj_close"})
        .dropna()
        .copy()
    )

    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.sort_index(inplace=True)

    if df.shape[0] < 252:
        raise ValueError(
            f"Not enough data for {ticker}: only {df.shape[0]} rows"
        )

    df.to_csv(cache_path)

    return df
