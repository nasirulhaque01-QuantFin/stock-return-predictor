from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    aliases = {str(column).strip().lower(): column for column in data.columns}
    rename = {}
    for expected in REQUIRED_COLUMNS:
        source = aliases.get(expected.lower())
        if source is not None:
            rename[source] = expected
    data = data.rename(columns=rename)
    missing = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Price data are missing columns: {sorted(missing)}")
    data = data.loc[:, list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    data.index = pd.to_datetime(data.index, utc=True).tz_convert(None).normalize()
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data.dropna(subset=list(REQUIRED_COLUMNS))
    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be strictly positive")
    if (data["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    if len(data) < 500:
        raise ValueError("At least 500 daily observations are required")
    return data


def load_price_data(
    ticker: str,
    start: str,
    end: str | None = None,
    csv_path: str | None = None,
    cache_dir: str | Path = "data",
) -> pd.DataFrame:
    """Load adjusted OHLCV data from CSV or Yahoo Finance.

    Yahoo's ``auto_adjust=True`` makes every OHLC field split/dividend adjusted.
    A CSV must contain Date plus Open/High/Low/Close/Volume columns.
    """
    cache_path = Path(cache_dir) / f"{ticker.upper()}_{start}_{end or 'latest'}.csv"
    if csv_path:
        raw = pd.read_csv(csv_path)
        date_column = next(
            (column for column in raw.columns if str(column).lower() in {"date", "datetime"}),
            None,
        )
        if date_column is None:
            raise ValueError("CSV must contain a Date or Datetime column")
        raw = raw.set_index(date_column)
        return _normalize_columns(raw)

    if cache_path.exists():
        return _normalize_columns(pd.read_csv(cache_path, index_col=0, parse_dates=True))

    import yfinance as yf

    yfinance_cache = cache_path.parent / ".yfinance_cache"
    yfinance_cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(yfinance_cache))
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        actions=False,
        threads=False,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    data = _normalize_columns(raw)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(cache_path, index_label="Date")
    return data
