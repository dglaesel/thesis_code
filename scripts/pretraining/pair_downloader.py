"""Download kline data from Binance for candidate crypto pairs.

Follows the same pattern as scripts/crypto/crypto_download_data.py:
1. Try data.binance.vision monthly ZIP archives (no API key)
2. Fallback to REST API for recent months (no API key, 1500/req)
3. Extract, merge legs on timestamp, save aligned CSV

References:
    data.binance.vision/data/futures/um/monthly/klines/{SYMBOL}/5m/
"""

import io
import logging
import os
import time
import zipfile
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import CANDIDATE_PAIRS, PairConfig

logger = logging.getLogger(__name__)

# Binance kline CSV columns (no header in ZIP)
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

VISION_URL = (
    "https://data.binance.vision/data/futures/um/monthly/klines"
    "/{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"
)

REST_URL = "https://fapi.binance.com/fapi/v1/klines"


class PairDataDownloader:
    """Download kline data from Binance for candidate pairs.

    Args:
        base_dir: Base directory for data storage.
        interval: Kline interval (default "5m").
    """

    def __init__(
        self,
        base_dir: str = "data/crypto",
        interval: str = "5m",
    ) -> None:
        self.base_dir = base_dir
        self.interval = interval

    def _download_monthly_zip(
        self,
        symbol: str,
        year: int,
        month: int,
    ) -> Optional[pd.DataFrame]:
        """Download one month of klines from data.binance.vision.

        Args:
            symbol: E.g. "ARBUSDT".
            year: Year (e.g. 2023).
            month: Month (1-12).

        Returns:
            DataFrame with parsed klines, or None if not available.
        """
        import requests

        url = VISION_URL.format(
            symbol=symbol, interval=self.interval, year=year, month=month
        )

        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 404:
                    return None  # Not available yet
                if resp.status_code >= 500:
                    logger.warning(
                        "Server error %d for %s %d-%02d, retry %d",
                        resp.status_code,
                        symbol,
                        year,
                        month,
                        attempt + 1,
                    )
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                break
            except requests.exceptions.RequestException as e:
                logger.warning(
                    "Request failed for %s %d-%02d: %s (attempt %d)",
                    symbol,
                    year,
                    month,
                    e,
                    attempt + 1,
                )
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    return None

        try:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    # Some Binance CSVs have a header row, some don't.
                    # Peek at first line to detect.
                    first_line = f.readline().decode("utf-8", errors="replace").strip()
                    f.seek(0)
                    if first_line.startswith("open_time") or not first_line[0].isdigit():
                        df = pd.read_csv(f, header=0)
                        df.columns = KLINE_COLUMNS[: len(df.columns)]
                    else:
                        df = pd.read_csv(f, header=None, names=KLINE_COLUMNS)
        except Exception as e:
            logger.warning("Failed to parse ZIP for %s %d-%02d: %s", symbol, year, month, e)
            return None

        # Coerce open_time to numeric (drop any stray header rows)
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
        df = df.dropna(subset=["open_time"])
        df["timestamp"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms")
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def _download_rest_fallback(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> Optional[pd.DataFrame]:
        """Download klines via REST API for recent months.

        Args:
            symbol: E.g. "ARBUSDT".
            start_ms: Start timestamp in milliseconds.
            end_ms: End timestamp in milliseconds.

        Returns:
            DataFrame or None.
        """
        import requests

        all_rows: List[list] = []
        current_start = start_ms

        while current_start < end_ms:
            params = {
                "symbol": symbol,
                "interval": self.interval,
                "startTime": current_start,
                "endTime": end_ms,
                "limit": 1500,
            }
            try:
                resp = requests.get(REST_URL, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                logger.warning("REST fallback failed for %s: %s", symbol, e)
                break

            if not data:
                break

            all_rows.extend(data)
            # Move start to after last candle
            current_start = int(data[-1][0]) + 1
            time.sleep(0.2)  # Rate limit

        if not all_rows:
            return None

        df = pd.DataFrame(all_rows, columns=KLINE_COLUMNS)
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def download_symbol(
        self,
        symbol: str,
        start_year: int = 2020,
        start_month: int = 1,
        end_year: int = 2026,
        end_month: int = 3,
    ) -> pd.DataFrame:
        """Download all available monthly klines for a single symbol.

        Args:
            symbol: E.g. "ARBUSDT".
            start_year: Start year.
            start_month: Start month.
            end_year: End year.
            end_month: End month.

        Returns:
            DataFrame with columns [timestamp, open, high, low, close, volume].
        """
        frames: List[pd.DataFrame] = []

        for year in range(start_year, end_year + 1):
            m_start = start_month if year == start_year else 1
            m_end = end_month if year == end_year else 12
            for month in range(m_start, m_end + 1):
                logger.info("Downloading %s %d-%02d...", symbol, year, month)
                df = self._download_monthly_zip(symbol, year, month)
                if df is not None and len(df) > 0:
                    frames.append(df)

        if not frames:
            raise ValueError(f"No data downloaded for {symbol}")

        result = pd.concat(frames, ignore_index=True)
        result = result.drop_duplicates(subset="timestamp").sort_values("timestamp")
        result = result.reset_index(drop=True)

        # Gap detection
        expected_dt = pd.Timedelta(self.interval.replace("m", "min"))
        gaps = result["timestamp"].diff()
        large_gaps = gaps[gaps > expected_dt * 2]
        if len(large_gaps) > 0:
            logger.warning(
                "%s: %d gaps > 2x interval (largest: %s)",
                symbol,
                len(large_gaps),
                large_gaps.max(),
            )

        logger.info(
            "%s: %d bars, %s to %s",
            symbol,
            len(result),
            result["timestamp"].iloc[0],
            result["timestamp"].iloc[-1],
        )
        return result

    def download_pair(
        self,
        config: PairConfig,
        start_year: int = 2020,
        end_year: int = 2026,
        end_month: int = 3,
    ) -> Optional[pd.DataFrame]:
        """Download both legs and merge on timestamp (inner join).

        Args:
            config: PairConfig with symbol names.
            start_year: Start year for download.
            end_year: End year for download.
            end_month: End month for end year.

        Returns:
            DataFrame: [timestamp, close_a, close_b, volume_a, volume_b].
            None if either symbol has < 1 year of data.
        """
        logger.info("Downloading pair %s: %s / %s", config.pair_name, config.symbol_a, config.symbol_b)

        df_a = self.download_symbol(config.symbol_a, start_year=start_year, end_year=end_year, end_month=end_month)
        df_b = self.download_symbol(config.symbol_b, start_year=start_year, end_year=end_year, end_month=end_month)

        # Inner join on timestamp
        merged = pd.merge(
            df_a[["timestamp", "close", "volume"]].rename(
                columns={"close": "close_a", "volume": "volume_a"}
            ),
            df_b[["timestamp", "close", "volume"]].rename(
                columns={"close": "close_b", "volume": "volume_b"}
            ),
            on="timestamp",
            how="inner",
        )

        # Check minimum history
        n_days = (merged["timestamp"].iloc[-1] - merged["timestamp"].iloc[0]).days
        if n_days < 365:
            logger.warning(
                "%s: only %d days of overlap (need 365). Returning None.",
                config.pair_name,
                n_days,
            )
            return None

        # Save to disk
        out_dir = os.path.join(self.base_dir, config.pair_name.lower())
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "bars_5m.csv")
        merged.to_csv(out_path, index=False)
        logger.info(
            "%s: saved %d bars to %s (%d days overlap)",
            config.pair_name,
            len(merged),
            out_path,
            n_days,
        )

        return merged

    def download_all_candidates(
        self,
        pairs: Optional[List[PairConfig]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Download all candidate pairs.

        Args:
            pairs: List of PairConfig. Defaults to CANDIDATE_PAIRS.

        Returns:
            {pair_name: DataFrame}.
        """
        if pairs is None:
            pairs = CANDIDATE_PAIRS

        results: Dict[str, pd.DataFrame] = {}
        for config in pairs:
            try:
                df = self.download_pair(config)
                if df is not None:
                    results[config.pair_name] = df
            except Exception as e:
                logger.error("Failed to download %s: %s", config.pair_name, e)

        return results

    def check_data_availability(
        self,
        pairs: Optional[List[PairConfig]] = None,
    ) -> pd.DataFrame:
        """Check which symbols exist and their date ranges.

        Args:
            pairs: List of PairConfig. Defaults to CANDIDATE_PAIRS.

        Returns:
            Summary DataFrame: [symbol, first_month, viable].
        """
        if pairs is None:
            pairs = CANDIDATE_PAIRS

        symbols = set()
        for p in pairs:
            symbols.add(p.symbol_a)
            symbols.add(p.symbol_b)

        rows = []
        for symbol in sorted(symbols):
            # Try early months to find start
            first_month = None
            for year in range(2019, 2027):
                for month in range(1, 13):
                    df = self._download_monthly_zip(symbol, year, month)
                    if df is not None and len(df) > 0:
                        first_month = f"{year}-{month:02d}"
                        break
                if first_month:
                    break

            rows.append(
                {
                    "symbol": symbol,
                    "first_month": first_month or "NOT_FOUND",
                    "viable": first_month is not None,
                }
            )

        return pd.DataFrame(rows)
