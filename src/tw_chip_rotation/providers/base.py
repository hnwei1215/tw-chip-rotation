from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime
import time
from typing import Any

import pandas as pd
import requests


def to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in {"--", "---", "N/A", "nan", "None", "X", "除權", "除息"}:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def parse_roc_date(roc_str: str) -> date:
    """Parse Taiwan ROC date like '114/05/02' or '1140502' into datetime.date."""
    s = str(roc_str).strip()
    if "/" in s:
        parts = s.split("/")
        y = int(parts[0]) + 1911
        return date(y, int(parts[1]), int(parts[2]))
    if "-" in s and len(s) == 10:
        return datetime.strptime(s, "%Y-%m-%d").date()
    if len(s) == 7 and s.isdigit():
        return date(int(s[:3]) + 1911, int(s[3:5]), int(s[5:7]))
    if len(s) == 8 and s.isdigit():
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    raise ValueError(f"Unrecognized date format: {roc_str}")


class HttpMixin:
    """Polite HTTP helper with retries and rate-limit sleep."""

    def __init__(self, timeout: float = 20.0, min_interval_sec: float = 0.6) -> None:
        self.timeout = timeout
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                ),
                "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
            }
        )

    def _get_json(self, url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
        for attempt in range(retries):
            elapsed = time.time() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                self._last_req_ts = time.time()
                resp.raise_for_status()
                return resp.json()
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return None

    def _get_text(self, url: str, params: dict[str, Any] | None = None, encoding: str | None = None, retries: int = 3) -> str:
        for attempt in range(retries):
            elapsed = time.time() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                self._last_req_ts = time.time()
                resp.raise_for_status()
                if encoding:
                    resp.encoding = encoding
                return resp.text
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return ""


class MarketDataProvider(ABC):
    """Pluggable provider interface for Taiwan equity, futures, TDCC, and ETF data."""

    name: str = "base"

    @abstractmethod
    def fetch_prices(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def fetch_institutional(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def fetch_margin_short(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def fetch_tdcc(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def fetch_futures_oi(self, start_date: date, end_date: date) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def fetch_etf_flows(self, start_date: date, end_date: date, etf_ids: list[str] | None = None) -> pd.DataFrame:
        raise NotImplementedError
