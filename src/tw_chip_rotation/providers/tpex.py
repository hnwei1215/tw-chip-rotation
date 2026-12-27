from __future__ import annotations

from datetime import date
import pandas as pd

from .base import HttpMixin, to_float


class TPEXProvider(HttpMixin):
    """TPEX (OTC) official daily endpoints for prices and institutional flows."""

    name = "tpex"

    @staticmethod
    def _roc_slash(d: date) -> str:
        return f"{d.year - 1911}/{d.month:02d}/{d.day:02d}"

    def fetch_daily_prices(self, trade_date: date) -> pd.DataFrame:
        url = "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
        data = self._get_json(url, params={"date": self._roc_slash(trade_date), "response": "json"})
        if not data:
            return pd.DataFrame()
        tables = data.get("tables", [])
        if not tables:
            return pd.DataFrame()
        rows_raw = tables[0].get("data", [])
        rows = []
        for row in rows_raw:
            if len(row) < 10:
                continue
            sid = str(row[0]).strip()
            close_px = to_float(row[2], default=0.0)
            if close_px <= 0:
                continue
            diff = to_float(row[3], default=0.0)
            open_px = to_float(row[4], default=close_px)
            high_px = to_float(row[5], default=close_px)
            low_px = to_float(row[6], default=close_px)
            vol = to_float(row[7], default=0.0)
            turnover = to_float(row[8], default=vol * close_px)
            prev_close = max(close_px - diff, 0.01)
            ret = (close_px / prev_close) - 1.0
            rows.append(
                {
                    "trade_date": trade_date,
                    "stock_id": sid,
                    "market": "TPEX",
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "prev_close": prev_close,
                    "volume": vol,
                    "turnover_twd": turnover,
                    "is_limit_up": bool(ret >= 0.095 and close_px == high_px),
                    "is_limit_down": bool(ret <= -0.095 and close_px == low_px),
                    "market_cap_twd": 0.0,
                    "is_etf": sid.startswith("00"),
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows)

    def fetch_daily_institutional(self, trade_date: date, price_map: dict[str, float] | None = None) -> pd.DataFrame:
        url = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade"
        data = self._get_json(url, params={"type": "Daily", "sect": "EW", "date": self._roc_slash(trade_date), "response": "json"})
        if not data:
            return pd.DataFrame()
        tables = data.get("tables", [])
        if not tables:
            return pd.DataFrame()
        price_map = price_map or {}
        rows = []
        for row in tables[0].get("data", []):
            if len(row) < 22:
                continue
            sid = str(row[0]).strip()
            px = price_map.get(sid, 0.0)
            foreign_sh = to_float(row[10])
            trust_sh = to_float(row[13])
            dealer_self_sh = to_float(row[16])
            dealer_hedge_sh = to_float(row[19])
            rows.append(
                {
                    "trade_date": trade_date,
                    "stock_id": sid,
                    "foreign_net_shares": foreign_sh,
                    "foreign_net_twd": foreign_sh * px,
                    "trust_net_shares": trust_sh,
                    "trust_net_twd": trust_sh * px,
                    "dealer_self_net_shares": dealer_self_sh,
                    "dealer_self_net_twd": dealer_self_sh * px,
                    "dealer_hedge_net_shares": dealer_hedge_sh,
                    "dealer_hedge_net_twd": dealer_hedge_sh * px,
                    "total_inst_net_twd": (foreign_sh + trust_sh + dealer_self_sh + dealer_hedge_sh) * px,
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows)
