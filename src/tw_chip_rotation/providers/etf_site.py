from __future__ import annotations

from datetime import date
import pandas as pd

from ..config import AppConfig
from .base import HttpMixin, to_float


class ETFFlowProvider(HttpMixin):
    """Loads curated ETF rebalance events & holdings config and fetches daily ETF NAV/premium from TWSE."""

    name = "etf_site"
    TWSE_ETF_NAV_URL = "https://mis.twse.com.tw/stock/data/all_etf.txt"

    def build_rebalance_events_df(self, cfg: AppConfig) -> pd.DataFrame:
        rows = []
        for ev in cfg.etf_rebalance_events:
            etf_id = str(ev["etf_id"])
            ann = pd.to_datetime(ev["announce_date"]).date()
            eff = pd.to_datetime(ev["effective_date"]).date()
            tdays = int(ev.get("transition_days", 5))
            for sid in ev.get("additions", []):
                rows.append(
                    {
                        "etf_id": etf_id,
                        "announce_date": ann,
                        "effective_date": eff,
                        "stock_id": str(sid),
                        "action": "ADD",
                        "transition_days": tdays,
                    }
                )
            for sid in ev.get("deletions", []):
                rows.append(
                    {
                        "etf_id": etf_id,
                        "announce_date": ann,
                        "effective_date": eff,
                        "stock_id": str(sid),
                        "action": "DEL",
                        "transition_days": tdays,
                    }
                )
        return pd.DataFrame(rows)

    def build_config_holdings_df(self, cfg: AppConfig, trade_date: date) -> pd.DataFrame:
        rows = []
        for etf in cfg.etf_universe.get("major_passive_etfs", []):
            etf_id = str(etf["etf_id"])
            for sid, w in etf.get("approx_weights", {}).items():
                rows.append(
                    {
                        "trade_date": trade_date,
                        "etf_id": etf_id,
                        "stock_id": str(sid),
                        "weight": float(w),
                        "shares_held": 0.0,
                        "source_quality": "approx_config",
                    }
                )
        return pd.DataFrame(rows)

    def fetch_twse_live_etf_nav(self, trade_date: date, etf_ids: list[str] | None = None) -> pd.DataFrame:
        """Fetch daily TWSE MIS ETF NAV, market price, premium/discount, and issued units."""
        data = self._get_json(self.TWSE_ETF_NAV_URL)
        if not data or "a1" not in data:
            return pd.DataFrame()
        wanted = set(etf_ids) if etf_ids else None
        rows = []
        for group in data.get("a1", []):
            for item in group.get("msgArray", []):
                etf_id = str(item.get("a", "")).strip()
                if not etf_id or (wanted and etf_id not in wanted):
                    continue
                nav = to_float(item.get("f"), default=0.0)
                mkt = to_float(item.get("e"), default=nav)
                prem = to_float(item.get("g"), default=0.0) / 100.0
                shares = to_float(item.get("c"), default=0.0)
                shares_delta = to_float(item.get("d"), default=0.0)
                rows.append(
                    {
                        "trade_date": trade_date,
                        "etf_id": etf_id,
                        "nav": nav,
                        "market_price": mkt,
                        "premium_discount_pct": prem,
                        "shares_outstanding": shares,
                        "shares_delta": shares_delta,
                        "net_inflow_twd": shares_delta * nav,
                        "source": self.name,
                    }
                )
        return pd.DataFrame(rows)
