from __future__ import annotations

from datetime import date
import os
import time
import pandas as pd

from .base import HttpMixin, MarketDataProvider, to_float
from .tdcc import TDCCProvider


class RateLimitReached(Exception):
    """Raised when FinMind API hourly request quota is exhausted (HTTP 402/429)."""


class FinMindProvider(HttpMixin, MarketDataProvider):
    """FinMind REST API v4 adapter (free tier or token via FINMIND_TOKEN env var).

    Handles exact FinMind v4 schemas, skips sponsor-only datasets when no token is set,
    and gracefully catches 402/429 hourly rate-limit responses without losing progress.
    """

    name = "finmind"
    API_URL = "https://api.finmindtrade.com/api/v4/data"

    def __init__(self, token: str | None = None, min_interval_sec: float = 0.25) -> None:
        super().__init__(timeout=30.0, min_interval_sec=min_interval_sec)
        self.token = token or os.getenv("FINMIND_TOKEN", "")
        self.request_count = 0
        self.rate_limited = False

    def _query(self, dataset: str, start_date: date, end_date: date, data_id: str | None = None) -> pd.DataFrame:
        if self.rate_limited:
            return pd.DataFrame()
        params: dict[str, str] = {
            "dataset": dataset,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        if data_id:
            params["data_id"] = data_id
        if self.token:
            params["token"] = self.token

        for attempt in range(3):
            elapsed = time.time() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            resp = self.session.get(self.API_URL, params=params, timeout=self.timeout)
            self._last_req_ts = time.time()
            self.request_count += 1
            if resp.status_code in (402, 429):
                self.rate_limited = True
                return pd.DataFrame()
            if resp.status_code == 400:
                return pd.DataFrame()
            if resp.ok:
                res = resp.json()
                if res.get("status") == 200:
                    return pd.DataFrame(res.get("data", []))
                if res.get("status") in (402, 429):
                    self.rate_limited = True
                return pd.DataFrame()
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
        return pd.DataFrame()

    def fetch_taiex_index(self, start_date: date, end_date: date) -> dict[date, float]:
        """Fetch TAIEX daily index series in a single FinMind request."""
        df = self._query("TaiwanStockPrice", start_date, end_date, data_id="TAIEX")
        if df.empty or "close" not in df.columns:
            df = self._query("TaiwanStockTotalReturnIndex", start_date, end_date, data_id="TAIEX")
            if df.empty or "price" not in df.columns:
                return {}
            return {pd.to_datetime(r["date"]).date(): to_float(r["price"]) for _, r in df.iterrows()}
        return {pd.to_datetime(r["date"]).date(): to_float(r["close"]) for _, r in df.iterrows()}

    def fetch_prices(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        frames = []
        for sid in (stock_ids or []):
            if self.rate_limited:
                break
            df = self._query("TaiwanStockPrice", start_date, end_date, data_id=sid)
            if df.empty:
                continue
            df = df.sort_values("date").copy()
            df["trade_date"] = pd.to_datetime(df["date"]).dt.date
            df["close"] = df["close"].map(to_float)
            df["open"] = df["open"].map(to_float)
            df["max"] = df["max"].map(to_float)
            df["min"] = df["min"].map(to_float)
            df = df[df["close"] > 0].copy()
            if df.empty:
                continue
            df["prev_close"] = df["close"].shift(1).fillna(df["open"].where(df["open"] > 0, df["close"]))
            ret = (df["close"] / df["prev_close"].replace(0, pd.NA)) - 1.0
            out = pd.DataFrame(
                {
                    "trade_date": df["trade_date"],
                    "stock_id": sid,
                    "market": "TWSE",
                    "open": df["open"].where(df["open"] > 0, df["close"]),
                    "high": df["max"].where(df["max"] > 0, df["close"]),
                    "low": df["min"].where(df["min"] > 0, df["close"]),
                    "close": df["close"],
                    "prev_close": df["prev_close"],
                    "volume": df["Trading_Volume"].map(to_float),
                    "turnover_twd": df["Trading_money"].map(to_float),
                    "is_limit_up": ((ret >= 0.095) & (df["close"] == df["max"])).fillna(False).astype(bool),
                    "is_limit_down": ((ret <= -0.095) & (df["close"] == df["min"])).fillna(False).astype(bool),
                    "market_cap_twd": 0.0,
                    "is_etf": sid.startswith("00"),
                    "source": self.name,
                }
            )
            frames.append(out)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def fetch_institutional(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        frames = []
        for sid in (stock_ids or []):
            if self.rate_limited:
                break
            df = self._query("TaiwanStockInstitutionalInvestorsBuySell", start_date, end_date, data_id=sid)
            if df.empty:
                continue
            df["net"] = df["buy"].map(to_float) - df["sell"].map(to_float)
            piv = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum", fill_value=0.0).reset_index()
            piv["trade_date"] = pd.to_datetime(piv["date"]).dt.date
            f_inv = piv["Foreign_Investor"] if "Foreign_Investor" in piv.columns else 0.0
            f_dlr = piv["Foreign_Dealer_Self"] if "Foreign_Dealer_Self" in piv.columns else 0.0
            tr_inv = piv["Investment_Trust"] if "Investment_Trust" in piv.columns else 0.0
            dl_self = piv["Dealer_self"] if "Dealer_self" in piv.columns else 0.0
            dl_hdg = piv["Dealer_Hedging"] if "Dealer_Hedging" in piv.columns else 0.0
            out = pd.DataFrame(
                {
                    "trade_date": piv["trade_date"],
                    "stock_id": sid,
                    "foreign_net_shares": f_inv + f_dlr,
                    "foreign_net_twd": 0.0,
                    "trust_net_shares": tr_inv,
                    "trust_net_twd": 0.0,
                    "dealer_self_net_shares": dl_self,
                    "dealer_self_net_twd": 0.0,
                    "dealer_hedge_net_shares": dl_hdg,
                    "dealer_hedge_net_twd": 0.0,
                    "total_inst_net_twd": 0.0,
                    "source": self.name,
                }
            )
            frames.append(out)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def fetch_margin_short(
        self,
        start_date: date,
        end_date: date,
        stock_ids: list[str] | None = None,
        include_day_trade: bool = True,
    ) -> pd.DataFrame:
        frames = []
        for sid in (stock_ids or []):
            if self.rate_limited:
                break
            df = self._query("TaiwanStockMarginPurchaseShortSale", start_date, end_date, data_id=sid)
            if df.empty:
                continue
            df = df.sort_values("date").copy()
            dt_map: dict[str, float] = {}
            if include_day_trade and not self.rate_limited:
                dt_df = self._query("TaiwanStockDayTrading", start_date, end_date, data_id=sid)
                if not dt_df.empty and "Volume" in dt_df.columns:
                    dt_map = dict(zip(dt_df["date"], dt_df["Volume"].map(to_float)))
            m_bal = df["MarginPurchaseTodayBalance"].map(to_float) * 1000.0
            m_prev = df["MarginPurchaseYesterdayBalance"].map(to_float) * 1000.0
            s_bal = df["ShortSaleTodayBalance"].map(to_float) * 1000.0
            s_prev = df["ShortSaleYesterdayBalance"].map(to_float) * 1000.0
            out = pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(df["date"]).dt.date,
                    "stock_id": sid,
                    "margin_buy_shares": df["MarginPurchaseBuy"].map(to_float) * 1000.0,
                    "margin_sell_shares": df["MarginPurchaseSell"].map(to_float) * 1000.0,
                    "margin_balance_shares": m_bal,
                    "margin_net_chg_shares": m_bal - m_prev,
                    "short_balance_shares": s_bal,
                    "short_net_chg_shares": s_bal - s_prev,
                    "sbl_short_balance_shares": 0.0,
                    "sbl_short_chg_shares": 0.0,
                    "day_trade_shares": [dt_map.get(d, 0.0) for d in df["date"]],
                    "day_trade_ratio": 0.0,
                    "source": self.name,
                }
            )
            frames.append(out)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def fetch_tdcc(self, start_date: date, end_date: date, stock_ids: list[str] | None = None) -> pd.DataFrame:
        # FinMind HoldingSharesPer requires sponsor tier; skip on free tier to preserve quota
        if not self.token:
            return pd.DataFrame()
        frames = []
        for sid in (stock_ids or []):
            if self.rate_limited:
                break
            df = self._query("TaiwanStockHoldingSharesPer", start_date, end_date, data_id=sid)
            if df.empty:
                continue
            for d_str, grp in df.groupby("date"):
                as_of = pd.to_datetime(d_str).date()
                lv = grp["HoldingSharesLevel"].astype(str)
                m400 = grp.loc[lv.str.contains("400,001|600,001|800,001|more than 1,000,001", regex=True), "percent"].map(to_float).sum()
                m1000 = grp.loc[lv.str.contains("more than 1,000,001", regex=False), "percent"].map(to_float).sum()
                r10 = grp.loc[lv.str.contains("1-999|1,000-5,000|5,001-10,000", regex=True), "percent"].map(to_float).sum()
                frames.append(
                    {
                        "as_of_date": as_of,
                        "available_date": TDCCProvider.next_monday(as_of),
                        "stock_id": sid,
                        "major_400_pct": float(m400),
                        "major_1000_pct": float(m1000),
                        "retail_10_pct": float(r10),
                        "total_shareholders": int(grp["people"].map(to_float).sum()),
                        "source": self.name,
                    }
                )
        return pd.DataFrame(frames)

    def fetch_futures_oi(self, start_date: date, end_date: date, taiex_map: dict[date, float] | None = None) -> pd.DataFrame:
        taiex_map = taiex_map or self.fetch_taiex_index(start_date, end_date)
        rows = []
        mtx_inst_sum: dict[date, float] = {}
        mtx_gross_oi: dict[date, float] = {}

        for contract in ["MTX", "TX"]:
            df = self._query("TaiwanFuturesInstitutionalInvestors", start_date, end_date, data_id=contract)
            if df.empty:
                continue
            long_col = "long_open_interest_balance_volume"
            short_col = "short_open_interest_balance_volume"
            df["net_oi"] = df[long_col].map(to_float) - df[short_col].map(to_float)
            df["gross_oi"] = df[long_col].map(to_float) + df[short_col].map(to_float)

            for d_str, grp in df.groupby("date"):
                d_val = pd.to_datetime(d_str).date()
                inv = grp["institutional_investors"].astype(str)
                f_net = grp.loc[inv.str.contains("外資|Foreign", case=False, regex=True), "net_oi"].sum()
                t_net = grp.loc[inv.str.contains("投信|Investment", case=False, regex=True), "net_oi"].sum()
                d_net = grp.loc[inv.str.contains("自營|Dealer", case=False, regex=True), "net_oi"].sum()
                if contract == "MTX":
                    mtx_inst_sum[d_val] = float(f_net + t_net + d_net)
                    mtx_gross_oi[d_val] = max(float(grp["gross_oi"].sum()), 1.0)
                retail_ratio = 0.0
                if d_val in mtx_inst_sum and mtx_gross_oi.get(d_val, 0.0) > 0:
                    # Institutional net MTX opposite proxy for retail MTX direction
                    retail_ratio = float(max(min(-mtx_inst_sum[d_val] / mtx_gross_oi[d_val], 1.0), -1.0))
                taiex_c = float(taiex_map.get(d_val, 0.0))
                rows.append(
                    {
                        "trade_date": d_val,
                        "contract": contract,
                        "foreign_oi_net": float(f_net),
                        "foreign_oi_chg": 0.0,
                        "trust_oi_net": float(t_net),
                        "dealer_oi_net": float(d_net),
                        "top10_net_oi": 0.0,
                        "retail_mtx_long_short_ratio": retail_ratio,
                        "taiex_close": taiex_c,
                        "tx_close": taiex_c,
                        "basis": 0.0,
                        "source": self.name,
                    }
                )
        out = pd.DataFrame(rows)
        if not out.empty:
            out = out.sort_values(["contract", "trade_date"])
            out["foreign_oi_chg"] = out.groupby("contract")["foreign_oi_net"].diff().fillna(0.0)
        return out

    def fetch_etf_flows(self, start_date: date, end_date: date, etf_ids: list[str] | None = None) -> pd.DataFrame:
        """Derive historical ETF flow proxy from price & signed turnover when daily shares are unavailable."""
        px = self.fetch_prices(start_date, end_date, stock_ids=etf_ids)
        if px.empty:
            return pd.DataFrame()
        px = px.sort_values(["stock_id", "trade_date"]).copy()
        px["ret"] = (px["close"] / px["prev_close"].replace(0, pd.NA) - 1.0).fillna(0.0)
        rows = []
        for etf_id, grp in px.groupby("stock_id"):
            for _, r in grp.iterrows():
                # Signed turnover proxy for net creation/redemption pressure
                proxy_inflow = float(r["turnover_twd"]) * float(max(min(r["ret"] * 8.0, 0.35), -0.35))
                rows.append(
                    {
                        "trade_date": r["trade_date"],
                        "etf_id": etf_id,
                        "nav": float(r["close"]),
                        "market_price": float(r["close"]),
                        "premium_discount_pct": 0.0,
                        "shares_outstanding": 0.0,
                        "shares_delta": 0.0,
                        "net_inflow_twd": proxy_inflow,
                        "source": f"{self.name}_proxy",
                    }
                )
        return pd.DataFrame(rows)
