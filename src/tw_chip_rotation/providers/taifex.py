from __future__ import annotations

from datetime import date
import pandas as pd

from .base import HttpMixin, parse_roc_date, to_float


class TAIFEXProvider(HttpMixin):
    """TAIFEX official OpenAPI for institutional futures OI (TX/MTX) and retail MTX long/short ratio."""

    name = "taifex"
    INST_OI_URL = "https://openapi.taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate"
    DAILY_FUT_URL = "https://openapi.taifex.com.tw/v1/DailyMarketReportFut"

    def fetch_latest_futures_oi(self, taiex_map: dict[date, float] | None = None) -> pd.DataFrame:
        """Fetch the latest published trading day's TX/MTX institutional OI and retail MTX ratio from TAIFEX OpenAPI."""
        inst_data = self._get_json(self.INST_OI_URL)
        if not inst_data or not isinstance(inst_data, list):
            return pd.DataFrame()

        # Optional daily market report for TX close & total MTX open interest
        tx_close_val = 0.0
        total_mtx_oi = 0.0
        try:
            fut_rep = self._get_json(self.DAILY_FUT_URL)
            if isinstance(fut_rep, list):
                tx_rows = [
                    r for r in fut_rep
                    if str(r.get("Contract", "")).strip() == "TX"
                    and str(r.get("TradingSession", "")).strip() in {"一般", "Regular", ""}
                    and to_float(r.get("Close")) > 0
                ]
                if tx_rows:
                    # Front-month contract has highest open interest
                    tx_rows.sort(key=lambda r: to_float(r.get("OpenInterest")), reverse=True)
                    tx_close_val = to_float(tx_rows[0].get("Close"))
                mtx_rows = [
                    r for r in fut_rep
                    if str(r.get("Contract", "")).strip() == "MTX"
                    and str(r.get("TradingSession", "")).strip() in {"一般", "Regular", ""}
                ]
                total_mtx_oi = sum(to_float(r.get("OpenInterest")) for r in mtx_rows)
        except Exception:
            pass

        # Parse institutional OI for TX and MTX
        by_date_contract: dict[tuple[date, str], dict[str, float]] = {}
        for item in inst_data:
            d_raw = str(item.get("Date", "")).strip()
            if not d_raw:
                continue
            try:
                d_val = parse_roc_date(d_raw)
            except Exception:
                continue
            c_name = str(item.get("ContractCode", "")).strip()
            if "臺股期貨" in c_name:
                code = "TX"
            elif "小型臺指" in c_name:
                code = "MTX"
            else:
                continue
            identity = str(item.get("Item", "")).strip()
            net_oi = to_float(item.get("OpenInterest(Net)"))
            rec = by_date_contract.setdefault((d_val, code), {"foreign": 0.0, "trust": 0.0, "dealer": 0.0})
            if "外資" in identity:
                rec["foreign"] = net_oi
            elif "投信" in identity:
                rec["trust"] = net_oi
            elif "自營" in identity:
                rec["dealer"] = net_oi

        # Compute retail MTX long/short ratio = -(total institutional MTX net OI) / total MTX OI
        retail_ratio_by_date: dict[date, float] = {}
        for (d_val, code), rec in by_date_contract.items():
            if code == "MTX" and total_mtx_oi > 0:
                inst_sum = rec["foreign"] + rec["trust"] + rec["dealer"]
                retail_ratio_by_date[d_val] = float(max(min(-inst_sum / total_mtx_oi, 1.0), -1.0))

        taiex_map = taiex_map or {}
        rows = []
        for (d_val, code), rec in sorted(by_date_contract.items()):
            taiex_c = float(taiex_map.get(d_val, 0.0))
            tx_c = tx_close_val if code == "TX" else 0.0
            rows.append(
                {
                    "trade_date": d_val,
                    "contract": code,
                    "foreign_oi_net": rec["foreign"],
                    "foreign_oi_chg": 0.0,
                    "trust_oi_net": rec["trust"],
                    "dealer_oi_net": rec["dealer"],
                    "top10_net_oi": 0.0,
                    "retail_mtx_long_short_ratio": retail_ratio_by_date.get(d_val, 0.0),
                    "taiex_close": taiex_c,
                    "tx_close": tx_c,
                    "basis": (tx_c - taiex_c) if (tx_c > 0 and taiex_c > 0) else 0.0,
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows)

    def fetch_daily_futures_oi(self, trade_date: date) -> pd.DataFrame:
        """Backward-compatible wrapper returning matching trade_date if present in latest TAIFEX OpenAPI."""
        df = self.fetch_latest_futures_oi()
        if df.empty:
            return df
        sub = df[df["trade_date"] == trade_date]
        return sub.copy()
