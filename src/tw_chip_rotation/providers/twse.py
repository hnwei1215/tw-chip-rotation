from __future__ import annotations

from datetime import date, timedelta
import pandas as pd

from .base import HttpMixin, to_float


class TWSEProvider(HttpMixin):
    """TWSE official daily endpoints for prices, institutional flow, margin/short, and day trading."""

    name = "twse"
    BASE_URL = "https://www.twse.com.tw/rwd/zh"

    def fetch_daily_prices(self, trade_date: date) -> pd.DataFrame:
        df, _ = self.fetch_daily_prices_and_taiex(trade_date)
        return df

    def fetch_daily_prices_and_taiex(self, trade_date: date) -> tuple[pd.DataFrame, float]:
        date_str = trade_date.strftime("%Y%m%d")
        data = self._get_json(
            f"{self.BASE_URL}/afterTrading/MI_INDEX",
            params={"date": date_str, "type": "ALLBUT0999", "response": "json"},
        )
        if not data or data.get("stat") != "OK":
            return pd.DataFrame(), 0.0

        tables = data.get("tables", [])
        taiex_close = 0.0
        target = None
        for tbl in tables:
            title = str(tbl.get("title", ""))
            if "價格指數" in title and tbl.get("data"):
                for row in tbl.get("data", []):
                    if row and "發行量加權股價指數" in str(row[0]):
                        taiex_close = to_float(row[1], default=0.0)
                        break
            if "每日收盤行情" in title and tbl.get("data"):
                target = tbl
        if target is None:
            return pd.DataFrame(), taiex_close

        rows = []
        for row in target.get("data", []):
            if len(row) < 11:
                continue
            stock_id = str(row[0]).strip()
            close_px = to_float(row[8], default=0.0)
            if close_px <= 0:
                continue
            open_px = to_float(row[5], default=close_px)
            high_px = to_float(row[6], default=close_px)
            low_px = to_float(row[7], default=close_px)
            vol = to_float(row[2], default=0.0)
            turnover = to_float(row[4], default=vol * close_px)
            sign_raw = str(row[9])
            diff = to_float(row[10], default=0.0)
            if "-" in sign_raw or "green" in sign_raw.lower():
                diff = -abs(diff)
            prev_close = max(close_px - diff, 0.01)
            ret = (close_px / prev_close) - 1.0
            rows.append(
                {
                    "trade_date": trade_date,
                    "stock_id": stock_id,
                    "market": "TWSE",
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
                    "is_etf": stock_id.startswith("00"),
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows), taiex_close

    def fetch_daily_institutional(self, trade_date: date, price_map: dict[str, float] | None = None) -> pd.DataFrame:
        date_str = trade_date.strftime("%Y%m%d")
        data = self._get_json(
            f"{self.BASE_URL}/fund/T86",
            params={"date": date_str, "selectType": "ALLBUT0999", "response": "json"},
        )
        if not data or data.get("stat") != "OK" or not data.get("data"):
            return pd.DataFrame()

        price_map = price_map or {}
        rows = []
        for row in data["data"]:
            if len(row) < 19:
                continue
            stock_id = str(row[0]).strip()
            px = price_map.get(stock_id, 0.0)
            # T86 columns: [4]=外陸資買賣超, [7]=外資自營買賣超, [10]=投信買賣超, [14]=自營商自行買賣超, [17]=自營商避險買賣超
            foreign_sh = to_float(row[4]) + to_float(row[7])
            trust_sh = to_float(row[10])
            dealer_self_sh = to_float(row[14])
            dealer_hedge_sh = to_float(row[17])
            foreign_twd = foreign_sh * px
            trust_twd = trust_sh * px
            dealer_self_twd = dealer_self_sh * px
            dealer_hedge_twd = dealer_hedge_sh * px
            rows.append(
                {
                    "trade_date": trade_date,
                    "stock_id": stock_id,
                    "foreign_net_shares": foreign_sh,
                    "foreign_net_twd": foreign_twd,
                    "trust_net_shares": trust_sh,
                    "trust_net_twd": trust_twd,
                    "dealer_self_net_shares": dealer_self_sh,
                    "dealer_self_net_twd": dealer_self_twd,
                    "dealer_hedge_net_shares": dealer_hedge_sh,
                    "dealer_hedge_net_twd": dealer_hedge_twd,
                    "total_inst_net_twd": foreign_twd + trust_twd + dealer_self_twd + dealer_hedge_twd,
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows)

    def fetch_daily_margin_short(self, trade_date: date) -> pd.DataFrame:
        date_str = trade_date.strftime("%Y%m%d")
        margin_data = self._get_json(
            f"{self.BASE_URL}/marginTrading/MI_MARGN",
            params={"date": date_str, "selectType": "ALL", "response": "json"},
        )
        day_trade_data = self._get_json(
            f"{self.BASE_URL}/dayTrading/TWTB4U",
            params={"date": date_str, "response": "json"},
        )
        sbl_data = self._get_json(
            f"{self.BASE_URL}/marginTrading/TWT93U",
            params={"date": date_str, "response": "json"},
        )

        records: dict[str, dict] = {}
        if margin_data and margin_data.get("stat") == "OK":
            for tbl in margin_data.get("tables", []):
                if "融資融券彙總" in str(tbl.get("title", "")) or len(tbl.get("fields", [])) >= 15:
                    for row in tbl.get("data", []):
                        if len(row) < 15:
                            continue
                        sid = str(row[0]).strip()
                        mbuy = to_float(row[2]) * 1000.0
                        msell = to_float(row[3]) * 1000.0
                        mprev = to_float(row[5]) * 1000.0
                        mbal = to_float(row[6]) * 1000.0
                        sprev = to_float(row[11]) * 1000.0
                        sbal = to_float(row[12]) * 1000.0
                        records[sid] = {
                            "trade_date": trade_date,
                            "stock_id": sid,
                            "margin_buy_shares": mbuy,
                            "margin_sell_shares": msell,
                            "margin_balance_shares": mbal,
                            "margin_net_chg_shares": mbal - mprev,
                            "short_balance_shares": sbal,
                            "short_net_chg_shares": sbal - sprev,
                            "sbl_short_balance_shares": 0.0,
                            "sbl_short_chg_shares": 0.0,
                            "day_trade_shares": 0.0,
                            "day_trade_ratio": 0.0,
                            "source": self.name,
                        }

        if day_trade_data and day_trade_data.get("stat") == "OK":
            for tbl in day_trade_data.get("tables", []):
                for row in tbl.get("data", []):
                    if len(row) < 6:
                        continue
                    sid = str(row[0]).strip()
                    dt_sh = to_float(row[3])
                    rec = records.setdefault(
                        sid,
                        {
                            "trade_date": trade_date,
                            "stock_id": sid,
                            "margin_buy_shares": 0.0,
                            "margin_sell_shares": 0.0,
                            "margin_balance_shares": 0.0,
                            "margin_net_chg_shares": 0.0,
                            "short_balance_shares": 0.0,
                            "short_net_chg_shares": 0.0,
                            "sbl_short_balance_shares": 0.0,
                            "sbl_short_chg_shares": 0.0,
                            "day_trade_shares": 0.0,
                            "day_trade_ratio": 0.0,
                            "source": self.name,
                        },
                    )
                    rec["day_trade_shares"] = dt_sh

        if sbl_data and sbl_data.get("stat") == "OK":
            for row in sbl_data.get("data", []):
                if len(row) < 12:
                    continue
                sid = str(row[0]).strip()
                sbl_prev = to_float(row[8])
                sbl_bal = to_float(row[11])
                rec = records.setdefault(
                    sid,
                    {
                        "trade_date": trade_date,
                        "stock_id": sid,
                        "margin_buy_shares": 0.0,
                        "margin_sell_shares": 0.0,
                        "margin_balance_shares": 0.0,
                        "margin_net_chg_shares": 0.0,
                        "short_balance_shares": 0.0,
                        "short_net_chg_shares": 0.0,
                        "sbl_short_balance_shares": 0.0,
                        "sbl_short_chg_shares": 0.0,
                        "day_trade_shares": 0.0,
                        "day_trade_ratio": 0.0,
                        "source": self.name,
                    },
                )
                rec["sbl_short_balance_shares"] = sbl_bal
                rec["sbl_short_chg_shares"] = sbl_bal - sbl_prev

        return pd.DataFrame(records.values())

    def iter_dates(self, start_date: date, end_date: date) -> list[date]:
        out: list[date] = []
        cur = start_date
        while cur <= end_date:
            if cur.weekday() < 5:
                out.append(cur)
            cur += timedelta(days=1)
        return out
