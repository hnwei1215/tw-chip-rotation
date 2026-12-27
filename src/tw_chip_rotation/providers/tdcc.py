from __future__ import annotations

from datetime import date, timedelta
import io
import pandas as pd

from .base import HttpMixin, to_float


class TDCCProvider(HttpMixin):
    """TDCC weekly shareholding dispersion open data (400+ and 1000+ lot major holders)."""

    name = "tdcc"
    OPEN_CSV_URL = "https://smart.tdcc.com.tw/opendata/getOD.ashx?id=1-5"

    @staticmethod
    def next_monday(as_of: date) -> date:
        """TDCC publishes Friday snapshot over the weekend; first tradable day is next Monday (or later)."""
        days_ahead = (7 - as_of.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 1
        return as_of + timedelta(days=days_ahead)

    def fetch_latest_tdcc(self) -> pd.DataFrame:
        text = self._get_text(self.OPEN_CSV_URL, encoding="utf-8-sig")
        if not text:
            return pd.DataFrame()
        raw = pd.read_csv(io.StringIO(text))
        if raw.empty or len(raw.columns) < 6:
            return pd.DataFrame()

        raw.columns = ["date_raw", "stock_id", "level", "holders", "shares", "pct"]
        raw["stock_id"] = raw["stock_id"].astype(str).str.strip()
        raw["level"] = pd.to_numeric(raw["level"], errors="coerce")
        raw["pct"] = raw["pct"].map(to_float)
        raw["holders"] = raw["holders"].map(to_float)

        # TDCC levels: 1..5 (<10 lots retail), 12..15 (400+ lots), 15 (1000+ lots), 17 (total)
        rows = []
        for (d_raw, sid), grp in raw.groupby(["date_raw", "stock_id"]):
            d_str = str(d_raw).strip()
            if len(d_str) != 8 or not d_str.isdigit():
                continue
            as_of = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
            major_400 = grp.loc[grp["level"].isin([12, 13, 14, 15]), "pct"].sum()
            major_1000 = grp.loc[grp["level"] == 15, "pct"].sum()
            retail_10 = grp.loc[grp["level"].isin([1, 2, 3, 4, 5]), "pct"].sum()
            total_row = grp.loc[grp["level"] == 17, "holders"]
            total_holders = int(total_row.iloc[0]) if not total_row.empty else int(grp["holders"].sum())
            rows.append(
                {
                    "as_of_date": as_of,
                    "available_date": self.next_monday(as_of),
                    "stock_id": sid,
                    "major_400_pct": float(major_400),
                    "major_1000_pct": float(major_1000),
                    "retail_10_pct": float(retail_10),
                    "total_shareholders": total_holders,
                    "source": self.name,
                }
            )
        return pd.DataFrame(rows)
