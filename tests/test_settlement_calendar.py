from __future__ import annotations

from datetime import date
import pandas as pd

from tw_chip_rotation.features.settlement import build_settlement_calendar


def test_monthly_and_holiday_rollover_settlement_calendar() -> None:
    """Verify 3rd Wednesday TX monthly expiry and automatic rollover when Wednesday is a holiday."""
    # May 2025: May 1 is Thursday -> 1st Wed May 7, 2nd Wed May 14, 3rd Wed May 21
    dates = [d.date() for d in pd.bdate_range("2025-05-01", "2025-05-30")]
    cal = build_settlement_calendar(dates).set_index("trade_date")
    assert cal.loc[date(2025, 5, 21), "days_to_monthly_expiry"] == 0
    assert cal.loc[date(2025, 5, 20), "days_to_monthly_expiry"] == 1
    assert cal.loc[date(2025, 5, 29), "days_to_ftse_expiry"] == 0  # Second-to-last business day

    # Verify even the final trading day in the dataset has exact upcoming expiry countdowns (never 99)
    assert cal.loc[date(2025, 5, 30), "days_to_weekly_expiry"] < 10
    assert cal.loc[date(2025, 5, 30), "days_to_monthly_expiry"] < 25
    assert cal.loc[date(2025, 5, 30), "days_to_ftse_expiry"] < 25

    # Simulate holiday on 3rd Wednesday (2025-05-21 removed) -> must roll to Thursday 2025-05-22
    dates_hol = [d for d in dates if d != date(2025, 5, 21)]
    cal_hol = build_settlement_calendar(dates_hol).set_index("trade_date")
    assert cal_hol.loc[date(2025, 5, 22), "days_to_monthly_expiry"] == 0
    assert bool(cal_hol.loc[date(2025, 5, 22), "is_monthly_expiry_day"]) is True
