from __future__ import annotations

from datetime import date
import pandas as pd

from tw_chip_rotation.config import load_config
from tw_chip_rotation.features.pipeline import build_all_features
from tw_chip_rotation.providers.sync import sync_warehouse
from tw_chip_rotation.storage.warehouse import Warehouse


def test_effective_date_and_tdcc_no_lookahead(tmp_path) -> None:
    """Verify curated theme effective_date and TDCC weekly available_date never leak future data."""
    cfg = load_config()
    db_path = tmp_path / "test_leak.duckdb"
    with Warehouse(db_path, tmp_path / "parquet") as wh:
        sync_warehouse(cfg, wh, mode="synthetic", start_date=date(2022, 11, 1), end_date=date(2023, 5, 31), seed=7)
        bundle = build_all_features(cfg, wh, save_to_db=False)
        tdcc = wh.query_df("SELECT * FROM weekly_tdcc")

    # 1. TDCC available_date must always be strictly after Friday as_of_date
    as_of = pd.to_datetime(tdcc["as_of_date"]).dt.date
    avail = pd.to_datetime(tdcc["available_date"]).dt.date
    assert (avail > as_of).all(), "TDCC available_date leaked onto or before as_of_date!"

    # 2. 'ai_server' has effective_date=2023-01-01, so it MUST NOT appear in 2022
    cur = bundle.theme_features[bundle.theme_features["track"] == "curated"].copy()
    cur["trade_date"] = pd.to_datetime(cur["trade_date"]).dt.date
    ai_in_2022 = cur[(cur["theme_id"] == "ai_server") & (cur["trade_date"] < date(2023, 1, 1))]
    assert ai_in_2022.empty, "Look-ahead bias detected: ai_server appeared before its effective_date!"

    # 3. 'cowos_advanced_pkg' has effective_date=2023-04-01, must not appear in Q1 2023
    cowos_early = cur[(cur["theme_id"] == "cowos_advanced_pkg") & (cur["trade_date"] < date(2023, 4, 1))]
    assert cowos_early.empty, "Look-ahead bias detected: cowos_advanced_pkg appeared before 2023-04-01!"
