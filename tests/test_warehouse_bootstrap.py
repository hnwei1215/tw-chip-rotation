from datetime import date
import pandas as pd

from tw_chip_rotation.storage.warehouse import Warehouse


def test_bootstrap_recovers_missing_tables_from_partial_db(tmp_path):
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir()

    pd.DataFrame(
        [
            {
                "trade_date": date(2026, 12, 31),
                "stock_id": "2330",
                "market": "TWSE",
                "open": 1000.0,
                "high": 1010.0,
                "low": 995.0,
                "close": 1005.0,
                "prev_close": 1000.0,
                "volume": 20000.0,
                "turnover_twd": 2e10,
                "is_limit_up": False,
                "is_limit_down": False,
                "market_cap_twd": 2.5e13,
                "is_etf": False,
                "source": "test",
            }
        ]
    ).to_parquet(pq_dir / "daily_prices.parquet", index=False)

    pd.DataFrame(
        [
            {
                "trade_date": date(2026, 12, 31),
                "contract": "TX",
                "foreign_oi_net": -10000.0,
                "foreign_oi_chg": -500.0,
                "trust_oi_net": 2000.0,
                "dealer_oi_net": 1000.0,
                "top10_net_oi": -5000.0,
                "retail_mtx_long_short_ratio": 0.25,
                "taiex_close": 23000.0,
                "tx_close": 23010.0,
                "basis": 10.0,
                "source": "test",
            }
        ]
    ).to_parquet(pq_dir / "daily_futures_oi.parquet", index=False)

    db_path = tmp_path / "warehouse.duckdb"
    # Simulate a partially bootstrapped DuckDB (daily_prices populated, daily_futures_oi empty)
    with Warehouse(db_path, pq_dir) as wh:
        wh.conn.execute("DELETE FROM daily_futures_oi")
        assert wh.table_counts()["daily_prices"] == 1
        assert wh.table_counts()["daily_futures_oi"] == 0

    # Reopening Warehouse must detect and rehydrate the empty daily_futures_oi table
    with Warehouse(db_path, pq_dir) as wh:
        counts = wh.table_counts()
        assert counts["daily_prices"] == 1
        assert counts["daily_futures_oi"] == 1


def test_warehouse_memory_mode_hydrates_from_parquet(tmp_path):
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir()
    pd.DataFrame(
        [
            {
                "trade_date": date(2026, 12, 31),
                "contract": "TX",
                "foreign_oi_net": -10000.0,
                "foreign_oi_chg": -500.0,
                "trust_oi_net": 2000.0,
                "dealer_oi_net": 1000.0,
                "top10_net_oi": -5000.0,
                "retail_mtx_long_short_ratio": 0.25,
                "taiex_close": 23000.0,
                "tx_close": 23010.0,
                "basis": 10.0,
                "source": "test",
            }
        ]
    ).to_parquet(pq_dir / "daily_futures_oi.parquet", index=False)

    with Warehouse(":memory:", pq_dir) as wh:
        assert wh.is_memory is True
        assert wh.table_counts()["daily_futures_oi"] == 1
        assert not (tmp_path / ":memory:").exists()
