from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key VARCHAR PRIMARY KEY,
    value VARCHAR,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS daily_prices (
    trade_date DATE NOT NULL,
    stock_id VARCHAR NOT NULL,
    market VARCHAR DEFAULT 'TWSE',
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    prev_close DOUBLE,
    volume DOUBLE,
    turnover_twd DOUBLE,
    is_limit_up BOOLEAN DEFAULT FALSE,
    is_limit_down BOOLEAN DEFAULT FALSE,
    market_cap_twd DOUBLE,
    is_etf BOOLEAN DEFAULT FALSE,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (trade_date, stock_id)
);

CREATE TABLE IF NOT EXISTS daily_institutional (
    trade_date DATE NOT NULL,
    stock_id VARCHAR NOT NULL,
    foreign_net_shares DOUBLE DEFAULT 0,
    foreign_net_twd DOUBLE DEFAULT 0,
    trust_net_shares DOUBLE DEFAULT 0,
    trust_net_twd DOUBLE DEFAULT 0,
    dealer_self_net_shares DOUBLE DEFAULT 0,
    dealer_self_net_twd DOUBLE DEFAULT 0,
    dealer_hedge_net_shares DOUBLE DEFAULT 0,
    dealer_hedge_net_twd DOUBLE DEFAULT 0,
    total_inst_net_twd DOUBLE DEFAULT 0,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (trade_date, stock_id)
);

CREATE TABLE IF NOT EXISTS daily_margin_short (
    trade_date DATE NOT NULL,
    stock_id VARCHAR NOT NULL,
    margin_buy_shares DOUBLE DEFAULT 0,
    margin_sell_shares DOUBLE DEFAULT 0,
    margin_balance_shares DOUBLE DEFAULT 0,
    margin_net_chg_shares DOUBLE DEFAULT 0,
    short_balance_shares DOUBLE DEFAULT 0,
    short_net_chg_shares DOUBLE DEFAULT 0,
    sbl_short_balance_shares DOUBLE DEFAULT 0,
    sbl_short_chg_shares DOUBLE DEFAULT 0,
    day_trade_shares DOUBLE DEFAULT 0,
    day_trade_ratio DOUBLE DEFAULT 0,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (trade_date, stock_id)
);

CREATE TABLE IF NOT EXISTS weekly_tdcc (
    as_of_date DATE NOT NULL,
    available_date DATE NOT NULL,
    stock_id VARCHAR NOT NULL,
    major_400_pct DOUBLE DEFAULT 0,
    major_1000_pct DOUBLE DEFAULT 0,
    retail_10_pct DOUBLE DEFAULT 0,
    total_shareholders INTEGER DEFAULT 0,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (as_of_date, stock_id)
);

CREATE TABLE IF NOT EXISTS daily_futures_oi (
    trade_date DATE NOT NULL,
    contract VARCHAR NOT NULL,
    foreign_oi_net DOUBLE DEFAULT 0,
    foreign_oi_chg DOUBLE DEFAULT 0,
    trust_oi_net DOUBLE DEFAULT 0,
    dealer_oi_net DOUBLE DEFAULT 0,
    top10_net_oi DOUBLE DEFAULT 0,
    retail_mtx_long_short_ratio DOUBLE DEFAULT 0,
    taiex_close DOUBLE DEFAULT 0,
    tx_close DOUBLE DEFAULT 0,
    basis DOUBLE DEFAULT 0,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (trade_date, contract)
);

CREATE TABLE IF NOT EXISTS etf_daily_flow (
    trade_date DATE NOT NULL,
    etf_id VARCHAR NOT NULL,
    nav DOUBLE DEFAULT 0,
    market_price DOUBLE DEFAULT 0,
    premium_discount_pct DOUBLE DEFAULT 0,
    shares_outstanding DOUBLE DEFAULT 0,
    shares_delta DOUBLE DEFAULT 0,
    net_inflow_twd DOUBLE DEFAULT 0,
    source VARCHAR DEFAULT 'unknown',
    PRIMARY KEY (trade_date, etf_id)
);

CREATE TABLE IF NOT EXISTS etf_holdings_snapshot (
    trade_date DATE NOT NULL,
    etf_id VARCHAR NOT NULL,
    stock_id VARCHAR NOT NULL,
    weight DOUBLE DEFAULT 0,
    shares_held DOUBLE DEFAULT 0,
    source_quality VARCHAR DEFAULT 'approx_config',
    PRIMARY KEY (trade_date, etf_id, stock_id)
);

CREATE TABLE IF NOT EXISTS etf_rebalance_events (
    etf_id VARCHAR NOT NULL,
    announce_date DATE NOT NULL,
    effective_date DATE NOT NULL,
    stock_id VARCHAR NOT NULL,
    action VARCHAR NOT NULL,
    transition_days INTEGER DEFAULT 5,
    PRIMARY KEY (etf_id, announce_date, stock_id, action)
);

CREATE TABLE IF NOT EXISTS theme_constituents (
    theme_id VARCHAR NOT NULL,
    theme_name VARCHAR NOT NULL,
    stock_id VARCHAR NOT NULL,
    effective_date DATE NOT NULL,
    heavyweight_bias DOUBLE DEFAULT 0.3,
    track VARCHAR DEFAULT 'curated',
    PRIMARY KEY (theme_id, stock_id, track)
);

CREATE TABLE IF NOT EXISTS dynamic_clusters (
    trade_date DATE NOT NULL,
    cluster_id VARCHAR NOT NULL,
    stock_id VARCHAR NOT NULL,
    avg_corr DOUBLE DEFAULT 0,
    cluster_size INTEGER DEFAULT 0,
    PRIMARY KEY (trade_date, cluster_id, stock_id)
);

CREATE TABLE IF NOT EXISTS daily_theme_features (
    trade_date DATE NOT NULL,
    theme_id VARCHAR NOT NULL,
    theme_name VARCHAR,
    track VARCHAR NOT NULL,
    n_stocks INTEGER,
    spot_chip_score DOUBLE,
    margin_risk_score DOUBLE,
    etf_flow_score DOUBLE,
    settlement_adj_score DOUBLE,
    baseline_score DOUBLE,
    ml_score DOUBLE,
    final_score DOUBLE,
    theme_rank INTEGER,
    theme_rank_pct DOUBLE,
    regime VARCHAR,
    heavyweight_bias DOUBLE,
    foreign_intensity DOUBLE,
    active_trust_intensity DOUBLE,
    passive_trust_intensity DOUBLE,
    chip_breadth DOUBLE,
    day_trade_avg DOUBLE,
    etf_event_flag VARCHAR,
    PRIMARY KEY (trade_date, theme_id, track)
);
"""


class Warehouse:
    """DuckDB + Parquet analytical storage for Taiwan chip rotation system."""

    def __init__(self, db_path: Path | str, parquet_dir: Path | str | None = None) -> None:
        self.is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path)
        if not self.is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.parquet_dir = Path(parquet_dir) if parquet_dir else (Path("data/parquet") if self.is_memory else self.db_path.parent / "parquet")
        if not self.is_memory:
            self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(":memory:" if self.is_memory else str(self.db_path))
        self.init_schema()
        self.bootstrap_from_parquet_if_empty()

    def init_schema(self) -> None:
        self.conn.execute(SCHEMA_SQL)

    def bootstrap_from_parquet_if_empty(self) -> dict[str, int]:
        """Automatically hydrate any empty core DuckDB tables from tracked Parquet files."""
        if not self.parquet_dir.exists():
            return {}
        loaded: dict[str, int] = {}
        for tbl in [
            "daily_prices",
            "daily_institutional",
            "daily_margin_short",
            "weekly_tdcc",
            "daily_futures_oi",
            "etf_daily_flow",
            "daily_theme_features",
        ]:
            existing_cnt = int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            if existing_cnt > 0:
                continue
            pq = self.parquet_dir / f"{tbl}.parquet"
            if not pq.exists():
                continue
            df = pd.read_parquet(pq)
            if not df.empty:
                loaded[tbl] = self.upsert_df(tbl, df)
        if loaded and not self.get_metadata("data_mode"):
            self.set_metadata("data_mode", "finmind_live")
        return loaded

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Warehouse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def set_metadata(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            [key, value],
        )

    def get_metadata(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM metadata WHERE key = ?", [key]).fetchone()
        return row[0] if row else default

    def upsert_df(self, table: str, df: pd.DataFrame) -> int:
        """Idempotently insert or replace rows from a DataFrame into the target DuckDB table."""
        if df is None or df.empty:
            return 0
        # Get target column order from schema
        cols_info = self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
        table_cols = [c[1] for c in cols_info]
        use_cols = [c for c in table_cols if c in df.columns]
        if not use_cols:
            raise ValueError(f"No matching columns found for table {table}: {df.columns.tolist()}")
        staged = df[use_cols].copy()
        self.conn.register("_staged_df", staged)
        cols_sql = ", ".join(use_cols)
        try:
            self.conn.execute(
                f"INSERT OR REPLACE INTO {table} ({cols_sql}) SELECT {cols_sql} FROM _staged_df"
            )
        finally:
            self.conn.unregister("_staged_df")
        return len(staged)

    def query_df(self, sql: str, params: list | None = None) -> pd.DataFrame:
        if params:
            return self.conn.execute(sql, params).df()
        return self.conn.execute(sql).df()

    def table_counts(self) -> dict[str, int]:
        tables = [
            "daily_prices",
            "daily_institutional",
            "daily_margin_short",
            "weekly_tdcc",
            "daily_futures_oi",
            "etf_daily_flow",
            "etf_holdings_snapshot",
            "etf_rebalance_events",
            "theme_constituents",
            "dynamic_clusters",
            "daily_theme_features",
        ]
        counts: dict[str, int] = {}
        for t in tables:
            counts[t] = int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        return counts

    def export_parquet(self, tables: Iterable[str] | None = None) -> list[Path]:
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        target_tables = list(tables) if tables else [
            "daily_prices",
            "daily_institutional",
            "daily_margin_short",
            "weekly_tdcc",
            "daily_futures_oi",
            "etf_daily_flow",
            "daily_theme_features",
        ]
        written: list[Path] = []
        for t in target_tables:
            out_path = self.parquet_dir / f"{t}.parquet"
            self.conn.execute(
                f"COPY (SELECT * FROM {t}) TO '{out_path.as_posix()}' (FORMAT PARQUET)"
            )
            written.append(out_path)
        return written
