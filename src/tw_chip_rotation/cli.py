from __future__ import annotations

from datetime import date
from pathlib import Path
import typer
from rich.console import Console
from rich.table import Table
import pandas as pd

from .backtest.engine import BacktestConfig, run_ablation_study, run_backtest
from .backtest.metrics import compute_factor_ic_decay, compute_settlement_window_tests
from .config import load_config
from .features.pipeline import build_all_features
from .models.baseline import score_baseline_themes
from .models.ml_ranker import run_walk_forward_ml
from .providers.sync import sync_warehouse
from .reports.daily_report import generate_daily_reports
from .storage.warehouse import Warehouse

app = typer.Typer(help="Taiwan Stock Theme Chip Rotation, Foreign Settlement & ETF Rebalancing CLI")
console = Console()


@app.command()
def sync(
    mode: str = typer.Option("synthetic", help="Data provider mode: synthetic | finmind | live"),
    start_date: str | None = typer.Option(None, help="Override start date YYYY-MM-DD"),
    end_date: str | None = typer.Option(None, help="Override end date YYYY-MM-DD"),
    root: Path | None = typer.Option(None, help="Project root directory"),
) -> None:
    """Sync market, institutional, margin/short, TDCC, futures OI, and ETF data into DuckDB."""
    cfg = load_config(root)
    s = date.fromisoformat(start_date) if start_date else None
    e = date.fromisoformat(end_date) if end_date else None
    with Warehouse(cfg.db_path, cfg.parquet_dir) as wh:
        counts = sync_warehouse(cfg, wh, mode=mode, start_date=s, end_date=e)
        wh.export_parquet()
    console.print(f"[bold green]Sync complete ({mode})![/bold green]")
    for k, v in counts.items():
        console.print(f"  {k}: {v:,} rows")


@app.command("run-all")
def run_all(
    mode: str | None = typer.Option(None, help="Optional: sync first with synthetic|finmind|live"),
    root: Path | None = typer.Option(None, help="Project root directory"),
) -> None:
    """Build features, score Baseline + Walk-Forward ML, run backtest + ablation, and emit daily reports."""
    cfg = load_config(root)
    with Warehouse(cfg.db_path, cfg.parquet_dir) as wh:
        if mode:
            sync_warehouse(cfg, wh, mode=mode)
        data_mode = wh.get_metadata("data_mode", "unknown") or "unknown"
        console.print(f"[cyan]Building dual-track features (data_mode={data_mode})...[/cyan]")
        bundle = build_all_features(cfg, wh, save_to_db=True)
        curated = wh.query_df("SELECT * FROM theme_constituents WHERE track = 'curated'")

        # Track A: Baseline
        scored = score_baseline_themes(bundle.theme_features, weights=cfg.settings["factors"]["baseline_weights"])

        # Track B: Walk-Forward ML Challenger
        ml_res = run_walk_forward_ml(cfg, scored, bundle.stock_panel, curated)
        scored = ml_res.scored_df

        # Persist daily_theme_features
        wh.upsert_df("daily_theme_features", scored)
        wh.export_parquet(["daily_theme_features"])

        # Run Backtests (Track A Baseline vs Track B ML OOS comparison)
        bcfg = BacktestConfig.from_app_config(cfg)
        bt_base = run_backtest(cfg, scored, bundle.stock_panel, curated, bundle.regime_df, bt_cfg=bcfg)

        # ML challenger backtest on dates with ML predictions
        ml_ready = scored.copy()
        ml_ready["final_score"] = ml_ready["ml_score"].fillna(ml_ready["baseline_score"])
        ml_ready["theme_rank"] = (
            ml_ready.groupby(["trade_date", "track"])["final_score"]
            .rank(ascending=False, method="first")
            .astype(int)
        )
        ml_ready["theme_rank_pct"] = ml_ready.groupby(["trade_date", "track"])["final_score"].rank(ascending=False, pct=True)
        bt_ml = run_backtest(cfg, ml_ready, bundle.stock_panel, curated, bundle.regime_df, bt_cfg=bcfg)

        min_imp = float(cfg.settings["ml"].get("min_sharpe_improvement", 0.15))
        use_ml = (bt_ml.metrics_net.get("sharpe", 0) - bt_base.metrics_net.get("sharpe", 0)) >= min_imp
        active_model = "Track B (Walk-Forward ML)" if use_ml else "Track A (Interpretable Multi-Factor Baseline)"
        wh.set_metadata("active_model", active_model)

        # Diagnostics & Ablation
        ic_df = compute_factor_ic_decay(scored, bundle.stock_panel, curated)
        settle_df = compute_settlement_window_tests(scored, bundle.stock_panel, curated, bundle.regime_df)
        ablation_df = run_ablation_study(cfg, bundle.theme_features, bundle.stock_panel, curated, bundle.regime_df)

        # Generate daily post-market reports
        md_p, html_p = generate_daily_reports(
            cfg,
            ml_ready if use_ml else scored,
            bundle.stock_panel,
            curated,
            bundle.regime_df,
            bundle.dynamic_clusters,
            data_mode=data_mode,
        )

    # Pretty console summary
    console.print(f"\n[bold green]Active Model Selected:[/bold green] {active_model}")
    console.print(
        f"OOS Spearman Rank IC ({ml_res.oos_dates_count} days) — "
        f"Baseline: {ml_res.oos_ic_baseline:.4f} | LightGBM: {ml_res.oos_ic_lgbm:.4f} | Ridge: {ml_res.oos_ic_ridge:.4f}"
    )

    t1 = Table(title="Backtest Net Summary (2021-2026)")
    for c in ["Model", "CAGR", "TAIEX CAGR", "Alpha", "Sharpe", "MDD", "Win Rate", "Profit Factor", "Trades", "Gap Skips"]:
        t1.add_column(c)
    for label, res in [("Track A Baseline (Net)", bt_base), ("Track B ML Challenger (Net)", bt_ml)]:
        m = res.metrics_net
        t1.add_row(
            label,
            f"{m.get('cagr', 0)*100:.2f}%",
            f"{m.get('benchmark_cagr', 0)*100:.2f}%",
            f"{m.get('alpha_cagr', 0)*100:+.2f}%",
            f"{m.get('sharpe', 0):.2f}",
            f"{m.get('max_drawdown', 0)*100:.2f}%",
            f"{m.get('win_rate', 0)*100:.1f}%",
            f"{m.get('profit_factor', 0):.2f}",
            str(m.get("n_trades", 0)),
            str(res.skipped_gap_entries),
        )
    ew = bt_base.theme_ew_metrics
    t1.add_row(
        "Theme Equal-Weight Basket",
        f"{ew.get('cagr', 0)*100:.2f}%",
        f"{ew.get('benchmark_cagr', 0)*100:.2f}%",
        f"{ew.get('alpha_cagr', 0)*100:+.2f}%",
        f"{ew.get('sharpe', 0):.2f}",
        f"{ew.get('max_drawdown', 0)*100:.2f}%",
        "-",
        "-",
        "-",
        "-",
    )
    console.print(t1)

    console.print("\n[bold]Ablation Study:[/bold]")
    console.print(ablation_df.to_string(index=False) if not ablation_df.empty else "  (insufficient history for ablation)")

    console.print("\n[bold]Multi-Horizon Factor IC Decay (T+1/3/5/10):[/bold]")
    console.print(ic_df.to_string(index=False) if not ic_df.empty else "  (insufficient history for multi-horizon IC)")

    console.print("\n[bold]Settlement Window Statistical Tests (OTC minus Heavyweight):[/bold]")
    console.print(settle_df.to_string(index=False) if not settle_df.empty else "  (insufficient history for settlement t-tests)")

    console.print("\n[bold]Yearly Breakdown (Track A Baseline):[/bold]")
    console.print(bt_base.yearly_breakdown.to_string(index=False) if not bt_base.yearly_breakdown.empty else "  (short live window; run FinMind backfill for multi-year breakdown)")

    console.print(f"\n[bold cyan]Daily Reports Generated:[/bold cyan]\n  - {md_p}\n  - {html_p}")


@app.command("daily-report")
def daily_report_cmd(
    root: Path | None = typer.Option(None, help="Project root directory"),
) -> None:
    """Fast-generate today's post-market Markdown & HTML decision reports without full backtest."""
    cfg = load_config(root)
    with Warehouse(cfg.db_path, cfg.parquet_dir) as wh:
        data_mode = wh.get_metadata("data_mode", "unknown") or "unknown"
        bundle = build_all_features(cfg, wh, save_to_db=False)
        curated = wh.query_df("SELECT * FROM theme_constituents WHERE track = ?", ["curated"])
        scored = score_baseline_themes(bundle.theme_features, weights=cfg.settings["factors"]["baseline_weights"])
        md_p, html_p = generate_daily_reports(
            cfg,
            scored,
            bundle.stock_panel,
            curated,
            bundle.regime_df,
            bundle.dynamic_clusters,
            data_mode=data_mode,
        )
    console.print(f"[bold cyan]Daily Reports Generated:[/bold cyan]\n  - {md_p}\n  - {html_p}")


if __name__ == "__main__":
    app()
