from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tw_chip_rotation.backtest.engine import BacktestConfig, run_backtest
from tw_chip_rotation.config import load_config
from tw_chip_rotation.features.pipeline import build_all_features
from tw_chip_rotation.models.baseline import score_baseline_themes
from tw_chip_rotation.storage.warehouse import Warehouse


def main() -> None:
    cfg = load_config(ROOT)
    with Warehouse(cfg.db_path, cfg.parquet_dir) as wh:
        bundle = build_all_features(cfg, wh, save_to_db=False)
        curated = wh.query_df("SELECT * FROM theme_constituents WHERE track = 'curated'")

    scored = score_baseline_themes(bundle.theme_features, weights=cfg.settings["factors"]["baseline_weights"])
    base_bt = BacktestConfig.from_app_config(cfg)

    rows = []
    for gap_pct in [0.015, 0.02, 0.03, 0.99]:
        for atr_m in [2.8, 3.2, 3.8]:
            for stop_p in [-0.10]:
                bcfg = BacktestConfig(**{**base_bt.__dict__})
                bcfg.enable_gap_filter = gap_pct < 0.5
                bcfg.max_gap_up_pct = gap_pct
                bcfg.atr_trailing_mult = atr_m
                bcfg.stock_stop_loss_pct = stop_p
                res = run_backtest(cfg, scored, bundle.stock_panel, curated, bundle.regime_df, bt_cfg=bcfg)
                m = res.metrics_net
                rows.append(
                    {
                        "gap_cap": "OFF" if gap_pct > 0.5 else f"+{gap_pct*100:.0f}%",
                        "atr_mult": atr_m,
                        "stop_loss": f"{stop_p*100:.0f}%",
                        "cagr": round(m.get("cagr", 0.0) * 100, 2),
                        "sharpe": m.get("sharpe", 0.0),
                        "mdd": round(m.get("max_drawdown", 0.0) * 100, 2),
                        "win_rate": round(m.get("win_rate", 0.0) * 100, 1),
                        "skipped_gaps": res.skipped_gap_entries,
                    }
                )
    out = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    print("\n=== Parameter Stability / Plateau Check (Top 12 by Net Sharpe) ===")
    print(out.head(12).to_string(index=False))
    print(
        f"\nMedian Net Sharpe across all {len(out)} combinations: {out['sharpe'].median():.3f} "
        f"(Min: {out['sharpe'].min():.3f}, Max: {out['sharpe'].max():.3f})"
    )


if __name__ == "__main__":
    main()
