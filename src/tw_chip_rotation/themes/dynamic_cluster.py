from __future__ import annotations

from datetime import date
import networkx as nx
import numpy as np
import pandas as pd


def compute_dynamic_clusters(
    prices_df: pd.DataFrame,
    futures_df: pd.DataFrame | None = None,
    lookback_days: int = 60,
    rebalance_weekday: int = 4,
    min_corr_threshold: float = 0.45,
    min_cluster_size: int = 4,
    max_cluster_size: int = 20,
) -> pd.DataFrame:
    """Discover data-driven stock clusters using strictly causal trailing return correlations.

    On each rebalance weekday (default Friday), computes excess returns over the trailing
    `lookback_days` trading days (strictly <= trade_date), constructs a correlation graph,
    and applies deterministic Louvain community detection.
    """
    if prices_df.empty:
        return pd.DataFrame(columns=["trade_date", "cluster_id", "stock_id", "avg_corr", "cluster_size"])

    px = prices_df[["trade_date", "stock_id", "close"]].copy()
    px["trade_date"] = pd.to_datetime(px["trade_date"]).dt.date
    piv = px.pivot_table(index="trade_date", columns="stock_id", values="close").sort_index()
    rets = piv.pct_change(fill_method=None)

    # Subtract market return to isolate thematic co-movement rather than pure market beta
    if futures_df is not None and not futures_df.empty and "taiex_close" in futures_df.columns:
        mkt = (
            futures_df.assign(trade_date=pd.to_datetime(futures_df["trade_date"]).dt.date)
            .drop_duplicates("trade_date")
            .set_index("trade_date")["taiex_close"]
            .sort_index()
            .pct_change(fill_method=None)
        )
        excess = rets.sub(mkt.reindex(rets.index).fillna(0.0), axis=0)
    else:
        excess = rets.sub(rets.mean(axis=1), axis=0)

    all_dates = list(excess.index)
    rows: list[dict] = []

    for idx in range(lookback_days, len(all_dates)):
        d: date = all_dates[idx]
        if d.weekday() != rebalance_weekday and idx != len(all_dates) - 1:
            continue
        window = excess.iloc[idx - lookback_days + 1 : idx + 1]
        valid_cols = window.columns[window.notna().sum() >= int(lookback_days * 0.7)]
        if len(valid_cols) < min_cluster_size:
            continue
        corr = window[valid_cols].corr().fillna(0.0)
        stocks = list(corr.columns)
        mat = corr.to_numpy()

        G = nx.Graph()
        G.add_nodes_from(stocks)
        n = len(stocks)
        for i in range(n):
            for j in range(i + 1, n):
                c = float(mat[i, j])
                if c >= min_corr_threshold:
                    G.add_edge(stocks[i], stocks[j], weight=c)

        if G.number_of_edges() == 0:
            continue

        communities = nx.community.louvain_communities(G, weight="weight", seed=42)
        c_idx = 0
        for comm in sorted(communities, key=lambda s: (-len(s), sorted(s)[0])):
            members = sorted(comm)
            if len(members) < min_cluster_size:
                continue
            if len(members) > max_cluster_size:
                # Keep top central nodes within the cluster
                deg = G.degree(members, weight="weight")
                members = [m for m, _ in sorted(deg, key=lambda x: -x[1])[:max_cluster_size]]
            sub_corr = corr.loc[members, members].to_numpy()
            upper = sub_corr[np.triu_indices(len(members), k=1)]
            avg_c = float(np.mean(upper)) if len(upper) > 0 else 0.0
            c_idx += 1
            cid = f"dyn_cluster_{c_idx:02d}"
            for sid in members:
                rows.append(
                    {
                        "trade_date": d,
                        "cluster_id": cid,
                        "stock_id": sid,
                        "avg_corr": avg_c,
                        "cluster_size": len(members),
                    }
                )

    return pd.DataFrame(rows)


def detect_emerging_clusters(
    latest_clusters: pd.DataFrame,
    curated_constituents: pd.DataFrame,
    max_jaccard_overlap: float = 0.40,
) -> pd.DataFrame:
    """Identify dynamic clusters that have low overlap with known curated themes (potential emerging themes)."""
    if latest_clusters.empty:
        return pd.DataFrame(columns=["cluster_id", "stocks", "cluster_size", "avg_corr", "best_curated_match", "max_jaccard", "is_emerging"])

    curated_sets: dict[str, set[str]] = {}
    if not curated_constituents.empty:
        for tid, grp in curated_constituents.groupby("theme_id"):
            curated_sets[str(tid)] = set(grp["stock_id"].astype(str))

    rows = []
    for cid, grp in latest_clusters.groupby("cluster_id"):
        members = set(grp["stock_id"].astype(str))
        best_match = "none"
        best_j = 0.0
        for tid, cset in curated_sets.items():
            union = members | cset
            j = len(members & cset) / len(union) if union else 0.0
            if j > best_j:
                best_j = j
                best_match = tid
        rows.append(
            {
                "cluster_id": str(cid),
                "stocks": ",".join(sorted(members)),
                "cluster_size": len(members),
                "avg_corr": float(grp["avg_corr"].iloc[0]),
                "best_curated_match": best_match,
                "max_jaccard": round(best_j, 3),
                "is_emerging": best_j < max_jaccard_overlap,
            }
        )
    return pd.DataFrame(rows).sort_values(["is_emerging", "avg_corr"], ascending=[False, False])
