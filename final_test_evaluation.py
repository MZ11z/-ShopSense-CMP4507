"""ShopSense FINAL HELD-OUT TEST — run once after model choice is frozen.

Evaluation scope: *judged candidate pools* for comparability with the saved
validation experiments. Unjudged products are NOT considered irrelevant.
The deployed Streamlit application separately ranks the FULL catalog.

Run from the project's activated Python environment:
  python final_test_evaluation.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

from shopsense_core import (
    ROOT, RAW, PROCESSED, METRICS, FIGURES, RRF_K,
    ShopSenseSearch, configure_local_caches,
)

configure_local_caches()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ndcg_score

SEED = 42
N_BOOTSTRAP = 10000
METRIC_NAMES = ("nDCG@10", "MRR@10", "Recall@10")


def evaluate_ranked(relevance: np.ndarray, scores: np.ndarray, ids: list[str]) -> dict:
    relevance = np.asarray(relevance, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    ids_numeric = np.asarray(ids, dtype=np.int64)
    if len(scores) != len(relevance) or not np.isfinite(scores).all():
        raise ValueError("Bad scores or relevance lengths")
    gains = (2.0 ** relevance) - 1.0
    if not np.any(gains):
        ndcg = 0.0
    elif len(gains) == 1:
        ndcg = 1.0
    else:
        ndcg = float(ndcg_score(gains.reshape(1, -1), scores.reshape(1, -1), k=10))
    ranked = relevance[np.lexsort((ids_numeric, -scores))]
    relevant = ranked >= 1
    positions = np.flatnonzero(relevant[:10])
    mrr = 1.0 / (1 + positions[0]) if len(positions) else 0.0
    recall = float(relevant[:10].sum() / relevant.sum()) if relevant.sum() else 0.0
    return {"nDCG@10": ndcg, "MRR@10": float(mrr), "Recall@10": recall}


def read_test() -> tuple[list[str], pd.DataFrame, dict[str, str]]:
    split = pd.read_csv(PROCESSED.parent / "splits" / "test_queries.csv", dtype=str, keep_default_na=False)
    key = "query_id" if "query_id" in split else "id"
    query_ids = split[key].tolist()
    if len(query_ids) != 96 or len(set(query_ids)) != 96:
        raise ValueError("Expected 96 unique held-out test queries")
    train = pd.read_csv(PROCESSED.parent / "splits" / "train_queries.csv", dtype=str)
    val = pd.read_csv(PROCESSED.parent / "splits" / "val_queries.csv", dtype=str)
    train_key = "query_id" if "query_id" in train else "id"
    val_key = "query_id" if "query_id" in val else "id"
    assert set(query_ids).isdisjoint(set(train[train_key]))
    assert set(query_ids).isdisjoint(set(val[val_key]))
    labels = pd.read_csv(
        PROCESSED / "test_labels_clean.csv",
        dtype={"query_id": str, "product_id": str},
    )
    label_map = {"exact": 2, "partial": 1, "irrelevant": 0, "2": 2, "1": 1, "0": 0}
    labels["relevance"] = labels["label"].astype(str).str.strip().str.lower().map(label_map)
    if labels["relevance"].isna().any():
        raise ValueError("Unexpected test relevance labels")
    labels["relevance"] = labels["relevance"].astype(np.int32)
    if labels.duplicated(["query_id", "product_id"]).any():
        raise ValueError("Duplicate cleaned test query–product judgments")
    if set(labels["query_id"]) != set(query_ids):
        raise ValueError("Test judgments and test split differ")
    query_data = pd.read_csv(RAW / "query.csv", sep="\t", dtype=str, keep_default_na=False)
    query_lookup = dict(zip(query_data["query_id"], query_data["query"]))
    if not set(query_ids).issubset(query_lookup):
        raise ValueError("Some held-out test queries not found")
    return query_ids, labels, query_lookup


def bootstrap_paired(df: pd.DataFrame, a: str, b: str, label: str) -> dict:
    difference = (df[f"{a}_nDCG@10"] - df[f"{b}_nDCG@10"]).to_numpy(np.float64)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(difference), size=(N_BOOTSTRAP, len(difference)))
    means = difference[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "Comparison": label,
        "Mean Difference": float(difference.mean()),
        "95% CI Lower": float(low),
        "95% CI Upper": float(high),
        "Wins": int((difference > 1e-10).sum()),
        "Losses": int((difference < -1e-10).sum()),
        "Ties": int((np.abs(difference) <= 1e-10).sum()),
    }


def validation_comparison() -> pd.DataFrame:
    """Read recorded validation results. Use no invented test or model numbers."""
    records = {}
    files = [
        METRICS / "hybrid_rrf_validation_summary.csv",
        METRICS / "bm25_entity_validation_summary.csv",
        METRICS / "bge_entity_validation_summary.csv",
        METRICS / "ltr_validation_summary.csv",
    ]
    for file in files:
        if not file.exists():
            continue
        frame = pd.read_csv(file)
        if not {"Model", "nDCG@10"}.issubset(frame.columns):
            continue
        for _, row in frame.iterrows():
            records[str(row["Model"])] = float(row["nDCG@10"])
    # TF-IDF Full is a documented earlier validation result (0.7446 rounded).
    # Keep it explicitly labeled as a rounded earlier notebook value.
    records["TF-IDF Full (rounded)"] = 0.7446
    order = [
        "TF-IDF Full (rounded)", "BM25 Tuned", "BGE Base",
        "BM25 + Entity", "BGE + Entity", "BM25 + BGE Hybrid",
        "Hybrid RRF", "LTR Base", "LTR + Entity",
    ]
    seen = set()
    rows = []
    for name in order:
        if name in records and name not in seen:
            rows.append({"Model": name, "nDCG@10": records[name]})
            seen.add(name)
    return pd.DataFrame(rows)


def plot_metric_comparison(frame: pd.DataFrame, title: str, dest: Path) -> None:
    frame = frame.sort_values("nDCG@10").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, max(5.2, 0.53 * len(frame) + 1.6)))
    bars = ax.barh(frame["Model"], frame["nDCG@10"])
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Mean nDCG@10")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(dest, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_figures(summary: pd.DataFrame, detailed: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    validation = validation_comparison()
    if len(validation):
        plot_metric_comparison(
            validation,
            "ShopSense | VALIDATION (judged candidates) — exploratory selection",
            FIGURES / "validation_model_comparison.png",
        )
    plot_metric_comparison(
        summary[["Model", "nDCG@10"]],
        "ShopSense | HELD-OUT TEST (judged candidates) — frozen models",
        FIGURES / "final_test_model_comparison.png",
    )
    # Per-query improvement vs BGE for the frozen hybrid model.
    delta = detailed["Hybrid_nDCG@10"] - detailed["BGE_nDCG@10"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hist(delta, bins=22, edgecolor="black", alpha=0.78)
    ax.axvline(0, linestyle="--", label="No difference")
    ax.axvline(delta.mean(), label=f"Mean difference: {delta.mean():+.4f}")
    ax.set_xlabel("Per-query nDCG@10 difference (Hybrid − BGE)")
    ax.set_ylabel("Number of test queries")
    ax.set_title("Held-out test | query-level improvements and regressions")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_test_query_differences.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(detailed["BGE_nDCG@10"], detailed["Hybrid_nDCG@10"], alpha=0.65)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Equal performance")
    ax.set(xlabel="BGE — nDCG@10", ylabel="Hybrid RRF — nDCG@10", xlim=(0, 1.03), ylim=(0, 1.03))
    ax.set_title("Held-out test | Hybrid vs BGE per query")
    ax.grid(alpha=0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "final_test_hybrid_vs_bge_scatter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    output = METRICS / "final_test_per_query.csv"
    if output.exists():
        print("Final test was previously evaluated and saved:", output)
        print("Results are not recomputed; this protects the held-out test from repeated selection.")
        print("For the existing plots, see:", FIGURES)
        return

    print("=" * 74)
    print("ShopSense — FINAL HELD-OUT TEST (frozen RRF k=60)")
    print("Scope: all judged products for each test query, NOT full-catalog precision")
    print("=" * 74)
    query_ids, labels, lookup = read_test()
    print("Test queries:", len(query_ids), "Judged pairs:", len(labels))
    print("Loading saved BM25 + BGE; no model training...")
    search_engine = ShopSenseSearch()
    grouped = {qid: group for qid, group in labels.groupby("query_id", sort=False)}
    records = []
    timings = []
    for index, qid in enumerate(query_ids, 1):
        start = perf_counter()
        query = lookup[qid]
        group = grouped[qid]
        ids = group["product_id"].astype(str).tolist()
        rows = np.array([search_engine.raw_id_to_row[pid] for pid in ids], dtype=np.int64)
        relevant = group["relevance"].to_numpy(dtype=np.int32)
        bm25_full, bge_full = search_engine.score_query(query)
        bm25_judged, bge_judged = bm25_full[rows], bge_full[rows]
        # Identical ranking scope to the frozen validation RRF evaluation.
        hybrid_judged = search_engine.rrf_from_scores(bm25_judged, bge_judged)
        record = {"query_id": qid, "query": query, "n_judged": len(ids), "n_relevant": int((relevant >= 1).sum())}
        for name, scores in [("BM25", bm25_judged), ("BGE", bge_judged), ("Hybrid", hybrid_judged)]:
            for metric, value in evaluate_ranked(relevant, scores, ids).items():
                record[f"{name}_{metric}"] = value
        timings.append(1000 * (perf_counter() - start))
        record["query_latency_ms"] = timings[-1]
        records.append(record)
        if index % 20 == 0 or index == len(query_ids):
            print(f"  Completed {index}/{len(query_ids)} test queries")
    detailed = pd.DataFrame(records)
    assert len(detailed) == 96 and detailed["query_id"].is_unique
    summary_rows = []
    for name in ["BM25", "BGE", "Hybrid"]:
        summary_rows.append({
            "Model": {"BM25": "BM25 Tuned", "BGE": "BGE Base", "Hybrid": "BM25 + BGE Hybrid RRF"}[name],
            **{m: float(detailed[f"{name}_{m}"].mean()) for m in METRIC_NAMES},
        })
    summary = pd.DataFrame(summary_rows).sort_values("nDCG@10", ascending=False)
    stats = pd.DataFrame([
        bootstrap_paired(detailed, "Hybrid", "BGE", "Hybrid vs BGE"),
        bootstrap_paired(detailed, "Hybrid", "BM25", "Hybrid vs BM25"),
    ])
    detailed["Delta_Hybrid_vs_BGE"] = detailed["Hybrid_nDCG@10"] - detailed["BGE_nDCG@10"]
    detailed["Delta_Hybrid_vs_BM25"] = detailed["Hybrid_nDCG@10"] - detailed["BM25_nDCG@10"]
    case_cols = [
        "query_id", "query", "BM25_nDCG@10", "BGE_nDCG@10",
        "Hybrid_nDCG@10", "Delta_Hybrid_vs_BGE", "Delta_Hybrid_vs_BM25",
    ]
    interesting = pd.concat([
        detailed.nlargest(8, "Delta_Hybrid_vs_BGE"),
        detailed.nsmallest(8, "Delta_Hybrid_vs_BGE"),
    ])[case_cols].drop_duplicates("query_id")
    # All evaluations and charts only use stored, genuinely computed test values.
    detailed.to_csv(output, index=False)
    summary.to_csv(METRICS / "final_test_summary.csv", index=False)
    stats.to_csv(METRICS / "final_test_paired_bootstrap.csv", index=False)
    interesting.to_csv(METRICS / "final_test_query_case_studies.csv", index=False)
    create_figures(summary, detailed)
    print("\nFINAL TEST SUMMARY:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nPAIRED BOOTSTRAP (descriptive; selected models were frozen before test):")
    print(stats.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nMean query latency (BM25 + BGE + judged ranking):", round(np.mean(timings), 1), "ms")
    print("Saved CSVs to", METRICS)
    print("Saved 4 presentation-ready PNG charts to", FIGURES)
    print("IMPORTANT: Test nDCG describes judged candidate ranking only, not catalog-wide retrieval.")


if __name__ == "__main__":
    main()
