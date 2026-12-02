"""ShopSense: qualitative full-catalog stress test for presentation readiness.

Usage (PowerShell, project root):
    python shopsense_batch_review.py

Reads existing BM25 / BGE models via shopsense_core.py. Does not train,
access held-out relevance labels, or calculate nDCG.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from shopsense_core import ROOT, ShopSenseSearch

TOP_K = 5
MODELS = ("BM25", "BGE", "Hybrid RRF")
OUTPUT = ROOT / "reports" / "manual_review"
OUTPUT.mkdir(parents=True, exist_ok=True)

# A broad qualitative sample, not additional model tuning or a benchmark.
TEST_CASES = [
    ("outdoor patio furniture", "Main product vs accessory", "Should mostly show furniture, not furniture covers"),
    ("outdoor patio furniture cover", "Main product vs accessory", "Should show protective furniture covers"),
    ("dining table", "Main product vs accessory", "Should show tables, not primarily table covers"),
    ("dining table cover", "Main product vs accessory", "Should show covers / tablecloths"),
    ("comfortable couch", "Semantic / synonym", "Should show sofas or suitable couches"),
    ("beds that have leds", "Semantic / feature", "Should prioritize beds with LED lighting"),
    ("stainless steel kitchen strainer", "Semantic / synonym", "Should show strainers or colanders"),
    ("kitchen islands with seating", "Product + function", "Should show kitchen islands with seating"),
    ("closet pull out valet rod", "Specific functional part", "Should show valet rods / pull-out closet accessories"),
    ("round black wooden dining table", "Attribute constraints", "Should match table type, color, material and shape"),
    ("gray leather cocktail table", "Attribute constraints", "Should match cocktail table, gray, leather where available"),
    ("black leather office chair", "Attribute constraints", "Should show black leather office chairs (not unrelated chairs)"),
    ("blue velvet sofa", "Attribute constraints", "Should show velvet sofas in blue where available"),
    ("46 inch closet door", "Numeric size", "Should show closet doors with requested size if available"),
    ("ge top loading washer 4.5", "Brand and numeric spec", "Should prioritize GE top-load washers, preferably matching capacity"),
    ("cloud modular sectional", "Specific terminology", "Should find modular sectional sofas"),
    ("zodiac pillow", "Specific term", "Should find zodiac-themed pillows"),
    ("7qt slow cooker", "Number + unit", "Should find seven-quart slow cookers"),
    ("twin bed frame", "Size / type", "Should show twin-size bed frames"),
    ("pool floats", "Category and plural", "Should show pool floats, not only pool accessories"),
    ("enclosed shoe rack", "Product + function", "Should show enclosed shoe racks / shoe cabinets"),
    ("storage ottoman", "Product + function", "Should show ottomans with storage"),
    ("clear shower curtain", "Color / transparency", "Should show transparent shower curtains"),
    ("outdor patio furnture", "Typo robustness", "Should ideally handle misspellings; failure is useful to report"),
]


def get_order(scores: np.ndarray, product_ids_numeric: np.ndarray) -> np.ndarray:
    return np.lexsort((product_ids_numeric, -scores))[:TOP_K]


def top_title(s: str, maxchars: int = 67) -> str:
    s = str(s).strip()
    return s if len(s) <= maxchars else s[: maxchars - 1] + "…"


def main():
    print("=" * 77)
    print("ShopSense — FULL-CATALOG QUALITATIVE STRESS TEST")
    print(f"{len(TEST_CASES)} searches × {len(MODELS)} models × top {TOP_K} results")
    print("No retraining. No test labels. No new evaluation metric.")
    print("=" * 77)

    t_init = perf_counter()
    search = ShopSenseSearch()
    print(f"Loaded saved models in {perf_counter() - t_init:.1f} sec")

    records = []
    overview = []

    for i, (query, category, expectation) in enumerate(TEST_CASES, start=1):
        start = perf_counter()
        bm25_scores, bge_scores = search.score_query(query)
        hybrid_scores = search.rrf_from_scores(bm25_scores, bge_scores)
        ms = 1000.0 * (perf_counter() - start)

        score_map = {"BM25": bm25_scores, "BGE": bge_scores, "Hybrid RRF": hybrid_scores}
        row = {"test_number": i, "query": query, "test_category": category,
               "what_to_check": expectation, "shared_scoring_time_ms": round(ms, 1)}

        for model in MODELS:
            indices = get_order(score_map[model], search.numeric_raw_ids)
            names = []
            categories = []
            for rank, idx in enumerate(indices, start=1):
                product = search.products.iloc[int(idx)]
                pid = str(product["product_id"])
                name = str(product["product_name"])
                pclass = str(product["product_class"])
                names.append(name)
                categories.append(pclass)
                records.append({
                    "test_number": i, "query": query, "test_category": category,
                    "what_to_check": expectation, "model": model, "rank": rank,
                    "product_id": pid, "product_name": name, "product_class": pclass,
                    "bm25_score": round(float(bm25_scores[idx]), 4),
                    "bge_similarity": round(float(bge_scores[idx]), 4),
                    # Do not show RRF scores to the user; only its final ranks.
                    "human_label_good_partial_wrong": "",
                    "reviewer_notes": "",
                })
            row[f"{model}_top1_name"] = names[0]
            row[f"{model}_top1_class"] = categories[0]
            row[f"{model}_top5_names"] = " | ".join(names)
        overview.append(row)
        print(f"[{i:02d}/{len(TEST_CASES)}] {query} ({ms:.0f} ms)")
        print("   BM25:   ", top_title(row["BM25_top1_name"]))
        print("   BGE:    ", top_title(row["BGE_top1_name"]))
        print("   HYBRID: ", top_title(row["Hybrid RRF_top1_name"]))

    detail = pd.DataFrame(records)
    summary = pd.DataFrame(overview)

    full_path = OUTPUT / "batch_search_top5_all_models.csv"
    summary_path = OUTPUT / "batch_search_summary.csv"
    html_path = OUTPUT / "batch_search_visual_review.html"

    detail.to_csv(full_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    sections = []
    for i, (query, category, expectation) in enumerate(TEST_CASES, start=1):
        tables = []
        for model in MODELS:
            subset = detail[(detail.test_number == i) & (detail.model == model)]
            body = "".join(
                "<tr><td>" + str(int(row["rank"])) + "</td><td>" +
                html.escape(str(row["product_name"])) + "</td><td>" +
                html.escape(str(row["product_class"])) + "</td><td>" +
                (f"{row['bm25_score']:.2f}" if model == "BM25" else f"{row['bge_similarity']:.3f}" if model == "BGE" else "—") + "</td></tr>"
                for _, row in subset.iterrows()
            )
            metric = "BM25 score" if model == "BM25" else "BGE cosine" if model == "BGE" else "Combined rank"
            tables.append(f"<div class='panel'><h3>{html.escape(model)}</h3>"
                          f"<table><thead><tr><th>#</th><th>Product</th><th>Category</th><th>{metric}</th></tr></thead>"
                          f"<tbody>{body}</tbody></table></div>")
        sections.append(f"<section><div class='section-header'>"
                        f"<span class='count'>#{i:02d}</span>"
                        f"<div><h2>{html.escape(query)}</h2><div class='hint'>{html.escape(category)} · "
                        f"{html.escape(expectation)}</div></div></div>"
                        f"<div class='grid'>{''.join(tables)}</div></section>")
    doc = """<!doctype html><html lang='en'><head><meta charset='utf-8'>
    <meta name='viewport' content='width=device-width,initial-scale=1'>
    <title>ShopSense — Search Quality Review</title>
    <style>
    :root{font-family:Inter,Segoe UI,Arial,sans-serif;color:#eaf1f8;background:#0a1523}
    body{margin:0;padding:25px;max-width:1800px;margin:auto}h1{font-size:31px;margin:4px 0}
    header{border-bottom:1px solid #40546b;padding:13px 0 24px;margin-bottom:25px}
    .hint,small{color:#9fb0c3;font-size:13px}.tag{display:inline-block;background:#163454;border:1px solid #3f709a;
    border-radius:24px;padding:6px 13px;font-size:12px;font-weight:700;color:#b7e7ff}
    section{background:#0e2031;border:1px solid #2d4860;border-radius:14px;margin:20px 0;padding:17px 20px}
    .section-header{display:flex;gap:16px;align-items:center;margin-bottom:14px}.section-header h2{margin:0 0 7px;font-size:21px}
    .count{color:#7dccff;font-size:22px;font-weight:800}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px}
    .panel{border:1px solid #38516a;border-radius:10px;overflow:hidden;background:#13283e}
    h3{font-size:15px;background:#1e3c55;padding:12px;margin:0}table{border-collapse:collapse;width:100%;font-size:12px}
    th,td{padding:9px;border-bottom:1px solid #30455b;vertical-align:top;text-align:left;overflow-wrap:anywhere}
    th{color:#b6d2e9;font-weight:700}td:first-child{color:#9adfff;font-weight:700}
    .note{color:#ffd79e;font-size:13px;margin-top:7px}.subtitle{line-height:1.65;color:#b7c8da;max-width:1100px}
    @media(max-width:1050px){.grid{grid-template-columns:1fr}}
    @media print{body{background:white;color:black}section,.panel{break-inside:avoid;background:white;color:black}}
    </style></head><body><header><div class='tag'>SHOP SENSE · QUALITATIVE QA</div>
    <h1>Full-Catalog Search Stress Test</h1>
    <p class='subtitle'>""" + f"{len(TEST_CASES)} different user queries · BM25 vs BGE vs Hybrid RRF · Top {TOP_K} products each. " + """
    Visual review only. This is <strong>not</strong> nDCG, accuracy, or a replacement for the held-out test.
    Results are drawn from the complete catalog of 42,994 products.</p>
    <p class='note'>Review each row for actual intent, product type, attributes, and accessories. A high rank is not proof of correctness.</p>
    </header>""" + "".join(sections) + "</body></html>"
    html_path.write_text(doc, encoding="utf-8")

    print("\n" + "=" * 77)
    print("DONE. Files generated for human review:")
    print("-", summary_path)
    print("-", full_path)
    print("-", html_path)
    print("\nOpen the HTML report in your browser, and manually inspect results.")
    print("No scores or metrics in your existing experiments were modified.")


if __name__ == "__main__":
    main()
