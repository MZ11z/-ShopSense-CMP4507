# ShopSense: Entity-Aware Product Search and Ranking

**A Comparative Study of Classical and Neural Text Mining Methods**

**Course:** CMP4507 — Text Mining  
**University:** Bahçeşehir University  
**Group:** 14  
**Authors:** Mustafa Ahmed Hasan and Ahmed Mohammed

## Project Overview

ShopSense is an e-commerce product-search project that compares lexical and neural ranking techniques on the **WANDS (Wayfair ANnotation Dataset)**. It explores how term matching, semantic embeddings, rank fusion, and explicitly extracted product attributes affect relevance ranking. A Streamlit interface demonstrates product search using BM25, BGE, and Hybrid RRF, with optional spelling correction.

## Dataset and Evaluation Protocol

The [WANDS dataset](https://github.com/wayfair/WANDS) contains **42,994 products**, **480 queries**, and **233,448 original human relevance judgments**: Irrelevant (0), Partial (1), and Exact (2).

We used query-disjoint partitions and removed duplicate or conflicting labels:

| Partition | Queries | Clean query–product judgments |
| --- | ---: | ---: |
| Training | 288 | 144,286 |
| Validation | 96 | 41,816 |
| Held-out test | 96 | 45,757 |

The formal evaluation ranks **human-judged candidate products for each query**. The Streamlit application instead searches the **full 42,994-product catalog**. Therefore, the reported nDCG@10, MRR@10, and Recall@10 scores must **not** be interpreted as full-catalog retrieval metrics.

## Methods

- **TF-IDF + cosine similarity:** lexical baseline, compared with basic and fuller product-text representations.
- **BM25:** lexical retrieval with validation-selected parameters (`k1=1.0`, `b=0.5` for the selected full-text configuration).
- **BGE:** pretrained `BAAI/bge-base-en-v1.5` English bi-encoder with 768-dimensional embeddings; **not fine-tuned** on WANDS.
- **Hybrid RRF:** combines BM25 and BGE rank positions using reciprocal rank fusion (`k=60`).
- **Rule-based attribute extraction:** validation experiments with product type, accessory status, color, material, shape, size, and related attributes.
- **LightGBM learning-to-rank:** validation comparison of five base features and a version with eleven additional entity features.

The attribute and LightGBM experiments were performed during development; they are **not required components of the live BM25/BGE/Hybrid search pipeline**.

## Results

**Held-out test (96 queries; judged candidates):**

| Method | nDCG@10 | MRR@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| BM25 tuned | 0.80095 | 0.95660 | 0.10698 |
| BGE base | 0.82363 | **0.98090** | **0.10981** |
| Hybrid RRF | **0.83160** | 0.96503 | 0.10940 |

Hybrid RRF had the highest **mean nDCG@10**, while BGE led on **MRR@10 and Recall@10**. The paired-bootstrap 95% interval for Hybrid minus BGE nDCG@10 included zero; the observed mean difference is **not** sufficient to establish a positive advantage over BGE.

Selected validation comparisons, final-test summary tables, paired-bootstrap results, query case studies, and figures are available under `reports/`.

## Repository Structure

```text
notebooks/
  01_data_exploration.ipynb
  02_text_preprocessing.ipynb
  03_tfidf_baseline.ipynb
  04_bm25.ipynb
  05_bge_embeddings.ipynb
  06_entity_extraction.ipynb
  07_learning_to_rank.ipynb

app.py                     # Streamlit interface
shopsense_core.py          # BM25/BGE/Hybrid search logic
shopsense_spellcheck.py    # Optional spelling correction
final_test_evaluation.py   # Saved-model test evaluation
reports/figures/           # Reported charts
reports/metrics/           # Validation and test summaries
requirements.txt
```

## Environment and Running the Application

The development code targets **Python 3.11** on Windows and currently uses the project folder `D:\ShopSense-CMP4507`. `shopsense_core.py` sets this location directly. Change its `ROOT` configuration before attempting to run the code in a different directory.

To install the Python dependencies from the project directory:

```powershell
python -m pip install -r requirements.txt
```

The spaCy preprocessing notebook uses the `en_core_web_sm` English language model. To run its lemmatization example:

```powershell
python -m spacy download en_core_web_sm
```

**Data and saved models are not distributed in this repository.** Before the application can run, the expected local files must be prepared, including:

- The WANDS raw product and query files under `data/raw/`.
- The saved tuned BM25 index under `models/bm25_full_tuned/`.
- The saved BGE product embeddings, product IDs, and metadata under `models/bge_base_v15_structured_v2/`.

These model artifacts were produced during the project's notebook-based workflow; installing packages or cloning this repository **does not automatically recreate them**. Some notebooks and the final-test evaluation also require local processed judgment/feature tables and train/validation/test query splits. Those datasets and artifacts are excluded from GitHub, so the repository is a documented code-and-results release, **not a self-contained one-command reproduction package**.

Once those artifacts are available at the expected paths, launch the demonstration with:

```powershell
python -m streamlit run app.py
```

The interface supports BM25, BGE, and Hybrid RRF search over the complete product catalog. The optional spelling-correction feature was added after the formal held-out evaluation and is **not part of the reported test metrics**.

## Scope and Limitations

The evaluation uses judged candidate pools rather than unrestricted catalog ranking. Some product requirements, such as exact dimensions or material, may not be enforced by semantic similarity alone. Further annotated tests would be needed to measure spelling-correction robustness and strict attribute matching.

## References

- [WANDS dataset](https://github.com/wayfair/WANDS)
- [BAAI/bge-base-en-v1.5 model card](https://huggingface.co/BAAI/bge-base-en-v1.5)
- Cormack, Clarke, and Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009.
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
