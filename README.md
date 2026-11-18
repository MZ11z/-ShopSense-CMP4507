# ShopSense

## Entity-Aware Product Search and Ranking

A Text Mining project developed for CMP4507 at
Bahcesehir University.

## Project Objective

ShopSense is an intelligent e-commerce product
search system that combines classical NLP,
neural semantic retrieval, and product-attribute
extraction.

The system aims to retrieve and rank relevant
home-product listings from natural-language queries.

## Dataset

WANDS - Wayfair ANnotation Dataset

- 42,994 products
- 480 search queries
- 233,448 human relevance judgments

Official dataset:
https://github.com/wayfair/WANDS

## Candidate Methods

1. TF-IDF + Cosine Similarity
2. BM25
3. BGE-Small
4. MiniLM Cross-Encoder
5. LightGBM Ranker
6. BM25 + BGE Hybrid Retrieval

Three or four methods will be selected for the
final research comparison.

## Additional NLP Component

Domain-specific entity and attribute extraction:

- Product type
- Color
- Material
- Size

## Evaluation

- nDCG@10
- MRR@10
- Recall@10
- Query Latency
- Error Analysis

## Application

The final system will include a Streamlit
product search interface and research dashboard.

## Development

Research and experiments will be conducted
primarily using Jupyter Notebooks.

Reusable functionality will be implemented
in Python modules under src/.

## Reproducibility

Environment setup, dataset preparation,
and experiment execution instructions
will be documented as development progresses.

## Authors

Mustafa Ahmed Hasan
Ahmed Mohammed
