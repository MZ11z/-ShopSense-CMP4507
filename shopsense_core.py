"""ShopSense shared inference layer for the Streamlit demo and final evaluation.

Requires the saved BM25 and BGE artifacts from the original ShopSense notebooks.
All paths, models and caches remain on D:.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(r"D:\ShopSense-CMP4507")
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODEL_BM25 = ROOT / "models" / "bm25_full_tuned"
MODEL_BGE = ROOT / "models" / "bge_base_v15_structured_v2"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
FIGURES = REPORTS / "figures"
RRF_K = 60  # Selected during the validation stage; frozen for test.


def configure_local_caches() -> None:
    """Set model / temp cache locations before importing HF, Torch or BM25S."""
    locations = {
        "HF_HOME": ROOT / ".cache" / "huggingface",
        "HF_HUB_CACHE": ROOT / ".cache" / "huggingface" / "hub",
        "SENTENCE_TRANSFORMERS_HOME": ROOT / ".cache" / "sentence_transformers",
        "TORCH_HOME": ROOT / ".cache" / "torch",
        "TEMP": ROOT / ".cache" / "tmp",
        "TMP": ROOT / ".cache" / "tmp",
        "TMPDIR": ROOT / ".cache" / "tmp",
        "PIP_CACHE_DIR": ROOT / ".cache" / "pip",
    }
    for name, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s./-]", " ", text)
    return " ".join(text.split())


def bm25_tokens(query: str) -> list[str]:
    """The query normalization used for LTR feature generation.

    The `7qt` -> `7 qt` handling was verified against all 96 saved BM25
    validation queries and restored the original saved nDCG/MRR/Recall.
    """
    text = normalize_text(query)
    text = re.sub(r"\b(\d+(?:\.\d+)?)qt\b", r"\1 qt", text)
    return text.split() or ["__empty_query__"]


def canonical_query_key(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _lexicon_values(text: str, aliases: dict[str, str]) -> list[str]:
    found = []
    for phrase, canonical in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text):
            if canonical not in found:
                found.append(canonical)
    return found


def read_lexicon() -> dict:
    path = PROCESSED / "entity_lexicon_v1.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_query_entities(query: str, lexicon: dict) -> dict:
    """Rule-based query features from the saved experiment; not a trained NER."""
    if not lexicon:
        return {}
    text = normalize_text(query)
    ptype = None
    for alias, canonical in sorted(
        lexicon.get("product_type_aliases", {}).items(),
        key=lambda x: (-len(x[0].split()), -len(x[0])),
    ):
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text):
            ptype = canonical
            break
    accessories = _lexicon_values(text, lexicon.get("accessory_aliases", {}))
    sizes = re.findall(r"\b\d+(?:\.\d+)?\s*(?:inches|inch|in|cm|mm|ft|feet)\b", text)
    for size in ("twin", "full", "queen", "king", "small", "medium", "large"):
        if re.search(r"(?<!\w)" + size + r"(?!\w)", text):
            sizes.append(size)
    return {
        "product_type": ptype,
        "accessory_type": accessories[0] if accessories else None,
        "color": _lexicon_values(text, lexicon.get("color_aliases", {})),
        "material": _lexicon_values(text, lexicon.get("material_aliases", {})),
        "shape": _lexicon_values(text, lexicon.get("shape_aliases", {})),
        "size": list(dict.fromkeys(sizes)),
        "feature": _lexicon_values(text, lexicon.get("feature_aliases", {})),
        "style": _lexicon_values(text, lexicon.get("style_aliases", {})),
        "brand": None,
    }


class ShopSenseSearch:
    """Reusable full-catalog lexical + semantic retrieval, in RAW WANDS product order."""

    def __init__(self):
        configure_local_caches()
        import bm25s
        import torch
        from sentence_transformers import SentenceTransformer

        self._torch = torch
        if not MODEL_BM25.exists():
            raise FileNotFoundError(f"Missing BM25 index: {MODEL_BM25}")
        if not (MODEL_BGE / "product_embeddings.npy").exists():
            raise FileNotFoundError(f"Missing BGE embeddings: {MODEL_BGE}")

        self.products = pd.read_csv(
            RAW / "product.csv", sep="\t", dtype=str, keep_default_na=False
        )
        self.raw_ids = self.products["product_id"].to_numpy(dtype=str)
        if len(self.raw_ids) != 42994 or len(set(self.raw_ids)) != len(self.raw_ids):
            raise ValueError("Expected 42,994 unique WANDS products in raw index order")
        self.raw_id_to_row = {pid: i for i, pid in enumerate(self.raw_ids)}
        self.numeric_raw_ids = self.raw_ids.astype(np.int64)

        self.bm25 = bm25s.BM25.load(str(MODEL_BM25), load_corpus=False, mmap=True)
        bge_ids = np.load(MODEL_BGE / "product_ids.npy").astype(str)
        bge_map = {pid: i for i, pid in enumerate(bge_ids)}
        if set(bge_map) != set(self.raw_ids):
            raise ValueError("BM25 product IDs and BGE product IDs do not match")
        self.raw_to_bge = np.array([bge_map[pid] for pid in self.raw_ids], dtype=np.int64)
        self.product_embeddings = np.load(
            MODEL_BGE / "product_embeddings.npy", mmap_mode="r"
        )
        if self.product_embeddings.shape != (42994, 768):
            raise ValueError(f"Unexpected BGE shape: {self.product_embeddings.shape}")
        metadata = json.loads((MODEL_BGE / "metadata.json").read_text(encoding="utf-8"))
        self.instruction = metadata["query_instruction"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = SentenceTransformer(
            "BAAI/bge-base-en-v1.5",
            device=self.device,
            cache_folder=str(ROOT / ".cache" / "sentence_transformers"),
        )
        self.encoder.eval()
        # Preload on GPU when possible; matrix is ~126 MiB.
        if self.device == "cuda":
            self._product_gpu = torch.from_numpy(
                np.asarray(self.product_embeddings).copy()
            ).to("cuda")
        else:
            self._product_gpu = None
        self.lexicon = read_lexicon()

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = self.encoder.encode(
            [self.instruction + q for q in queries],
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def bge_scores_for_vector(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32)
        if self._product_gpu is not None:
            with self._torch.inference_mode():
                bge_order_scores = (
                    self._product_gpu
                    @ self._torch.from_numpy(vector).to("cuda")
                ).cpu().numpy()
        else:
            bge_order_scores = np.asarray(self.product_embeddings @ vector)
        return bge_order_scores[self.raw_to_bge].astype(np.float64, copy=False)

    def score_query(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        bm25_scores = np.asarray(self.bm25.get_scores(bm25_tokens(query)), dtype=np.float64).reshape(-1)
        query_vector = self.encode_queries([query])[0]
        bge_scores = self.bge_scores_for_vector(query_vector)
        if bm25_scores.shape != (42994,) or bge_scores.shape != (42994,):
            raise ValueError("Unexpected score array sizes")
        return bm25_scores, bge_scores

    @staticmethod
    def rrf_from_scores(bm25_scores: np.ndarray, bge_scores: np.ndarray) -> np.ndarray:
        """Average ranks handle tied BM25 scores, just as in validation experiment."""
        r_bm25 = rankdata(-np.asarray(bm25_scores), method="average")
        r_bge = rankdata(-np.asarray(bge_scores), method="average")
        return 1.0 / (RRF_K + r_bm25) + 1.0 / (RRF_K + r_bge)

    def search(self, query: str, method: str = "Hybrid RRF", top_k: int = 10):
        if not query.strip():
            return pd.DataFrame(), {}, 0.0
        from time import perf_counter
        start = perf_counter()
        bm25_scores, bge_scores = self.score_query(query)
        if method == "BM25":
            scores = bm25_scores
        elif method == "BGE":
            scores = bge_scores
        elif method == "Hybrid RRF":
            scores = self.rrf_from_scores(bm25_scores, bge_scores)
        else:
            raise ValueError(f"Unknown search method: {method}")
        top_k = max(1, min(int(top_k), len(scores)))
        ordering = np.lexsort((self.numeric_raw_ids, -scores))[:top_k]
        display_cols = [
            "product_id", "product_name", "product_class", "product_description"
        ]
        results = self.products.iloc[ordering][display_cols].copy().reset_index(drop=True)
        results.insert(0, "Rank", range(1, len(results) + 1))
        results["Score"] = scores[ordering].round(5)
        results["BM25"] = bm25_scores[ordering].round(4)
        results["BGE"] = bge_scores[ordering].round(4)
        elapsed_ms = 1000 * (perf_counter() - start)
        return results, extract_query_entities(query, self.lexicon), elapsed_ms
