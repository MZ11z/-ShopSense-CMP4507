"""Optional, catalog-aware English query spell correction for ShopSense.

Uses only the Python standard library and existing pandas. No model training,
no internet requests, no changes to BM25/BGE/RRF artifacts or evaluation.
It learns a spelling vocabulary from WANDS product names and categories.

Limitations: rare brands, long model identifiers, and numeric product attributes
are intentionally preserved; correction is conservative and may miss typos.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re

import pandas as pd

WORD = re.compile(r"[a-z]{3,}")
ALPHABETIC = re.compile(r"\b[A-Za-z]{4,}\b")
PROTECTED = {
    'small', 'medium', 'large', 'mini', 'tiny', 'big', 'xl', 'xxl',
    'twin', 'full', 'queen', 'king', 'california', 'inch', 'inches',
    'foot', 'feet', 'meter', 'meters', 'litre', 'liter', 'liters',
    'sofa', 'loveseat', 'couch', 'chair', 'stool', 'dresser', 'bed',
    'bar', 'patio', 'office', 'black', 'white', 'gray', 'grey',
    'leather', 'faux', 'wood', 'metal', 'velvet', 'cotton', 'glass',
    'round', 'square', 'rectangular', 'oval', 'wide', 'tall',
    'storage', 'with', 'without', 'and', 'the', 'for', 'from',
    'into', 'that', 'have', 'has', 'this', 'need', 'something',
    'outdoor', 'indoor', 'set', 'sets', 'leds', 'wifi', 'oled',
}


def _edit_distance(a: str, b: str, cutoff: int = 2) -> int:
    """Optimal string alignment: insert/delete/substitute/adjacent swap."""
    if abs(len(a) - len(b)) > cutoff:
        return cutoff + 1
    n, m = len(a), len(b)
    prev2 = None
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        row = [i] + [0] * m
        for j in range(1, m + 1):
            row[j] = min(
                row[j - 1] + 1,
                prev[j] + 1,
                prev[j - 1] + (a[i - 1] != b[j - 1]),
            )
            if (prev2 is not None and i > 1 and j > 1
                    and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                row[j] = min(row[j], prev2[j - 2] + 1)
        if min(row) > cutoff:
            return cutoff + 1
        prev2, prev = prev, row
    return prev[m]


class CatalogSpellingCorrector:
    """One-time WANDS vocabulary, conservative fuzzy query correction."""

    def __init__(self, product_csv: str | Path):
        self.product_csv = Path(product_csv)
        if not self.product_csv.is_file():
            raise FileNotFoundError(f"Missing WANDS catalog: {self.product_csv}")
        counts: Counter[str] = Counter()
        chunks = pd.read_csv(
            self.product_csv,
            sep='\t',
            usecols=['product_name', 'product_class'],
            dtype=str,
            keep_default_na=False,
            chunksize=10000,
        )
        for chunk in chunks:
            for field in ('product_name', 'product_class'):
                for name in chunk[field]:
                    counts.update(WORD.findall(name.lower()))
        # A true catalog word is preserved even when rare. Corrections only
        # target candidates seen several times, limiting brand overcorrection.
        self.counts = counts
        self.buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
        for word, freq in counts.items():
            if freq >= 3 and 4 <= len(word) <= 20:
                self.buckets[(word[0], len(word))].append(word)

    @lru_cache(maxsize=8192)
    def _fix_word(self, token: str) -> str:
        word = token.lower()
        if (word in self.counts or word in PROTECTED or
                len(word) < 4 or len(word) > 20):
            return token
        # Avoid changing identifiers/acronyms such as OLED, SKU or USB-C.
        if token.isupper():
            return token
        candidates: list[tuple[int, int, str]] = []
        # Scan only words with same first character and similar length.
        for size in range(max(4, len(word) - 2), min(20, len(word) + 2) + 1):
            for other in self.buckets.get((word[0], size), ()):
                # Character-bag difference is a cheap prefilter.
                if sum((Counter(word) - Counter(other)).values()) > 2:
                    continue
                dist = _edit_distance(word, other, cutoff=2)
                if dist <= 2:
                    candidates.append((dist, -self.counts[other], other))
        if not candidates:
            return token
        candidates.sort()
        dist, neg_freq, best = candidates[0]
        freq = -neg_freq
        # Two-edit substitutions are riskier than a single typo.
        if dist == 2 and (freq < 40 or len(word) < 6):
            return token
        if dist == 1 and freq < 5:
            return token
        # Avoid making ambiguous low-confidence choices.
        if len(candidates) > 1:
            d2, n2, second = candidates[1]
            if d2 == dist and freq < (-n2 * 1.5):
                return token
        return best.capitalize() if token.istitle() else best

    def correct(self, query: str) -> tuple[str, list[str]]:
        changed: list[str] = []

        def replace(match: re.Match[str]) -> str:
            original = match.group(0)
            updated = self._fix_word(original)
            if updated.lower() != original.lower():
                changed.append(f"{original} → {updated}")
            return updated

        corrected = ALPHABETIC.sub(replace, query)
        return corrected, changed
