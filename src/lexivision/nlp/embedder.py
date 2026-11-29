"""BM25 + LSA semantic text embedder and structured visual-spatial-negation query parser."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import svd

from lexivision.nlp.tokenizer import BPESubwordTokenizer, normalize_bilingual_text

NEGATION_TRIGGERS = frozenset({"not", "no", "without", "except", "minus"})

SPATIAL_ANCHORS: dict[str, tuple[float, float, float, float]] = {
    # term -> (cx, cy, sigma_x, sigma_y)
    "top-left": (0.25, 0.25, 0.24, 0.24),
    "top-right": (0.75, 0.25, 0.24, 0.24),
    "bottom-left": (0.25, 0.75, 0.24, 0.24),
    "bottom-right": (0.75, 0.75, 0.24, 0.24),
    "center": (0.50, 0.50, 0.26, 0.26),
    "top": (0.50, 0.22, 0.45, 0.22),
    "bottom": (0.50, 0.78, 0.45, 0.22),
    "left": (0.22, 0.50, 0.22, 0.45),
    "right": (0.78, 0.50, 0.22, 0.45),
}

VISUAL_CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    "color_red": ("red", "crimson", "scarlet", "ruby"),
    "color_blue": ("blue", "cobalt", "navy", "azure", "ocean"),
    "color_green": ("green", "emerald", "forest", "jade"),
    "color_yellow": ("yellow", "golden", "gold", "amber"),
    "color_purple": ("purple", "violet", "magenta", "lavender"),
    "color_orange": ("orange", "sunset", "amber", "warm"),
    "color_cyan": ("cyan", "teal", "turquoise", "aqua"),
    "shape_circle": ("circle", "orb", "round", "sphere"),
    "shape_square": ("square", "box", "block", "rectangle"),
    "shape_triangle": ("triangle", "prism", "pyramid"),
    "shape_diamond": ("diamond", "rhombus", "gem"),
    "shape_ring": ("ring", "halo", "donut", "hoop"),
    "shape_star": ("star", "burst", "asterisk"),
    "tex_smooth": ("smooth", "solid", "clean", "flat"),
    "tex_hstripe": ("horizontal", "horizontal_stripes", "stripes"),
    "tex_vstripe": ("vertical", "vertical_stripes"),
    "tex_checker": ("checkerboard", "grid", "checkered"),
    "bg_dark": ("dark", "night", "moody", "sky"),
    "bg_bright": ("bright", "light", "studio", "minimalist", "white"),
    "bg_warm": ("warm", "sunset", "desert", "sand"),
    "bg_cool": ("cool", "ocean", "misty", "forest"),
    "pos_tl": ("top-left",),
    "pos_tr": ("top-right",),
    "pos_bl": ("bottom-left",),
    "pos_br": ("bottom-right",),
}


@dataclass(frozen=True)
class ParsedQuery:
    """Structured semantic decomposition of a natural-language multimodal query."""

    raw_query: str
    normalized_query: str
    positive_text: str
    negative_text: str
    positive_terms: tuple[str, ...]
    negative_terms: tuple[str, ...]
    spatial_terms: tuple[str, ...]
    detected_concepts: tuple[str, ...]

    def spatial_prior_map(self, centers_norm: np.ndarray) -> np.ndarray | None:
        """Evaluate a smooth 2D Gaussian spatial prior over patch centers (N, 2) if spatial cues exist."""
        if not self.spatial_terms:
            return None
        prior = np.zeros(centers_norm.shape[0], dtype=np.float64)
        for term in self.spatial_terms:
            cx, cy, sx, sy = SPATIAL_ANCHORS[term]
            dx = (centers_norm[:, 0] - cx) / sx
            dy = (centers_norm[:, 1] - cy) / sy
            prior = np.maximum(prior, np.exp(-0.5 * (dx * dx + dy * dy)))
        return prior


class StructuredQueryParser:
    """Parses bilingual queries into positive/negative clauses, spatial cues, and visual concepts."""

    def parse(self, query: str) -> ParsedQuery:
        norm = normalize_bilingual_text(query)
        words = BPESubwordTokenizer.pre_tokenize(norm)

        pos_terms: list[str] = []
        neg_terms: list[str] = []
        spatial_terms: list[str] = []

        neg_window = 0
        for w in words:
            if w in NEGATION_TRIGGERS:
                neg_window = 2
                continue
            if neg_window > 0:
                neg_terms.append(w)
                neg_window -= 1
            else:
                pos_terms.append(w)
                if w in SPATIAL_ANCHORS and w not in spatial_terms:
                    spatial_terms.append(w)

        pos_set = set(pos_terms)
        detected: list[str] = []
        for concept, keywords in VISUAL_CONCEPT_GROUPS.items():
            if any(k in pos_set for k in keywords):
                detected.append(concept)

        return ParsedQuery(
            raw_query=query,
            normalized_query=norm,
            positive_text=" ".join(pos_terms),
            negative_text=" ".join(neg_terms),
            positive_terms=tuple(pos_terms),
            negative_terms=tuple(neg_terms),
            spatial_terms=tuple(spatial_terms),
            detected_concepts=tuple(detected),
        )


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


class SemanticTextEmbedder:
    """From-scratch BM25-TFIDF + Truncated SVD (LSA) + Visual-Concept Semantic Embedder.

    Combines:
      1. Learned BPE subword + word + bigram vocabulary
      2. Okapi BM25 term saturation (k1=1.5, b=0.75) with smooth IDF weighting
      3. Truncated SVD (LSA) dense latent semantic projection
      4. Explicit visual-semantic concept channels for strong OOV generalization
    """

    def __init__(
        self,
        latent_dim: int = 48,
        k1: float = 1.5,
        b: float = 0.75,
        num_bpe_merges: int = 180,
        negation_weight: float = 0.45,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.k1 = float(k1)
        self.b = float(b)
        self.num_bpe_merges = int(num_bpe_merges)
        self.negation_weight = float(negation_weight)

        self.tokenizer = BPESubwordTokenizer(num_merges=self.num_bpe_merges)
        self.parser = StructuredQueryParser()

        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None
        self.avg_dl_: float = 1.0
        self.svd_components_: np.ndarray | None = None  # (k, V)
        self.concept_names_: tuple[str, ...] = tuple(VISUAL_CONCEPT_GROUPS.keys())
        self.fitted_: bool = False

    def _bm25_vector(self, text: str) -> np.ndarray:
        assert self.idf_ is not None
        tokens = self.tokenizer.tokenize(text)
        vec = np.zeros(len(self.vocab_), dtype=np.float64)
        if not tokens:
            return vec
        counts = Counter(tokens)
        dl = len(tokens)
        norm_denom = self.k1 * (1.0 - self.b + self.b * dl / max(self.avg_dl_, 1.0))
        for tok, tf in counts.items():
            idx = self.vocab_.get(tok)
            if idx is not None:
                weight = (tf * (self.k1 + 1.0)) / (tf + norm_denom)
                vec[idx] = weight * self.idf_[idx]
        return vec

    def _concept_vector(self, text: str) -> np.ndarray:
        words = set(BPESubwordTokenizer.pre_tokenize(text))
        tokens = set(self.tokenizer.tokenize(text, include_subwords=False))
        combined = words | tokens
        vec = np.zeros(len(self.concept_names_), dtype=np.float64)
        for i, cname in enumerate(self.concept_names_):
            if any(kw in combined for kw in VISUAL_CONCEPT_GROUPS[cname]):
                vec[i] = 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def fit(self, corpus: Sequence[str]) -> "SemanticTextEmbedder":
        if not corpus:
            raise ValueError("Cannot fit SemanticTextEmbedder on empty corpus.")
        self.tokenizer.fit(corpus)
        tokenized_docs = [self.tokenizer.tokenize(doc) for doc in corpus]
        n_docs = len(tokenized_docs)
        self.avg_dl_ = float(np.mean([max(len(d), 1) for d in tokenized_docs]))

        df: Counter[str] = Counter()
        for doc_tokens in tokenized_docs:
            for tok in set(doc_tokens):
                df[tok] += 1

        sorted_terms = sorted(df.keys())
        self.vocab_ = {term: i for i, term in enumerate(sorted_terms)}
        self.idf_ = np.array(
            [np.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) for t in sorted_terms],
            dtype=np.float64,
        )

        # Build BM25 document-term matrix and factorize via SVD (Latent Semantic Analysis)
        dtm = np.vstack([self._bm25_vector(doc) for doc in corpus])
        _, s, vt = svd(dtm, full_matrices=False)
        k = min(self.latent_dim, vt.shape[0], int(np.sum(s > 1e-8)))
        k = max(1, k)
        self.svd_components_ = vt[:k, :]  # (k, V)
        self.fitted_ = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of texts into L2-normalized dense semantic vectors."""
        if not self.fitted_ or self.svd_components_ is None:
            raise RuntimeError("SemanticTextEmbedder must be fitted before encode().")
        rows: list[np.ndarray] = []
        for text in texts:
            bm25 = self._bm25_vector(text)
            lsa = bm25 @ self.svd_components_.T
            lsa_norm = float(np.linalg.norm(lsa))
            if lsa_norm > 1e-8:
                lsa = lsa / lsa_norm
            concept = self._concept_vector(text)
            rows.append(np.concatenate([1.15 * lsa, 1.35 * concept]))
        return _l2_normalize_rows(np.vstack(rows))

    def encode_query(self, query: str) -> tuple[np.ndarray, ParsedQuery]:
        """Encode a structured query with negation subtraction and return (vector, ParsedQuery)."""
        parsed = self.parser.parse(query)
        pos_vec = self.encode([parsed.positive_text or parsed.normalized_query])[0]
        if parsed.negative_text:
            neg_vec = self.encode([parsed.negative_text])[0]
            combined = pos_vec - self.negation_weight * neg_vec
            norm = float(np.linalg.norm(combined))
            vec = combined / norm if norm > 1e-8 else pos_vec
        else:
            vec = pos_vec
        return vec, parsed

    @property
    def output_dim(self) -> int:
        if not self.fitted_ or self.svd_components_ is None:
            raise RuntimeError("Fit embedder first to determine output_dim.")
        return int(self.svd_components_.shape[0] + len(self.concept_names_))
