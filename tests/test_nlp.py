"""Unit tests for BPE subword tokenizer, BM25+LSA semantic embedder, and bilingual query parser."""

from __future__ import annotations

import unittest

import numpy as np

from lexivision.nlp import (
    BPESubwordTokenizer,
    SemanticTextEmbedder,
    StructuredQueryParser,
    normalize_bilingual_text,
)


class TestNLPEngine(unittest.TestCase):
    def test_bpe_subword_tokenizer_learns_merges_and_bilingual_bridge(self) -> None:
        corpus = [
            "crimson red circle with horizontal stripes in the top-left",
            "cobalt blue triangle with vertical stripes in the bottom-right",
            "golden yellow star with smooth solid texture over dark night sky",
            "emerald green diamond with checkerboard texture in the top-right",
        ]
        tok = BPESubwordTokenizer(num_merges=40, min_pair_freq=2).fit(corpus)
        self.assertGreater(len(tok.merges), 5)

        tokens = tok.tokenize("左上角的红色圆形")
        self.assertIn("top-left", tokens)
        self.assertIn("crimson", tokens)
        self.assertIn("circle", tokens)

        self.assertIn("not", normalize_bilingual_text("红色圆形 不要 暗色"))

    def test_structured_query_parser_negation_and_spatial_prior(self) -> None:
        parser = StructuredQueryParser()
        parsed = parser.parse("crimson red circle top-left not dark")
        self.assertIn("crimson", parsed.positive_terms)
        self.assertIn("dark", parsed.negative_terms)
        self.assertEqual(parsed.spatial_terms, ("top-left",))
        self.assertIn("color_red", parsed.detected_concepts)
        self.assertIn("shape_circle", parsed.detected_concepts)

        centers = np.array([[0.2, 0.2], [0.8, 0.8]])
        prior = parsed.spatial_prior_map(centers)
        assert prior is not None
        self.assertGreater(prior[0], prior[1] * 3.0)

    def test_semantic_embedder_similarity_and_negation_subtraction(self) -> None:
        corpus = [
            "crimson red circle in top-left over dark night sky",
            "crimson red circle in top-left over bright light studio",
            "cobalt blue square in bottom-right over cool ocean",
            "golden yellow triangle in top-right over warm sunset",
        ]
        emb = SemanticTextEmbedder(latent_dim=16).fit(corpus)
        vecs = emb.encode(corpus)
        self.assertEqual(vecs.shape, (4, emb.output_dim))

        # Query with negation "not dark" should prefer bright studio over dark night
        q_vec, _ = emb.encode_query("crimson red circle top-left not dark")
        sims = vecs @ q_vec
        self.assertGreater(sims[1], sims[0])
        self.assertGreater(sims[1], sims[2])


if __name__ == "__main__":
    unittest.main()
