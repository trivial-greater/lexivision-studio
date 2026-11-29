"""From-scratch Byte-Pair Encoding (BPE) subword tokenizer with bilingual (EN/ZH) visual normalization."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# Bilingual (Chinese -> canonical English visual-semantic tokens) bridge so users can query
# LexiVision Studio seamlessly in either English or Chinese.
ZH_TO_EN_LEXICON: tuple[tuple[str, str], ...] = (
    ("左上角", " top-left "),
    ("左上", " top-left "),
    ("右上角", " top-right "),
    ("右上", " top-right "),
    ("左下角", " bottom-left "),
    ("左下", " bottom-left "),
    ("右下角", " bottom-right "),
    ("右下", " bottom-right "),
    ("顶部", " top "),
    ("上方", " top "),
    ("底部", " bottom "),
    ("下方", " bottom "),
    ("左侧", " left "),
    ("右边", " right "),
    ("右侧", " right "),
    ("中间", " center "),
    ("中央", " center "),
    ("不要", " not "),
    ("不含", " not "),
    ("除了", " not "),
    ("没有", " not "),
    ("深红", " crimson red "),
    ("红色", " crimson red "),
    ("红", " red "),
    ("钴蓝", " cobalt blue "),
    ("蓝色", " cobalt blue "),
    ("蓝", " blue "),
    ("翠绿", " emerald green "),
    ("绿色", " emerald green "),
    ("绿", " green "),
    ("金黄", " golden yellow "),
    ("黄色", " golden yellow "),
    ("黄", " yellow "),
    ("紫色", " violet purple "),
    ("紫", " purple "),
    ("橙色", " bright orange "),
    ("橘色", " bright orange "),
    ("青色", " cyan teal "),
    ("青绿", " cyan teal "),
    ("圆形", " circle "),
    ("圆环", " ring "),
    ("圆", " circle "),
    ("正方形", " square "),
    ("方块", " square "),
    ("矩形", " square "),
    ("三角形", " triangle "),
    ("三角", " triangle "),
    ("菱形", " diamond "),
    ("钻石", " diamond "),
    ("五角星", " star "),
    ("星形", " star "),
    ("星星", " star "),
    ("横条纹", " horizontal stripes "),
    ("水平条纹", " horizontal stripes "),
    ("竖条纹", " vertical stripes "),
    ("垂直条纹", " vertical stripes "),
    ("棋盘格", " checkerboard "),
    ("网格", " checkerboard "),
    ("光滑", " smooth solid "),
    ("纯色", " smooth solid "),
    ("夜景", " dark night "),
    ("星空", " dark night sky "),
    ("夜空", " dark night sky "),
    ("暗色", " dark "),
    ("日落", " warm sunset "),
    ("夕阳", " warm sunset "),
    ("暖色", " warm sunset orange "),
    ("海洋", " cool ocean "),
    ("大海", " cool ocean "),
    ("冷色", " cool ocean blue "),
    ("森林", " deep forest "),
    ("明亮", " bright light studio "),
    ("极简", " minimalist light studio "),
    ("沙漠", " desert sand "),
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and",
        "or", "over", "under", "by", "is", "are", "be", "that", "this", "it",
        "image", "photo", "picture", "scene", "background", "texture", "object",
    }
)

_TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)*|[0-9]+|[\u4e00-\u9fff]+")


def normalize_bilingual_text(text: str) -> str:
    """Normalize English/Chinese input into clean canonical lowercase text."""
    out = text.strip().lower()
    for zh, en in ZH_TO_EN_LEXICON:
        if zh in out:
            out = out.replace(zh, en)
    out = re.sub(r"\s+", " ", out).strip()
    return out


class BPESubwordTokenizer:
    """From-scratch Byte-Pair Encoding (BPE) subword tokenizer + word/bigram extractor.

    Learns deterministic merge operations over a training corpus to decompose unseen
    morphological variants into shared subword tokens while preserving whole words
    and informative bigrams (e.g., `crimson_red`, `top-left`, `horizontal_stripes`).
    """

    def __init__(self, num_merges: int = 180, min_pair_freq: int = 2) -> None:
        self.num_merges = int(num_merges)
        self.min_pair_freq = int(min_pair_freq)
        self.merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    @staticmethod
    def pre_tokenize(text: str) -> list[str]:
        norm = normalize_bilingual_text(text)
        return _TOKEN_RE.findall(norm)

    def fit(self, corpus: Iterable[str]) -> "BPESubwordTokenizer":
        """Train BPE merge rules from scratch on a text corpus."""
        word_counts: Counter[str] = Counter()
        for doc in corpus:
            for tok in self.pre_tokenize(doc):
                if tok not in STOPWORDS and len(tok) >= 2:
                    word_counts[tok] += 1

        # Represent each word as a tuple of characters + end-of-word sentinel </w>
        vocab: dict[tuple[str, ...], int] = {
            tuple(list(word) + ["</w>"]): freq for word, freq in word_counts.items()
        }

        self.merges = []
        for _ in range(self.num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for symbols, freq in vocab.items():
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < self.min_pair_freq:
                break
            self.merges.append(best_pair)
            merged_token = best_pair[0] + best_pair[1]

            new_vocab: dict[tuple[str, ...], int] = {}
            for symbols, freq in vocab.items():
                updated: list[str] = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                        updated.append(merged_token)
                        i += 2
                    else:
                        updated.append(symbols[i])
                        i += 1
                new_vocab[tuple(updated)] = freq
            vocab = new_vocab

        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._bpe_cache.clear()
        return self

    def encode_word_bpe(self, word: str) -> tuple[str, ...]:
        """Apply learned BPE merge operations to a single word."""
        if word in self._bpe_cache:
            return self._bpe_cache[word]

        symbols = list(word) + ["</w>"]
        while len(symbols) > 1:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            ranked = [(self._merge_ranks[p], p) for p in pairs if p in self._merge_ranks]
            if not ranked:
                break
            _, best_pair = min(ranked, key=lambda item: item[0])
            merged = best_pair[0] + best_pair[1]
            new_symbols: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        out = tuple(s for s in symbols if s != "</w>")
        self._bpe_cache[word] = out
        return out

    def tokenize(self, text: str, include_bigrams: bool = True, include_subwords: bool = True) -> list[str]:
        """Tokenize text into filtered words, bigrams, and learned BPE subword pieces."""
        raw_words = [w for w in self.pre_tokenize(text) if w not in STOPWORDS]
        tokens: list[str] = list(raw_words)

        if include_bigrams and len(raw_words) >= 2:
            for a, b in zip(raw_words, raw_words[1:]):
                tokens.append(f"{a}_{b}")

        if include_subwords and self.merges:
            for w in raw_words:
                for piece in self.encode_word_bpe(w):
                    if len(piece) >= 2:
                        tokens.append(f"bpe:{piece}")
        return tokens
