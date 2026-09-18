"""
StatisticalTokenizer That Learns Token Boundaries From A Corpus Using Pointwise Mutual Information (PMI) Between Adjacent Character N-Grams. After Training, The Tokenizer Greedily Segments New Text Into The Highest-PMI Token Sequences. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional


class StatisticalTokenizer:
    """Tokenizer That Learns Segmentation Boundaries From A Training Corpus.

    Training Counts Unigram And Bigram Character-Sequence Frequencies, Then
    Computes The Pointwise Mutual Information (PMI) For Every Adjacent Pair Of
    Candidate Tokens. At Inference Time The Text Is Pre-Split Into Whitespace-
    Delimited Words And Each Word Is Greedily Merged According To The Learned
    PMI Scores Until No Beneficial Merge Remains.

    Parameters
    ----------
    min_freq:
        Minimum Frequency A Token Must Appear In The Corpus To Be Retained In
        The PMI Table. Pairs Involving Rare Tokens Are Ignored During Merging.
    pmi_threshold:
        Minimum PMI Score Required For Two Adjacent Tokens To Be Merged.
        Higher Values Produce More Conservative (Shorter) Tokens.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        min_freq: int = 2,
        pmi_threshold: float = 0.0,
        build_vocab: bool = False,
    ) -> None:
        self.min_freq = int(min_freq)
        self.pmi_threshold = float(pmi_threshold)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._unigram_counts: Counter = Counter()
        self._bigram_pmi: Dict[str, float] = {}
        self._total_tokens: int = 0
        self._is_trained: bool = False

    def train(self, corpus: List[str]) -> None:
        """Learn PMI Statistics From A List of Raw Text Strings.

        Raises `TypeError` If `corpus` Is Not A List of Strings.
        """
        if not isinstance(corpus, list) or not all(isinstance(s, str) for s in corpus):
            raise TypeError("Corpus Must Be A List of Strings")

        unigram: Counter = Counter()
        bigram: Counter = Counter()

        for text in corpus:
            tokens = self._pre_tokenize(text)
            for token in tokens:
                unigram[token] += 1
            for a, b in zip(tokens, tokens[1:]):
                bigram[(a, b)] += 1

        total = sum(unigram.values())
        self._total_tokens = total
        self._unigram_counts = unigram

        if total == 0:
            self._is_trained = True
            return

        pmi_table: Dict[str, float] = {}
        for (a, b), count in bigram.items():
            if unigram[a] < self.min_freq or unigram[b] < self.min_freq:
                continue
            p_ab = count / total
            p_a = unigram[a] / total
            p_b = unigram[b] / total
            if p_a > 0 and p_b > 0 and p_ab > 0:
                pmi = math.log2(p_ab / (p_a * p_b))
                pmi_table[f"{a}\t{b}"] = pmi

        self._bigram_pmi = pmi_table
        self._is_trained = True

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Using The Learned PMI Merge Table.

        Raises `TypeError` If `text` Is Not A String.
        Raises `RuntimeError` If The Tokenizer Has Not Been Trained Yet.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        if not self._is_trained:
            raise RuntimeError("Tokenizer Must Be Trained Before Tokenization. Call train() First")

        all_tokens: List[str] = []
        for word in self._pre_tokenize(text):
            chars = list(word)
            merged = self._merge(chars)
            all_tokens.extend(merged)

        if self.build_vocab:
            self._update_vocab(all_tokens)

        return all_tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Joining With A Single Space.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return " ".join(tokens)

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split `text` Into Whitespace-Delimited Candidate Tokens."""
        return [t for t in re.split(r"\s+", text.strip()) if t]

    def _merge(self, tokens: List[str]) -> List[str]:
        """Greedily Merge Adjacent Tokens While Their PMI Exceeds The Threshold."""
        if len(tokens) <= 1:
            return tokens

        changed = True
        while changed and len(tokens) > 1:
            changed = False
            best_score: float = self.pmi_threshold
            best_idx: Optional[int] = None

            for i in range(len(tokens) - 1):
                key = f"{tokens[i]}\t{tokens[i + 1]}"
                score = self._bigram_pmi.get(key, float("-inf"))
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx is not None:
                merged_token = tokens[best_idx] + tokens[best_idx + 1]
                tokens = tokens[:best_idx] + [merged_token] + tokens[best_idx + 2:]
                changed = True

        return tokens

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<StatisticalTokenizer min_freq={self.min_freq} "
            f"pmi_threshold={self.pmi_threshold} "
            f"trained={self._is_trained} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
