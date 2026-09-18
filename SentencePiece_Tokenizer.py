"""
SentencePieceTokenizer That Implements A Pure-Python Approximation of The SentencePiece Subword Tokenization Algorithm. The Tokenizer Treats Whitespace As An Explicit Token Boundary Marker (``▁``), Trains A Unigram Language Model Over Subword Candidates, And Applies Viterbi Decoding At Inference Time. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple


class SentencePieceTokenizer:
    """Tokenizer Approximating SentencePiece's Unigram Segmentation Model.

    Training Collects Character N-Gram Candidate Pieces From The Corpus,
    Estimates Their Log-Probabilities From Frequency, And Stores The Result As
    A Unigram Score Table. Inference Joins All Input Characters (Marking Word
    Beginnings With ``▁``) Into A Single Stream And Runs Viterbi Decoding To
    Find The Most Probable Segmentation.

    Parameters
    ----------
    vocab_size:
        Maximum Number of Subword Pieces To Retain In The Vocabulary After
        Training (Including The Special ``▁`` Token). Defaults To ``8000``.
    character_coverage:
        Fraction of Characters In The Training Corpus That Must Be Covered By
        The Vocabulary. Defaults To ``0.9995``.
    unk_token:
        The String Emitted For Characters That Cannot Be Covered By Any
        Vocabulary Entry. Defaults To ``'<unk>'``.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    WHITESPACE_MARKER: str = "\u2581"

    def __init__(
        self,
        vocab_size: int = 8_000,
        character_coverage: float = 0.9995,
        unk_token: str = "<unk>",
        build_vocab: bool = False,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.character_coverage = float(character_coverage)
        self.unk_token = str(unk_token)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._scores: Dict[str, float] = {}
        self._is_trained: bool = False

    def train(self, corpus: List[str]) -> None:
        """Learn Subword Vocabulary And Scores From A List of Raw Text Strings.

        Raises `TypeError` If `corpus` Is Not A List of Strings.
        """
        if not isinstance(corpus, list) or not all(isinstance(s, str) for s in corpus):
            raise TypeError("Corpus Must Be A List of Strings")

        normalised = [
            re.sub(r"\s+", self.WHITESPACE_MARKER, text.strip()) for text in corpus
        ]
        combined = self.WHITESPACE_MARKER.join(normalised)

        freq: Counter = Counter()
        max_len = 16
        for i in range(len(combined)):
            for length in range(1, max_len + 1):
                piece = combined[i: i + length]
                if len(piece) < length:
                    break
                freq[piece] += 1

        char_counts = Counter(combined)
        total_chars = sum(char_counts.values())
        cumulative = 0.0
        covered_chars: set = set()
        for char, count in char_counts.most_common():
            cumulative += count / total_chars
            covered_chars.add(char)
            if cumulative >= self.character_coverage:
                break

        filtered = {
            piece: count
            for piece, count in freq.items()
            if all(ch in covered_chars for ch in piece)
        }

        total = sum(filtered.values())
        log_probs: Dict[str, float] = {
            piece: math.log(count / total)
            for piece, count in filtered.items()
            if count > 0
        }

        sorted_pieces = sorted(log_probs.items(), key=lambda x: x[1], reverse=True)
        kept = dict(sorted_pieces[: self.vocab_size])

        if self.WHITESPACE_MARKER not in kept and self.WHITESPACE_MARKER in log_probs:
            kept[self.WHITESPACE_MARKER] = log_probs[self.WHITESPACE_MARKER]

        self._scores = kept
        self._is_trained = True

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Using The Learned Unigram Scores And Viterbi Search.

        Raises `TypeError` If `text` Is Not A String.
        Raises `RuntimeError` If The Tokenizer Has Not Been Trained Yet.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        if not self._is_trained:
            raise RuntimeError("Tokenizer Must Be Trained Before Tokenization. Call train() First")

        normalised = re.sub(r"\s+", self.WHITESPACE_MARKER, text.strip())
        if not normalised:
            return []

        tokens = self._viterbi(normalised)

        if self.build_vocab:
            self._update_vocab(tokens)

        return tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Replacing Whitespace Markers
        With Spaces And Joining Without A Separator.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return "".join(tokens).replace(self.WHITESPACE_MARKER, " ").strip()

    def _viterbi(self, text: str) -> List[str]:
        """Find The Best Segmentation of `text` Via Viterbi Decoding."""
        n = len(text)
        NEG_INF = float("-inf")
        best: List[Tuple[float, int]] = [(NEG_INF, -1)] * (n + 1)
        best[0] = (0.0, -1)

        for end in range(1, n + 1):
            for start in range(end):
                if best[start][0] == NEG_INF:
                    continue
                piece = text[start:end]
                score = self._scores.get(piece)
                if score is None:
                    if end - start == 1:
                        score = -math.log(len(self._scores) + 1) * 10
                    else:
                        continue
                candidate = best[start][0] + score
                if candidate > best[end][0]:
                    best[end] = (candidate, start)

        tokens: List[str] = []
        pos = n
        while pos > 0:
            _, start = best[pos]
            if start == -1:
                return [self.unk_token]
            piece = text[start:pos]
            tokens.append(piece if piece in self._scores else self.unk_token)
            pos = start

        tokens.reverse()
        return tokens

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<SentencePieceTokenizer vocab_size={self.vocab_size} "
            f"character_coverage={self.character_coverage} "
            f"trained={self._is_trained} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size_seen={len(self.vocab)}>"
        )
