"""
UnigramTokenizer That Implements The Unigram Language Model Subword Segmentation Algorithm. The Tokenizer Finds The Most Probable Segmentation of Each Word Using A Vocabulary With Associated Log-Probabilities, Falling Back To A Special Unknown Token For Unmatched Characters. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import math
import re
from typing import Dict, List, Optional, Tuple


class UnigramTokenizer:
    """Tokenizer That Segments Text Using A Unigram Language Model.

    Each Word Is Segmented Into The Sequence of Subwords That Maximises The
    Sum of Log-Probabilities From The Vocabulary Table. The Search Is Done Via
    A Standard Viterbi (Dynamic-Programming) Decoding Over Character Positions.

    Parameters
    ----------
    vocab:
        A Dictionary Mapping Subword Strings To Their Log-Probabilities
        (Natural Logarithm). More Probable Subwords Have Less Negative Values.
    unk_token:
        The String Emitted For Single Characters That Are Not In The Vocabulary.
        Defaults To ``'<unk>'``.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, float]] = None,
        unk_token: str = "<unk>",
        build_vocab: bool = False,
    ) -> None:
        self.unk_token = str(unk_token)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._vocab_scores: Dict[str, float] = vocab if vocab is not None else {}

    def update_scores(self, vocab: Dict[str, float]) -> None:
        """Update Or Extend The Vocabulary Score Table.

        Raises `TypeError` If `vocab` Is Not A Dict Of ``str -> float``.
        """
        if not isinstance(vocab, dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float))
            for k, v in vocab.items()
        ):
            raise TypeError("Vocab Must Be A Dict Mapping Strings To Floats")
        self._vocab_scores.update(vocab)

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into The Most Probable Unigram Subword Sequence.

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        all_tokens: List[str] = []
        for word in self._pre_tokenize(text):
            all_tokens.extend(self._viterbi(word))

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
        """Split `text` Into Whitespace-Delimited Words."""
        return [t for t in re.split(r"\s+", text.strip()) if t]

    def _viterbi(self, word: str) -> List[str]:
        """Find The Best Segmentation of `word` Via Viterbi Decoding.

        Each Position `i` Stores The Best (Score, Back-Pointer) Pair For
        Segmentations That End At Character Index `i`.
        """
        n = len(word)
        NEG_INF = float("-inf")
        best: List[Tuple[float, int]] = [(NEG_INF, -1)] * (n + 1)
        best[0] = (0.0, -1)

        for end in range(1, n + 1):
            for start in range(end):
                if best[start][0] == NEG_INF:
                    continue
                piece = word[start:end]
                score = self._vocab_scores.get(piece)
                if score is None:
                    if end - start == 1:
                        score = -math.log(len(self._vocab_scores) + 1) * 10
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
            piece = word[start:pos]
            tokens.append(piece if piece in self._vocab_scores else self.unk_token)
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
            f"<UnigramTokenizer unigram_vocab_size={len(self._vocab_scores)} "
            f"unk_token='{self.unk_token}' "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
