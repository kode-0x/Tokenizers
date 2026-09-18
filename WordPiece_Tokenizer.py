"""
WordPieceTokenizer That Implements The WordPiece Subword Segmentation Algorithm Used In BERT. The Tokenizer Greedily Segments Each Word Into The Longest Matching Subwords From Its Vocabulary, Marking Non-Initial Pieces With A ``##`` Prefix. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List, Optional


class WordPieceTokenizer:
    """Tokenizer That Applies The WordPiece Greedy Longest-Match Segmentation.

    Each Whitespace-Delimited Word Is Scanned Left To Right. The Algorithm
    Tries To Match The Longest Vocabulary Entry Starting At The Current
    Position. Continuation Pieces (All Except The First) Are Prefixed With
    ``##``. If Any Position Cannot Be Matched The Entire Word Is Replaced By
    The ``unk_token``.

    Parameters
    ----------
    vocab:
        An Iterable of Known Subword Strings. Should Include Both Full Words
        And ``##``-Prefixed Continuation Pieces.
    unk_token:
        The Token Emitted For Words That Cannot Be Fully Segmented.
        Defaults To ``'[UNK]'``.
    continuation_prefix:
        The Prefix Used For Non-Initial Subword Pieces. Defaults To ``'##'``.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        unk_token: str = "[UNK]",
        continuation_prefix: str = "##",
        build_vocab: bool = False,
    ) -> None:
        self.unk_token = str(unk_token)
        self.continuation_prefix = str(continuation_prefix)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._vocab_set: set = set(vocab) if vocab is not None else set()

    def add_to_vocab(self, tokens: List[str]) -> None:
        """Add New Entries To The WordPiece Vocabulary.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        self._vocab_set.update(tokens)

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Using WordPiece Greedy Longest-Match Segmentation.

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        all_tokens: List[str] = []
        for word in self._pre_tokenize(text):
            all_tokens.extend(self._segment(word))

        if self.build_vocab:
            self._update_vocab(all_tokens)

        return all_tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Removing Continuation
        Prefixes And Joining With A Single Space Between Words.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")

        words: List[str] = []
        current: str = ""
        for token in tokens:
            if token.startswith(self.continuation_prefix):
                current += token[len(self.continuation_prefix):]
            else:
                if current:
                    words.append(current)
                current = token
        if current:
            words.append(current)

        return " ".join(words)

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split `text` Into Whitespace-Delimited Words."""
        return [t for t in re.split(r"\s+", text.strip()) if t]

    def _segment(self, word: str) -> List[str]:
        """Greedily Segment A Single Word Into WordPiece Tokens."""
        sub_tokens: List[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            cur_substr: Optional[str] = None
            while start < end:
                substr = word[start:end]
                if start > 0:
                    substr = self.continuation_prefix + substr
                if substr in self._vocab_set:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                return [self.unk_token]
            sub_tokens.append(cur_substr)
            start = end
        return sub_tokens

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<WordPieceTokenizer wordpiece_vocab_size={len(self._vocab_set)} "
            f"unk_token='{self.unk_token}' "
            f"continuation_prefix='{self.continuation_prefix}' "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
