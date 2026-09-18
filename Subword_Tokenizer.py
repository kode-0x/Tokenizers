"""
SubwordTokenizer That Segments Words Into Subword Units Using A Pre-Defined Vocabulary. Unknown Words Are Decomposed Into The Longest Matching Vocabulary Substrings From Left To Right, Falling Back To A Special Unknown Token. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List, Optional


class SubwordTokenizer:
    """Tokenizer That Decomposes Words Into Subword Units From A Given Vocabulary.

    At Tokenization Time Each Whitespace-Delimited Word Is Greedily Segmented
    From Left To Right By Finding The Longest Prefix That Exists In The
    Vocabulary. If No Prefix Matches, The Leading Character Is Emitted As The
    ``unk_token`` And The Scan Advances By One Character.

    Parameters
    ----------
    vocab:
        An Iterable of Known Subword Strings. Longer Entries Take Priority
        Over Shorter Ones When Both Could Match At The Same Position.
    unk_token:
        The String Emitted When A Character Cannot Be Matched To Any Subword
        In The Vocabulary. Defaults To ``'<unk>'``.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        unk_token: str = "<unk>",
        build_vocab: bool = False,
    ) -> None:
        self.unk_token = str(unk_token)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._subword_vocab: List[str] = sorted(
            vocab if vocab is not None else [], key=len, reverse=True
        )

    def add_to_vocab(self, tokens: List[str]) -> None:
        """Add New Subword Entries To The Tokenizer's Vocabulary.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        for t in tokens:
            if t not in self._subword_vocab:
                self._subword_vocab.append(t)
        self._subword_vocab.sort(key=len, reverse=True)

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into Subword Units.

        Each Word (Whitespace-Delimited) Is Greedily Segmented Using The
        Longest-Match Strategy Against The Vocabulary. Raises `TypeError`
        If `text` Is Not A String.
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
        """Reconstruct A String From `tokens` By Joining With A Single Space.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return " ".join(tokens)

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split `text` Into Whitespace-Delimited Words."""
        return [t for t in re.split(r"\s+", text.strip()) if t]

    def _segment(self, word: str) -> List[str]:
        """Greedily Segment A Single Word Into Subword Tokens."""
        tokens: List[str] = []
        pos = 0
        while pos < len(word):
            matched = False
            for subword in self._subword_vocab:
                end = pos + len(subword)
                if word[pos:end] == subword:
                    tokens.append(subword)
                    pos = end
                    matched = True
                    break
            if not matched:
                tokens.append(self.unk_token)
                pos += 1
        return tokens

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<SubwordTokenizer subword_vocab_size={len(self._subword_vocab)} "
            f"unk_token='{self.unk_token}' "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
