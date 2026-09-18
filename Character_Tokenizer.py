"""
CharacterTokenizer That Can Tokenize Text Into Individual Characters. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List


class CharacterTokenizer:
    """Tokenizer That Splits Text Into Individual Characters.

    Parameters
    ----------
    lowercase:
        If True, All Characters Are Lowercased Before Tokenization.
    skip_whitespace:
        If True, Whitespace Characters Are Excluded From The Token List.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        lowercase: bool = False,
        skip_whitespace: bool = False,
        build_vocab: bool = False,
    ) -> None:
        self.lowercase = bool(lowercase)
        self.skip_whitespace = bool(skip_whitespace)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into A List of Individual Characters.

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        if self.lowercase:
            text = text.lower()

        tokens = list(text)

        if self.skip_whitespace:
            tokens = [t for t in tokens if not re.match(r"\s", t)]

        if self.build_vocab:
            self._update_vocab(tokens)

        return tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Joining Without A Separator.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return "".join(tokens)

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<CharacterTokenizer lowercase={self.lowercase} "
            f"skip_whitespace={self.skip_whitespace} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
