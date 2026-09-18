"""
WordTokenizer That Can Tokenize Text Into Words Using A Regular-Expression Pattern. The Class Optionally Lowercases Input, Strips Punctuation, And Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List


class WordTokenizer:
    """Tokenizer That Splits Text Into Word Tokens Using A Regex Pattern.

    Parameters
    ----------
    lowercase:
        If True, All Text Is Lowercased Before Tokenization.
    strip_punctuation:
        If True, Punctuation-Only Tokens Are Removed From The Output.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        lowercase: bool = False,
        strip_punctuation: bool = False,
        build_vocab: bool = False,
    ) -> None:
        self.lowercase = bool(lowercase)
        self.strip_punctuation = bool(strip_punctuation)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into A List of Word Tokens.

        Words Are Extracted Via The Pattern ``\\w+``, Which Matches Sequences
        of Alphanumeric Characters And Underscores. Raises `TypeError` If
        `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        if self.lowercase:
            text = text.lower()

        tokens = re.findall(r"\w+", text)

        if self.strip_punctuation:
            tokens = [t for t in tokens if not re.fullmatch(r"[^\w\s]+", t)]

        if self.build_vocab:
            self._update_vocab(tokens)

        return tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Joining With A Single Space.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return " ".join(tokens)

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<WordTokenizer lowercase={self.lowercase} "
            f"strip_punctuation={self.strip_punctuation} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
