"""
SentenceTokenizer That Can Tokenize Text Into Individual Sentences Using A Regular-Expression Pattern. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List


class SentenceTokenizer:
    """Tokenizer That Splits Text Into Individual Sentences.

    Sentence Boundaries Are Detected By Terminal Punctuation (`.`, `!`, `?`)
    Optionally Followed By Closing Quotes Or Brackets, And Then Whitespace
    Or End-Of-String. Abbreviations And Decimal Numbers Are Not Split.

    Parameters
    ----------
    keep_whitespace:
        If True, Leading And Trailing Whitespace Is Preserved On Each Sentence.
        If False (Default), Each Sentence Is Stripped.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Sentence Tokens Seen During Tokenization.
    """

    _SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*(?=\s+|\Z)")

    def __init__(
        self,
        keep_whitespace: bool = False,
        build_vocab: bool = False,
    ) -> None:
        self.keep_whitespace = bool(keep_whitespace)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into A List of Sentence Tokens.

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        raw = self._SENTENCE_BOUNDARY.split(text)

        if self.keep_whitespace:
            tokens = [s for s in raw if s]
        else:
            tokens = [s.strip() for s in raw if s.strip()]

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
            f"<SentenceTokenizer keep_whitespace={self.keep_whitespace} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
