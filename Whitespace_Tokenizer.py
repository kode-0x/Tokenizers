"""WhitespaceTokenizer That Can
Tokenize Text Using Either Whitespace Splitting or A Regular-Expression Pattern. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import List


class WhitespaceTokenizer:
    """TTokenizer That Splits Text On Whitespace or By A Regex Pattern.

    Parameters
    ----------
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(self, build_vocab: bool = False) -> None:
        self.vocab: List[str] = []
        self.build_vocab = bool(build_vocab)

    def regex_tokenize(self, text: str, pattern: str = r"\S+") -> List[str]:
        """Tokenize `text` Using The Provided Regular Expression `pattern`.

        Returns A List Of Tokens. Raises `TypeError` If `text` Is Not A
        String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        tokens = re.findall(pattern, text)
        if self.build_vocab:
            self._update_vocab(tokens)
        return tokens

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` By Splitting On Whitespace.

        This Is Equivalent To `text.split()`. Returns The List of Tokens.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        tokens = text.split()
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
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order"""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return f"<WhitespaceTokenizer build_vocab={self.build_vocab} vocab_size={len(self.vocab)}>"
