"""
RuleBasedTokenizer That Can Tokenize Text Using An Ordered List of User-Defined Regular-Expression Rules. Each Rule Maps A Pattern To A Token Category, And The First Matching Rule Wins. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from typing import Dict, List, Optional, Tuple


class RuleBasedTokenizer:
    """Tokenizer That Applies An Ordered Set of Regex Rules To Produce Tokens.

    Each Rule Is A ``(pattern, label)`` Pair. The Tokenizer Scans `text` From
    Left To Right; At Each Position The First Matching Rule Determines The
    Token And Its Category Label. Unmatched Characters Are Emitted As
    Individual ``'UNKNOWN'`` Tokens.

    Parameters
    ----------
    rules:
        An Ordered List of ``(regex_pattern, label)`` Tuples. Patterns Are
        Compiled In The Order Given; The First Match Wins.
    skip_unknown:
        If True, Characters That Do Not Match Any Rule Are Silently Dropped
        Instead of Being Emitted As ``'UNKNOWN'`` Tokens.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Token Strings Seen During Tokenization.
    """

    _DEFAULT_RULES: List[Tuple[str, str]] = [
        (r"\d+(?:\.\d+)?", "NUMBER"),
        (r"[A-Za-z_]\w*", "WORD"),
        (r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]", "PUNCT"),
        (r"\s+", "WHITESPACE"),
    ]

    def __init__(
        self,
        rules: Optional[List[Tuple[str, str]]] = None,
        skip_unknown: bool = False,
        build_vocab: bool = False,
    ) -> None:
        self.rules: List[Tuple[str, str]] = rules if rules is not None else list(self._DEFAULT_RULES)
        self.skip_unknown = bool(skip_unknown)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._pattern = re.compile(
            "|".join(f"(?P<{self._safe_group_name(label, i)}>{pattern})"
                     for i, (pattern, label) in enumerate(self.rules))
        )
        self._group_to_label: Dict[str, str] = {
            self._safe_group_name(label, i): label
            for i, (_, label) in enumerate(self.rules)
        }

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` According To The Configured Rules.

        Returns A Flat List of Token Strings. Raises `TypeError` If `text`
        Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        tokens = [token for token, _label in self._scan(text)]

        if self.build_vocab:
            self._update_vocab(tokens)

        return tokens

    def tokenize_with_labels(self, text: str) -> List[Tuple[str, str]]:
        """Tokenize `text` And Return ``(token, label)`` Pairs.

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        pairs = list(self._scan(text))

        if self.build_vocab:
            self._update_vocab([token for token, _ in pairs])

        return pairs

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Joining Without A Separator.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return "".join(tokens)

    def _scan(self, text: str):
        """Yield ``(token, label)`` Pairs By Scanning `text` Left To Right."""
        pos = 0
        while pos < len(text):
            match = self._pattern.match(text, pos)
            if match:
                group_name = match.lastgroup
                label = self._group_to_label[group_name]
                token = match.group()
                if not (label == "WHITESPACE" and self.skip_unknown):
                    yield token, label
                pos = match.end()
            else:
                if not self.skip_unknown:
                    yield text[pos], "UNKNOWN"
                pos += 1

    @staticmethod
    def _safe_group_name(label: str, index: int) -> str:
        """Return A Valid Python Regex Group Name For A Label."""
        safe = re.sub(r"\W", "_", label)
        return f"r{index}_{safe}"

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<RuleBasedTokenizer rules={len(self.rules)} "
            f"skip_unknown={self.skip_unknown} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
