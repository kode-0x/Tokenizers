"""
BPETokenizer That Implements Byte Pair Encoding. The Tokenizer Learns A Set of Merge Rules From A Training Corpus By Iteratively Merging The Most Frequent Adjacent Token Pair, Then Applies Those Rules To Tokenize New Text. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple


class BPETokenizer:
    """Tokenizer That Learns And Applies Byte Pair Encoding (BPE) Merge Rules.

    Training Starts With A Character-Level Vocabulary (Each Word Split Into
    Characters With A Special End-Of-Word Marker ``</w>``). The Most Frequent
    Adjacent Pair Is Merged Repeatedly Until `num_merges` Merges Have Been
    Performed Or No Pair Occurs More Than Once. At Inference Time The Learned
    Merge Rules Are Applied In Order To Produce Subword Tokens.

    Parameters
    ----------
    num_merges:
        Maximum Number of Merge Operations To Learn During Training.
    end_of_word:
        The Marker Appended To The Last Character of Each Word Before
        Training. Defaults To ``'</w>'``.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    def __init__(
        self,
        num_merges: int = 10_000,
        end_of_word: str = "</w>",
        build_vocab: bool = False,
    ) -> None:
        self.num_merges = int(num_merges)
        self.end_of_word = str(end_of_word)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._merges: List[Tuple[str, str]] = []
        self._merge_set: Dict[Tuple[str, str], int] = {}
        self._is_trained: bool = False

    def train(self, corpus: List[str]) -> None:
        """Learn BPE Merge Rules From A List of Raw Text Strings.

        Raises `TypeError` If `corpus` Is Not A List of Strings.
        """
        if not isinstance(corpus, list) or not all(isinstance(s, str) for s in corpus):
            raise TypeError("Corpus Must Be A List of Strings")

        word_freqs: Counter = Counter()
        for text in corpus:
            for word in self._pre_tokenize(text):
                char_seq = tuple(list(word[:-1]) + [word[-1] + self.end_of_word]) if word else ()
                if char_seq:
                    word_freqs[char_seq] += 1

        vocab = dict(word_freqs)

        for _ in range(self.num_merges):
            pairs = self._get_pair_counts(vocab)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            vocab = self._merge_vocab(best, vocab)
            self._merges.append(best)

        self._merge_set = {pair: rank for rank, pair in enumerate(self._merges)}
        self._is_trained = True

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Using The Learned BPE Merge Rules.

        Raises `TypeError` If `text` Is Not A String.
        Raises `RuntimeError` If The Tokenizer Has Not Been Trained Yet.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        if not self._is_trained:
            raise RuntimeError("Tokenizer Must Be Trained Before Tokenization. Call train() First")

        all_tokens: List[str] = []
        for word in self._pre_tokenize(text):
            all_tokens.extend(self._encode_word(word))

        if self.build_vocab:
            self._update_vocab(all_tokens)

        return all_tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From `tokens` By Removing End-Of-Word Markers
        And Joining With A Single Space.

        Raises `TypeError` If `tokens` Is Not A List of Strings.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")
        return " ".join(t.replace(self.end_of_word, "") for t in tokens)

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split `text` Into Whitespace-Delimited Words."""
        return [t for t in re.split(r"\s+", text.strip()) if t]

    def _encode_word(self, word: str) -> List[str]:
        """Apply Learned Merge Rules To A Single Word."""
        symbols: List[str] = list(word[:-1]) + [word[-1] + self.end_of_word] if word else []

        if not symbols:
            return symbols

        changed = True
        while changed and len(symbols) > 1:
            changed = False
            best_rank: Optional[int] = None
            best_idx: Optional[int] = None

            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self._merge_set.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i

            if best_idx is not None:
                merged = symbols[best_idx] + symbols[best_idx + 1]
                symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2:]
                changed = True

        return symbols

    @staticmethod
    def _get_pair_counts(vocab: Dict[Tuple[str, ...], int]) -> Counter:
        """Count All Adjacent Symbol Pairs Across The Vocabulary."""
        pairs: Counter = Counter()
        for word, freq in vocab.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] += freq
        return pairs

    @staticmethod
    def _merge_vocab(
        pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        """Merge All Occurrences of `pair` In The Vocabulary."""
        merged = pair[0] + pair[1]
        new_vocab: Dict[Tuple[str, ...], int] = {}
        for word, freq in vocab.items():
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_vocab[tuple(new_word)] = freq
        return new_vocab

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<BPETokenizer num_merges={self.num_merges} "
            f"merges_learned={len(self._merges)} "
            f"trained={self._is_trained} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
