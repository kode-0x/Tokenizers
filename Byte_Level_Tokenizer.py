"""
ByteLevelTokenizer That Operates Directly On The UTF-8 Byte Representation of Text. Every Byte Is Mapped To A Printable Single-Character Token Using A 256-Entry Alphabet, Ensuring That Any Input String Can Be Tokenized Without Any Unknown Tokens. The Class Optionally Maintains A Vocabulary Built From Tokenized Inputs
"""

from typing import List, Optional


class ByteLevelTokenizer:
    """Tokenizer That Encodes Text As A Sequence of Byte-Level Tokens.

    Each Input String Is Encoded To UTF-8 Bytes. Every Byte Value (0-255) Is
    Mapped To A Unique Printable Token String Using A Fixed 256-Entry Alphabet
    Derived From The GPT-2 Byte-To-Unicode Mapping. This Guarantees That Every
    Possible Input Can Be Tokenized With No ``<unk>`` Tokens.

    Parameters
    ----------
    add_prefix_space:
        If True, A Single Space Is Prepended To `text` Before Encoding.
        This Matches The Behaviour of GPT-Style Byte-Level BPE Tokenizers
        Which Treat Leading Spaces As Part of The First Token.
    build_vocab:
        If True, The Tokenizer Will Maintain An Internal Vocabulary List
        (`self.vocab`) Containing Unique Tokens Seen During Tokenization.
    """

    @staticmethod
    def _build_byte_encoder() -> dict:
        """Return The GPT-2 Byte-To-Unicode Character Mapping.

        Bytes That Correspond To Printable ASCII Or Latin-1 Supplement
        Characters Are Mapped To Themselves. The Remaining 68 Bytes Are
        Mapped To Characters Starting At U+0100 So That Every Byte Has A
        Distinct, Printable Unicode Representative.
        """
        base: List[int] = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        byte_to_char: dict = {b: chr(b) for b in base}
        extra = 0
        for byte in range(256):
            if byte not in byte_to_char:
                byte_to_char[byte] = chr(256 + extra)
                extra += 1
        return byte_to_char

    _BYTE_ENCODER: dict = {}
    _BYTE_DECODER: dict = {}

    @classmethod
    def _get_byte_encoder(cls) -> dict:
        if not cls._BYTE_ENCODER:
            cls._BYTE_ENCODER = cls._build_byte_encoder()
            cls._BYTE_DECODER = {v: k for k, v in cls._BYTE_ENCODER.items()}
        return cls._BYTE_ENCODER

    @classmethod
    def _get_byte_decoder(cls) -> dict:
        cls._get_byte_encoder()
        return cls._BYTE_DECODER

    def __init__(
        self,
        add_prefix_space: bool = False,
        build_vocab: bool = False,
    ) -> None:
        self.add_prefix_space = bool(add_prefix_space)
        self.build_vocab = bool(build_vocab)
        self.vocab: List[str] = []

        self._get_byte_encoder()

    def tokenize(self, text: str) -> List[str]:
        """Tokenize `text` Into A List of Byte-Level Unicode Tokens.

        Each Token Is A Single Character From The 256-Entry Byte Alphabet.
        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")

        if self.add_prefix_space:
            text = " " + text

        encoder = self._get_byte_encoder()
        tokens = [encoder[byte] for byte in text.encode("utf-8")]

        if self.build_vocab:
            self._update_vocab(tokens)

        return tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Reconstruct A String From A List of Byte-Level Tokens.

        Maps Each Token Back To Its Byte Value, Then Decodes The Resulting
        Byte Sequence As UTF-8. Raises `TypeError` If `tokens` Is Not A List
        of Strings. Raises `ValueError` If A Token Is Not In The Byte Alphabet.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("Tokens Must Be A List of Strings")

        decoder = self._get_byte_decoder()
        try:
            raw_bytes = bytes([decoder[t] for t in tokens])
        except KeyError as exc:
            raise ValueError(f"Token {exc} Is Not In The Byte-Level Alphabet") from exc

        return raw_bytes.decode("utf-8", errors="replace")

    def encode(self, text: str) -> List[int]:
        """Encode `text` Directly To A List of Byte Values (0-255).

        Raises `TypeError` If `text` Is Not A String.
        """
        if not isinstance(text, str):
            raise TypeError("Text Must Be A String")
        if self.add_prefix_space:
            text = " " + text
        return list(text.encode("utf-8"))

    def decode(self, byte_ids: List[int]) -> str:
        """Decode A List of Byte Values Back To A String.

        Raises `TypeError` If `byte_ids` Is Not A List of Integers.
        """
        if not isinstance(byte_ids, list) or not all(isinstance(b, int) for b in byte_ids):
            raise TypeError("Byte IDs Must Be A List of Integers")
        return bytes(byte_ids).decode("utf-8", errors="replace")

    def _update_vocab(self, tokens: List[str]) -> None:
        """Add Tokens To The Internal Vocabulary, Preserving Insertion Order."""
        for t in tokens:
            if t not in self.vocab:
                self.vocab.append(t)

    def __repr__(self) -> str:
        return (
            f"<ByteLevelTokenizer add_prefix_space={self.add_prefix_space} "
            f"build_vocab={self.build_vocab} "
            f"vocab_size={len(self.vocab)}>"
        )
