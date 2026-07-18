"""
Thin wrapper around a BPE tokenizer.

We use tiktoken's GPT-2 encoding rather than writing a byte-pair-encoding
trainer from scratch, since a production-grade BPE tokenizer is a project
in its own right and reusing GPT-2's vocabulary lets us stay compatible
with any pretrained GPT-2 weights later on.
"""

import tiktoken


class Tokenizer:
    def __init__(self, encoding_name: str = "gpt2"):
        self._enc = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, allowed_special={"<|endoftext|>"})

    def decode(self, token_ids: list[int]) -> str:
        return self._enc.decode(token_ids)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab


if __name__ == "__main__":
    tok = Tokenizer()
    ids = tok.encode("Hello, world! This is a test.")
    print("Token ids:", ids)
    print("Decoded  :", tok.decode(ids))
