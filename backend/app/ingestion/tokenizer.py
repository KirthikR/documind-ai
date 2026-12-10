"""Tokenizer used for chunk sizing.

``cl100k_base`` is the encoding of ``text-embedding-3-small``. tiktoken downloads the
encoding file on first use and caches it (``TIKTOKEN_CACHE_DIR``); the Docker image
pre-fetches it at build time.
"""

from functools import lru_cache
from typing import Protocol

import tiktoken

ENCODING_NAME = "cl100k_base"


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode_with_offsets(self, tokens: list[int]) -> tuple[str, list[int]]: ...


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    return tiktoken.get_encoding(ENCODING_NAME)
