"""Run the real `liblens` CLI with a deterministic offline encoder instead of BGE weights.

Regression flows run `prepare-embeddings`, `search`, and `serve` as separate processes.
Model weights are not available in CI, so this launcher swaps only the encoder class;
argument parsing, corpus loading, the embedding cache, ranking, and HTTP are unchanged.
Vectors are hashed bags of words, so semantic rankings follow shared vocabulary.
"""

import hashlib
import math
import re
import sys

from liblens import cli, embeddings

STOPWORDS = frozenset("a an and are as at be by for from how in into is it of on or the to with".split())


class HashingEncoder:
    def __init__(self, *, model_cache_dir=None, config=embeddings.DEFAULT_EMBEDDING_CONFIG):
        self.config = config

    @property
    def runtime_versions(self):
        return (("encoder", "regression-hashing-v1"),)

    def _vector(self, text):
        vector = [0.0] * self.config.dimension
        vector[0] = 0.01  # keeps empty or stopword-only text at unit norm
        for token in re.findall(r"[a-z0-9]+", text.casefold()):
            if token in STOPWORDS:
                continue
            value = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
            vector[1 + value % (self.config.dimension - 1)] += 1.0
        norm = math.sqrt(math.fsum(item * item for item in vector))
        return tuple(item / norm for item in vector)

    def encode_passages(self, texts):
        return tuple(self._vector(text) for text in texts)

    def encode_queries(self, texts):
        return tuple(self._vector(text) for text in texts)


if __name__ == "__main__":
    embeddings.BGEEncoder = HashingEncoder
    sys.argv[0] = "liblens"
    sys.exit(cli.main())
