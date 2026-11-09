"""Pinned local BGE embeddings, with explicit preparation and no implicit downloads."""

from __future__ import annotations

import math
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, StringConstraints, model_validator

from liblens.errors import UserFacingError
from liblens.models import Passage, Record, identify
from liblens.search import SemanticAnalysisConfig
from liblens.semantic import _unit_vector

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_MODEL_CACHE = Path("data/models")


class EmbeddingConfig(Record):
    model: Literal["BAAI/bge-small-en-v1.5"] = BGE_MODEL
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")] = BGE_REVISION
    dimension: Literal[384] = 384
    implementation: Literal["bge-windows-v1"] = "bge-windows-v1"
    include_headings: bool = Field(default=True, strict=True)
    text_template: Literal["headings-text-v1"] = "headings-text-v1"
    query_instruction: Literal[QUERY_INSTRUCTION] = QUERY_INSTRUCTION
    max_length: int = Field(default=512, ge=16, le=512, strict=True)
    window_overlap: int = Field(default=64, ge=0, strict=True)
    pooling: Literal["cls"] = "cls"
    window_pooling: Literal["mean-normalize-v1"] = "mean-normalize-v1"
    device: Literal["cpu"] = "cpu"
    precision: Literal["float32"] = "float32"

    @model_validator(mode="after")
    def valid_overlap(self) -> Self:
        if self.window_overlap >= self.max_length - 2:
            raise ValueError("Window overlap must leave room for content and special tokens")
        return self

    @property
    def fingerprint(self) -> str:
        return identify("embedding-config-v1", self)

    @property
    def analysis(self) -> SemanticAnalysisConfig:
        return SemanticAnalysisConfig(include_headings=self.include_headings)


DEFAULT_EMBEDDING_CONFIG = EmbeddingConfig()


def passage_text(passage: Passage, config: EmbeddingConfig) -> str:
    """Match SemanticIndex's original heading/text convention exactly."""
    return (" ".join((*passage.heading_path, passage.text))
            if config.include_headings else passage.text)


class PassageEncoder(Protocol):
    config: EmbeddingConfig

    @property
    def runtime_versions(self) -> tuple[tuple[str, str], ...]: ...

    def encode_passages(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def encode_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def _load_model(config: EmbeddingConfig, cache_dir: Path, *, local_files_only: bool):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise UserFacingError(
            "Install the optional semantic dependencies: uv sync --extra semantic"
        ) from error
    try:
        model = SentenceTransformer(
            config.model, revision=config.revision, cache_folder=str(cache_dir),
            device="cpu", local_files_only=local_files_only, trust_remote_code=False,
            model_kwargs={"use_safetensors": True, "attn_implementation": "eager"},
        )
    except OSError as error:
        if local_files_only:
            raise UserFacingError(
                "Pinned BGE weights are unavailable locally. Run prepare_bge_model() online first."
            ) from error
        raise
    model.float().eval()
    if model.get_sentence_embedding_dimension() != config.dimension:
        raise ValueError("Loaded model has an unexpected embedding dimension")
    if model.max_seq_length < config.max_length:
        raise ValueError("Loaded model cannot support the configured token limit")
    return model


def prepare_bge_model(
    model_cache_dir: Path = DEFAULT_MODEL_CACHE, *,
    config: EmbeddingConfig = DEFAULT_EMBEDDING_CONFIG,
) -> None:
    """Explicit online step: download/load the pinned model into the local HF cache."""
    config = EmbeddingConfig.model_validate(config.model_dump())
    _load_model(config, Path(model_cache_dir), local_files_only=False)


class BGEEncoder:
    """CPU float32 Sentence Transformers adapter, always loading local files only.

    Passages have no instruction. The retrieval instruction is prepended to each
    query window. Windows contain original tokenizer IDs, never decoded/re-encoded
    strings. CLS vectors are normalized, averaged in window order, and normalized
    again to give one vector per original passage/query, covering all input tokens.
    """

    def __init__(
        self, *, model_cache_dir: Path = DEFAULT_MODEL_CACHE,
        config: EmbeddingConfig = DEFAULT_EMBEDDING_CONFIG,
    ):
        self._config = EmbeddingConfig.model_validate(config.model_dump())
        self._model_cache_dir = Path(model_cache_dir)
        self._model = None

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def runtime_versions(self) -> tuple[tuple[str, str], ...]:
        return tuple((name, version(name)) for name in (
            "sentence-transformers", "torch", "transformers", "tokenizers",
        ))

    def encode_passages(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return self._encode(texts, instruction="")

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return self._encode(texts, instruction=self.config.query_instruction)

    def _encode(self, texts: Sequence[str], *, instruction: str) -> tuple[tuple[float, ...], ...]:
        if not texts:
            return ()
        if self._model is None:
            self._model = _load_model(self.config, self._model_cache_dir, local_files_only=True)
        import torch

        tokenizer = self._model.tokenizer
        prefix = tokenizer.encode(instruction, add_special_tokens=False, truncation=False) if instruction else []
        capacity = self.config.max_length - tokenizer.num_special_tokens_to_add(pair=False) - len(prefix)
        if capacity <= self.config.window_overlap:
            raise ValueError("Token limit/overlap leaves no content capacity after the query instruction")
        results = []
        with torch.inference_mode():
            for text in texts:
                tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)
                windows = []
                start = 0
                while True:
                    content = tokens[start:start + capacity]
                    features = tokenizer.prepare_for_model(
                        prefix + content, add_special_tokens=True, truncation=False,
                        return_attention_mask=True,
                    )
                    if len(features["input_ids"]) > self.config.max_length:
                        raise ValueError("Token window exceeds the configured model limit")
                    batch = tokenizer.pad([features], padding=True, return_tensors="pt")
                    output = self._model.forward(batch)["sentence_embedding"].float().cpu().tolist()
                    if len(output) != 1 or len(output[0]) != self.config.dimension:
                        raise ValueError("Model returned an unexpected embedding shape")
                    windows.append(_unit_vector(output[0]))
                    if start + capacity >= len(tokens):
                        break
                    start += capacity - self.config.window_overlap
                mean = tuple(math.fsum(window[i] for window in windows) / len(windows)
                             for i in range(self.config.dimension))
                results.append(_unit_vector(mean))
        return tuple(results)
