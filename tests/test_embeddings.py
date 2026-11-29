import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from liblens import embeddings
from liblens.embeddings import (
    BGE_MODEL,
    BGE_REVISION,
    QUERY_INSTRUCTION,
    BGEEncoder,
    EmbeddingConfig,
    prepare_bge_model,
)
from liblens.errors import UserFacingError


class FakeTokenizer:
    def __init__(self):
        self.vocabulary = {}
        self.inputs = []

    def encode(self, text, *, add_special_tokens, truncation):
        assert add_special_tokens is False and truncation is False
        return [self.vocabulary.setdefault(word, len(self.vocabulary) + 10) for word in text.split()]

    def num_special_tokens_to_add(self, *, pair):
        assert pair is False
        return 2

    def prepare_for_model(self, ids, *, add_special_tokens, truncation, return_attention_mask):
        assert add_special_tokens and return_attention_mask and truncation is False
        self.inputs.append(tuple(ids))
        return {"input_ids": [1, *ids, 2], "attention_mask": [1] * (len(ids) + 2)}

    def pad(self, features, *, padding, return_tensors):
        assert padding and return_tensors == "pt"
        return features[0]


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class FakeModel:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 512
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 384

    def float(self):
        return self

    def eval(self):
        return self

    def forward(self, features):
        self.calls.append(features)
        tail = self.tokenizer.vocabulary.get("TAIL")
        return {"sentence_embedding": FakeTensor([
            [1.0, float(tail in features["input_ids"]), *([0.0] * 382)],
        ])}


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    loads = []

    def load(config, cache_dir, *, local_files_only):
        loads.append((config, cache_dir, local_files_only))
        return model

    monkeypatch.setattr(embeddings, "_load_model", load)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    return model, loads


def test_pinned_configuration_and_explicit_online_preparation(fake_model, tmp_path):
    _, loads = fake_model
    config = EmbeddingConfig()
    assert config.model == BGE_MODEL
    assert config.revision == BGE_REVISION
    assert config.query_instruction == QUERY_INSTRUCTION
    prepare_bge_model(tmp_path)
    assert loads == [(config, tmp_path, False)]
    encoder = BGEEncoder(model_cache_dir=tmp_path)
    assert len(loads) == 1
    assert encoder.encode_passages(()) == ()
    encoder.encode_queries(("query",))
    assert loads[-1] == (config, tmp_path, True)
    encoder.encode_queries(("query again",))
    assert len(loads) == 2


def test_model_loader_enforces_revision_cpu_safetensors_and_local_only(monkeypatch, tmp_path):
    calls = []
    model = FakeModel()

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=factory))
    result = embeddings._load_model(EmbeddingConfig(), tmp_path, local_files_only=True)
    assert result is model
    args, kwargs = calls[0]
    assert args == (BGE_MODEL,)
    assert kwargs == {
        "revision": BGE_REVISION, "cache_folder": str(tmp_path), "device": "cpu",
        "local_files_only": True, "trust_remote_code": False,
        "model_kwargs": {"use_safetensors": True, "attn_implementation": "eager"},
    }


def test_query_instruction_is_repeated_for_each_query_window_only(fake_model):
    model, _ = fake_model
    encoder = BGEEncoder(config=EmbeddingConfig(max_length=16, window_overlap=2))
    text = " ".join(f"word{i}" for i in range(30))
    encoder.encode_passages((text,))
    passage_windows = tuple(model.tokenizer.inputs)
    body_tokens = model.tokenizer.encode(text, add_special_tokens=False, truncation=False)
    assert passage_windows[0] == tuple(body_tokens[:14])
    model.tokenizer.inputs.clear()
    encoder.encode_queries((text,))
    prefix = model.tokenizer.encode(QUERY_INSTRUCTION, add_special_tokens=False, truncation=False)
    assert len(model.tokenizer.inputs) > 1
    assert all(list(window[:len(prefix)]) == prefix for window in model.tokenizer.inputs)
    assert all(len(window) + 2 <= 16 for window in model.tokenizer.inputs)


def test_long_passages_cover_all_original_tokens_and_the_tail_affects_embedding(fake_model):
    model, _ = fake_model
    encoder = BGEEncoder(config=EmbeddingConfig(max_length=16, window_overlap=3))
    text = " ".join([*(f"word{i}" for i in range(43)), "TAIL"])
    vector = encoder.encode_passages((text,))[0]
    tokens = model.tokenizer.encode(text, add_special_tokens=False, truncation=False)
    windows = model.tokenizer.inputs
    assert windows == [tuple(tokens[start:start + 14]) for start in (0, 11, 22, 33)]
    assert {token for window in windows for token in window} == set(tokens)
    assert vector[1] > 0
    mean = ((3 + 1 / math.sqrt(2)) / 4, 1 / math.sqrt(2) / 4)
    assert vector[:2] == pytest.approx(tuple(value / math.hypot(*mean) for value in mean))
    assert sum(value * value for value in vector) == pytest.approx(1)
    assert len(vector) == 384
    assert encoder.encode_passages((text,))[0] == vector
    short = encoder.encode_passages(("short passage",))[0]
    assert short == (1.0, *([0.0] * 383))


@pytest.mark.parametrize("words,windows", [(0, 1), (14, 1), (15, 2), (25, 2), (26, 3)])
def test_window_boundaries_are_explicit_without_empty_trailing_windows(fake_model, words, windows):
    model, _ = fake_model
    encoder = BGEEncoder(config=EmbeddingConfig(max_length=16, window_overlap=3))
    assert len(encoder.encode_passages(("word " * words,))) == 1
    assert len(model.calls) == windows


@pytest.mark.parametrize("update", [
    {"revision": "main"}, {"revision": "A" * 40}, {"model": "other/model"},
    {"dimension": 2}, {"max_length": 513}, {"window_overlap": -1},
    {"max_length": 16, "window_overlap": 14}, {"include_headings": 1},
    {"query_instruction": ""}, {"pooling": "mean"},
])
def test_invalid_encoding_configuration_is_rejected(update):
    with pytest.raises(ValueError):
        EmbeddingConfig(**update)


def test_query_prefix_capacity_is_checked_instead_of_truncating(fake_model):
    encoder = BGEEncoder(config=EmbeddingConfig(max_length=16, window_overlap=10))
    with pytest.raises(ValueError, match="content capacity"):
        encoder.encode_queries(("query",))


def test_missing_local_model_is_actionable_and_does_not_retry_online(monkeypatch, tmp_path):
    calls = []

    def missing(*args, **kwargs):
        calls.append(kwargs)
        raise OSError("not cached")

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=missing))
    with pytest.raises(UserFacingError, match="prepare_bge_model"):
        embeddings._load_model(EmbeddingConfig(), tmp_path, local_files_only=True)
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True
