import builtins
import json
import socket
from dataclasses import FrozenInstanceError

import pytest
from test_lexical import corpus_factory as corpus_factory

from liblens import embedding_cache
from liblens.artifacts import IntegrityError, record_files
from liblens.embedding_cache import (
    embedding_path,
    load_embeddings,
    load_semantic_index,
    prepare_embeddings,
)
from liblens.embeddings import BGEEncoder, EmbeddingConfig
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.models import canonical, digest
from liblens.search import SearchQuery
from liblens.semantic import SemanticIndex


class FakeEncoder:
    def __init__(self, config=None):
        self.config = config or EmbeddingConfig()
        self.passage_calls = []
        self.query_calls = []

    @property
    def runtime_versions(self):
        return (("encoder", "fake-v1"),)

    def encode_passages(self, texts):
        self.passage_calls.append(tuple(texts))
        return tuple((3.0, 4.0, *([0.0] * 382)) for _ in texts)

    def encode_queries(self, texts):
        self.query_calls.append(tuple(texts))
        return tuple((1.0, *([0.0] * 383)) for _ in texts)


def test_prepare_load_and_reuse_preserve_frozen_corpus_and_vectors(corpus_factory, tmp_path):
    corpus = corpus_factory(("one", "two"), headings=("Heading",))
    before = record_files(corpus)
    encoder = FakeEncoder()
    prepared = prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    assert encoder.passage_calls == [tuple("Heading " + p.text for p in sorted(corpus.passages, key=lambda p: p.id))]
    assert encoder.query_calls == []
    assert prepared.manifests[0].runtime_versions == (("encoder", "fake-v1"),)
    assert prepared.manifests[0].snapshot_id == corpus.snapshot_id
    assert all(vector[:2] == pytest.approx((0.6, 0.8)) for vector in prepared.vectors.values())
    assert load_embeddings((corpus,), cache_dir=tmp_path) == prepared
    assert prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder) == prepared
    assert len(encoder.passage_calls) == 1
    path = embedding_path(tmp_path, corpus.snapshot_id, encoder.config)
    assert {p.name for p in path.iterdir()} == {"manifest.json", "vectors.jsonl"}
    assert record_files(corpus) == before
    with pytest.raises(TypeError):
        prepared.vectors["new"] = (1,)
    with pytest.raises(FrozenInstanceError):
        prepared.config = EmbeddingConfig()


def test_prepared_index_encodes_only_queries_and_still_supports_hybrid(corpus_factory, tmp_path):
    corpus = corpus_factory(("apple", "pear"))
    encoder = FakeEncoder()
    prepared = prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    encoder.passage_calls.clear()
    index = load_semantic_index((corpus,), cache_dir=tmp_path, encoder=encoder)
    result = index.search(SearchQuery(text="apple"))
    direct = SemanticIndex((corpus,), vectors=prepared.vectors).search(
        SearchQuery(text="apple"), query_vector=(1, *([0] * 383)),
    )
    assert result == direct
    assert encoder.passage_calls == []
    assert encoder.query_calls == [("apple",)]
    assert HybridIndex(LexicalIndex((corpus,)), index).search(SearchQuery(text="apple")).hits


def test_cache_load_and_reuse_need_no_model_packages_or_network(corpus_factory, tmp_path, monkeypatch):
    corpus = corpus_factory(("body",))
    prepared = prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=FakeEncoder())
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "sentence_transformers", "transformers"}:
            pytest.fail("Loading cached vectors imported a model package")
        return original_import(name, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Offline embedding reuse attempted network access")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    assert load_embeddings((corpus,), cache_dir=tmp_path) == prepared
    assert prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=BGEEncoder()) == prepared
    index = load_semantic_index((corpus,), cache_dir=tmp_path)
    assert index.search(SearchQuery(text="query"), query_vector=(1, *([0] * 383))).hits


@pytest.mark.parametrize("config", [
    EmbeddingConfig(revision="a" * 40), EmbeddingConfig(include_headings=False),
    EmbeddingConfig(window_overlap=32), EmbeddingConfig(max_length=256),
])
def test_changed_encoding_configuration_requires_another_cache_entry(corpus_factory, tmp_path, config):
    corpus = corpus_factory(("body",), headings=("Heading",))
    first = prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=FakeEncoder())
    with pytest.raises(FileNotFoundError):
        load_embeddings((corpus,), cache_dir=tmp_path, config=config)
    encoder = FakeEncoder(config)
    second = prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    assert first.manifests != second.manifests
    assert first.config.fingerprint != second.config.fingerprint
    assert load_embeddings((corpus,), cache_dir=tmp_path) == first
    assert len(encoder.passage_calls) == 1
    expected_text = "Heading body" if config.include_headings else "body"
    assert encoder.passage_calls == [(expected_text,)]


def test_snapshot_changes_are_isolated_and_selection_order_is_stable(corpus_factory, tmp_path):
    alpha = corpus_factory(("alpha body",), slug="alpha")
    zeta = corpus_factory(("zeta body",), slug="zeta")
    encoder = FakeEncoder()
    before = prepare_embeddings((zeta, alpha), cache_dir=tmp_path, encoder=encoder)
    assert [m.snapshot_id for m in before.manifests] == [alpha.snapshot_id, zeta.snapshot_id]
    assert load_embeddings((alpha, zeta), cache_dir=tmp_path) == before
    changed = corpus_factory(("changed body",), slug="alpha")
    with pytest.raises(FileNotFoundError):
        load_embeddings((changed,), cache_dir=tmp_path)
    prepare_embeddings((changed,), cache_dir=tmp_path, encoder=encoder)
    assert load_embeddings((zeta, alpha), cache_dir=tmp_path) == before


def rewrite_rows(path, mutation):
    rows = [json.loads(line) for line in (path / "vectors.jsonl").read_bytes().splitlines()]
    mutation(rows)
    body = b"".join(canonical(row) + b"\n" for row in rows)
    manifest = json.loads((path / "manifest.json").read_bytes())
    manifest.update(vectors_size=len(body), vectors_sha256=digest(body))
    (path / "vectors.jsonl").write_bytes(body)
    (path / "manifest.json").write_bytes(canonical(manifest) + b"\n")


@pytest.mark.parametrize("corruption", [
    "checksum", "rows", "duplicate", "order", "dimension", "zero", "norm",
    "passage", "document", "content", "input", "snapshot", "config", "nonfinite",
    "manifest-duplicate-key",
])
def test_corrupt_caches_fail_validation_and_are_not_silently_rebuilt(corpus_factory, tmp_path, corruption):
    corpus = corpus_factory(("one", "two"))
    encoder = FakeEncoder()
    prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    path = embedding_path(tmp_path, corpus.snapshot_id, encoder.config)
    if corruption == "checksum":
        (path / "vectors.jsonl").write_bytes(b"tampered")
    elif corruption in {"snapshot", "config"}:
        manifest = json.loads((path / "manifest.json").read_bytes())
        if corruption == "snapshot":
            manifest["snapshot_id"] = "f" * 64
        else:
            manifest["config"]["window_overlap"] = 32
        (path / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    elif corruption == "nonfinite":
        body = (path / "vectors.jsonl").read_bytes().replace(b"0.6", b"NaN", 1)
        manifest = json.loads((path / "manifest.json").read_bytes())
        manifest.update(vectors_size=len(body), vectors_sha256=digest(body))
        (path / "vectors.jsonl").write_bytes(body)
        (path / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    elif corruption == "manifest-duplicate-key":
        body = (path / "manifest.json").read_bytes()
        (path / "manifest.json").write_bytes(b'{"schema_version":1,' + body[1:])
    else:
        def mutate(rows):
            if corruption == "rows":
                rows.pop()
            elif corruption == "duplicate":
                rows[1] = rows[0]
            elif corruption == "order":
                rows.reverse()
            elif corruption == "dimension":
                rows[0]["vector"] = [1.0]
            elif corruption == "zero":
                rows[0]["vector"] = [0.0] * 384
            elif corruption == "norm":
                rows[0]["vector"] = [3.0, 4.0, *([0.0] * 382)]
            else:
                field = {"passage": "passage_id", "document": "document_id",
                         "content": "content_hash", "input": "input_sha256"}[corruption]
                rows[0][field] = "f" * 64
        rewrite_rows(path, mutate)
    for operation in (
        lambda: load_embeddings((corpus,), cache_dir=tmp_path),
        lambda: prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder),
    ):
        with pytest.raises(ValueError):
            operation()
    assert len(encoder.passage_calls) == 1


def test_interrupted_publication_leaves_no_visible_cache(corpus_factory, tmp_path, monkeypatch):
    corpus = corpus_factory(("body",))

    def fail(*args):
        raise OSError("interrupted rename")

    monkeypatch.setattr(embedding_cache.os, "rename", fail)
    with pytest.raises(OSError, match="interrupted"):
        prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=FakeEncoder())
    assert not embedding_path(tmp_path, corpus.snapshot_id, EmbeddingConfig()).exists()
    assert not list(tmp_path.rglob(".pending-*"))


@pytest.mark.parametrize("vector", [(0.0,) * 384, (float("nan"),) * 384, (1.0,)])
def test_invalid_encoder_vectors_do_not_publish(corpus_factory, tmp_path, vector):
    class BadEncoder(FakeEncoder):
        def encode_passages(self, texts):
            return [vector] * len(texts)

    corpus = corpus_factory(("body",))
    with pytest.raises(ValueError):
        prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=BadEncoder())
    assert not list(tmp_path.rglob("manifest.json"))


def test_invalid_corpora_fail_before_encoding_or_writes(corpus_factory, tmp_path):
    corpus = corpus_factory(("body",))
    encoder = FakeEncoder()
    with pytest.raises(ValueError, match="one snapshot per library"):
        prepare_embeddings((corpus, corpus), cache_dir=tmp_path, encoder=encoder)
    corrupt = corpus.model_copy(update={
        "passages": (corpus.passages[0].model_copy(update={"text": "corrupt"}),),
    })
    with pytest.raises(IntegrityError):
        prepare_embeddings((corrupt,), cache_dir=tmp_path, encoder=encoder)
    assert encoder.passage_calls == []
    assert list(tmp_path.iterdir()) == []
