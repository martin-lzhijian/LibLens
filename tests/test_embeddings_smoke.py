"""Opt in with LIBLENS_RUN_MODEL_SMOKE=1 after installing/preparing the model.

These tests never download weights. See README for the separate preparation step.
"""

import math
import os
from pathlib import Path

import pytest
from test_lexical import GOLDEN

from liblens.artifacts import load_bundle
from liblens.embedding_cache import load_semantic_index, prepare_embeddings
from liblens.embeddings import QUERY_INSTRUCTION, BGEEncoder
from liblens.search import SearchQuery

pytestmark = [
    pytest.mark.embedding_model,
    pytest.mark.skipif(os.environ.get("LIBLENS_RUN_MODEL_SMOKE") != "1",
                       reason="Set LIBLENS_RUN_MODEL_SMOKE=1 with locally prepared BGE weights"),
]


def encoder():
    return BGEEncoder(model_cache_dir=Path(os.environ.get("LIBLENS_MODEL_CACHE", "data/models")))


def test_real_bge_matches_sentence_transformers_for_short_inputs_and_handles_long_text():
    model = encoder()
    passage = "PyMuPDF extracts text from PDF documents."
    query = "extract PDF text"
    passage_vector = model.encode_passages((passage,))[0]
    query_vector = model.encode_queries((query,))[0]
    expected = model._model.encode([passage, QUERY_INSTRUCTION + query], normalize_embeddings=True)
    assert passage_vector == pytest.approx(expected[0].tolist(), abs=1e-6)
    assert query_vector == pytest.approx(expected[1].tolist(), abs=1e-6)
    long = (passage + " ") * 120 + "The final paragraph discusses table extraction."
    assert len(model._model.tokenizer.encode(long, add_special_tokens=False)) > 512
    vector = model.encode_passages((long,))[0]
    assert len(vector) == 384
    assert all(math.isfinite(value) for value in vector)
    assert math.hypot(*vector) == pytest.approx(1)
    assert model.encode_passages((long,))[0] == vector


def test_real_bge_prepared_embeddings_support_offline_search(tmp_path, monkeypatch):
    import socket

    corpus = load_bundle(GOLDEN)
    model = encoder()
    prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=model)

    def forbidden(*args, **kwargs):
        pytest.fail("Prepared real-model search attempted network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    index = load_semantic_index((corpus,), cache_dir=tmp_path, encoder=encoder())
    result = index.search(SearchQuery(text="execute upstream and downstream tasks"))
    assert result.hits[0].library.slug == "airflow"
    assert result.hits[0].evidence[0].snapshot_id == corpus.snapshot_id
