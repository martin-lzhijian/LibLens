from pathlib import Path

import pytest
from pydantic import ValidationError

from liblens.artifacts import load_bundle
from liblens.lexical import LexicalIndex
from liblens.search import (
    BM25_LUCENE,
    BM25_MP1_TUNED,
    BM25_STARTER,
    CATEGORIES,
    CATEGORY_ALIASES,
    AnalysisConfig,
    BM25Config,
    LibraryHit,
    SearchQuery,
    SearchResponse,
    canonical_category,
)

GOLDEN = Path("tests/fixtures/airflow-golden/4083b76c5daca9485674011ea58b63e87efcb383a436b84b129c34f81cf2f0f4")


@pytest.mark.parametrize("legacy,canonical", [
    ("Workflow orchestration", "Data pipelines and workflow orchestration"),
    ("Web crawling and extraction", "HTTP and networking"),
    ("Document processing", "Document parsing and extraction"),
    ("Vector database", "Databases and storage"),
    ("Natural language processing", "Text processing and retrieval"),
])
def test_legacy_category_projection(legacy, canonical):
    assert canonical_category(legacy) == canonical
    assert canonical_category(f"  {canonical.upper()}  ") == canonical


def test_category_policy_is_explicit_and_immutable():
    assert len(CATEGORIES) == 6
    for category in CATEGORIES:
        assert canonical_category(category) == category
    with pytest.raises(ValueError, match="Unknown search category"):
        canonical_category("unclassified")
    with pytest.raises(TypeError):
        CATEGORY_ALIASES["new"] = "HTTP and networking"
    with pytest.raises(ValidationError):
        SearchQuery(text="task", category="Workflow orchestration")


def test_default_settings_and_reference_presets():
    assert BM25Config() == BM25_LUCENE
    assert (BM25_STARTER.k1, BM25_STARTER.b) == (0.9, 0.4)
    assert (BM25_LUCENE.k1, BM25_LUCENE.b) == (1.2, 0.75)
    assert (BM25_MP1_TUNED.k1, BM25_MP1_TUNED.b) == (2.0, 1.0)
    assert BM25Config(k1=0, b=0).k1 == 0
    assert BM25Config(k1=1e308, b=1).k1 == 1e308
    assert AnalysisConfig().model_dump() == {
        "tokenizer_version": "lexical-v1", "include_headings": True,
        "category_policy_version": "categories-v1",
    }
    assert SearchQuery(text="").top_k == 10
    assert SearchQuery(text="").evidence_k == 3


@pytest.mark.parametrize("field,value", [
    ("k1", -0.1), ("k1", float("nan")), ("k1", float("inf")),
    ("k1", float("-inf")), ("k1", True), ("k1", "1.2"),
    ("b", -0.01), ("b", 1.01), ("b", float("nan")), ("b", float("inf")),
    ("b", True), ("b", "0.75"),
])
def test_invalid_scoring_is_rejected(field, value):
    with pytest.raises(ValidationError):
        BM25Config(**{field: value})


@pytest.mark.parametrize("field", ["top_k", "evidence_k"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, 2.0, "2"])
def test_cutoffs_are_strict_positive_integers(field, value):
    with pytest.raises(ValidationError):
        SearchQuery(text="tasks", **{field: value})


@pytest.mark.parametrize("values", [
    {"tokenizer_version": "future"}, {"category_policy_version": "future"},
    {"include_headings": 1}, {"include_headings": "true"}, {"stemming": True},
])
def test_analysis_rejects_unimplemented_settings(values):
    with pytest.raises(ValidationError):
        AnalysisConfig(**values)


def test_query_rejects_unimplemented_modes():
    with pytest.raises(ValidationError):
        SearchQuery(text="tasks", mode="semantic")


def test_results_roundtrip_and_preserve_source_metadata():
    corpus = load_bundle(GOLDEN)
    original = corpus.model_dump_json()
    result = LexicalIndex((corpus,)).search(SearchQuery(text="tasks"))
    assert result.hits
    assert SearchResponse.model_validate_json(result.model_dump_json()) == result
    assert result.ranking() == (("airflow", result.hits[0].score),)
    hit = result.hits[0]
    assert hit.library == corpus.manifest.capture.spec.library
    assert hit.library.category == "Workflow orchestration"
    assert hit.category == "Data pipelines and workflow orchestration"
    assert hit.score == hit.evidence[0].score
    assert hit.snapshot_id == corpus.snapshot_id
    assert corpus.model_dump_json() == original
    with pytest.raises(ValidationError):
        hit.score = 10
    with pytest.raises(ValidationError):
        result.analysis.include_headings = False


def test_hit_requires_nonempty_consistent_ordered_evidence():
    hit = LexicalIndex((load_bundle(GOLDEN),)).search(SearchQuery(text="tasks")).hits[0]
    values = hit.model_dump()
    for change in ({"evidence": ()}, {"score": hit.score + 1}, {"snapshot_id": "f" * 64}):
        with pytest.raises(ValidationError):
            LibraryHit.model_validate(values | change)
    first = hit.evidence[0]
    larger = first.model_copy(update={"score": first.score + 1})
    with pytest.raises(ValidationError, match="ordered"):
        LibraryHit.model_validate(values | {"evidence": (first, larger)})
