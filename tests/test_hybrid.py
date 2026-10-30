from dataclasses import FrozenInstanceError

import pytest
from pydantic import ValidationError
from test_lexical import GOLDEN
from test_lexical import corpus_factory as corpus_factory

from liblens.artifacts import load_bundle, record_files
from liblens.hybrid import HybridIndex, reciprocal_rank_fusion
from liblens.lexical import LexicalIndex
from liblens.search import (
    BM25Config,
    HybridLibraryHit,
    HybridPassageEvidence,
    HybridSearchResponse,
    RRFConfig,
    SearchQuery,
    SearchResponse,
)
from liblens.semantic import SemanticIndex


def test_hand_calculated_rrf_uses_ranks_and_missing_libraries_contribute_zero():
    rankings = (
        (("alpha", 100), ("beta", 2), ("gamma", -1)),
        (("beta", 1), ("alpha", 0), ("delta", -10)),
    )
    fused = reciprocal_rank_fusion(rankings)
    assert [slug for slug, _ in fused] == ["alpha", "beta", "delta", "gamma"]
    assert dict(fused) == pytest.approx({
        "alpha": 1 / 61 + 1 / 62, "beta": 1 / 61 + 1 / 62,
        "gamma": 1 / 63, "delta": 1 / 63,
    })
    changed_scores = tuple(tuple((slug, -1000 * (i + 1)) for i, (slug, _) in enumerate(ranking))
                           for ranking in rankings)
    assert reciprocal_rank_fusion(changed_scores) == fused
    assert reciprocal_rank_fusion(rankings[::-1]) == fused
    assert reciprocal_rank_fusion(rankings, top_k=1) == fused[:1]


def test_rrf_zero_constant_and_empty_components():
    assert reciprocal_rank_fusion(()) == ()
    assert reciprocal_rank_fusion(((), ())) == ()
    assert reciprocal_rank_fusion(((), (("alpha", 0),)), k=0) == (("alpha", 1),)
    assert reciprocal_rank_fusion(((("alpha", 0), ("beta", 0)),
                                   (("beta", 0), ("alpha", 0))), k=0) == (
        ("alpha", 1.5), ("beta", 1.5),
    )


@pytest.mark.parametrize("value", [-1, True, 1.0, "60", float("nan"), float("inf")])
def test_rrf_rejects_invalid_constants(value):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion((), k=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.0, "2"])
def test_rrf_rejects_invalid_cutoffs(value):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion((), top_k=value)


@pytest.mark.parametrize("ranking", [
    (("alpha", 1), ("alpha", 0)), (("bad slug", 1),),
    (("alpha", float("nan")),), (("alpha", float("inf")),),
    (("alpha", True),), (("alpha", "1"),),
    (("alpha", 1), ("beta", float("-inf"))),
])
def test_rrf_validates_entire_component_rankings_before_truncation(ranking):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion((ranking,), top_k=1)


@pytest.fixture
def hybrid(corpus_factory):
    corpora = tuple(corpus_factory((text,), slug=slug, category=category) for slug, text, category in (
        ("alpha", "apple apple apple apple", "Vector database"),
        ("beta", "apple apple apple pear", "Workflow orchestration"),
        ("gamma", "apple apple pear pear", "Workflow orchestration"),
        ("zeta", "apple pear pear pear", "Vector database"),
    ))
    vectors = {corpus.passages[0].id: vector for corpus, vector in zip(
        corpora, ((0, 1), (4, 3), (3, 4), (1, 0)), strict=True,
    )}
    return HybridIndex(LexicalIndex(corpora), SemanticIndex(corpora, vectors=vectors))


def test_hybrid_fuses_complete_library_rankings_before_top_k(hybrid):
    query = SearchQuery(text="apple", top_k=1, evidence_k=1)
    lexical = hybrid.lexical.search(SearchQuery(text="apple"))
    semantic = hybrid.semantic.search(SearchQuery(text="apple"), query_vector=(1, 0))
    assert [slug for slug, _ in lexical.ranking()] == ["alpha", "beta", "gamma", "zeta"]
    assert [slug for slug, _ in semantic.ranking()] == ["zeta", "beta", "gamma", "alpha"]
    # beta is absent from BOTH top-1 lists, but wins after fusing the complete lists.
    response = hybrid.search(query, query_vector=(1, 0))
    assert response.ranking() == (("beta", 2 / 62),)
    assert response.ranking() == hybrid.search(SearchQuery(text="apple"), query_vector=(1, 0)).ranking()[:1]
    assert response.query == query
    assert response.snapshot_ids == hybrid.lexical.snapshot_ids == hybrid.semantic.snapshot_ids
    assert response.hits[0].bm25_rank == response.hits[0].semantic_rank == 2
    evidence = response.hits[0].evidence[0]
    assert evidence.semantic_score == pytest.approx(0.8)
    assert evidence.bm25_score == lexical.hits[1].score
    assert response.hits[0].score != evidence.semantic_score
    assert response.hits[0].score != evidence.bm25_score
    assert response.mode == "hybrid"
    assert HybridSearchResponse.model_validate_json(response.model_dump_json()) == response
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(response)


def test_filters_precede_component_rank_assignment_and_preserve_bm25_statistics(hybrid):
    query = SearchQuery(text="apple", category="Data pipelines and workflow orchestration")
    result = hybrid.search(query, query_vector=(1, 0))
    assert result.ranking()[0] == ("beta", 2 / 61)
    assert [hit.library.slug for hit in result.hits] == ["beta", "gamma"]
    assert result.index_counts == hybrid.counts
    assert result.eligible_counts.libraries == 2
    assert result.eligible_counts.passages == 2
    assert result.eligible_counts.tokens == 8
    assert result.snapshot_ids == hybrid.snapshot_ids
    raw = hybrid.lexical.search(SearchQuery(text="apple"))
    assert result.hits[0].evidence[0].bm25_score == raw.hits[1].score
    empty = hybrid.search(SearchQuery(text="apple", category="HTTP and networking"))
    assert empty.hits == ()
    assert empty.eligible_counts.libraries == 0


def test_hybrid_keeps_original_component_evidence_and_deduplicates_passages(corpus_factory):
    corpus = corpus_factory(("apple apple", "apple"), headings=("Heading",),
                            anchors=("one space", "two/#"))
    vectors = dict(zip((p.id for p in corpus.passages), ((-1, 0), (0, 1)), strict=True))
    index = HybridIndex(LexicalIndex((corpus,)), SemanticIndex((corpus,), vectors=vectors))
    query = SearchQuery(text="apple", evidence_k=2)
    lexical = index.lexical.search(query).hits[0]
    semantic = index.semantic.search(query, query_vector=(1, 0)).hits[0]
    hit = index.search(query, query_vector=(1, 0)).hits[0]
    assert hit.score == 2 / 61
    assert len(hit.evidence) == 2
    assert [e.passage_id for e in hit.evidence] == sorted(p.id for p in corpus.passages)
    lexical_evidence = {e.passage_id: (i, e) for i, e in enumerate(lexical.evidence, start=1)}
    semantic_evidence = {e.passage_id: (i, e) for i, e in enumerate(semantic.evidence, start=1)}
    for evidence in hit.evidence:
        bm25_rank, bm25 = lexical_evidence[evidence.passage_id]
        semantic_rank, cosine = semantic_evidence[evidence.passage_id]
        assert evidence.bm25_score == bm25.score
        assert evidence.semantic_score == cosine.score
        assert evidence.bm25_rank == bm25_rank
        assert evidence.semantic_rank == semantic_rank
        source_fields = set(bm25.model_dump()) - {"score"}
        assert evidence.model_dump(include=source_fields) == bm25.model_dump(exclude={"score"})
    limited = index.search(SearchQuery(text="apple", evidence_k=1), query_vector=(1, 0))
    assert limited.ranking() == (("airflow", hit.score),)
    assert len(limited.hits[0].evidence) == 1
    assert limited.hits[0].evidence[0].passage_id == min(p.id for p in corpus.passages)


def test_hybrid_can_return_semantic_only_negative_evidence(corpus_factory):
    corpus = corpus_factory(("body",))
    index = HybridIndex(LexicalIndex((corpus,)), SemanticIndex(
        (corpus,), vectors={corpus.passages[0].id: (-1, 0)},
    ))
    result = index.search(SearchQuery(text="unmatched"), query_vector=(1, 0))
    assert result.ranking() == (("airflow", 1 / 61),)
    hit = result.hits[0]
    assert hit.bm25_rank is None
    assert hit.semantic_rank == 1
    assert hit.evidence[0].bm25_score is None
    assert hit.evidence[0].semantic_score == -1
    assert index.search(SearchQuery(text="")).hits == ()


def test_hybrid_preserves_golden_code_evidence_and_frozen_records():
    corpus = load_bundle(GOLDEN)
    before = record_files(corpus)
    index = HybridIndex(LexicalIndex((corpus,)), SemanticIndex(
        (corpus,), vectors={passage.id: (-1, 0) for passage in corpus.passages},
    ))
    result = index.search(SearchQuery(text="execute", evidence_k=1), query_vector=(1, 0))
    evidence = result.hits[0].evidence[0]
    lexical = index.lexical.search(SearchQuery(text="execute")).hits[0].evidence[0]
    assert evidence.code_snippets == lexical.code_snippets
    assert evidence.source_url == lexical.source_url
    assert evidence.document_id == lexical.document_id
    assert evidence.text == lexical.text
    assert evidence.display_content == lexical.display_content
    assert evidence.semantic_score == -1
    assert "def execute()" in evidence.code_snippets[0].text
    assert HybridSearchResponse.model_validate_json(result.model_dump_json()) == result
    assert record_files(corpus) == before


def test_hybrid_ties_and_input_order_are_deterministic(corpus_factory):
    corpora = tuple(corpus_factory(("apple",), slug=slug) for slug in ("zeta", "alpha"))
    vectors = {c.passages[0].id: (1, 0) for c in corpora}
    forward = HybridIndex(LexicalIndex(corpora), SemanticIndex(corpora, vectors=vectors))
    reverse = HybridIndex(LexicalIndex(corpora[::-1]), SemanticIndex(corpora[::-1], vectors=vectors))
    query = SearchQuery(text="apple")
    result = forward.search(query, query_vector=(1, 0))
    assert result == reverse.search(query, query_vector=(1, 0))
    assert [hit.library.slug for hit in result.hits] == ["alpha", "zeta"]
    assert [hit.rank for hit in result.hits] == [1, 2]


def test_hybrid_configuration_does_not_mutate_bm25_or_index_settings(hybrid):
    query = SearchQuery(text="apple")
    baseline = hybrid.lexical.search(query)
    result = hybrid.search(query, scoring=BM25Config(k1=0, b=0), rrf=RRFConfig(k=0),
                           query_vector=(1, 0))
    assert result.bm25_scoring == BM25Config(k1=0, b=0)
    assert result.scoring == RRFConfig(k=0)
    assert hybrid.lexical.search(query) == baseline
    assert result.analysis == hybrid.lexical.analysis
    assert result.semantic_analysis == hybrid.semantic.analysis
    with pytest.raises(FrozenInstanceError):
        hybrid.semantic = hybrid.semantic


def test_hybrid_rejects_mismatched_snapshot_selections(corpus_factory):
    first = corpus_factory(("apple",))
    second = corpus_factory(("pear",))
    with pytest.raises(ValueError, match="same snapshot selection"):
        HybridIndex(LexicalIndex((first,)), SemanticIndex(
            (second,), vectors={second.passages[0].id: (1, 0)},
        ))


def test_hybrid_records_validate_evidence_without_equating_it_to_library_score(hybrid):
    hit = hybrid.search(SearchQuery(text="apple"), query_vector=(1, 0)).hits[0]
    for update in ({"evidence": ()}, {"snapshot_id": "f" * 64},
                   {"bm25_rank": None, "semantic_rank": None},
                   {"evidence": (hit.evidence[0], hit.evidence[0])}, {"score": 0}):
        with pytest.raises(ValidationError):
            HybridLibraryHit.model_validate(hit.model_dump() | update)
    evidence = hit.evidence[0].model_dump()
    for update in ({"bm25_score": None}, {"semantic_rank": None},
                   {"bm25_score": None, "bm25_rank": None,
                    "semantic_score": None, "semantic_rank": None}):
        with pytest.raises(ValidationError):
            HybridPassageEvidence.model_validate(evidence | update)
    with pytest.raises(ValidationError):
        hit.score = 1
