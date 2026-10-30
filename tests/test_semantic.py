import math
from dataclasses import FrozenInstanceError

import pytest
from pydantic import ValidationError
from test_lexical import GOLDEN
from test_lexical import corpus_factory as corpus_factory

from liblens.artifacts import IntegrityError, load_bundle, record_files
from liblens.lexical import LexicalIndex
from liblens.models import Block
from liblens.search import (
    LibraryHit,
    PassageEvidence,
    SearchQuery,
    SearchResponse,
    SemanticAnalysisConfig,
    SemanticLibraryHit,
    SemanticSearchResponse,
)
from liblens.semantic import SemanticIndex


def passage_vectors(corpus, vectors):
    return dict(zip((passage.id for passage in corpus.passages), vectors, strict=True))


class FakeEncoder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [self.vectors[text] for text in texts]


def test_hand_calculated_cosines_include_zero_and_negative_scores(corpus_factory):
    corpus = corpus_factory(("parallel", "angled", "orthogonal", "opposite"))
    vectors = passage_vectors(corpus, ((5, 0), (3, 4), (0, 2), (-5, 0)))
    index = SemanticIndex((corpus,), vectors=vectors)
    response = index.search(SearchQuery(text="query", evidence_k=4), query_vector=(7, 0))
    assert [item.text for item in response.hits[0].evidence] == [
        "parallel", "angled", "orthogonal", "opposite",
    ]
    assert [item.score for item in response.hits[0].evidence] == pytest.approx([1, 0.6, 0, -1])
    assert response.hits[0].score == 1
    assert index.dimension == 2
    assert response.scoring == "cosine"
    assert response.mode == "semantic"


def test_libraries_with_nonpositive_best_scores_are_ranked(corpus_factory):
    zero = corpus_factory(("orthogonal",), slug="zero")
    negative = corpus_factory(("opposite",), slug="negative")
    angled = corpus_factory(("angle",), slug="angled")
    index = SemanticIndex((zero, negative, angled), vectors={
        **passage_vectors(zero, ((0, 1),)),
        **passage_vectors(negative, ((-1, 0),)),
        **passage_vectors(angled, ((-3, 4),)),
    })
    response = index.search(SearchQuery(text="query"), query_vector=(1, 0))
    assert [slug for slug, _ in response.ranking()] == ["zero", "angled", "negative"]
    assert [score for _, score in response.ranking()] == pytest.approx([0, -0.6, -1])
    assert [hit.rank for hit in response.hits] == [1, 2, 3]


def test_maximum_passage_score_precedes_library_and_evidence_cutoffs(corpus_factory):
    many = corpus_factory(("one", "two", "three"), slug="many")
    best = corpus_factory(("winner",), slug="best")
    index = SemanticIndex((many, best), vectors={
        **passage_vectors(many, ((4, 3),) * 3),
        **passage_vectors(best, ((1, 0),)),
    })
    full = index.search(SearchQuery(text="query", evidence_k=2), query_vector=(1, 0))
    assert [slug for slug, _ in full.ranking()] == ["best", "many"]
    assert full.hits[1].score == pytest.approx(0.8)
    assert len(full.hits[1].evidence) == 2
    assert full.hits[1].score == full.hits[1].evidence[0].score
    short = index.search(SearchQuery(text="query", top_k=1, evidence_k=1), query_vector=(1, 0))
    assert short.ranking() == full.ranking()[:1]
    assert len(short.hits[0].evidence) == 1


def test_ties_and_input_order_are_deterministic(corpus_factory):
    alpha = corpus_factory(("one", "two"), slug="alpha")
    zeta = corpus_factory(("other",), slug="zeta")
    vectors = {passage.id: (3, 4) for corpus in (alpha, zeta) for passage in corpus.passages}
    forward = SemanticIndex((alpha, zeta), vectors=vectors)
    reverse = SemanticIndex((zeta, alpha), vectors=dict(reversed(tuple(vectors.items()))))
    query = SearchQuery(text="query")
    result = forward.search(query, query_vector=(1, 0))
    assert result == reverse.search(query, query_vector=(1, 0))
    assert [slug for slug, _ in result.ranking()] == ["alpha", "zeta"]
    assert [item.passage_id for item in result.hits[0].evidence] == sorted(
        passage.id for passage in alpha.passages
    )
    assert forward.snapshot_ids == (alpha.snapshot_id, zeta.snapshot_id)


def test_near_unequal_scores_are_not_rounded_for_library_or_passage_order(corpus_factory):
    alpha = corpus_factory(("lower",), slug="alpha")
    zeta = corpus_factory(("higher", "lower"), slug="zeta")
    first, second = sorted(passage.id for passage in zeta.passages)
    vectors = {alpha.passages[0].id: (1, 1e-6), first: (1, 1e-6), second: (1, 0)}
    result = SemanticIndex((alpha, zeta), vectors=vectors).search(
        SearchQuery(text="query"), query_vector=(1, 0),
    )
    assert [slug for slug, _ in result.ranking()] == ["zeta", "alpha"]
    assert 0 < result.hits[0].score - result.hits[1].score < 1e-12
    assert [item.passage_id for item in result.hits[0].evidence] == [second, first]


def test_category_projection_and_filter_keep_full_selection_and_statistics(corpus_factory):
    alpha = corpus_factory(("apple", "apple pear"), slug="alpha", category="Vector database")
    zeta = corpus_factory(("apple banana",), slug="zeta")
    vectors = {passage.id: (1, 1) for corpus in (alpha, zeta) for passage in corpus.passages}
    index = SemanticIndex((zeta, alpha), vectors=vectors)
    full = index.search(SearchQuery(text="apple"), query_vector=(1, 0))
    filtered = index.search(
        SearchQuery(text="apple", category="Databases and storage"), query_vector=(1, 0),
    )
    assert filtered.ranking() == tuple(item for item in full.ranking() if item[0] == "alpha")
    assert filtered.snapshot_ids == full.snapshot_ids
    assert filtered.index_counts == index.counts
    assert filtered.index_counts.model_dump() == {
        "libraries": 2, "documents": 2, "passages": 3, "tokens": 5,
    }
    assert filtered.eligible_counts.model_dump() == {
        "libraries": 1, "documents": 1, "passages": 2, "tokens": 3,
    }
    assert filtered.hits[0].library.category == "Vector database"
    assert filtered.hits[0].category == "Databases and storage"
    empty = index.search(SearchQuery(text="apple", category="HTTP and networking"))
    assert empty.hits == ()
    assert empty.eligible_counts.model_dump() == dict.fromkeys(index.counts.model_dump(), 0)


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_blank_query_needs_no_encoder_or_query_vector(corpus_factory, query):
    corpus = corpus_factory(("body",))
    index = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((1, 0),)))
    result = index.search(SearchQuery(text=query))
    assert result.hits == ()
    assert result.eligible_counts == result.index_counts == index.counts


@pytest.mark.parametrize("query", ["and the", "中文", "?!?", "no lexical overlap"])
def test_semantic_queries_are_not_gated_by_lexical_tokens(corpus_factory, query):
    corpus = corpus_factory(("body",))
    encoder = FakeEncoder({"body": (1, 0), query: (1, 0)})
    index = SemanticIndex((corpus,), encoder=encoder)
    assert index.search(SearchQuery(text=query)).hits[0].score == 1
    assert encoder.calls[-1] == (query,)


@pytest.mark.parametrize("include_headings", [False, True])
def test_encoder_receives_deterministic_text_once_then_only_queries(corpus_factory, include_headings):
    corpus = corpus_factory(("body one", "body two"), headings=("Heading", "Section"))
    prefix = "Heading Section " if include_headings else ""
    encoder = FakeEncoder({prefix + "body one": (1, 0), prefix + "body two": (0, 1),
                           "query": (2, 0)})
    index = SemanticIndex((corpus,), encoder=encoder,
                          analysis=SemanticAnalysisConfig(include_headings=include_headings))
    assert encoder.calls == [tuple(prefix + p.text for p in sorted(corpus.passages, key=lambda p: p.id))]
    expected = index.search(SearchQuery(text="query"))
    assert index.search(SearchQuery(text="query")) == expected
    assert encoder.calls[1:] == [("query",), ("query",)]
    assert index.counts.tokens == (8 if include_headings else 4)


def test_precomputed_vectors_are_copied_and_can_share_a_query_encoder(corpus_factory):
    corpus = corpus_factory(("body",))
    raw = [3, 4]
    vectors = {corpus.passages[0].id: raw}
    encoder = FakeEncoder({"query": (1, 0)})
    index = SemanticIndex((corpus,), vectors=vectors, encoder=encoder)
    assert encoder.calls == []
    raw[:] = [-1, 0]
    vectors.clear()
    result = index.search(SearchQuery(text="query"))
    assert result.hits[0].score == pytest.approx(0.6)
    assert encoder.calls == [("query",)]
    assert index.search(SearchQuery(text="query"), query_vector=(0, 1)).hits[0].score == pytest.approx(0.8)
    assert encoder.calls == [("query",)]
    with pytest.raises(FrozenInstanceError):
        index.dimension = 10
    with pytest.raises(TypeError):
        index._library_counts["new"] = index.counts


@pytest.mark.parametrize("scale", [1e-308, 1, 1e308])
def test_large_and_small_finite_vectors_are_stable(corpus_factory, scale):
    corpus = corpus_factory(("body",))
    index = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((scale, scale),)))
    score = index.search(SearchQuery(text="query"), query_vector=(scale, 0)).hits[0].score
    assert math.isfinite(score)
    assert score == pytest.approx(1 / math.sqrt(2))


@pytest.mark.parametrize("vector", [(), (0, 0), (float("nan"), 1), (float("inf"), 1),
                                     (float("-inf"), 1), (True, 0), ("1", 0)])
def test_invalid_passage_and_query_vectors_are_rejected(corpus_factory, vector):
    corpus = corpus_factory(("body",))
    with pytest.raises(ValueError):
        SemanticIndex((corpus,), vectors=passage_vectors(corpus, (vector,)))
    index = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((1, 0),)))
    with pytest.raises(ValueError):
        index.search(SearchQuery(text="query"), query_vector=vector)


def test_vector_membership_dimensions_and_missing_query_encoder_are_checked(corpus_factory):
    corpus = corpus_factory(("one", "two"))
    vectors = passage_vectors(corpus, ((1, 0), (0, 1)))
    for bad in ({}, {**vectors, "unknown": (1, 0)}, {corpus.passages[0].id: (1, 0)}):
        with pytest.raises(ValueError, match="exactly match"):
            SemanticIndex((corpus,), vectors=bad)
    with pytest.raises(ValueError, match="dimensions"):
        SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((1,), (0, 1))))
    index = SemanticIndex((corpus,), vectors=vectors)
    with pytest.raises(ValueError, match="dimension"):
        index.search(SearchQuery(text="query"), query_vector=(1,))
    with pytest.raises(ValueError, match="query vector"):
        index.search(SearchQuery(text="query"))


def test_encoder_output_count_is_checked_for_passages_and_queries(corpus_factory):
    class WrongCount:
        def encode(self, texts):
            return []

    corpus = corpus_factory(("body",))
    with pytest.raises(ValueError, match="one vector per passage"):
        SemanticIndex((corpus,), encoder=WrongCount())
    index = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((1, 0),)), encoder=WrongCount())
    with pytest.raises(ValueError, match="one vector per query"):
        index.search(SearchQuery(text="query"))


def test_invalid_corpora_fail_before_encoder_calls(corpus_factory):
    encoder = FakeEncoder({})
    corpus = corpus_factory(("body",))
    with pytest.raises(ValueError, match="at least one"):
        SemanticIndex((), encoder=encoder)
    with pytest.raises(ValueError, match="one snapshot per library"):
        SemanticIndex((corpus, corpus), encoder=encoder)
    with pytest.raises(ValueError, match="Unknown search category"):
        SemanticIndex((corpus_factory(("body",), category="unknown"),), encoder=encoder)
    corrupt = corpus.model_copy(update={
        "passages": (corpus.passages[0].model_copy(update={"text": "changed"}),),
    })
    with pytest.raises(IntegrityError, match="checksums"):
        SemanticIndex((corrupt,), encoder=encoder)
    assert encoder.calls == []
    with pytest.raises(ValueError, match="encoder or precomputed"):
        SemanticIndex((corpus,))


def test_evidence_matches_bm25_provenance_and_keeps_corpus_unchanged(corpus_factory):
    source = load_bundle(GOLDEN).documents[0].blocks[0].source_sha256
    code = Block(kind="code", ordinal=0, text="client.open()\n", language="python",
                 variant="Async", anchor="example space/#", source_sha256=source)
    nested = Block(kind="admonition", ordinal=0, text="apple", children=(
        Block(kind="list", ordinal=0, text="", children=(code,), source_sha256=source),
    ), source_sha256=source)
    outside = Block(kind="code", ordinal=1, text="excluded()", source_sha256=source)
    corpus = corpus_factory(("apple", "banana"), blocks=(nested, outside),
                            anchors=("passage space", None), final_url="https://example.org/page?x=1#old")
    before = record_files(corpus)
    semantic = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((0, 1), (-1, 0))))
    result = semantic.search(SearchQuery(text="apple", evidence_k=1), query_vector=(1, 0))
    evidence = result.hits[0].evidence[0]
    lexical = LexicalIndex((corpus,)).search(SearchQuery(text="apple")).hits[0].evidence[0]
    assert evidence.model_dump(exclude={"score"}) == lexical.model_dump(exclude={"score"})
    assert evidence.score == 0
    assert evidence.source_url == "https://example.org/page?x=1#passage%20space"
    assert evidence.code_snippets[0].source_url.endswith("#example%20space%2F%23")
    assert evidence.code_snippets[0].text == code.text
    assert len(evidence.code_snippets) == 1
    assert record_files(corpus) == before
    assert SemanticSearchResponse.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        result.hits[0].score = 2
    with pytest.raises(ValidationError):
        result.analysis.include_headings = False


def test_semantic_records_keep_evidence_invariants_without_weakening_bm25(corpus_factory):
    corpus = corpus_factory(("body",))
    response = SemanticIndex((corpus,), vectors=passage_vectors(corpus, ((-1, 0),))).search(
        SearchQuery(text="query"), query_vector=(1, 0),
    )
    hit = response.hits[0]
    with pytest.raises(ValidationError):
        LibraryHit.model_validate(hit)
    with pytest.raises(ValidationError):
        PassageEvidence.model_validate(hit.evidence[0])
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(response)
    for update in ({"score": 0}, {"evidence": ()}, {"snapshot_id": "f" * 64}):
        with pytest.raises(ValidationError):
            SemanticLibraryHit.model_validate(hit.model_dump() | update)
    first = hit.evidence[0]
    larger = first.model_copy(update={"score": 0.0})
    with pytest.raises(ValidationError, match="ordered"):
        SemanticLibraryHit.model_validate(hit.model_dump() | {"evidence": (first, larger)})
    for score in (-1, 0):
        with pytest.raises(ValidationError):
            PassageEvidence.model_validate(first.model_dump() | {"score": score})
        with pytest.raises(ValidationError):
            LibraryHit.model_validate(hit.model_dump() | {"score": score})
