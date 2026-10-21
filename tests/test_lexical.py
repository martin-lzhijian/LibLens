import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from liblens.artifacts import (
    IntegrityError,
    file_digests,
    load_bundle,
    record_files,
    validate_corpus,
)
from liblens.lexical import LexicalIndex, tokenize
from liblens.models import Block, Corpus, Document, Passage, identify, semantic_block
from liblens.search import AnalysisConfig, BM25Config, IndexCounts, SearchQuery

GOLDEN = Path("tests/fixtures/airflow-golden/4083b76c5daca9485674011ea58b63e87efcb383a436b84b129c34f81cf2f0f4")


@pytest.fixture
def corpus_factory():
    original = load_bundle(GOLDEN)

    def make(texts, *, slug="airflow", category="Workflow orchestration", headings=(),
             anchors=None, blocks=None, final_url=None):
        capture = original.manifest.capture
        library = capture.spec.library.model_copy(update={"slug": slug, "category": category})
        spec = capture.spec.model_copy(update={"library": library})
        if final_url:
            page = spec.pages[0].model_copy(update={"allowed_redirect_urls": (final_url,)})
            spec = spec.model_copy(update={"pages": (page,)})
            record = capture.captures[0].model_copy(update={"final_url": final_url})
            record = record.model_copy(update={
                "id": identify("capture-v1", record.model_dump(mode="json", exclude={"id"})),
            })
            capture = capture.model_copy(update={"captures": (record,)})
        capture = capture.model_copy(update={"spec": spec})
        source = original.documents[0].blocks[0].source_sha256
        if blocks is None:
            blocks = tuple(Block(
                kind="paragraph", ordinal=i, text=text, heading_path=headings,
                source_sha256=source,
            ) for i, text in enumerate(texts))
        document = Document(
            id=identify("test-document", [slug, texts, blocks]), library_slug=slug,
            page_key=capture.captures[0].page_key, capture_id=capture.captures[0].id,
            source_url=capture.captures[0].requested_url,
            final_url=capture.captures[0].final_url, title="Fixture page", blocks=blocks,
            content_hash=identify("test-content", [semantic_block(block) for block in blocks]),
        )
        passages = tuple(Passage(
            id=identify("test-passage", [document.id, i]), document_id=document.id,
            ordinal=i, heading_path=headings, source_anchor=anchors[i] if anchors else None,
            block_start=i, block_end=i + 1, text=text, display_content=f"Display {text}",
            content_hash=identify("test-passage-content", text),
        ) for i, text in enumerate(texts))
        manifest = original.manifest.model_copy(update={
            "capture": capture, "scope": "airflow-only" if slug == "airflow" else "single-library",
        })
        corpus = Corpus(manifest=manifest, documents=(document,), passages=passages)
        corpus = corpus.model_copy(update={
            "manifest": manifest.model_copy(update={"files": file_digests(record_files(corpus))}),
        })
        corpus = Corpus.model_validate_json(corpus.model_dump_json())
        validate_corpus(corpus)
        return corpus

    return make


@pytest.mark.parametrize("text,expected", [
    ("PyMuPDF.open find_tables", ("pymupdf.open", "pymupdf", "open", "find_tables", "find", "tables")),
    ("foo.foo foo_foo foo", ("foo.foo", "foo", "foo_foo", "foo", "foo")),
    ("a_b.c a..b x__y", ("a_b.c", "b", "c", "b", "x", "y")),
    ("The TABLES, table; tables!", ("tables", "table", "tables")),
    ("café 中文 Δ Straße", ("caf", "strasse")),
    ("foo2 123 path/to-file", ("foo2", "123", "path", "file")),
    ("", ()), ("a an and are as at be by for from in is it of on or that the this to was with", ()),
])
def test_frozen_tokenizer(text, expected):
    assert tokenize(text) == expected


def test_hand_calculated_scores_and_repeated_query_terms(corpus_factory):
    corpus = corpus_factory(("apple apple pear", "apple", "banana"))
    index = LexicalIndex((corpus,), analysis=AnalysisConfig(include_headings=False))
    result = index.search(SearchQuery(text="apple apple pear"), scoring=BM25Config(k1=1.2, b=0.75))
    apple_idf = math.log(1 + 1.5 / 2.5)
    pear_idf = math.log(1 + 2.5 / 1.5)
    expected = {
        corpus.passages[0].id: 2 * apple_idf * (2 * 2.2 / (2 + 1.2 * 1.6)) + pear_idf * (2.2 / (1 + 1.2 * 1.6)),
        corpus.passages[1].id: 2 * apple_idf * (2.2 / (1 + 1.2 * 0.7)),
    }
    evidence = result.hits[0].evidence
    assert len(evidence) == 2
    for item in evidence:
        assert item.score == pytest.approx(expected[item.passage_id], rel=1e-14)
    once = index.search(SearchQuery(text="apple")).hits[0].score
    twice = index.search(SearchQuery(text="apple apple")).hits[0].score
    assert twice == pytest.approx(2 * once)
    assert index.search(SearchQuery(text="pear apple apple")) == result.model_copy(update={"query": SearchQuery(text="pear apple apple")})


def test_heading_tokens_are_included_once_and_cannot_change_at_query_time(corpus_factory):
    corpus = corpus_factory(("body",), headings=("find_tables",))
    index = LexicalIndex((corpus,))
    without = LexicalIndex((corpus,), analysis=AnalysisConfig(include_headings=False))
    assert index.counts.tokens == 4
    assert without.counts.tokens == 1
    assert index.search(SearchQuery(text="tables")).hits
    assert without.search(SearchQuery(text="tables")).hits == ()
    with pytest.raises(TypeError):
        index.search(SearchQuery(text="tables"), analysis=AnalysisConfig())
    with pytest.raises(FrozenInstanceError):
        index.analysis = AnalysisConfig(include_headings=False)
    assert index.analysis.include_headings


def test_aggregation_precedes_library_cutoff_and_retains_best_evidence(corpus_factory):
    first = corpus_factory(("apple apple", "apple apple", "apple apple", "banana"))
    second = corpus_factory(("apple pear",), slug="zeta")
    result = LexicalIndex((first, second)).search(SearchQuery(text="apple", top_k=2, evidence_k=2))
    assert [hit.library.slug for hit in result.hits] == ["airflow", "zeta"]
    assert [hit.rank for hit in result.hits] == [1, 2]
    assert len(result.hits[0].evidence) == 2
    expected_ids = sorted(passage.id for passage in first.passages[:3])[:2]
    assert [item.passage_id for item in result.hits[0].evidence] == expected_ids
    assert result.hits[0].score == result.hits[0].evidence[0].score
    single = LexicalIndex((first, second)).search(SearchQuery(text="apple", top_k=1, evidence_k=1))
    assert single.ranking() == result.ranking()[:1]
    assert len(single.hits[0].evidence) == 1


def test_raw_near_scores_are_not_rounded_before_sorting(corpus_factory):
    long = corpus_factory(("apple extra",), slug="alpha")
    short = corpus_factory(("apple",), slug="zeta")
    result = LexicalIndex((long, short)).search(SearchQuery(text="apple"), scoring=BM25Config(b=1e-12))
    assert [hit.library.slug for hit in result.hits] == ["zeta", "alpha"]
    assert 0 < result.hits[0].score - result.hits[1].score < 1e-12
    tied = LexicalIndex((short, long)).search(SearchQuery(text="apple"), scoring=BM25Config(b=0))
    assert [hit.library.slug for hit in tied.hits] == ["alpha", "zeta"]
    assert tied.hits[0].score == tied.hits[1].score


def test_raw_passage_scores_precede_passage_id_ties(corpus_factory):
    corpus = corpus_factory(("apple extra", "apple"))
    first, second = corpus.passages
    passages = (first.model_copy(update={"id": "0" * 64}), second.model_copy(update={"id": "f" * 64}))
    corpus = corpus.model_copy(update={"passages": passages})
    corpus = corpus.model_copy(update={
        "manifest": corpus.manifest.model_copy(update={"files": file_digests(record_files(corpus))}),
    })
    index = LexicalIndex((corpus,))
    near = index.search(SearchQuery(text="apple"), scoring=BM25Config(b=1e-12))
    assert [item.passage_id for item in near.hits[0].evidence] == ["f" * 64, "0" * 64]
    tied = index.search(SearchQuery(text="apple"), scoring=BM25Config(b=0))
    assert [item.passage_id for item in tied.hits[0].evidence] == ["0" * 64, "f" * 64]


def test_scoring_sweeps_leave_index_settings_and_results_unchanged(corpus_factory):
    index = LexicalIndex((corpus_factory(("apple apple pear", "apple")),))
    query = SearchQuery(text="apple")
    before = index.search(query)
    different = index.search(query, scoring=BM25Config(k1=2, b=0))
    assert different.scoring == BM25Config(k1=2, b=0)
    assert different.hits[0].score != before.hits[0].score
    assert index.search(query) == before
    assert different.analysis == before.analysis == index.analysis
    assert different.snapshot_ids == before.snapshot_ids == index.snapshot_ids
    assert different.index_counts == before.index_counts == index.counts


def test_selection_order_and_term_order_are_deterministic(corpus_factory):
    first = corpus_factory(("apple pear",), slug="alpha")
    second = corpus_factory(("apple pear",), slug="zeta")
    forward = LexicalIndex((first, second))
    reverse = LexicalIndex((second, first))
    query = SearchQuery(text="pear apple apple")
    assert forward.search(query) == reverse.search(query)
    assert forward.snapshot_ids == (first.snapshot_id, second.snapshot_id)
    assert forward.search(query).ranking() == forward.search(SearchQuery(text="apple pear apple")).ranking()


def test_filter_changes_candidates_not_statistics(corpus_factory):
    first = corpus_factory(("apple", "apple pear"), slug="alpha", category="Vector database")
    second = corpus_factory(("apple banana",), slug="zeta")
    index = LexicalIndex((first, second))
    full = index.search(SearchQuery(text="apple"))
    filtered = index.search(SearchQuery(text="apple", category="Databases and storage"))
    assert filtered.ranking() == tuple(item for item in full.ranking() if item[0] == "alpha")
    assert filtered.index_counts == IndexCounts(libraries=2, documents=2, passages=3, tokens=5)
    assert filtered.eligible_counts == IndexCounts(libraries=1, documents=1, passages=2, tokens=3)
    assert filtered.snapshot_ids == full.snapshot_ids
    none = index.search(SearchQuery(text="apple", category="HTTP and networking"))
    assert none.hits == ()
    assert none.eligible_counts == IndexCounts(libraries=0, documents=0, passages=0, tokens=0)


@pytest.mark.parametrize("query", ["", "and the", "中文", "nonmatching"])
def test_empty_tokenless_and_no_match_queries(corpus_factory, query):
    index = LexicalIndex((corpus_factory(("apple",)),))
    result = index.search(SearchQuery(text=query))
    assert result.hits == ()
    assert result.ranking() == ()
    assert result.eligible_counts == result.index_counts == index.counts


def test_zero_token_passages_contribute_to_statistics(corpus_factory):
    corpus = corpus_factory(("apple", "the and", "中文"))
    index = LexicalIndex((corpus,))
    result = index.search(SearchQuery(text="apple"), scoring=BM25Config(k1=0))
    assert index.counts == IndexCounts(libraries=1, documents=1, passages=3, tokens=1)
    assert result.hits[0].score == pytest.approx(math.log(1 + 2.5 / 1.5))
    scored = index.search(SearchQuery(text="apple"), scoring=BM25Config(k1=1.2, b=1))
    assert scored.hits[0].score == pytest.approx(math.log(1 + 2.5 / 1.5) * 2.2 / 4.6)
    empty = LexicalIndex((corpus_factory(("and", "中文")),))
    assert empty.counts.passages == 2
    assert empty.counts.tokens == 0
    assert empty.search(SearchQuery(text="apple"), scoring=BM25Config(k1=0)).hits == ()


@pytest.mark.parametrize("k1", [0, 1e-300, 1, 1.2, 1e308])
@pytest.mark.parametrize("b", [0, 0.75, 1])
def test_extreme_finite_scoring_is_stable(corpus_factory, k1, b):
    corpus = corpus_factory(("apple apple", "apple", "and"))
    result = LexicalIndex((corpus,)).search(SearchQuery(text="apple"), scoring=BM25Config(k1=k1, b=b))
    scores = {item.text: item.score for item in result.hits[0].evidence}
    idf = math.log(1 + 1.5 / 2.5)
    assert all(math.isfinite(score) and score > 0 for score in scores.values())
    if k1 == 0:
        assert scores["apple apple"] == scores["apple"] == pytest.approx(idf)
    if k1 == 1e308:
        assert scores["apple apple"] == pytest.approx(idf * 2 / (1 + b))
        assert scores["apple"] == pytest.approx(idf)


def test_nested_code_evidence_preserves_sources_and_fragment_safe_urls(corpus_factory):
    source = load_bundle(GOLDEN).documents[0].blocks[0].source_sha256
    code = Block(kind="code", ordinal=0, text="client.open()\n", language="python",
                 variant="Async", anchor="example space/#", source_sha256=source)
    nested = Block(kind="admonition", ordinal=0, text="apple", children=(
        Block(kind="list", ordinal=0, text="", children=(code,), source_sha256=source),
    ), source_sha256=source)
    outside = Block(kind="code", ordinal=1, text="excluded()", source_sha256=source)
    corpus = corpus_factory(("apple", "banana"), blocks=(nested, outside),
                            anchors=("passage space", None), final_url="https://example.org/page?x=1#old")
    result = LexicalIndex((corpus,)).search(SearchQuery(text="apple"))
    evidence = result.hits[0].evidence[0]
    assert evidence.page_title == "Fixture page"
    assert evidence.document_id == corpus.documents[0].id
    assert evidence.passage_id == corpus.passages[0].id
    assert evidence.text == "apple"
    assert evidence.display_content == "Display apple"
    assert evidence.source_url == "https://example.org/page?x=1#passage%20space"
    assert len(evidence.code_snippets) == 1
    snippet = evidence.code_snippets[0]
    assert snippet.text == code.text
    assert snippet.language == "python"
    assert snippet.variant == "Async"
    assert snippet.source_sha256 == source
    assert snippet.source_url == "https://example.org/page?x=1#example%20space%2F%23"
    missing_anchor = LexicalIndex((corpus,)).search(SearchQuery(text="banana")).hits[0].evidence[0]
    assert missing_anchor.source_url == "https://example.org/page?x=1#old"
    assert missing_anchor.code_snippets[0].source_url == missing_anchor.source_url


def test_rejects_empty_duplicate_unknown_category_and_corrupt_corpora(corpus_factory):
    corpus = corpus_factory(("apple",))
    with pytest.raises(ValueError, match="at least one"):
        LexicalIndex(())
    with pytest.raises(ValueError, match="one snapshot per library"):
        LexicalIndex((corpus, corpus_factory(("pear",))))
    with pytest.raises(ValueError, match="Unknown search category"):
        LexicalIndex((corpus_factory(("apple",), category="unknown"),))
    corrupt = corpus.model_copy(update={"passages": (corpus.passages[0].model_copy(update={"text": "corrupt"}),)})
    with pytest.raises(IntegrityError, match="checksums"):
        LexicalIndex((corrupt,))


def test_golden_corpus_is_searchable_without_mutation():
    corpus = load_bundle(GOLDEN)
    original = record_files(corpus)
    index = LexicalIndex((corpus,))
    result = index.search(SearchQuery(text="execute"))
    assert result.hits[0].library.slug == "airflow"
    assert any("def execute()" in snippet.text for item in result.hits[0].evidence for snippet in item.code_snippets)
    assert result.snapshot_ids == (GOLDEN.name,)
    assert record_files(corpus) == original
    assert all(body == (GOLDEN / name).read_bytes() for name, body in original.items())
