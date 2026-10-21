"""Pure BM25 retrieval over frozen corpora, with no loading or persistence.

lexical-v1 casefolds before matching ASCII alphanumerics. Non-ASCII characters
that remain after casefolding separate tokens. Compounds emit their complete
form, then distinct components in occurrence order. There is no stemming.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import quote, urlsplit, urlunsplit

from liblens.artifacts import validate_corpus
from liblens.models import Block, Corpus, Document, LibrarySpec, Passage
from liblens.search import (
    BM25_LUCENE,
    AnalysisConfig,
    BM25Config,
    CanonicalCategory,
    CodeSnippet,
    IndexCounts,
    LibraryHit,
    PassageEvidence,
    SearchQuery,
    SearchResponse,
    canonical_category,
)

_DEFAULT_ANALYSIS = AnalysisConfig()

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with",
})
_TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")
_COMPONENT = re.compile(r"[._]")


def tokenize(text: str) -> tuple[str, ...]:
    """Return lexical-v1 tokens, preserving frequencies across occurrences."""
    tokens = []
    for match in _TOKEN.finditer(text.casefold()):
        compound = match.group()
        for token in dict.fromkeys((compound, *_COMPONENT.split(compound))):
            if token not in STOPWORDS:
                tokens.append(token)
    return tuple(tokens)


def _source_url(url: str, anchor: str | None) -> str:
    if not anchor:
        return url
    return urlunsplit(urlsplit(url)._replace(fragment=quote(anchor, safe="")))


def _code_snippets(
    blocks: tuple[Block, ...], url: str, anchor: str | None,
) -> tuple[CodeSnippet, ...]:
    snippets = []
    for block in blocks:
        source_anchor = block.anchor or anchor
        if block.kind == "code":
            snippets.append(CodeSnippet(
                text=block.text,
                language=block.language,
                variant=block.variant,
                source_sha256=block.source_sha256,
                source_url=_source_url(url, source_anchor),
            ))
        snippets.extend(_code_snippets(block.children, url, source_anchor))
    return tuple(snippets)


@dataclass(frozen=True)
class _Entry:
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: str
    document: Document
    passage: Passage
    length: int

    def evidence(self, score: float) -> PassageEvidence:
        passage = self.passage
        document = self.document
        return PassageEvidence(
            snapshot_id=self.snapshot_id,
            document_id=document.id,
            passage_id=passage.id,
            page_title=document.title,
            heading_path=passage.heading_path,
            text=passage.text,
            display_content=passage.display_content,
            source_url=_source_url(document.final_url, passage.source_anchor),
            score=score,
            code_snippets=_code_snippets(
                document.blocks[passage.block_start:passage.block_end],
                document.final_url,
                passage.source_anchor,
            ),
        )


@dataclass(frozen=True, init=False)
class LexicalIndex:
    """An immutable index. Analysis changes require constructing another index."""

    _analysis: AnalysisConfig
    _snapshot_ids: tuple[str, ...]
    _counts: IndexCounts
    _library_counts: Mapping[str, IndexCounts]
    _categories: Mapping[str, CanonicalCategory]
    _entries: tuple[_Entry, ...]
    _postings: Mapping[str, tuple[tuple[int, int], ...]]
    _average_length: float

    def __init__(self, corpora: tuple[Corpus, ...], *, analysis: AnalysisConfig = _DEFAULT_ANALYSIS):
        if not corpora:
            raise ValueError("Select at least one corpus")
        libraries = [corpus.manifest.capture.spec.library.slug for corpus in corpora]
        if len(libraries) != len(set(libraries)):
            raise ValueError("Select only one snapshot per library")
        entries = []
        postings = defaultdict(list)
        library_counts = {}
        categories = {}
        snapshot_ids = []
        for corpus in sorted(corpora, key=lambda item: item.manifest.capture.spec.library.slug):
            validate_corpus(corpus)
            library = corpus.manifest.capture.spec.library
            category = canonical_category(library.category)
            categories[library.slug] = category
            snapshot_id = corpus.snapshot_id
            snapshot_ids.append(snapshot_id)
            documents = {document.id: document for document in corpus.documents}
            token_count = 0
            for passage in sorted(corpus.passages, key=lambda item: item.id):
                text = " ".join((*passage.heading_path, passage.text)) if analysis.include_headings else passage.text
                tokens = tokenize(text)
                position = len(entries)
                entries.append(_Entry(
                    library, category, snapshot_id,
                    documents[passage.document_id], passage, len(tokens),
                ))
                token_count += len(tokens)
                for term, frequency in Counter(tokens).items():
                    postings[term].append((position, frequency))
            library_counts[library.slug] = IndexCounts(
                libraries=1, documents=len(corpus.documents),
                passages=len(corpus.passages), tokens=token_count,
            )
        counts = self._sum_counts(tuple(library_counts.values()))
        object.__setattr__(self, "_analysis", analysis)
        object.__setattr__(self, "_snapshot_ids", tuple(snapshot_ids))
        object.__setattr__(self, "_counts", counts)
        object.__setattr__(self, "_library_counts", MappingProxyType(library_counts))
        object.__setattr__(self, "_categories", MappingProxyType(categories))
        object.__setattr__(self, "_entries", tuple(entries))
        object.__setattr__(self, "_postings", MappingProxyType({term: tuple(items) for term, items in postings.items()}))
        object.__setattr__(self, "_average_length", counts.tokens / counts.passages if counts.passages else 0.0)

    @property
    def analysis(self) -> AnalysisConfig:
        return self._analysis

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        """Snapshot IDs ordered by library slug, independently of input order."""
        return self._snapshot_ids

    @property
    def counts(self) -> IndexCounts:
        return self._counts

    @staticmethod
    def _sum_counts(counts: tuple[IndexCounts, ...]) -> IndexCounts:
        return IndexCounts(
            libraries=sum(item.libraries for item in counts),
            documents=sum(item.documents for item in counts),
            passages=sum(item.passages for item in counts),
            tokens=sum(item.tokens for item in counts),
        )

    def search(self, query: SearchQuery, *, scoring: BM25Config = BM25_LUCENE) -> SearchResponse:
        eligible = frozenset(
            slug for slug, category in self._categories.items()
            if query.category is None or category == query.category
        )
        eligible_counts = self._sum_counts(tuple(self._library_counts[slug] for slug in sorted(eligible)))
        terms = Counter(tokenize(query.text))
        contributions = defaultdict(list)
        if self._average_length and eligible:
            for term in sorted(terms):
                postings = self._postings.get(term, ())
                frequency = len(postings)
                idf = math.log1p((self.counts.passages - frequency + 0.5) / (frequency + 0.5))
                for position, tf in postings:
                    entry = self._entries[position]
                    if entry.library.slug not in eligible:
                        continue
                    norm = 1 - scoring.b + scoring.b * entry.length / self._average_length
                    # Divide by k1 before multiplying to avoid overflow for finite large k1.
                    if scoring.k1 >= 1:
                        weight = tf * ((1 + 1 / scoring.k1) / (tf / scoring.k1 + norm))
                    else:
                        weight = tf * (scoring.k1 + 1) / (tf + scoring.k1 * norm)
                    contributions[position].append(terms[term] * idf * weight)
        grouped = defaultdict(list)
        for position, values in contributions.items():
            score = math.fsum(values)
            if score > 0:
                grouped[self._entries[position].library.slug].append((position, score))
        for matches in grouped.values():
            matches.sort(key=lambda item: (-item[1], self._entries[item[0]].passage.id))
        ranked = sorted(grouped, key=lambda slug: (-grouped[slug][0][1], slug))[:query.top_k]
        hits = []
        for rank, slug in enumerate(ranked, start=1):
            matches = grouped[slug][:query.evidence_k]
            best = self._entries[matches[0][0]]
            hits.append(LibraryHit(
                library=best.library,
                category=best.category,
                snapshot_id=best.snapshot_id,
                rank=rank,
                score=matches[0][1],
                evidence=tuple(self._entries[position].evidence(score) for position, score in matches),
            ))
        return SearchResponse(
            query=query, analysis=self.analysis, scoring=scoring,
            snapshot_ids=self.snapshot_ids, index_counts=self.counts,
            eligible_counts=eligible_counts, hits=tuple(hits),
        )
