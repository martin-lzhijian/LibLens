from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, insert
from sqlalchemy.engine import Connection

from liblens.models import (
    ArtifactUse,
    CaptureFailure,
    CaptureManifest,
    CaptureRecord,
    Corpus,
    Document,
    LibrarySpec,
    Passage,
    SnapshotManifest,
    canonical,
    digest,
    identify,
    jsonl,
    utc_now,
)

metadata = sa.MetaData()

libraries = sa.Table(
    "libraries",
    metadata,
    sa.Column("library_slug", sa.Text, primary_key=True),
    sa.Column("package_name", sa.Text, nullable=False, unique=True),
    sa.CheckConstraint(
        "library_slug ~ '^[a-z0-9]+(-[a-z0-9]+)*$'", name="ck_libraries_library_slug"
    ),
    sa.CheckConstraint(
        "package_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]*$'", name="ck_libraries_package_name"
    ),
)
ingestion_runs = sa.Table(
    "ingestion_runs",
    metadata,
    sa.Column("run_id", sa.Text, primary_key=True),
    sa.Column("operation", sa.Text, nullable=False),
    sa.Column("started_at", sa.Text, nullable=False),
    sa.Column("finished_at", sa.Text),
    sa.Column("outcome", sa.Text, nullable=False),
    sa.Column("snapshot_id", sa.Text),
    sa.Column("diagnostics", JSONB, nullable=False),
    sa.CheckConstraint("operation IN ('capture', 'import')"),
    sa.CheckConstraint("outcome IN ('running', 'succeeded', 'failed')"),
    sa.CheckConstraint("operation != 'capture' OR outcome != 'running'"),
)
artifacts = sa.Table(
    "artifacts",
    metadata,
    sa.Column("sha256", sa.Text, primary_key=True),
    sa.Column("size", sa.BigInteger, nullable=False),
    sa.Column("relative_path", sa.Text, nullable=False, unique=True),
    sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$' AND size >= 0"),
    sa.CheckConstraint("relative_path = 'raw/sha256/' || left(sha256, 2) || '/' || sha256"),
)
fetches = sa.Table(
    "fetches",
    metadata,
    sa.Column("capture_id", sa.Text, primary_key=True),
    sa.Column("run_id", sa.Text, sa.ForeignKey("ingestion_runs.run_id"), nullable=False),
    sa.Column("library_slug", sa.Text, sa.ForeignKey("libraries.library_slug"), nullable=False),
    sa.Column("page_key", sa.Text, nullable=False),
    sa.Column("outcome", sa.Text, nullable=False),
    sa.Column("requested_url", sa.Text, nullable=False),
    sa.Column("final_url", sa.Text),
    sa.Column("retrieved_at", sa.Text, nullable=False),
    sa.Column("status", sa.Integer),
    sa.Column("headers", ARRAY(sa.Text, dimensions=2), nullable=False),
    sa.Column("browser_config", JSONB(none_as_null=True)),
    sa.Column("redirects", ARRAY(sa.Text), nullable=False),
    sa.Column("diagnostics", JSONB, nullable=False),
    sa.Column("attempt", sa.Integer),
    sa.Column("error", sa.Text),
    sa.Column("failure_position", sa.Integer),
    sa.UniqueConstraint("capture_id", "library_slug", "page_key", "outcome"),
    sa.UniqueConstraint("run_id", "failure_position"),
    sa.CheckConstraint("outcome IN ('succeeded', 'failed')"),
    sa.CheckConstraint(
        "(outcome = 'succeeded' AND status IS NOT NULL AND status >= 200 AND status < 300 AND final_url IS NOT NULL AND browser_config IS NOT NULL AND attempt IS NULL AND error IS NULL AND failure_position IS NULL) OR (outcome = 'failed' AND attempt IS NOT NULL AND attempt > 0 AND error IS NOT NULL AND failure_position IS NOT NULL AND failure_position >= 0 AND final_url IS NULL AND browser_config IS NULL)"
    ),
)
sa.Index("ix_fetches_run_id", fetches.c.run_id)
fetch_artifacts = sa.Table(
    "fetch_artifacts",
    metadata,
    sa.Column("capture_id", sa.Text, sa.ForeignKey("fetches.capture_id"), primary_key=True),
    sa.Column("position", sa.Integer, primary_key=True),
    sa.Column("sha256", sa.Text, sa.ForeignKey("artifacts.sha256"), nullable=False),
    sa.Column("role", sa.Text, nullable=False),
    sa.Column("label", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("media_type", sa.Text, nullable=False),
    sa.UniqueConstraint("capture_id", "role", "label"),
    sa.UniqueConstraint("capture_id", "ordinal"),
    sa.CheckConstraint("position >= 0 AND ordinal >= 0"),
    sa.CheckConstraint("role IN ('response', 'rendered', 'variant', 'robots')"),
    sa.CheckConstraint("role != 'rendered' OR label = 'primary'"),
)
sa.Index("ix_fetch_artifacts_sha256", fetch_artifacts.c.sha256)
for role in ("response", "rendered"):
    sa.Index(
        f"uq_fetch_{role}",
        fetch_artifacts.c.capture_id,
        unique=True,
        postgresql_where=fetch_artifacts.c.role == role,
    )

snapshots = sa.Table(
    "snapshots",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("manifest", JSONB, nullable=False),
    sa.Column("transform_config", JSONB, nullable=False),
    sa.Column(
        "source_run_id",
        sa.Text,
        sa.ForeignKey("ingestion_runs.run_id", deferrable=True, initially="DEFERRED"),
        nullable=False,
    ),
    sa.Column("state", sa.Text, nullable=False),
    sa.CheckConstraint("snapshot_id ~ '^[0-9a-f]{64}$'"),
    sa.CheckConstraint("state IN ('staging', 'published')"),
)
snapshot_libraries = sa.Table(
    "snapshot_libraries",
    metadata,
    sa.Column("snapshot_id", sa.Text, sa.ForeignKey("snapshots.snapshot_id"), primary_key=True),
    sa.Column("library_slug", sa.Text, sa.ForeignKey("libraries.library_slug"), primary_key=True),
    *[
        sa.Column(name, sa.Text, nullable=False)
        for name in (
            "package_name",
            "name",
            "description",
            "category",
            "version",
            "official_url",
            "license_name",
            "license_url",
            "license_evidence",
            "attribution",
        )
    ],
    sa.Column("capability_tags", ARRAY(sa.Text), nullable=False),
    sa.CheckConstraint(
        "library_slug ~ '^[a-z0-9]+(-[a-z0-9]+)*$'", name="ck_snapshot_libraries_library_slug"
    ),
    sa.CheckConstraint(
        "package_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]*$'", name="ck_snapshot_libraries_package_name"
    ),
)
sa.Index(
    "ix_snapshot_libraries_category",
    snapshot_libraries.c.category,
    snapshot_libraries.c.snapshot_id,
)
sa.Index("ix_snapshot_libraries_tags", snapshot_libraries.c.capability_tags, postgresql_using="gin")
snapshot_pages = sa.Table(
    "snapshot_pages",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("page_key", sa.Text, primary_key=True),
    sa.Column("library_slug", sa.Text, nullable=False),
    sa.Column("capture_id", sa.Text, nullable=False),
    sa.Column("outcome", sa.Text, nullable=False, server_default="succeeded"),
    sa.Column("position", sa.Integer, nullable=False),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "library_slug"],
        ["snapshot_libraries.snapshot_id", "snapshot_libraries.library_slug"],
    ),
    sa.ForeignKeyConstraint(
        ["capture_id", "library_slug", "page_key", "outcome"],
        ["fetches.capture_id", "fetches.library_slug", "fetches.page_key", "fetches.outcome"],
    ),
    sa.UniqueConstraint("snapshot_id", "page_key", "library_slug", "capture_id"),
    sa.UniqueConstraint("snapshot_id", "position"),
    sa.CheckConstraint("outcome = 'succeeded' AND position >= 0"),
)
snapshot_evidence = sa.Table(
    "snapshot_evidence",
    metadata,
    sa.Column("snapshot_id", sa.Text, sa.ForeignKey("snapshots.snapshot_id"), primary_key=True),
    sa.Column("position", sa.Integer, primary_key=True),
    sa.Column("sha256", sa.Text, sa.ForeignKey("artifacts.sha256"), nullable=False),
    sa.Column("role", sa.Text, nullable=False),
    sa.Column("label", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("media_type", sa.Text, nullable=False),
    sa.CheckConstraint("position >= 0 AND ordinal >= 0"),
    sa.CheckConstraint("role IN ('response', 'rendered', 'variant', 'robots')"),
)
sa.Index("ix_snapshot_evidence_sha256", snapshot_evidence.c.sha256)
documents = sa.Table(
    "documents",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("document_id", sa.Text, primary_key=True),
    sa.Column("library_slug", sa.Text, nullable=False),
    sa.Column("page_key", sa.Text, nullable=False),
    sa.Column("capture_id", sa.Text, nullable=False),
    sa.Column("source_url", sa.Text, nullable=False),
    sa.Column("final_url", sa.Text, nullable=False),
    sa.Column("title", sa.Text, nullable=False),
    sa.Column("blocks", JSONB, nullable=False),
    sa.Column("content_hash", sa.Text, nullable=False),
    sa.Column("block_count", sa.Integer, nullable=False),
    sa.UniqueConstraint("snapshot_id", "page_key"),
    sa.UniqueConstraint("snapshot_id", "library_slug", "source_url"),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "page_key", "library_slug", "capture_id"],
        [
            "snapshot_pages.snapshot_id",
            "snapshot_pages.page_key",
            "snapshot_pages.library_slug",
            "snapshot_pages.capture_id",
        ],
    ),
    sa.CheckConstraint("document_id ~ '^[0-9a-f]{64}$' AND content_hash ~ '^[0-9a-f]{64}$'"),
    sa.CheckConstraint(
        "jsonb_typeof(blocks) = 'array' AND jsonb_array_length(blocks) = block_count AND block_count > 0"
    ),
)
sa.Index("ix_documents_library", documents.c.snapshot_id, documents.c.library_slug)
sa.Index("ix_documents_capture_id", documents.c.capture_id)
passages = sa.Table(
    "passages",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("passage_id", sa.Text, primary_key=True),
    sa.Column("document_id", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("heading_path", ARRAY(sa.Text), nullable=False),
    sa.Column("source_anchor", sa.Text),
    sa.Column("block_start", sa.Integer, nullable=False),
    sa.Column("block_end", sa.Integer, nullable=False),
    sa.Column("text", sa.Text, nullable=False),
    sa.Column("display_content", sa.Text, nullable=False),
    sa.Column("content_hash", sa.Text, nullable=False),
    sa.Column("oversized", sa.Boolean, nullable=False),
    sa.UniqueConstraint("snapshot_id", "document_id", "ordinal"),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "document_id"], ["documents.snapshot_id", "documents.document_id"]
    ),
    sa.CheckConstraint("ordinal >= 0 AND block_start >= 0 AND block_end > block_start"),
    sa.CheckConstraint("length(text) > 0 AND length(display_content) > 0"),
    sa.CheckConstraint("passage_id ~ '^[0-9a-f]{64}$' AND content_hash ~ '^[0-9a-f]{64}$'"),
)


class StorageConflict(ValueError):
    pass


def _insert_compare(conn: Connection, table: sa.Table, values: dict[str, Any]) -> None:
    keys = [c.name for c in table.primary_key.columns]
    inserted = conn.execute(
        insert(table)
        .values(**values)
        .on_conflict_do_nothing(index_elements=keys)
        .returning(*table.primary_key.columns)
    ).first()
    if inserted is None:
        row = (
            conn.execute(sa.select(table).where(*[table.c[k] == values[k] for k in keys]))
            .mappings()
            .one()
        )
        if canonical(dict(row)) != canonical(values):
            raise StorageConflict(f"Conflicting immutable {table.name} record")


def _failure_values(
    failure: CaptureFailure, position: int, *, library_slug: str = "airflow"
) -> dict[str, Any]:
    return dict(
        capture_id=identify("capture-failure-v1", failure),
        run_id=failure.run_id,
        library_slug=library_slug,
        page_key=failure.page_key,
        outcome="failed",
        requested_url=failure.requested_url,
        final_url=None,
        retrieved_at=failure.attempted_at,
        status=failure.status,
        headers=[],
        browser_config=None,
        redirects=[],
        diagnostics=[],
        attempt=failure.attempt,
        error=failure.error,
        failure_position=position,
    )


def _source_rows(conn: Connection, capture: CaptureManifest) -> None:
    library = capture.spec.library
    _insert_compare(
        conn, libraries, {"library_slug": library.slug, "package_name": library.package_name}
    )
    _insert_compare(
        conn,
        ingestion_runs,
        dict(
            run_id=capture.run_id,
            operation="capture",
            started_at=capture.started_at,
            finished_at=capture.finished_at,
            outcome="succeeded",
            snapshot_id=None,
            diagnostics=[],
        ),
    )
    uses = [a for c in capture.captures for a in c.artifacts] + list(capture.evidence)
    for ref in sorted(
        {a.artifact.sha256: a.artifact for a in uses}.values(), key=lambda a: a.sha256
    ):
        _insert_compare(
            conn,
            artifacts,
            dict(
                sha256=ref.sha256,
                size=ref.size,
                relative_path=f"raw/sha256/{ref.sha256[:2]}/{ref.sha256}",
            ),
        )
    for c in sorted(capture.captures, key=lambda c: c.id):
        _insert_compare(
            conn,
            fetches,
            dict(
                capture_id=c.id,
                run_id=c.run_id,
                library_slug=capture.spec.library.slug,
                page_key=c.page_key,
                outcome="succeeded",
                requested_url=c.requested_url,
                final_url=c.final_url,
                retrieved_at=c.retrieved_at,
                status=c.status,
                headers=[list(h) for h in c.headers],
                browser_config=c.browser.model_dump(mode="json"),
                redirects=list(c.redirects),
                diagnostics=list(c.diagnostics),
                attempt=None,
                error=None,
                failure_position=None,
            ),
        )
        for position, use in enumerate(c.artifacts):
            _insert_compare(
                conn,
                fetch_artifacts,
                dict(
                    capture_id=c.id,
                    position=position,
                    sha256=use.artifact.sha256,
                    **use.model_dump(exclude={"artifact"}),
                ),
            )
    for position, failure in enumerate(capture.failures):
        _insert_compare(
            conn, fetches, _failure_values(failure, position, library_slug=library.slug)
        )


def _validate_corpus(corpus: Corpus) -> None:
    capture = corpus.manifest.capture
    if any(d.library_slug != capture.spec.library.slug for d in corpus.documents):
        raise ValueError("Document library differs from source library")
    docs = {d.page_key: d for d in corpus.documents}
    if len(docs) != len(corpus.documents) or set(docs) != {p.key for p in capture.spec.pages}:
        raise ValueError("Document inventory mismatch")
    if len({d.id for d in corpus.documents}) != len(docs):
        raise ValueError("Duplicate document identity")
    if len({p.id for p in corpus.passages}) != len(corpus.passages):
        raise ValueError("Duplicate passage identity")
    captures = {c.page_key: c for c in capture.captures}
    if any(f.run_id != capture.run_id or f.attempt < 1 for f in capture.failures):
        raise ValueError("Invalid source failure provenance")
    by_doc: dict[str, list[Passage]] = {d.id: [] for d in corpus.documents}
    for p in corpus.passages:
        if p.document_id not in by_doc:
            raise ValueError("Passage has no snapshot document")
        by_doc[p.document_id].append(p)
    for page in capture.spec.pages:
        doc, cap = docs[page.key], captures[page.key]
        if (doc.capture_id, doc.source_url, doc.final_url) != (
            cap.id,
            cap.requested_url,
            cap.final_url,
        ):
            raise ValueError("Document capture provenance mismatch")
        if [b.ordinal for b in doc.blocks] != list(range(len(doc.blocks))):
            raise ValueError("Non-dense block ordinals")
        sources = {a.artifact.sha256 for a in cap.artifacts if a.role in {"rendered", "variant"}}
        stack = list(doc.blocks)
        while stack:
            block = stack.pop()
            if block.source_sha256 not in sources:
                raise ValueError("Block source is not a selected rendered artifact")
            stack.extend(block.children)
        chunks = sorted(by_doc[doc.id], key=lambda p: p.ordinal)
        if not chunks or [p.ordinal for p in chunks] != list(range(len(chunks))):
            raise ValueError("Missing passages or non-dense passage ordinals")
        covered: Counter[int] = Counter()
        for p in chunks:
            if p.block_end > len(doc.blocks):
                raise ValueError("Passage exceeds document blocks")
            covered.update(
                i for i in range(p.block_start, p.block_end) if doc.blocks[i].kind != "heading"
            )
        if covered != Counter({b.ordinal: 1 for b in doc.blocks if b.kind != "heading"}):
            raise ValueError("Passages must cover every content block exactly once")
    records = {
        "libraries.jsonl": (capture.spec.library,),
        "documents.jsonl": corpus.documents,
        "passages.jsonl": corpus.passages,
    }
    if {f.name for f in corpus.manifest.files} != set(records) or len(corpus.manifest.files) != 3:
        raise ValueError("Invalid normalized file inventory")
    for f in corpus.manifest.files:
        body = jsonl(records[f.name])
        if (f.sha256, f.size, f.count) != (digest(body), len(body), len(records[f.name])):
            raise ValueError(f"Normalized digest mismatch for {f.name}")


def _check_installed(corpus: Corpus, data_dir: Path) -> None:
    from liblens.artifacts import load_bundle, read_artifact

    installed = load_bundle(data_dir / "bundles" / corpus.snapshot_id)
    if canonical(installed) != canonical(corpus):
        raise StorageConflict("Installed bundle differs from publication input")
    capture = corpus.manifest.capture
    for use in (*capture.evidence, *(a for c in capture.captures for a in c.artifacts)):
        read_artifact(data_dir, use.artifact)


def _artifact_use(conn: Connection, row: dict[str, Any]) -> ArtifactUse:
    size = conn.execute(
        sa.select(artifacts.c.size).where(artifacts.c.sha256 == row["sha256"])
    ).scalar_one()
    return ArtifactUse(
        artifact={"sha256": row["sha256"], "size": size},
        **{k: row[k] for k in ("role", "label", "ordinal", "media_type")},
    )


def _read(conn: Connection, snapshot_id: str) -> Corpus:
    snap = (
        conn.execute(
            sa.select(snapshots).where(
                snapshots.c.snapshot_id == snapshot_id, snapshots.c.state == "published"
            )
        )
        .mappings()
        .one_or_none()
    )
    if snap is None:
        raise LookupError(f"Published snapshot not found: {snapshot_id}")
    frozen = SnapshotManifest.model_validate(snap["manifest"])
    lib_row = dict(
        conn.execute(
            sa.select(snapshot_libraries).where(snapshot_libraries.c.snapshot_id == snapshot_id)
        )
        .mappings()
        .one()
    )
    lib_row.pop("snapshot_id")
    lib_row["slug"] = lib_row.pop("library_slug")
    library = LibrarySpec.model_validate(lib_row)
    run = (
        conn.execute(
            sa.select(ingestion_runs).where(ingestion_runs.c.run_id == snap["source_run_id"])
        )
        .mappings()
        .one()
    )
    capture_rows = conn.execute(
        sa.select(fetches)
        .join(snapshot_pages, snapshot_pages.c.capture_id == fetches.c.capture_id)
        .where(snapshot_pages.c.snapshot_id == snapshot_id)
        .order_by(snapshot_pages.c.position)
    ).mappings()
    capture_records = []
    for row in capture_rows:
        uses = conn.execute(
            sa.select(fetch_artifacts)
            .where(fetch_artifacts.c.capture_id == row["capture_id"])
            .order_by(fetch_artifacts.c.position)
        ).mappings()
        capture_records.append(
            CaptureRecord(
                id=row["capture_id"],
                run_id=row["run_id"],
                page_key=row["page_key"],
                requested_url=row["requested_url"],
                final_url=row["final_url"],
                retrieved_at=row["retrieved_at"],
                status=row["status"],
                headers=row["headers"],
                browser=row["browser_config"],
                redirects=row["redirects"],
                diagnostics=row["diagnostics"],
                artifacts=tuple(_artifact_use(conn, u) for u in uses),
            )
        )
    failures = tuple(
        CaptureFailure(
            run_id=r["run_id"],
            page_key=r["page_key"],
            requested_url=r["requested_url"],
            attempted_at=r["retrieved_at"],
            attempt=r["attempt"],
            error=r["error"],
            status=r["status"],
        )
        for r in conn.execute(
            sa.select(fetches)
            .where(fetches.c.run_id == run["run_id"], fetches.c.outcome == "failed")
            .order_by(fetches.c.failure_position)
        ).mappings()
    )
    evidence = tuple(
        _artifact_use(conn, r)
        for r in conn.execute(
            sa.select(snapshot_evidence)
            .where(snapshot_evidence.c.snapshot_id == snapshot_id)
            .order_by(snapshot_evidence.c.position)
        ).mappings()
    )
    capture = CaptureManifest(
        schema_version=frozen.capture.schema_version,
        spec=frozen.capture.spec.model_copy(update={"library": library}),
        run_id=run["run_id"],
        started_at=run["started_at"],
        finished_at=run["finished_at"],
        captures=tuple(capture_records),
        failures=failures,
        evidence=evidence,
    )
    manifest = frozen.model_copy(
        update={
            "capture": capture,
            "transform": type(frozen.transform).model_validate(snap["transform_config"]),
        }
    )
    docs = []
    for row in conn.execute(
        sa.select(documents)
        .where(documents.c.snapshot_id == snapshot_id)
        .order_by(documents.c.page_key, documents.c.document_id)
    ).mappings():
        value = dict(row)
        value.pop("snapshot_id")
        value.pop("block_count")
        value["id"] = value.pop("document_id")
        docs.append(Document.model_validate(value))
    chunks = []
    for row in conn.execute(
        sa.select(passages)
        .where(passages.c.snapshot_id == snapshot_id)
        .order_by(passages.c.document_id, passages.c.ordinal)
    ).mappings():
        value = dict(row)
        value.pop("snapshot_id")
        value["id"] = value.pop("passage_id")
        chunks.append(Passage.model_validate(value))
    corpus = Corpus(manifest=manifest, documents=tuple(docs), passages=tuple(chunks))
    _validate_corpus(corpus)
    if corpus.snapshot_id != snapshot_id or canonical(manifest) != canonical(frozen):
        raise StorageConflict("Stored relational provenance differs from frozen manifest")
    return corpus


def publish(
    corpus: Corpus,
    *,
    database_url: str,
    data_dir: Path,
    _fault_hook: Callable[[str, Connection], None] | None = None,
) -> dict[str, Any]:
    corpus = Corpus.model_validate(corpus.model_dump(mode="json"))
    _validate_corpus(corpus)
    _check_installed(corpus, data_dir)
    engine = sa.create_engine(database_url)
    run_id = str(uuid4())
    try:
        with engine.begin() as conn:
            conn.execute(
                ingestion_runs.insert().values(
                    run_id=run_id,
                    operation="import",
                    started_at=utc_now(),
                    finished_at=None,
                    outcome="running",
                    snapshot_id=corpus.snapshot_id,
                    diagnostics=[],
                )
            )
        try:
            with engine.begin() as conn:
                capture = corpus.manifest.capture
                # The source FK is deferred so the unique snapshot claim comes first.
                conn.execute(sa.text("SET CONSTRAINTS ALL DEFERRED"))
                claimed = conn.execute(
                    insert(snapshots)
                    .values(
                        snapshot_id=corpus.snapshot_id,
                        manifest=corpus.manifest.model_dump(mode="json"),
                        transform_config=corpus.manifest.transform.model_dump(mode="json"),
                        source_run_id=capture.run_id,
                        state="staging",
                    )
                    .on_conflict_do_nothing(index_elements=["snapshot_id"])
                    .returning(snapshots.c.snapshot_id)
                ).scalar_one_or_none()
                if claimed is None:
                    if canonical(_read(conn, corpus.snapshot_id)) != canonical(corpus):
                        raise StorageConflict("Existing snapshot differs from installed corpus")
                    outcome = "already_present"
                else:
                    _source_rows(conn, capture)
                    lib = capture.spec.library.model_dump(mode="json")
                    lib["library_slug"] = lib.pop("slug")
                    conn.execute(
                        snapshot_libraries.insert().values(snapshot_id=corpus.snapshot_id, **lib)
                    )
                    for position, c in enumerate(capture.captures):
                        conn.execute(
                            snapshot_pages.insert().values(
                                snapshot_id=corpus.snapshot_id,
                                page_key=c.page_key,
                                library_slug=capture.spec.library.slug,
                                capture_id=c.id,
                                outcome="succeeded",
                                position=position,
                            )
                        )
                    for position, use in enumerate(capture.evidence):
                        conn.execute(
                            snapshot_evidence.insert().values(
                                snapshot_id=corpus.snapshot_id,
                                position=position,
                                sha256=use.artifact.sha256,
                                **use.model_dump(exclude={"artifact"}),
                            )
                        )
                    for doc in corpus.documents:
                        values = doc.model_dump(mode="json")
                        values["document_id"] = values.pop("id")
                        conn.execute(
                            documents.insert().values(
                                snapshot_id=corpus.snapshot_id,
                                block_count=len(doc.blocks),
                                **values,
                            )
                        )
                    if _fault_hook:
                        _fault_hook("after_documents", conn)
                    for passage in corpus.passages:
                        values = passage.model_dump(mode="json")
                        values["passage_id"] = values.pop("id")
                        conn.execute(
                            passages.insert().values(snapshot_id=corpus.snapshot_id, **values)
                        )
                    _check_installed(corpus, data_dir)
                    conn.execute(
                        snapshots.update()
                        .where(snapshots.c.snapshot_id == corpus.snapshot_id)
                        .values(state="published")
                    )
                    if canonical(_read(conn, corpus.snapshot_id)) != canonical(corpus):
                        raise StorageConflict("Database readback differs from input")
                    if _fault_hook:
                        _fault_hook("before_commit", conn)
                    outcome = "published"
        except Exception as exc:
            with engine.begin() as conn:
                conn.execute(
                    ingestion_runs.update()
                    .where(ingestion_runs.c.run_id == run_id)
                    .values(
                        outcome="failed",
                        finished_at=utc_now(),
                        diagnostics=[{"error": str(exc), "type": type(exc).__name__}],
                    )
                )
            raise
        audit_error = None
        try:
            with engine.begin() as conn:
                conn.execute(
                    ingestion_runs.update()
                    .where(ingestion_runs.c.run_id == run_id)
                    .values(outcome="succeeded", finished_at=utc_now())
                )
        except sa.exc.SQLAlchemyError as exc:
            audit_error = (
                f"Publication committed, but import audit update failed: {type(exc).__name__}"
            )
        result = dict(
            snapshot_id=corpus.snapshot_id,
            outcome=outcome,
            documents=len(corpus.documents),
            passages=len(corpus.passages),
            run_id=run_id,
        )
        if audit_error:
            result["audit_error"] = audit_error
        return result
    finally:
        engine.dispose()


def read_published(snapshot_id: str, *, database_url: str) -> Corpus:
    engine = sa.create_engine(database_url)
    try:
        with engine.connect() as conn:
            return _read(conn, snapshot_id)
    finally:
        engine.dispose()


def record_capture_failure(
    run_id: str,
    started_at: str,
    failures: tuple[CaptureFailure, ...],
    *,
    database_url: str,
    library_slug: str = "airflow",
    package_name: str | None = None,
) -> None:
    if not failures or any(f.run_id != run_id or f.attempt < 1 for f in failures):
        raise ValueError("Failure audit requires matching run IDs and positive attempts")
    engine = sa.create_engine(database_url)
    try:
        with engine.begin() as conn:
            _insert_compare(
                conn,
                libraries,
                {
                    "library_slug": library_slug,
                    "package_name": package_name
                    or ("apache-airflow" if library_slug == "airflow" else library_slug),
                },
            )
            _insert_compare(
                conn,
                ingestion_runs,
                dict(
                    run_id=run_id,
                    operation="capture",
                    started_at=started_at,
                    finished_at=max(f.attempted_at for f in failures),
                    outcome="failed",
                    snapshot_id=None,
                    diagnostics=[],
                ),
            )
            for position, failure in enumerate(failures):
                _insert_compare(
                    conn, fetches, _failure_values(failure, position, library_slug=library_slug)
                )
    finally:
        engine.dispose()


def db_counts(snapshot_id: str, *, database_url: str) -> dict[str, int]:
    engine = sa.create_engine(database_url)
    try:
        with engine.connect() as conn:
            source_run = conn.execute(
                sa.select(snapshots.c.source_run_id).where(
                    snapshots.c.snapshot_id == snapshot_id, snapshots.c.state == "published"
                )
            ).scalar_one_or_none()
            if source_run is None:
                raise LookupError(f"Published snapshot not found: {snapshot_id}")
            counts = {
                table.name: conn.execute(
                    sa.select(sa.func.count())
                    .select_from(table)
                    .where(table.c.snapshot_id == snapshot_id)
                ).scalar_one()
                for table in (
                    snapshot_libraries,
                    snapshot_pages,
                    documents,
                    passages,
                    snapshot_evidence,
                )
            }
            counts["fetches"] = counts["snapshot_pages"]
            counts["failed"] = conn.execute(
                sa.select(sa.func.count())
                .select_from(fetches)
                .where(fetches.c.run_id == source_run, fetches.c.outcome == "failed")
            ).scalar_one()
            return counts
    finally:
        engine.dispose()
