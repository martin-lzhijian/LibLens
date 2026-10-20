from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import DBAPIError

from liblens import storage
from liblens.artifacts import put_artifact, write_bundle
from liblens.models import (
    ArtifactUse,
    Block,
    BrowserEvidence,
    CaptureConfig,
    CaptureFailure,
    CaptureManifest,
    CaptureRecord,
    Corpus,
    Document,
    ExtractionProfile,
    FileDigest,
    LibrarySpec,
    PageSpec,
    Passage,
    SnapshotManifest,
    SourceSpec,
    TransformConfig,
    canonical,
    digest,
    identify,
    jsonl,
    semantic_block,
)


def insert_staged(conn, corpus, *, include_source=True):
    if include_source:
        storage._source_rows(conn, corpus.manifest.capture)
    sid = corpus.snapshot_id
    conn.execute(
        storage.snapshots.insert().values(
            snapshot_id=sid,
            manifest=corpus.manifest.model_dump(mode="json"),
            transform_config=corpus.manifest.transform.model_dump(mode="json"),
            source_run_id=corpus.manifest.capture.run_id,
            state="staging",
        )
    )
    lib = corpus.manifest.capture.spec.library.model_dump(mode="json")
    lib["library_slug"] = lib.pop("slug")
    conn.execute(storage.snapshot_libraries.insert().values(snapshot_id=sid, **lib))
    for position, cap in enumerate(corpus.manifest.capture.captures):
        conn.execute(
            storage.snapshot_pages.insert().values(
                snapshot_id=sid,
                page_key=cap.page_key,
                library_slug=corpus.manifest.capture.spec.library.slug,
                capture_id=cap.id,
                position=position,
            )
        )
    for position, use in enumerate(corpus.manifest.capture.evidence):
        conn.execute(
            storage.snapshot_evidence.insert().values(
                snapshot_id=sid,
                position=position,
                sha256=use.artifact.sha256,
                **use.model_dump(exclude={"artifact"}),
            )
        )
    for doc in corpus.documents:
        values = doc.model_dump(mode="json")
        values["document_id"] = values.pop("id")
        conn.execute(
            storage.documents.insert().values(
                snapshot_id=sid, block_count=len(doc.blocks), **values
            )
        )
    for passage in corpus.passages:
        values = passage.model_dump(mode="json")
        values["passage_id"] = values.pop("id")
        conn.execute(storage.passages.insert().values(snapshot_id=sid, **values))


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("ordinal", "passage ordinal"),
        ("range", "passage ordinal or range"),
        ("coverage", "content block coverage"),
        ("source", "block source"),
        ("provenance", "document URL"),
        ("evidence", "evidence differs"),
        ("manifest_page", "expected page missing"),
    ],
)
def test_direct_sql_publication_checks(database_url, tmp_path, mutation, message):
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(database_url)
    with pytest.raises(DBAPIError, match=message):
        with engine.begin() as conn:
            if mutation == "manifest_page":
                cap = corpus.manifest.capture
                pages = (cap.spec.pages[0].model_copy(update={"key": "wrong"}), cap.spec.pages[1])
                spec = cap.spec.model_copy(update={"pages": pages})
                corpus = corpus.model_copy(
                    update={
                        "manifest": corpus.manifest.model_copy(
                            update={"capture": cap.model_copy(update={"spec": spec})}
                        )
                    }
                )
            insert_staged(conn, corpus)
            if mutation == "ordinal":
                conn.execute(storage.passages.update().values(ordinal=2))
            elif mutation == "range":
                conn.execute(storage.passages.update().values(block_end=100))
            elif mutation == "coverage":
                row = dict(conn.execute(sa.select(storage.passages)).mappings().first())
                row.update(passage_id="f" * 64, ordinal=1)
                conn.execute(storage.passages.insert().values(**row))
            elif mutation == "source":
                blocks = [b.model_dump(mode="json") for b in corpus.documents[0].blocks]
                blocks[0]["source_sha256"] = "f" * 64
                conn.execute(
                    storage.documents.update()
                    .where(storage.documents.c.document_id == corpus.documents[0].id)
                    .values(blocks=blocks)
                )
            elif mutation == "provenance":
                conn.execute(storage.documents.update().values(final_url="https://unrelated.test/"))
            elif mutation == "evidence":
                conn.execute(storage.snapshot_evidence.update().values(label="unrelated"))
            conn.execute(storage.snapshots.update().values(state="published"))
    engine.dispose()


def test_uncommitted_publication_is_invisible(database_url, tmp_path):
    corpus = make_corpus(tmp_path)

    def inspect(stage, conn):
        if stage == "before_commit":
            with pytest.raises(LookupError):
                storage.read_published(corpus.snapshot_id, database_url=database_url)

    storage.publish(corpus, database_url=database_url, data_dir=tmp_path, _fault_hook=inspect)
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_two_databases_have_exact_readback(database_url, tmp_path, monkeypatch):
    corpus = make_corpus(tmp_path)
    storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    second_url = database_url_fixture(monkeypatch)
    storage.publish(corpus, database_url=second_url, data_dir=tmp_path)
    assert canonical(
        storage.read_published(corpus.snapshot_id, database_url=database_url)
    ) == canonical(storage.read_published(corpus.snapshot_id, database_url=second_url))


def test_child_write_racing_publication_is_rejected(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(database_url)
    publish_started, commit_allowed, writer_started = Event(), Event(), Event()
    with engine.begin() as conn:
        storage._source_rows(conn, corpus.manifest.capture)

    def publish():
        with engine.begin() as conn:
            insert_staged(conn, corpus)
            conn.execute(storage.snapshots.update().values(state="published"))
            publish_started.set()
            assert commit_allowed.wait(timeout=10)

    def append_failure():
        assert publish_started.wait(timeout=10)
        failure = corpus.manifest.capture.failures[0].model_copy(update={"attempt": 9})
        with engine.begin() as conn:
            writer_started.set()
            conn.execute(storage.fetches.insert().values(**storage._failure_values(failure, 9)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        publisher = pool.submit(publish)
        writer = pool.submit(append_failure)
        assert writer_started.wait(timeout=10)
        commit_allowed.set()
        publisher.result(timeout=15)
        with pytest.raises(DBAPIError, match="immutable published source run membership"):
            writer.result(timeout=15)
    engine.dispose()
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_shared_source_concurrent_snapshots(database_url, tmp_path):
    first = make_corpus(tmp_path)
    cap = first.manifest.capture
    spec = cap.spec.model_copy(
        update={
            "pages": (
                cap.spec.pages[0].model_copy(update={"purpose": "new annotation"}),
                cap.spec.pages[1],
            )
        }
    )
    second = first.model_copy(
        update={
            "manifest": first.manifest.model_copy(
                update={"capture": cap.model_copy(update={"spec": spec})}
            )
        }
    )
    write_bundle(second, tmp_path, tmp_path / "bundles")
    barrier = Barrier(2)

    def publish(corpus):
        barrier.wait(timeout=10)
        return storage.publish(corpus, database_url=database_url, data_dir=tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish, corpus) for corpus in (first, second)]
        assert [f.result(timeout=30)["outcome"] for f in futures] == ["published", "published"]
    for corpus in (first, second):
        assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_import_audit_failure_does_not_hide_committed_publication(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.exec_driver_sql("""
            CREATE FUNCTION test_reject_audit() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN RAISE EXCEPTION 'audit unavailable'; END $$;
            CREATE TRIGGER test_reject_audit BEFORE UPDATE ON ingestion_runs
            FOR EACH ROW WHEN (OLD.operation = 'import') EXECUTE FUNCTION test_reject_audit();
        """)
    result = storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    assert result["outcome"] == "published"
    assert "Publication committed" in result["audit_error"]
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus
    engine.dispose()


def test_schema_matches_sqlalchemy_metadata(database_url):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        differences = compare_metadata(MigrationContext.configure(conn), storage.metadata)
        assert differences == []
    engine.dispose()


def test_missing_variant_rejected_at_commit(database_url, tmp_path):
    from liblens.models import Interaction

    corpus = make_corpus(tmp_path)
    cap = corpus.manifest.capture
    interaction = Interaction(
        label="alternate", control_selector="button", ready_selector="pre", region_selector="pre"
    )
    page = cap.spec.pages[0].model_copy(update={"interactions": (interaction,)})
    spec = cap.spec.model_copy(update={"pages": (page, cap.spec.pages[1])})
    corpus = corpus.model_copy(
        update={
            "manifest": corpus.manifest.model_copy(
                update={"capture": cap.model_copy(update={"spec": spec})}
            )
        }
    )
    engine = sa.create_engine(database_url)
    with pytest.raises(DBAPIError, match="variant inventory"):
        with engine.begin() as conn:
            insert_staged(conn, corpus)
            conn.execute(storage.snapshots.update().values(state="published"))
    engine.dispose()


def test_duplicate_import_checks_existing_normalized_rows(database_url, tmp_path, monkeypatch):
    corpus = make_corpus(tmp_path)
    storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    tampered = corpus.model_copy(
        update={
            "documents": (
                corpus.documents[0].model_copy(update={"title": "different title"}),
                corpus.documents[1],
            )
        }
    )
    monkeypatch.setattr(storage, "_validate_corpus", lambda corpus: None)
    monkeypatch.setattr(storage, "_check_installed", lambda corpus, data_dir: None)
    with pytest.raises(storage.StorageConflict, match="Existing snapshot differs"):
        storage.publish(tampered, database_url=database_url, data_dir=tmp_path)


pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "postgresql+psycopg://liblens:liblens-local@127.0.0.1:55432/liblens"
STAMP = "2026-10-19T12:00:00.000000+00:00"


@pytest.fixture
def database_url(monkeypatch):
    return database_url_fixture(monkeypatch)


def database_url_fixture(monkeypatch, revision="head"):
    base = sa.engine.make_url(os.environ.get("LIBLENS_TEST_DATABASE_URL", DEFAULT_URL))
    name = "liblens_test_" + uuid4().hex
    admin = sa.create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
    finally:
        admin.dispose()
    url = base.set(database=name).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config(str(ROOT / "alembic.ini"))
    if revision is not None:
        command.upgrade(config, revision)
    print(f"Retained isolated PostgreSQL test database {name}")
    return url


def make_corpus(
    data_dir: Path, *, suffix: str = "", run_id: str | None = None, library_slug: str = "airflow"
) -> Corpus:
    run_id = run_id or str(uuid4())
    library = LibrarySpec(
        slug=library_slug,
        package_name="apache-airflow" if library_slug == "airflow" else library_slug,
        name="Apache Airflow",
        description="Workflow orchestration",
        category="orchestration",
        capability_tags=("scheduling", "workflows"),
        version="3.1.0",
        official_url="https://airflow.apache.org/docs/apache-airflow/3.1.0/",
        license_name="Apache-2.0",
        license_url="https://airflow.apache.org/license",
        license_evidence="Fixture license evidence",
        attribution="Apache Software Foundation",
    )
    spec = SourceSpec(
        library=library,
        profile=ExtractionProfile(
            article_selector="article",
            remove_selectors=(),
            resource_origins=(),
            resource_path_prefixes=(),
        ),
        capture=CaptureConfig(user_agent="LibLens-test"),
        transform=TransformConfig(parser_version="storage-fixture-v1"),
        pages=tuple(
            PageSpec(key=key, path=f"{key}.html", purpose=key, expected_markers=("Airflow",))
            for key in ("overview", "tasks")
        ),
    )
    captures, docs, chunks = [], [], []
    for page in spec.pages:
        text = f"Airflow {page.key} café λ {suffix}"
        body = f"<article><p>{text}</p></article>".encode()
        raw = put_artifact(data_dir, body)
        values = dict(
            run_id=run_id,
            page_key=page.key,
            requested_url=spec.page_url(page),
            final_url=spec.page_url(page),
            retrieved_at=STAMP,
            status=200,
            headers=(("content-type", "text/html"),),
            browser=BrowserEvidence(playwright_version="fixture", chromium_version="fixture"),
            artifacts=(
                ArtifactUse(artifact=raw, role="response", label="response", ordinal=0),
                ArtifactUse(artifact=raw, role="rendered", label="primary", ordinal=1),
            ),
            redirects=(),
            diagnostics=("fixture",),
        )
        capture = CaptureRecord(
            id=identify(
                "capture-v1",
                {
                    k: v.model_dump(mode="json")
                    if hasattr(v, "model_dump")
                    else [a.model_dump(mode="json") for a in v]
                    if k == "artifacts"
                    else v
                    for k, v in values.items()
                },
            ),
            **values,
        )
        captures.append(capture)
        blocks = (Block(kind="paragraph", ordinal=0, text=text, source_sha256=raw.sha256),)
        content_hash = identify(
            "document-content-v1",
            {
                "title": page.key,
                "blocks": [semantic_block(b) for b in blocks],
            },
        )
        doc_id = identify(
            "document-v1",
            {
                "library": library_slug,
                "page": page.key,
                "url": capture.final_url,
                "content_hash": content_hash,
                "transform": spec.transform.model_dump(mode="json"),
            },
        )
        docs.append(
            Document(
                id=doc_id,
                library_slug=library_slug,
                page_key=page.key,
                capture_id=capture.id,
                source_url=capture.requested_url,
                final_url=capture.final_url,
                title=page.key,
                blocks=blocks,
                content_hash=content_hash,
            )
        )
        payload = dict(
            heading_path=[],
            source_anchor=None,
            block_start=0,
            block_end=1,
            text=text,
            display_content=text,
            oversized=False,
        )
        chunk_hash = identify("passage-content-v1", payload)
        chunks.append(
            Passage(
                id=identify(
                    "passage-v1",
                    {
                        "document_id": doc_id,
                        "ordinal": 0,
                        "content_hash": chunk_hash,
                        "transform": spec.transform.model_dump(mode="json"),
                    },
                ),
                document_id=doc_id,
                ordinal=0,
                content_hash=chunk_hash,
                **payload,
            )
        )
    robots = put_artifact(data_dir, b"User-agent: *\nAllow: /\n")
    failure = CaptureFailure(
        run_id=run_id,
        page_key="overview",
        requested_url=spec.page_url(spec.pages[0]),
        attempted_at=STAMP,
        attempt=1,
        error="retry fixture",
        status=503,
    )
    capture_manifest = CaptureManifest(
        spec=spec,
        run_id=run_id,
        started_at=STAMP,
        finished_at=STAMP,
        captures=tuple(captures),
        failures=(failure,),
        evidence=(
            ArtifactUse(
                artifact=robots, role="robots", label="robots", ordinal=0, media_type="text/plain"
            ),
        ),
    )
    docs = tuple(sorted(docs, key=lambda d: d.page_key))
    chunks = tuple(sorted(chunks, key=lambda p: (p.document_id, p.ordinal)))
    records = {"libraries.jsonl": (library,), "documents.jsonl": docs, "passages.jsonl": chunks}
    files = tuple(
        FileDigest(
            name=name,
            sha256=digest(jsonl(records[name])),
            size=len(jsonl(records[name])),
            count=len(records[name]),
        )
        for name in sorted(records)
    )
    manifest = SnapshotManifest(
        capture=capture_manifest,
        transform=spec.transform,
        files=files,
        scope="airflow-only" if library_slug == "airflow" else "single-library",
    )
    corpus = Corpus(manifest=manifest, documents=docs, passages=chunks)
    write_bundle(corpus, data_dir, data_dir / "bundles")
    return corpus


def test_migration_and_exact_duplicate_readback(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    first = storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    second = storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    assert first["outcome"] == "published"
    assert second["outcome"] == "already_present"
    assert first["run_id"] != second["run_id"] != corpus.manifest.capture.run_id
    assert canonical(
        storage.read_published(corpus.snapshot_id, database_url=database_url)
    ) == canonical(corpus)
    counts = storage.db_counts(corpus.snapshot_id, database_url=database_url)
    assert counts == dict(
        snapshot_libraries=1,
        snapshot_pages=2,
        documents=2,
        passages=2,
        snapshot_evidence=1,
        fetches=2,
        failed=1,
    )
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(storage.snapshots)).scalar_one()
            == 1
        )
        assert (
            conn.execute(
                sa.select(sa.func.count())
                .select_from(storage.ingestion_runs)
                .where(storage.ingestion_runs.c.operation == "import")
            ).scalar_one()
            == 2
        )
        assert (
            conn.exec_driver_sql(
                "select count(*) from pg_indexes where indexname = 'ix_snapshot_libraries_tags'"
            ).scalar_one()
            == 1
        )
    engine.dispose()
    (tmp_path / "bundles" / corpus.snapshot_id).rename(tmp_path / "detached-bundle")
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_concurrent_same_bundle(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    barrier = Barrier(2)

    def publish():
        barrier.wait(timeout=10)
        return storage.publish(corpus, database_url=database_url, data_dir=tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
        outcomes = [future.result(timeout=30)["outcome"] for future in futures]
    assert sorted(outcomes) == ["already_present", "published"]
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_new_snapshot_reuses_frozen_source_provenance(database_url, tmp_path):
    first = make_corpus(tmp_path)
    storage.publish(first, database_url=database_url, data_dir=tmp_path)
    capture = first.manifest.capture
    page = capture.spec.pages[0].model_copy(update={"purpose": "Revised source annotation"})
    spec = capture.spec.model_copy(update={"pages": (page, *capture.spec.pages[1:])})
    manifest = first.manifest.model_copy(
        update={"capture": capture.model_copy(update={"spec": spec})}
    )
    second = first.model_copy(update={"manifest": manifest})
    write_bundle(second, tmp_path, tmp_path / "bundles")
    storage.publish(second, database_url=database_url, data_dir=tmp_path)
    assert storage.read_published(first.snapshot_id, database_url=database_url) == first
    assert storage.read_published(second.snapshot_id, database_url=database_url) == second


@pytest.mark.parametrize("stage", ["after_documents", "before_commit"])
def test_publication_rolls_back(database_url, tmp_path, stage):
    corpus = make_corpus(tmp_path)

    def fail(current, conn):
        if current == stage:
            raise RuntimeError("injected interruption")

    with pytest.raises(RuntimeError, match="injected"):
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path, _fault_hook=fail)
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        for table in (
            storage.snapshots,
            storage.documents,
            storage.passages,
            storage.fetches,
            storage.artifacts,
        ):
            assert conn.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 0
        assert conn.execute(sa.select(storage.ingestion_runs.c.outcome)).scalar_one() == "failed"
    engine.dispose()
    assert (
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path)["outcome"]
        == "published"
    )


def test_installed_bundle_and_managed_blobs_required(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    bundle = tmp_path / "bundles" / corpus.snapshot_id
    bundle.rename(tmp_path / "detached")
    with pytest.raises(FileNotFoundError):
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    (tmp_path / "detached").rename(bundle)
    sha = corpus.manifest.capture.captures[0].artifacts[0].artifact.sha256
    (tmp_path / "raw" / "sha256" / sha[:2] / sha).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    with pytest.raises(LookupError):
        storage.read_published(corpus.snapshot_id, database_url=database_url)


def test_immutable_conflict_is_compared(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    ref = corpus.manifest.capture.captures[0].artifacts[0].artifact
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.execute(
            storage.artifacts.insert().values(
                sha256=ref.sha256,
                size=ref.size + 1,
                relative_path=f"raw/sha256/{ref.sha256[:2]}/{ref.sha256}",
            )
        )
    with pytest.raises(storage.StorageConflict, match="artifacts"):
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    with engine.connect() as conn:
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(storage.snapshots)).scalar_one()
            == 0
        )
    engine.dispose()


@pytest.mark.parametrize("library_slug", ["airflow", "scrapy", "pymupdf", "lancedb", "spacy"])
def test_failed_capture_audit_is_idempotent_and_immutable(database_url, library_slug):
    run_id = str(uuid4())
    failures = (
        CaptureFailure(
            run_id=run_id,
            page_key="overview",
            requested_url="https://example.test/",
            attempted_at=STAMP,
            attempt=1,
            error="robots unavailable",
            status=503,
        ),
    )
    for _ in range(2):
        kwargs = {} if library_slug == "airflow" else {"library_slug": library_slug}
        storage.record_capture_failure(run_id, STAMP, failures, database_url=database_url, **kwargs)
    engine = sa.create_engine(database_url)
    with engine.connect() as conn:
        assert conn.execute(sa.select(storage.fetches.c.library_slug)).scalar_one() == library_slug
        assert conn.execute(sa.select(storage.ingestion_runs.c.outcome)).scalar_one() == "failed"
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(storage.fetches)).scalar_one() == 1
        )
    with pytest.raises(DBAPIError, match="immutable"):
        with engine.begin() as conn:
            conn.execute(storage.ingestion_runs.update().values(outcome="succeeded"))
    engine.dispose()


def test_published_graph_immutability(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    storage.publish(corpus, database_url=database_url, data_dir=tmp_path)
    engine = sa.create_engine(database_url)
    for table, field, value in (
        (storage.snapshots, "state", "staging"),
        (storage.snapshot_libraries, "name", "changed"),
        (storage.snapshot_pages, "position", 5),
        (storage.snapshot_evidence, "label", "changed"),
        (storage.documents, "title", "changed"),
        (storage.passages, "text", "changed"),
        (storage.fetches, "requested_url", "https://invalid/"),
        (storage.fetch_artifacts, "media_type", "changed"),
        (storage.artifacts, "size", 0),
        (storage.libraries, "package_name", "changed"),
    ):
        with pytest.raises(DBAPIError, match="immutable"):
            with engine.begin() as conn:
                conn.execute(table.update().values(**{field: value}))
        with pytest.raises(DBAPIError, match="immutable"):
            with engine.begin() as conn:
                conn.execute(table.delete())
    with pytest.raises(DBAPIError, match="immutable"):
        with engine.begin() as conn:
            row = dict(conn.execute(sa.select(storage.passages)).mappings().first())
            row.update(passage_id="f" * 64, ordinal=100)
            conn.execute(storage.passages.insert().values(**row))
    engine.dispose()
    assert storage.read_published(corpus.snapshot_id, database_url=database_url) == corpus


def test_direct_sql_rejects_staging(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(database_url)
    with pytest.raises(DBAPIError, match="staging snapshot cannot commit"):
        with engine.begin() as conn:
            storage._source_rows(conn, corpus.manifest.capture)
            conn.execute(
                storage.snapshots.insert().values(
                    snapshot_id=corpus.snapshot_id,
                    manifest=corpus.manifest.model_dump(mode="json"),
                    transform_config=corpus.manifest.transform.model_dump(mode="json"),
                    source_run_id=corpus.manifest.capture.run_id,
                    state="staging",
                )
            )
    engine.dispose()


def test_foreign_keys_reject_wrong_page_and_cross_snapshot_document(database_url, tmp_path):
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(database_url)
    with pytest.raises(DBAPIError, match="foreign key"):
        with engine.begin() as conn:
            storage._source_rows(conn, corpus.manifest.capture)
            conn.execute(
                storage.snapshots.insert().values(
                    snapshot_id=corpus.snapshot_id,
                    manifest=corpus.manifest.model_dump(mode="json"),
                    transform_config=corpus.manifest.transform.model_dump(mode="json"),
                    source_run_id=corpus.manifest.capture.run_id,
                    state="staging",
                )
            )
            lib = corpus.manifest.capture.spec.library.model_dump(mode="json")
            lib["library_slug"] = lib.pop("slug")
            conn.execute(
                storage.snapshot_libraries.insert().values(snapshot_id=corpus.snapshot_id, **lib)
            )
            cap = corpus.manifest.capture.captures[0]
            conn.execute(
                storage.snapshot_pages.insert().values(
                    snapshot_id=corpus.snapshot_id,
                    page_key="wrong-page",
                    library_slug="airflow",
                    capture_id=cap.id,
                    position=0,
                )
            )
    with pytest.raises(DBAPIError, match="foreign key"):
        with engine.begin() as conn:
            values = corpus.passages[0].model_dump(mode="json")
            values["passage_id"] = values.pop("id")
            conn.execute(storage.passages.insert().values(snapshot_id="f" * 64, **values))
    engine.dispose()


@pytest.mark.parametrize(
    "mutation",
    ["missing_document", "ordinal_gap", "bad_block_source", "missing_response", "wrong_page"],
)
def test_deferred_publication_rejects_invalid_graph(database_url, tmp_path, mutation):
    corpus = make_corpus(tmp_path)

    def corrupt(stage, conn):
        if stage != "after_documents":
            return
        if mutation == "missing_document":
            conn.execute(
                storage.documents.delete().where(
                    storage.documents.c.document_id == corpus.documents[0].id
                )
            )
        elif mutation == "ordinal_gap":
            altered = corpus.passages[0].model_copy(update={"ordinal": 5})
            values = altered.model_dump(mode="json")
            values["passage_id"] = "f" * 64
            values.pop("id")
            conn.execute(storage.passages.insert().values(snapshot_id=corpus.snapshot_id, **values))
        elif mutation == "bad_block_source":
            block = corpus.documents[0].blocks[0].model_dump(mode="json")
            block["source_sha256"] = "f" * 64
            conn.execute(
                storage.documents.update()
                .where(storage.documents.c.document_id == corpus.documents[0].id)
                .values(blocks=[block])
            )
        elif mutation == "missing_response":
            conn.execute(
                storage.fetch_artifacts.delete().where(storage.fetch_artifacts.c.role == "response")
            )
        else:
            conn.execute(
                storage.snapshot_pages.update()
                .where(storage.snapshot_pages.c.page_key == "overview")
                .values(page_key="unselected")
            )

    with pytest.raises((DBAPIError, ValueError)):
        storage.publish(corpus, database_url=database_url, data_dir=tmp_path, _fault_hook=corrupt)
    with pytest.raises(LookupError):
        storage.read_published(corpus.snapshot_id, database_url=database_url)
