from __future__ import annotations

import importlib.util
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy.exc import DBAPIError
from test_storage import ROOT, database_url_fixture, insert_staged, make_corpus

from liblens import storage
from liblens.artifacts import record_files
from liblens.models import canonical, digest

pytestmark = pytest.mark.integration


def schema_catalog(conn):
    return {
        "constraints": conn.exec_driver_sql("""
            SELECT c.relname, con.conname, pg_get_constraintdef(con.oid)
            FROM pg_constraint con JOIN pg_class c ON c.oid = con.conrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = current_schema()
            ORDER BY c.relname, con.conname
        """).all(),
        "triggers": conn.exec_driver_sql("""
            SELECT c.relname, t.tgname, pg_get_triggerdef(t.oid)
            FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = current_schema() AND NOT t.tgisinternal
            ORDER BY c.relname, t.tgname
        """).all(),
        "functions": conn.exec_driver_sql("""
            SELECT p.proname, pg_get_functiondef(p.oid)
            FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
            WHERE n.nspname = current_schema() AND p.proname LIKE 'liblens_%%'
            ORDER BY p.proname
        """).all(),
    }


def export_bytes(corpus):
    return {"manifest.json": canonical(corpus.manifest) + b"\n", **record_files(corpus)}


def deploy_legacy_variant(conn):
    for table in storage.metadata.tables:
        conn.exec_driver_sql(f"DROP TRIGGER no_truncate_{table} ON {table}")
    conn.exec_driver_sql("ALTER TABLE fetches DROP CONSTRAINT fetches_check")
    conn.exec_driver_sql("""
        ALTER TABLE fetches ADD CONSTRAINT fetches_check CHECK (
            (outcome = 'succeeded' AND status >= 200 AND status < 300
             AND final_url IS NOT NULL AND browser_config IS NOT NULL
             AND attempt IS NULL AND error IS NULL AND failure_position IS NULL)
            OR (outcome = 'failed' AND attempt > 0 AND error IS NOT NULL
                AND failure_position >= 0 AND final_url IS NULL AND browser_config IS NULL)
        )
    """)
    function = conn.exec_driver_sql(
        "SELECT pg_get_functiondef('liblens_complete_snapshot()'::regprocedure)"
    ).scalar_one()
    start = function.index("    IF s.manifest->>'schema_version'")
    end = function.index("    IF s.manifest->>'scope'", start)
    conn.execute(sa.text(function[:start] + function[end:]))
    for name, guard in (
        (
            "liblens_child_guard",
            "        IF current_state IS NULL THEN\n"
            "            RAISE EXCEPTION 'foreign key requires a visible snapshot' USING ERRCODE = '23503';\n"
            "        END IF;\n",
        ),
        (
            "liblens_fetch_artifact_guard",
            "    IF NOT FOUND THEN\n"
            "        RAISE EXCEPTION 'foreign key requires a visible fetch' USING ERRCODE = '23503';\n"
            "    END IF;\n",
        ),
    ):
        definition = conn.exec_driver_sql(
            f"SELECT pg_get_functiondef('{name}()'::regprocedure)"
        ).scalar_one()
        assert guard in definition
        conn.execute(sa.text(definition.replace(guard, "")))


@pytest.mark.parametrize("deployed_variant", [False, True], ids=["repository", "deployed"])
def test_populated_legacy_upgrade_preserves_exports_and_matches_fresh(
    monkeypatch, tmp_path, deployed_variant
):
    upgraded_url = database_url_fixture(monkeypatch, revision="0001_corpus")
    upgraded = sa.create_engine(upgraded_url)
    if deployed_variant:
        with upgraded.begin() as conn:
            deploy_legacy_variant(conn)
            catalog = schema_catalog(conn)
            assert not any("no_truncate" in row[1] for row in catalog["triggers"])
            assert (
                "invalid manifest configuration"
                not in dict(catalog["functions"])["liblens_complete_snapshot"]
            )
            check = next(row[2] for row in catalog["constraints"] if row[1] == "fetches_check")
            for clause in (
                "status IS NOT NULL",
                "attempt IS NOT NULL",
                "failure_position IS NOT NULL",
            ):
                assert clause not in check
    corpus = make_corpus(tmp_path, run_id="00000000-0000-0000-0000-000000000001")
    assert corpus.snapshot_id == "8e5aad7d192007c2a7ebdf43cb88ecd5a44b0a2631701f83944496598846b96f"
    expected = export_bytes(corpus)
    assert {name: digest(body) for name, body in expected.items()} == {
        "manifest.json": "8b64ef592fecedc784fd84adbe86b48322e5fdef49fc4d8edecd0b17e8406827",
        "libraries.jsonl": "6e676d381d41573e9af69319da8b7530891c8556e7e879f0caa4ef671279d05a",
        "documents.jsonl": "d04a633d90cfdcb28d592b92bc70614c02bc4463f3c78be7c475f7762ace2f8c",
        "passages.jsonl": "26bb83069b22a0e203980d08c5ab6abca35fcddc3b719c027ed1df82a4b6c73a",
    }
    storage.publish(corpus, database_url=upgraded_url, data_dir=tmp_path)
    assert (
        export_bytes(storage.read_published(corpus.snapshot_id, database_url=upgraded_url))
        == expected
    )
    with upgraded.begin() as conn:
        legacy = schema_catalog(conn)
        for table in ("libraries", "snapshot_libraries"):
            check = sa.inspect(conn).get_check_constraints(table)[0]
            name = conn.dialect.identifier_preparer.quote(check["name"])
            conn.exec_driver_sql(
                f'ALTER TABLE {table} RENAME CONSTRAINT {name} TO "renamed_{table}_check"'
            )
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    assert (
        export_bytes(storage.read_published(corpus.snapshot_id, database_url=upgraded_url))
        == expected
    )
    assert (
        storage.publish(corpus, database_url=upgraded_url, data_dir=tmp_path)["outcome"]
        == "already_present"
    )
    fresh_url = database_url_fixture(monkeypatch)
    fresh = sa.create_engine(fresh_url)
    with upgraded.connect() as conn, fresh.connect() as clean:
        current = schema_catalog(conn)
        assert current == schema_catalog(clean)
        assert compare_metadata(MigrationContext.configure(conn), storage.metadata) == []
        assert compare_metadata(MigrationContext.configure(clean), storage.metadata) == []
        assert len([t for t in current["triggers"] if t[1].startswith("no_truncate_")]) == 11
        assert [t for t in current["triggers"] if not t[1].startswith("no_truncate_")] == [
            t for t in legacy["triggers"] if not t[1].startswith("no_truncate_")
        ]
        replaced = {
            "liblens_complete_snapshot",
            "liblens_fetch_insert_guard",
            "liblens_child_guard",
            "liblens_fetch_artifact_guard",
        }
        assert [f for f in current["functions"] if f[0] not in replaced] == [
            f for f in legacy["functions"] if f[0] not in replaced
        ]
        affected_tables = {"libraries", "snapshot_libraries", "fetches"}
        assert [c for c in current["constraints"] if c[0] not in affected_tables] == [
            c for c in legacy["constraints"] if c[0] not in affected_tables
        ]
    storage.publish(corpus, database_url=fresh_url, data_dir=tmp_path)
    assert (
        export_bytes(storage.read_published(corpus.snapshot_id, database_url=fresh_url)) == expected
    )
    fresh.dispose()
    upgraded.dispose()


def test_frozen_legacy_metadata_and_runtime_checks_match(monkeypatch):
    legacy_url = database_url_fixture(monkeypatch, revision="0001_corpus")
    spec = importlib.util.spec_from_file_location(
        "frozen_corpus", ROOT / "migrations/versions/0001_corpus.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.metadata is not storage.metadata
    legacy = sa.create_engine(legacy_url)
    with legacy.connect() as conn:
        assert compare_metadata(MigrationContext.configure(conn), module.metadata) == []
        for table in ("libraries", "snapshot_libraries"):
            assert "airflow" in sa.inspect(conn).get_check_constraints(table)[0]["sqltext"]
    head_url = database_url_fixture(monkeypatch)
    metadata_url = database_url_fixture(monkeypatch, revision=None)
    head = sa.create_engine(head_url)
    generated = sa.create_engine(metadata_url)
    with generated.begin() as conn:
        storage.metadata.create_all(conn)
    with head.connect() as conn, generated.connect() as reference:
        actual = schema_catalog(conn)["constraints"]
        expected = schema_catalog(reference)["constraints"]
        assert [
            row for row in actual if row[0] != "alembic_version" and row[1] != "complete_snapshot"
        ] == expected
    legacy.dispose()
    head.dispose()
    generated.dispose()


@pytest.mark.parametrize("library_slug", ["scrapy", "pymupdf", "lancedb", "spacy"])
def test_generic_library_graph_publishes(monkeypatch, tmp_path, library_slug):
    url = database_url_fixture(monkeypatch)
    corpus = make_corpus(tmp_path, library_slug=library_slug)
    storage._validate_corpus(corpus)
    engine = sa.create_engine(url)
    with engine.begin() as conn:
        insert_staged(conn, corpus)
        conn.execute(storage.snapshots.update().values(state="published"))
    with engine.connect() as conn:
        assert conn.execute(sa.select(storage.snapshots.c.state)).scalar_one() == "published"
        for table in (
            storage.libraries,
            storage.fetches,
            storage.snapshot_libraries,
            storage.snapshot_pages,
            storage.documents,
        ):
            assert set(conn.execute(sa.select(table.c.library_slug)).scalars()) == {library_slug}
    engine.dispose()


def test_libraries_with_shared_page_keys_remain_isolated(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch)
    corpora = [
        make_corpus(tmp_path, library_slug=slug)
        for slug in ("airflow", "scrapy", "pymupdf", "lancedb", "spacy")
    ]
    engine = sa.create_engine(url)
    for corpus in corpora:
        with engine.begin() as conn:
            insert_staged(conn, corpus)
            conn.execute(
                storage.snapshots.update()
                .where(storage.snapshots.c.snapshot_id == corpus.snapshot_id)
                .values(state="published")
            )
    with engine.connect() as conn:
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(storage.snapshots)).scalar_one()
            == 5
        )
        ids = conn.execute(sa.select(storage.documents.c.document_id)).scalars().all()
        assert len(ids) == len(set(ids)) == 10
        assert (
            conn.execute(
                sa.select(sa.func.count(sa.distinct(storage.documents.c.page_key)))
            ).scalar_one()
            == 2
        )
    engine.dispose()


def test_failure_only_run_rejects_second_library(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch)
    corpus = make_corpus(tmp_path)
    failure = corpus.manifest.capture.failures[0]
    storage.record_capture_failure(
        failure.run_id, failure.attempted_at, (failure,), database_url=url
    )
    engine = sa.create_engine(url)
    with pytest.raises(DBAPIError, match="source run library mismatch"):
        with engine.begin() as conn:
            conn.execute(
                storage.libraries.insert().values(library_slug="scrapy", package_name="scrapy")
            )
            conn.execute(
                storage.fetches.insert().values(
                    **storage._failure_values(
                        failure.model_copy(update={"attempt": 2}), 1, library_slug="scrapy"
                    )
                )
            )
    engine.dispose()


def test_concurrent_first_failures_keep_one_run_library(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch)
    failure = make_corpus(tmp_path).manifest.capture.failures[0]
    engine = sa.create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            storage.libraries.insert(),
            [
                {"library_slug": "airflow", "package_name": "apache-airflow"},
                {"library_slug": "scrapy", "package_name": "scrapy"},
            ],
        )
        conn.execute(
            storage.ingestion_runs.insert().values(
                run_id=failure.run_id,
                operation="capture",
                outcome="failed",
                started_at=failure.attempted_at,
                finished_at=failure.attempted_at,
                snapshot_id=None,
                diagnostics=[],
            )
        )
    inserted, second_started, allow_commit = Event(), Event(), Event()

    def first_writer():
        with engine.begin() as conn:
            conn.execute(storage.fetches.insert().values(**storage._failure_values(failure, 0)))
            inserted.set()
            assert allow_commit.wait(timeout=10)

    def second_writer():
        assert inserted.wait(timeout=10)
        with engine.begin() as conn:
            second_started.set()
            conn.execute(
                storage.fetches.insert().values(
                    **storage._failure_values(
                        failure.model_copy(update={"attempt": 2}), 1, library_slug="scrapy"
                    )
                )
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_writer)
        second = pool.submit(second_writer)
        assert second_started.wait(timeout=10)
        allow_commit.set()
        first.result(timeout=15)
        with pytest.raises(DBAPIError, match="source run library mismatch"):
            second.result(timeout=15)
    with engine.connect() as conn:
        assert conn.execute(sa.select(storage.fetches.c.library_slug)).scalars().all() == [
            "airflow"
        ]
    engine.dispose()


@pytest.mark.parametrize("deployed_variant", [False, True], ids=["repository", "deployed"])
@pytest.mark.parametrize("field", ["status", "attempt", "failure_position"])
def test_upgrade_rejects_null_fetch_state(monkeypatch, tmp_path, deployed_variant, field):
    url = database_url_fixture(monkeypatch, revision="0001_corpus")
    engine = sa.create_engine(url)
    if deployed_variant:
        with engine.begin() as conn:
            deploy_legacy_variant(conn)
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    corpus = make_corpus(tmp_path)
    with pytest.raises(DBAPIError, match="fetches_check"):
        with engine.begin() as conn:
            storage._source_rows(conn, corpus.manifest.capture)
            outcome = "succeeded" if field == "status" else "failed"
            row = dict(
                conn.execute(sa.select(storage.fetches).where(storage.fetches.c.outcome == outcome))
                .mappings()
                .first()
            )
            row.update(capture_id="f" * 64, failure_position=None if outcome == "succeeded" else 1)
            row[field] = None
            conn.execute(storage.fetches.insert().values(**row))
    engine.dispose()


@pytest.mark.parametrize("deployed_variant", [False, True], ids=["repository", "deployed"])
def test_upgrade_rejects_invalid_manifest_and_truncation(monkeypatch, tmp_path, deployed_variant):
    url = database_url_fixture(monkeypatch, revision="0001_corpus")
    engine = sa.create_engine(url)
    if deployed_variant:
        with engine.begin() as conn:
            deploy_legacy_variant(conn)
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    corpus = make_corpus(tmp_path)
    invalid = corpus.model_copy(
        update={"manifest": corpus.manifest.model_copy(update={"schema_version": 2})}
    )
    with pytest.raises(DBAPIError, match="invalid manifest configuration"):
        with engine.begin() as conn:
            insert_staged(conn, invalid)
            conn.execute(storage.snapshots.update().values(state="published"))
    storage.publish(corpus, database_url=url, data_dir=tmp_path)
    for table in storage.metadata.tables:
        with pytest.raises(DBAPIError, match="immutable"):
            with engine.begin() as conn:
                conn.exec_driver_sql(f"TRUNCATE {table} CASCADE")
    assert export_bytes(
        storage.read_published(corpus.snapshot_id, database_url=url)
    ) == export_bytes(corpus)
    engine.dispose()


def test_airflow_rejects_noncanonical_scope(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch)
    corpus = make_corpus(tmp_path)
    engine = sa.create_engine(url)
    corpus = corpus.model_copy(
        update={"manifest": corpus.manifest.model_copy(update={"scope": "single-library"})}
    )
    with pytest.raises(DBAPIError, match="single-library publication scope"):
        with engine.begin() as conn:
            insert_staged(conn, corpus)
            conn.execute(storage.snapshots.update().values(state="published"))
    engine.dispose()


@pytest.mark.parametrize(
    "library_slug, package_name",
    [("", "ok"), ("two--parts", "ok"), ("ok", ""), ("ok", "bad package")],
)
def test_invalid_library_identifiers_rejected(monkeypatch, library_slug, package_name):
    url = database_url_fixture(monkeypatch)
    engine = sa.create_engine(url)
    with pytest.raises(DBAPIError, match="ck_libraries_"):
        with engine.begin() as conn:
            conn.execute(
                storage.libraries.insert().values(
                    library_slug=library_slug, package_name=package_name
                )
            )
    engine.dispose()


def test_runtime_rejects_document_from_other_library(tmp_path):
    corpus = make_corpus(tmp_path, library_slug="scrapy")
    corpus = corpus.model_copy(
        update={
            "documents": (
                corpus.documents[0].model_copy(update={"library_slug": "airflow"}),
                *corpus.documents[1:],
            )
        }
    )
    with pytest.raises(ValueError, match="Document library differs from source library"):
        storage._validate_corpus(corpus)


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("legacy_scope", "single-library publication scope"),
        ("missing_scope", "single-library publication scope"),
        ("failure_library", "source run library mismatch"),
        ("extra_library", "one snapshot library"),
        ("package", "library package differs"),
        ("document_library", "foreign key"),
        ("page_library", "foreign key"),
        ("manifest_library", "library differs from manifest"),
    ],
)
def test_cross_library_publication_rejected(monkeypatch, tmp_path, mutation, message):
    url = database_url_fixture(monkeypatch)
    corpus = make_corpus(tmp_path, library_slug="scrapy")
    if mutation in {"legacy_scope", "missing_scope"}:
        corpus = corpus.model_copy(
            update={
                "manifest": corpus.manifest.model_copy(
                    update={"scope": "airflow-only" if mutation == "legacy_scope" else None}
                )
            }
        )
    engine = sa.create_engine(url)
    with pytest.raises(DBAPIError, match=message):
        with engine.begin() as conn:
            conn.execute(
                storage.libraries.insert().values(library_slug="other", package_name="other")
            )
            if mutation == "failure_library":
                capture = corpus.manifest.capture
                storage._source_rows(conn, capture.model_copy(update={"failures": ()}))
                for position, failure in enumerate(capture.failures):
                    conn.execute(
                        storage.fetches.insert().values(
                            **storage._failure_values(failure, position, library_slug="other")
                        )
                    )
                insert_staged(conn, corpus, include_source=False)
            elif mutation == "package":
                conn.execute(
                    storage.libraries.insert().values(library_slug="scrapy", package_name="wrong")
                )
                capture = corpus.manifest.capture
                wrong = capture.spec.library.model_copy(update={"package_name": "wrong"})
                storage._source_rows(
                    conn,
                    capture.model_copy(
                        update={"spec": capture.spec.model_copy(update={"library": wrong})}
                    ),
                )
                insert_staged(conn, corpus, include_source=False)
            else:
                insert_staged(conn, corpus)
            if mutation == "extra_library":
                row = dict(conn.execute(sa.select(storage.snapshot_libraries)).mappings().one())
                row.update(library_slug="other", package_name="other")
                conn.execute(storage.snapshot_libraries.insert().values(**row))
            elif mutation == "document_library":
                conn.execute(storage.documents.update().values(library_slug="other"))
            elif mutation == "page_library":
                conn.execute(storage.snapshot_pages.update().values(library_slug="other"))
            elif mutation == "manifest_library":
                conn.execute(storage.snapshot_libraries.update().values(name="wrong"))
            conn.execute(storage.snapshots.update().values(state="published"))
    with engine.connect() as conn:
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(storage.snapshots)).scalar_one()
            == 0
        )
    engine.dispose()
