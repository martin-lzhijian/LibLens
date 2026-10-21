from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import sqlalchemy as sa
from test_storage import database_url_fixture, insert_staged, make_corpus

from liblens import artifacts, storage
from liblens.corpus_selection import load_bundle_corpora, load_database_corpora
from liblens.models import Corpus

GOLDEN = (
    Path(__file__).parent
    / "fixtures/airflow-golden/4083b76c5daca9485674011ea58b63e87efcb383a436b84b129c34f81cf2f0f4"
)


def with_finished_at(corpus: Corpus, stamp: str, data_dir: Path) -> Corpus:
    capture = corpus.manifest.capture.model_copy(update={"finished_at": stamp})
    changed = corpus.model_copy(
        update={"manifest": corpus.manifest.model_copy(update={"capture": capture})}
    )
    artifacts.write_bundle(changed, data_dir, data_dir / "bundles")
    return changed


@pytest.fixture
def golden_bundle(tmp_path):
    target = tmp_path / "bundles" / GOLDEN.name
    shutil.copytree(GOLDEN, target)
    return target


@pytest.mark.parametrize(
    "snapshot_ids",
    [
        (),
        ("a" * 64, "a" * 64),
        ("A" * 64,),
        ("g" * 64,),
        ("a" * 63,),
        ("a" * 64 + "\n",),
        ("../outside",),
        ("a" * 64, "invalid"),
    ],
)
def test_invalid_explicit_selection_fails_before_io(tmp_path, monkeypatch, snapshot_ids):
    def no_io(*args, **kwargs):
        pytest.fail("Invalid selection attempted I/O")

    monkeypatch.setattr(Path, "is_symlink", no_io)
    monkeypatch.setattr(Path, "iterdir", no_io)
    monkeypatch.setattr(artifacts, "load_bundle", no_io)
    monkeypatch.setattr(sa, "create_engine", no_io)
    monkeypatch.setattr(storage, "read_published", no_io)
    with pytest.raises(ValueError):
        load_bundle_corpora(tmp_path, snapshot_ids=snapshot_ids)
    with pytest.raises(ValueError):
        load_database_corpora(database_url="invalid", snapshot_ids=snapshot_ids)


def test_frozen_golden_loads_exactly(golden_bundle):
    expected = artifacts.load_bundle(GOLDEN)
    assert load_bundle_corpora(golden_bundle.parent) == (expected,)
    assert load_bundle_corpora(
        golden_bundle.parent, snapshot_ids=(GOLDEN.name,)
    ) == (expected,)


def test_empty_bundle_discovery_fails(tmp_path):
    with pytest.raises(ValueError, match="No corpus"):
        load_bundle_corpora(tmp_path)


def test_missing_bundle_selection_fails(golden_bundle):
    with pytest.raises(FileNotFoundError):
        load_bundle_corpora(golden_bundle.parent, snapshot_ids=(GOLDEN.name, "0" * 64))


@pytest.mark.parametrize("explicit", [False, True])
def test_directory_identity_must_match_loaded_manifest(golden_bundle, explicit):
    renamed = golden_bundle.with_name("0" * 64)
    golden_bundle.rename(renamed)
    with pytest.raises(artifacts.IntegrityError, match="identity"):
        load_bundle_corpora(
            renamed.parent, snapshot_ids=(renamed.name,) if explicit else None
        )


@pytest.mark.parametrize("corruption", ["raw", "records", "manifest"])
def test_bundle_integrity_checks_remain_active(golden_bundle, corruption):
    if corruption == "raw":
        corpus = artifacts.load_bundle(golden_bundle)
        ref = artifacts.artifact_refs(corpus.manifest.capture)[0]
        target = artifacts.raw_path(golden_bundle, ref.sha256)
    elif corruption == "records":
        target = golden_bundle / "documents.jsonl"
    else:
        target = golden_bundle / "manifest.json"
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        load_bundle_corpora(golden_bundle.parent, snapshot_ids=(golden_bundle.name,))


def test_explicit_selection_does_not_read_unrelated_corruption(golden_bundle):
    unrelated = golden_bundle.with_name("0" * 64)
    unrelated.mkdir()
    (unrelated / "manifest.json").write_text("corrupt")
    expected = artifacts.load_bundle(GOLDEN)
    assert load_bundle_corpora(
        golden_bundle.parent, snapshot_ids=(golden_bundle.name,)
    ) == (expected,)
    with pytest.raises(ValueError):
        load_bundle_corpora(golden_bundle.parent)


def test_discovery_ignores_recognized_pending_directories(golden_bundle):
    pending = golden_bundle.parent / ".pending-interrupted"
    pending.mkdir()
    (pending / "manifest.json").write_text("incomplete")
    assert load_bundle_corpora(golden_bundle.parent) == (artifacts.load_bundle(GOLDEN),)


@pytest.mark.parametrize(
    "name, kind",
    [
        (".pending-interrupted", "file"),
        (".pending-interrupted", "symlink"),
        (".pending-", "directory"),
        (".hidden", "directory"),
        ("not-a-digest", "directory"),
        ("A" * 64, "directory"),
        ("0" * 64, "file"),
        ("0" * 64, "symlink"),
        ("0" * 64, "broken-symlink"),
    ],
)
def test_discovery_rejects_malformed_or_symlink_candidates(golden_bundle, name, kind):
    candidate = golden_bundle.parent / name
    if kind == "directory":
        candidate.mkdir()
    elif kind == "file":
        candidate.write_text("not a bundle")
    else:
        target = golden_bundle if kind == "symlink" else golden_bundle.parent / "absent"
        candidate.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        load_bundle_corpora(golden_bundle.parent)


def test_explicit_symlink_bundle_is_rejected(golden_bundle):
    target = golden_bundle.parent.parent / "detached"
    golden_bundle.rename(target)
    golden_bundle.symlink_to(target, target_is_directory=True)
    with pytest.raises(artifacts.IntegrityError, match="Symlink"):
        load_bundle_corpora(golden_bundle.parent, snapshot_ids=(golden_bundle.name,))


def test_symlink_bundle_root_is_rejected(golden_bundle):
    alias = golden_bundle.parent.parent / "alias"
    alias.symlink_to(golden_bundle.parent, target_is_directory=True)
    with pytest.raises(artifacts.IntegrityError, match="Symlink"):
        load_bundle_corpora(alias)


def test_explicit_duplicate_libraries_are_rejected(tmp_path):
    first = make_corpus(tmp_path)
    second = with_finished_at(first, "2026-10-20T12:00:00Z", tmp_path)
    with pytest.raises(ValueError, match="Multiple snapshots.*airflow"):
        load_bundle_corpora(
            tmp_path / "bundles", snapshot_ids=(first.snapshot_id, second.snapshot_id)
        )


def test_latest_uses_utc_capture_time_not_name_or_mtime(tmp_path):
    first = make_corpus(tmp_path)
    earlier = with_finished_at(first, "2026-10-20T23:00:00+02:00", tmp_path)
    latest = with_finished_at(first, "2026-10-20T20:30:00-01:00", tmp_path)
    os.utime(tmp_path / "bundles" / earlier.snapshot_id, (2_000_000_000, 2_000_000_000))
    os.utime(tmp_path / "bundles" / latest.snapshot_id, (1, 1))
    assert load_bundle_corpora(tmp_path / "bundles") == (latest,)


def test_equal_utc_capture_times_use_snapshot_id_tiebreak(tmp_path):
    first = make_corpus(tmp_path)
    left = with_finished_at(first, "2026-10-20T12:00:00Z", tmp_path)
    right = with_finished_at(first, "2026-10-20T14:00:00+02:00", tmp_path)
    expected = max((left, right), key=lambda corpus: corpus.snapshot_id)
    assert load_bundle_corpora(tmp_path / "bundles") == (expected,)


@pytest.mark.parametrize("stamp", ["", "invalid", "2026-10-20", "2026-10-20T12:00:00"])
@pytest.mark.parametrize("explicit", [False, True])
def test_invalid_or_naive_capture_timestamp_is_rejected(tmp_path, stamp, explicit):
    first = make_corpus(tmp_path)
    invalid = with_finished_at(first, stamp, tmp_path)
    with_finished_at(first, "2026-10-21T12:00:00Z", tmp_path)
    with pytest.raises(artifacts.IntegrityError, match="finished_at"):
        load_bundle_corpora(
            tmp_path / "bundles",
            snapshot_ids=(invalid.snapshot_id,) if explicit else None,
        )


def test_library_order_is_deterministic_for_explicit_and_latest(tmp_path):
    spacy = make_corpus(tmp_path, library_slug="spacy")
    airflow = make_corpus(tmp_path, library_slug="airflow")
    scrapy = make_corpus(tmp_path, library_slug="scrapy")
    expected = (airflow, scrapy, spacy)
    assert load_bundle_corpora(tmp_path / "bundles") == expected
    for selection in ((spacy, airflow, scrapy), (scrapy, spacy, airflow)):
        assert load_bundle_corpora(
            tmp_path / "bundles", snapshot_ids=tuple(c.snapshot_id for c in selection)
        ) == expected


@pytest.fixture
def database_url(monkeypatch):
    return database_url_fixture(monkeypatch)


@pytest.mark.integration
def test_database_explicit_parity_latest_and_duplicate_libraries(database_url, tmp_path):
    first = make_corpus(tmp_path / "first")
    latest = with_finished_at(
        first, "2026-10-20T20:30:00-01:00", tmp_path / "first"
    )
    second = make_corpus(tmp_path / "second")
    earlier = with_finished_at(
        second, "2026-10-20T23:00:00+02:00", tmp_path / "second"
    )
    spacy = make_corpus(tmp_path / "spacy", library_slug="spacy")
    for corpus, data_dir in (
        (latest, tmp_path / "first"),
        (earlier, tmp_path / "second"),
        (spacy, tmp_path / "spacy"),
    ):
        storage.publish(corpus, database_url=database_url, data_dir=data_dir)
        artifacts.install_bundle(
            data_dir / "bundles" / corpus.snapshot_id, tmp_path / "combined"
        )
    selected = (spacy.snapshot_id, latest.snapshot_id)
    expected = load_bundle_corpora(tmp_path / "combined/bundles", snapshot_ids=selected)
    assert load_database_corpora(database_url=database_url, snapshot_ids=selected) == expected
    assert load_database_corpora(database_url=database_url) == (latest, spacy)
    with pytest.raises(ValueError, match="Multiple snapshots"):
        load_database_corpora(
            database_url=database_url, snapshot_ids=(earlier.snapshot_id, latest.snapshot_id)
        )
    (tmp_path / "combined/bundles").rename(tmp_path / "detached")
    for name in ("first", "second", "spacy"):
        (tmp_path / name).rename(tmp_path / f"detached-{name}")
    assert load_database_corpora(database_url=database_url, snapshot_ids=selected) == expected


@pytest.mark.integration
def test_database_empty_and_missing_selection(database_url):
    with pytest.raises(ValueError, match="No corpus"):
        load_database_corpora(database_url=database_url)
    with pytest.raises(LookupError):
        load_database_corpora(database_url=database_url, snapshot_ids=("0" * 64,))


@pytest.mark.integration
def test_database_only_discovers_published_snapshots(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch, revision=None)
    engine = sa.create_engine(url)
    published = make_corpus(tmp_path / "published")
    staged = make_corpus(tmp_path / "staged", library_slug="spacy")
    try:
        with engine.begin() as conn:
            storage.metadata.create_all(conn)
            insert_staged(conn, published)
            conn.execute(
                storage.snapshots.update()
                .where(storage.snapshots.c.snapshot_id == published.snapshot_id)
                .values(state="published")
            )
            insert_staged(conn, staged)
        assert load_database_corpora(database_url=url) == (published,)
        with pytest.raises(LookupError):
            load_database_corpora(database_url=url, snapshot_ids=(staged.snapshot_id,))
    finally:
        engine.dispose()


@pytest.mark.integration
def test_database_corruption_is_checked_only_for_selected_snapshots(monkeypatch, tmp_path):
    url = database_url_fixture(monkeypatch, revision=None)
    engine = sa.create_engine(url)
    valid = make_corpus(tmp_path / "valid")
    corrupt = make_corpus(tmp_path / "corrupt", library_slug="spacy")
    try:
        with engine.begin() as conn:
            storage.metadata.create_all(conn)
            insert_staged(conn, valid)
            insert_staged(conn, corrupt)
            conn.execute(storage.snapshots.update().values(state="published"))
            conn.execute(
                storage.snapshot_libraries.update()
                .where(storage.snapshot_libraries.c.snapshot_id == corrupt.snapshot_id)
                .values(name="Tampered relational metadata")
            )
        assert load_database_corpora(
            database_url=url, snapshot_ids=(valid.snapshot_id,)
        ) == (valid,)
        with pytest.raises(ValueError):
            load_database_corpora(database_url=url)
        with pytest.raises(ValueError):
            load_database_corpora(database_url=url, snapshot_ids=(corrupt.snapshot_id,))
    finally:
        engine.dispose()


@pytest.mark.integration
def test_database_utc_tie_uses_snapshot_id_not_publication_order(database_url, tmp_path):
    left = with_finished_at(
        make_corpus(tmp_path / "left"), "2026-10-20T12:00:00Z", tmp_path / "left"
    )
    right = with_finished_at(
        make_corpus(tmp_path / "right"), "2026-10-20T14:00:00+02:00", tmp_path / "right"
    )
    ordered = sorted(
        ((left, tmp_path / "left"), (right, tmp_path / "right")),
        key=lambda item: item[0].snapshot_id,
        reverse=True,
    )
    for corpus, data_dir in ordered:
        storage.publish(corpus, database_url=database_url, data_dir=data_dir)
    assert load_database_corpora(database_url=database_url) == (ordered[0][0],)


@pytest.mark.integration
@pytest.mark.parametrize("stamp", ["invalid", "2026-10-20T12:00:00"])
def test_database_rejects_invalid_or_naive_capture_time(database_url, tmp_path, stamp):
    invalid = with_finished_at(make_corpus(tmp_path), stamp, tmp_path)
    storage.publish(invalid, database_url=database_url, data_dir=tmp_path)
    for selection in (None, (invalid.snapshot_id,)):
        with pytest.raises(artifacts.IntegrityError, match="finished_at"):
            load_database_corpora(database_url=database_url, snapshot_ids=selection)


def test_database_loaded_identity_must_match_request(monkeypatch):
    corpus = artifacts.load_bundle(GOLDEN)
    monkeypatch.setattr(storage, "read_published", lambda *args, **kwargs: corpus)
    with pytest.raises(artifacts.IntegrityError, match="identity"):
        load_database_corpora(database_url="unused", snapshot_ids=("0" * 64,))


def test_database_discovery_disposes_engine_on_query_failure(monkeypatch):
    class BrokenEngine:
        disposed = False

        def connect(self):
            raise RuntimeError("connection failed")

        def dispose(self):
            self.disposed = True

    engine = BrokenEngine()
    monkeypatch.setattr(sa, "create_engine", lambda url: engine)
    with pytest.raises(RuntimeError, match="connection failed"):
        load_database_corpora(database_url="unused")
    assert engine.disposed
