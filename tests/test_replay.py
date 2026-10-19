import socket
from pathlib import Path

import pytest

from liblens.artifacts import (
    IntegrityError,
    artifact_refs,
    install_bundle,
    load_bundle,
    put_artifact,
    raw_path,
    record_files,
    save_capture,
    write_bundle,
)
from liblens.ingestion import compile_capture, rebuild
from liblens.models import (
    ArtifactUse,
    BrowserEvidence,
    CaptureManifest,
    CaptureRecord,
    PageSpec,
    identify,
    load_sources,
)


def fixture_capture(data_dir: Path, body: bytes | None = None) -> CaptureManifest:
    spec = load_sources(Path('sources/libraries.toml'))
    page = PageSpec(key='tasks', path='core-concepts/tasks.html', purpose='Fixture', expected_markers=('Tasks', 'Relationships'), expect_code=True)
    spec = spec.model_copy(update={'pages': (page,)})
    body = body if body is not None else Path('tests/fixtures/airflow.html').read_bytes()
    ref = put_artifact(data_dir, body)
    fields = dict(run_id='fixture-run', page_key='tasks', requested_url=spec.page_url(page), final_url=spec.page_url(page), retrieved_at='2026-10-19T00:00:00+00:00', status=200, browser=BrowserEvidence(playwright_version='fixture', chromium_version='fixture'), artifacts=(ArtifactUse(artifact=ref, role='response', label='response', ordinal=0), ArtifactUse(artifact=ref, role='rendered', label='primary', ordinal=1)))
    capture = CaptureRecord(id='0' * 64, **fields)
    capture = capture.model_copy(update={'id': identify('capture-v1', capture.model_dump(mode='json', exclude={'id'}))})
    return CaptureManifest(spec=spec, run_id='fixture-run', started_at='2026-10-19T00:00:00+00:00', finished_at='2026-10-19T00:00:01+00:00', captures=(capture,))


def test_offline_rebuild_is_byte_identical(tmp_path, monkeypatch):
    capture = fixture_capture(tmp_path)
    path = save_capture(tmp_path, capture)
    def no_network(*args, **kwargs):
        raise AssertionError('Offline replay attempted network access')
    monkeypatch.setattr(socket, 'socket', no_network)
    a = rebuild(capture=path, data_dir=tmp_path, out=tmp_path / 'a')
    b = rebuild(capture=path, data_dir=tmp_path, out=tmp_path / 'b')
    assert a.name == b.name
    assert record_files(load_bundle(a)) == record_files(load_bundle(b))
    assert load_bundle(a) == load_bundle(b)


def test_portable_import_installs_all_sources(tmp_path):
    original = tmp_path / 'original'
    corpus = compile_capture(fixture_capture(original), original)
    bundle = write_bundle(corpus, original, original / 'bundles')
    imported, installed = install_bundle(bundle, tmp_path / 'target')
    assert imported == corpus
    assert load_bundle(installed) == corpus
    for ref in artifact_refs(corpus.manifest.capture):
        assert raw_path(tmp_path / 'target', ref.sha256).is_file()


def test_changed_fixture_preserves_previous_bundle(tmp_path):
    first = compile_capture(fixture_capture(tmp_path), tmp_path)
    first_path = write_bundle(first, tmp_path, tmp_path / 'bundles')
    body = Path('tests/fixtures/airflow.html').read_bytes().replace(b'Retries are bounded.', b'Retries use a changed policy.')
    second = compile_capture(fixture_capture(tmp_path, body), tmp_path)
    second_path = write_bundle(second, tmp_path, tmp_path / 'bundles')
    assert first_path != second_path
    assert load_bundle(first_path) == first
    assert load_bundle(second_path) == second


def test_corrupt_bundle_fails_before_import(tmp_path):
    corpus = compile_capture(fixture_capture(tmp_path), tmp_path)
    bundle = write_bundle(corpus, tmp_path, tmp_path / 'bundles')
    ref = artifact_refs(corpus.manifest.capture)[0]
    raw_path(bundle, ref.sha256).write_bytes(b'corrupt')
    with pytest.raises(IntegrityError):
        install_bundle(bundle, tmp_path / 'target')


def test_interrupted_bundle_never_appears_final(tmp_path, monkeypatch):
    import liblens.artifacts as artifacts
    corpus = compile_capture(fixture_capture(tmp_path), tmp_path)
    real_write = artifacts.atomic_write
    def fail_manifest(path, body, **kwargs):
        if path.name == 'manifest.json':
            raise OSError('injected finalization interruption')
        return real_write(path, body, **kwargs)
    monkeypatch.setattr(artifacts, 'atomic_write', fail_manifest)
    with pytest.raises(OSError, match='interruption'):
        write_bundle(corpus, tmp_path, tmp_path / 'bundles')
    assert not (tmp_path / 'bundles' / corpus.snapshot_id).exists()
