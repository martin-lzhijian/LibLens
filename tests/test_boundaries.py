from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from test_replay import fixture_capture

from liblens import artifacts, extract, ingestion, storage
from liblens.artifacts import IntegrityError, load_bundle, write_bundle
from liblens.models import CaptureManifest
from liblens.verify import verify_snapshot


@pytest.mark.parametrize('content, message', [
    ('<h1>Unrelated</h1><pre>code</pre>', 'Missing content marker'),
    ('<h1>Tasks</h1><p>Relationships</p>', 'Missing code examples'),
    ('<h1>Tasks</h1><p>Relationships</p><pre>  </pre>', 'Missing code examples'),
])
def test_invalid_source_content_cannot_reach_publication(tmp_path, monkeypatch, content, message):
    body = f'<div class="body" role="main">{content}</div>'.encode()
    capture = fixture_capture(tmp_path, body)
    with monkeypatch.context() as patch:
        patch.setattr(ingestion, 'validate_document_content', lambda *_: None)
        corpus = ingestion.compile_capture(capture, tmp_path)
        bundle = write_bundle(corpus, tmp_path, tmp_path / 'bundles')
    publish = Mock()
    monkeypatch.setattr(storage, 'publish', publish)
    with pytest.raises(IntegrityError, match=message):
        ingestion.import_bundle(bundle=bundle, data_dir=tmp_path, database_url='unused')
    publish.assert_not_called()


@pytest.mark.parametrize('field, value', [('id', 'f' * 64), ('retrieved_at', '2027-01-01T00:00:00+00:00')])
def test_capture_identity_covers_canonical_provenance(tmp_path, field, value):
    capture = fixture_capture(tmp_path)
    payload = capture.model_dump(mode='json')
    payload['captures'][0][field] = value
    with pytest.raises(ValidationError, match='Capture identity'):
        CaptureManifest.model_validate(payload)
    altered = capture.model_copy(update={'captures': (capture.captures[0].model_copy(update={field: value}),)})
    with pytest.raises(ValidationError, match='Capture identity'):
        ingestion.compile_capture(altered, tmp_path)


@pytest.mark.parametrize('newline', [b'\r\n', b'\r'])
def test_verify_accepts_extraction_newline_normalization(tmp_path, monkeypatch, newline):
    body = Path('tests/fixtures/airflow.html').read_bytes().replace(b'\n', newline)
    corpus = ingestion.compile_capture(fixture_capture(tmp_path, body), tmp_path)
    monkeypatch.setattr(storage, 'read_published', lambda *_, **__: corpus)
    monkeypatch.setattr(storage, 'db_counts', lambda *_, **__: {})
    report = verify_snapshot(snapshot_id=corpus.snapshot_id, database_url='unused', data_dir=tmp_path)
    assert report['ok'], report['failures']


@pytest.mark.parametrize('newline', [b'\n', b'\r\n', b'\r'])
def test_verify_accepts_editor_and_hidden_tab_code(tmp_path, monkeypatch, newline):
    body = (
        b'<div class="body" role="main"><h1>Tasks</h1><p>Relationships</p>'
        b'<pre><h4>Editable Code</h4><div class="cm-content">'
        b'<div class="cm-line">first()</div><div class="cm-line"><br></div>'
        b'<div class="cm-line">    second()</div><div class="cm-line"><br></div>'
        b'</div><button>Run</button></pre><div role="tabpanel" id="hidden" hidden>'
        b'<div data-component-part="code-group-tab-content">\n\tthird()\n</div></div></div>'
    ).replace(b'\n', newline)
    capture = fixture_capture(tmp_path, body)
    transform = capture.spec.transform.model_copy(update={'version': 'docs-v1'})
    capture = capture.model_copy(update={'spec': capture.spec.model_copy(update={'transform': transform})})
    corpus = ingestion.compile_capture(capture, tmp_path)
    monkeypatch.setattr(storage, 'read_published', lambda *_, **__: corpus)
    monkeypatch.setattr(storage, 'db_counts', lambda *_, **__: {})
    report = verify_snapshot(snapshot_id=corpus.snapshot_id, database_url='unused', data_dir=tmp_path)
    assert report['ok'], report['failures']
    assert report['code_examples'][0]['code'] == 'first()\n\n    second()\n'


@pytest.mark.parametrize('transform_version', ['airflow-v1', 'docs-v1'])
def test_verify_checks_later_nested_code_independently(tmp_path, monkeypatch, transform_version):
    body = (
        b'<div class="body" role="main"><h1>Tasks</h1><p>Relationships</p>'
        b'<pre>first()</pre><ul><li><pre>second()</pre></li></ul></div>'
    )
    capture = fixture_capture(tmp_path, body)
    transform = capture.spec.transform.model_copy(update={'version': transform_version})
    capture = capture.model_copy(update={'spec': capture.spec.model_copy(update={'transform': transform})})
    real_extract = extract.extract_document

    def broken_extract(*args, **kwargs):
        document = real_extract(*args, **kwargs)

        def corrupt(block):
            return block.model_copy(update={
                'text': 'second() corrupted' if block.text == 'second()' else block.text,
                'children': tuple(corrupt(child) for child in block.children),
            })

        return document.model_copy(update={'blocks': tuple(corrupt(block) for block in document.blocks)})

    monkeypatch.setattr(extract, 'extract_document', broken_extract)
    corpus = ingestion.compile_capture(capture, tmp_path)
    monkeypatch.setattr(storage, 'read_published', lambda *_, **__: corpus)
    monkeypatch.setattr(storage, 'db_counts', lambda *_, **__: {})
    report = verify_snapshot(snapshot_id=corpus.snapshot_id, database_url='unused', data_dir=tmp_path)
    assert not report['ok']
    assert report['failures'] == ['IntegrityError: Code differs from saved source in tasks']


def test_successful_bundle_race_cleans_only_own_staging(tmp_path, monkeypatch):
    corpus = ingestion.compile_capture(fixture_capture(tmp_path), tmp_path)
    out = tmp_path / 'bundles'
    abandoned = out / '.pending-interrupted'
    abandoned.mkdir(parents=True)
    (abandoned / 'evidence').write_bytes(b'preserve interrupted work')
    barrier = Barrier(4)
    rename = artifacts.os.rename

    def synchronized_rename(source, destination):
        barrier.wait(timeout=10)
        return rename(source, destination)

    monkeypatch.setattr(artifacts.os, 'rename', synchronized_rename)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(write_bundle, corpus, tmp_path, out) for _ in range(4)]
        paths = [future.result(timeout=20) for future in futures]
    assert len(set(paths)) == 1
    assert load_bundle(paths[0]) == corpus
    assert set(out.iterdir()) == {paths[0], abandoned}
    assert (abandoned / 'evidence').read_bytes() == b'preserve interrupted work'
