import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_multilibrary import GOLDEN

from liblens import cli, corpus_selection
from liblens.artifacts import install_bundle, load_bundle
from liblens.ingestion import compile_capture


def run_search(data_dir, *arguments):
    return subprocess.run(
        ['uv', 'run', 'liblens', 'search', '--data-dir', str(data_dir), *arguments],
        capture_output=True, text=True,
    )


def assert_saved(report, data_dir):
    path = Path(report['report_path'])
    assert path.parent == data_dir / 'reports'
    assert json.loads(path.read_text()) == report
    assert list(path.parent.glob('*.json')) == [path]


def test_search_frozen_golden_evidence_and_report(tmp_path):
    result = run_search(
        tmp_path, '--query', 'execute', '--bundle-dir', str(GOLDEN.parent),
        '--snapshot', GOLDEN.name,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    report = json.loads(result.stdout)
    assert report['operation'] == 'search'
    assert report['scope'] == 'multi-library'
    assert 'library' not in report
    assert report['source'] == 'bundles'
    assert report['outcome'] == 'succeeded'
    response = report['result']
    assert response['snapshot_ids'] == [GOLDEN.name]
    assert response['query'] == {
        'text': 'execute', 'category': None, 'top_k': 10, 'evidence_k': 3,
    }
    assert response['scoring'] == {'k1': 1.2, 'b': 0.75}
    assert response['analysis'] == {
        'tokenizer_version': 'lexical-v1', 'include_headings': True,
        'category_policy_version': 'categories-v1',
    }
    assert response['index_counts']['libraries'] == 1
    assert response['index_counts']['passages'] == 3
    assert response['eligible_counts'] == response['index_counts']
    assert len(response['hits']) == 1
    hit = response['hits'][0]
    assert hit['library']['slug'] == 'airflow'
    assert hit['category'] == 'Data pipelines and workflow orchestration'
    assert hit['rank'] == 1
    assert hit['score'] > 0
    evidence = hit['evidence'][0]
    assert hit['score'] == evidence['score']
    assert evidence['passage_id'] == '5de3e5ef528d95097cf0e48b9b4a666518ab64314e51dd6255a53b3fe04a39ef'
    assert evidence['source_url'].endswith('#relationships')
    assert evidence['code_snippets'][0]['language'] == 'python'
    assert 'def execute():' in evidence['code_snippets'][0]['text']
    assert_saved(report, tmp_path)


@pytest.mark.parametrize(('query', 'category', 'eligible', 'hits'), [
    ('tasks', 'Data pipelines and workflow orchestration', 1, 1),
    ('tasks', 'HTTP and networking', 0, 0),
    ('xyznotinthecorpus', None, 1, 0),
    ('the and', None, 1, 0),
    ('', None, 1, 0),
])
def test_search_filters_and_no_hits_are_success(tmp_path, query, category, eligible, hits):
    flags = ['--category', category] if category else []
    result = run_search(tmp_path, '--bundle-dir', str(GOLDEN.parent), '--query', query, *flags)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['outcome'] == 'succeeded'
    response = report['result']
    assert response['eligible_counts']['libraries'] == eligible
    assert len(response['hits']) == hits
    assert response['index_counts']['libraries'] == 1
    assert_saved(report, tmp_path)


def test_default_bundle_directory_and_query_parameters(tmp_path):
    install_bundle(GOLDEN, tmp_path)
    result = run_search(
        tmp_path, '--query', 'tasks', '--top-k', '1', '--evidence-k', '1',
        '--k1', '0', '--b', '1',
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    response = report['result']
    assert response['scoring'] == {'k1': 0.0, 'b': 1.0}
    assert response['query']['top_k'] == 1
    assert response['query']['evidence_k'] == 1
    assert len(response['hits']) == 1
    assert len(response['hits'][0]['evidence']) == 1
    assert_saved(report, tmp_path)


INVALID_ARGUMENTS = [
    [],
    ['--query', 'tasks', '--top-k', '0'],
    ['--query', 'tasks', '--top-k', '-1'],
    ['--query', 'tasks', '--top-k', '1.5'],
    ['--query', 'tasks', '--evidence-k', '0'],
    ['--query', 'tasks', '--evidence-k', '-3'],
    ['--query', 'tasks', '--k1', '-0.1'],
    ['--query', 'tasks', '--k1', 'nan'],
    ['--query', 'tasks', '--k1', 'inf'],
    ['--query', 'tasks', '--b', '-0.1'],
    ['--query', 'tasks', '--b', '1.1'],
    ['--query', 'tasks', '--b', 'nan'],
    ['--query', 'tasks', '--b', 'inf'],
    ['--query', 'tasks', '--category', 'workflow orchestration'],
    ['--query', 'tasks', '--snapshot', '../escape'],
    ['--query', 'tasks', '--snapshot', 'A' * 64],
    ['--query', 'tasks', '--snapshot', GOLDEN.name, '--snapshot', GOLDEN.name],
    ['--query', 'tasks', '--source', 'automatic'],
    ['--query', 'tasks', '--mode', 'unknown'],
    ['--query', 'tasks', '--library', 'airflow'],
    ['--query', 'tasks', '--source', 'database', '--bundle-dir', 'somewhere'],
]


@pytest.mark.parametrize('arguments', INVALID_ARGUMENTS)
def test_invalid_arguments_have_no_file_side_effects(tmp_path, arguments):
    data_dir = tmp_path / 'not-created'
    result = run_search(data_dir, *arguments)
    assert result.returncode == 2
    assert result.stdout == ''
    assert 'usage: liblens' in result.stderr
    assert 'error:' in result.stderr
    assert not data_dir.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('arguments', INVALID_ARGUMENTS)
def test_invalid_arguments_do_not_read_sources(monkeypatch, tmp_path, arguments):
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid arguments must not read sources or write reports')

    monkeypatch.setattr(corpus_selection, 'load_bundle_corpora', forbidden)
    monkeypatch.setattr(corpus_selection, 'load_database_corpora', forbidden)
    monkeypatch.setattr(cli, 'selected_spec', forbidden)
    monkeypatch.setattr(cli, 'atomic_write', forbidden)
    monkeypatch.setattr(sys, 'argv', ['liblens', 'search', '--data-dir', str(tmp_path), *arguments])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_missing_bundle_reports_operational_failure(tmp_path):
    result = run_search(tmp_path, '--query', 'tasks')
    assert result.returncode == 1
    assert result.stdout == ''
    report = json.loads(result.stderr)
    assert report['outcome'] == 'failed'
    assert 'FileNotFoundError' in report['error']
    assert_saved(report, tmp_path)


def test_missing_explicit_snapshot_does_not_fall_back(tmp_path):
    result = run_search(
        tmp_path, '--query', 'tasks', '--bundle-dir', str(GOLDEN.parent),
        '--snapshot', '0' * 64,
    )
    assert result.returncode == 1
    report = json.loads(result.stderr)
    assert report['outcome'] == 'failed'
    assert 'result' not in report
    assert_saved(report, tmp_path)


def test_database_loader_parity_and_early_dispatch(monkeypatch, tmp_path, capsys):
    corpus = load_bundle(GOLDEN)
    bundle = run_search(
        tmp_path / 'bundles-run', '--query', 'tasks', '--bundle-dir', str(GOLDEN.parent),
        '--snapshot', corpus.snapshot_id, '--k1', '0.9', '--b', '0.4',
    )
    assert bundle.returncode == 0, bundle.stderr
    database_url = 'postgresql://reader:private@localhost/unused'
    monkeypatch.setenv('DATABASE_URL', database_url)

    def read_database(*, database_url, snapshot_ids):
        assert database_url == 'postgresql://reader:private@localhost/unused'
        assert snapshot_ids == (corpus.snapshot_id,)
        return (corpus,)

    def forbidden(*args, **kwargs):
        pytest.fail('Search must not select a single library or load bundles for database search')

    monkeypatch.setattr(corpus_selection, 'load_database_corpora', read_database)
    monkeypatch.setattr(corpus_selection, 'load_bundle_corpora', forbidden)
    monkeypatch.setattr(cli, 'selected_spec', forbidden)
    data_dir = tmp_path / 'database-run'
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--source', 'database', '--data-dir', str(data_dir),
        '--query', 'tasks', '--snapshot', corpus.snapshot_id, '--k1', '0.9', '--b', '0.4',
    ])
    assert cli.main() == 0
    output = capsys.readouterr()
    assert output.err == ''
    report = json.loads(output.out)
    assert report['source'] == 'database'
    assert report['result'] == json.loads(bundle.stdout)['result']
    assert database_url not in output.out
    assert_saved(report, data_dir)


def test_multiple_libraries_and_repeated_snapshots(monkeypatch, tmp_path, capsys):
    original = load_bundle(GOLDEN)
    capture = original.manifest.capture
    library = capture.spec.library.model_copy(update={
        'slug': 'scrapy', 'package_name': 'Scrapy', 'category': 'web crawling and extraction',
    })
    capture = capture.model_copy(update={'spec': capture.spec.model_copy(update={'library': library})})
    other = compile_capture(capture, GOLDEN)

    def read_database(*, database_url, snapshot_ids):
        assert snapshot_ids == (other.snapshot_id, original.snapshot_id)
        return (other, original)

    monkeypatch.setattr(corpus_selection, 'load_database_corpora', read_database)
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--source', 'database', '--data-dir', str(tmp_path),
        '--query', 'tasks', '--snapshot', other.snapshot_id, '--snapshot', original.snapshot_id,
    ])
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report['result']['index_counts']['libraries'] == 2
    assert [hit['library']['slug'] for hit in report['result']['hits']] == ['airflow', 'scrapy']
    assert report['result']['snapshot_ids'] == [original.snapshot_id, other.snapshot_id]
    assert_saved(report, tmp_path)


@pytest.mark.parametrize('message', [
    'connection failed for reader with password p%40ss%2Fword at secret-host',
    'connection failed for reader with password p@ss/word at secret-host',
    'driver emitted password fragment ss/word and host secret-host',
    'postgresql://reader:p%40ss%2Fword@secret-host/private-db',
])
@pytest.mark.parametrize('error_type', [RuntimeError, ValueError])
def test_database_errors_never_expose_raw_driver_content(
    monkeypatch, tmp_path, capsys, message, error_type,
):
    def fail(**kwargs):
        raise error_type(message)

    monkeypatch.setattr(corpus_selection, 'load_database_corpora', fail)
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--source', 'database', '--data-dir', str(tmp_path),
        '--query', 'tasks', '--database-url',
        'postgresql://reader:p%40ss%2Fword@secret-host/private-db',
    ])
    assert cli.main() == 1
    output = capsys.readouterr()
    assert output.out == ''
    report = json.loads(output.err)
    assert report['outcome'] == 'failed'
    assert 'Database search failed' in report['error']
    assert_saved(report, tmp_path)
    stored = Path(report['report_path']).read_text()
    for secret in ('reader', 'p%40ss%2Fword', 'p@ss/word', 'ss/word', 'secret-host', 'private-db'):
        assert secret not in output.err
        assert secret not in stored


def test_bundle_failure_redacts_database_credentials(monkeypatch, tmp_path, capsys):
    def fail(*args, **kwargs):
        raise ValueError('reader failed with p@ss/word or p%40ss%2Fword')

    monkeypatch.setattr(corpus_selection, 'load_bundle_corpora', fail)
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--data-dir', str(tmp_path), '--query', 'tasks',
        '--database-url', 'postgresql://reader:p%40ss%2Fword@localhost/unused',
    ])
    assert cli.main() == 1
    output = capsys.readouterr()
    report = json.loads(output.err)
    assert '<redacted>' in report['error']
    for secret in ('reader', 'p@ss/word', 'p%40ss%2Fword'):
        assert secret not in output.err
    assert_saved(report, tmp_path)


@pytest.mark.parametrize('source', ['bundles', 'database'])
def test_user_facing_guidance_is_not_mangled_by_url_redaction(monkeypatch, tmp_path, capsys, source):
    # The default database user is "liblens", which also names the command to run.
    from liblens.errors import UserFacingError

    def fail(*args, **kwargs):
        raise UserFacingError('Run liblens prepare-embeddings first.')

    loader = 'load_bundle_corpora' if source == 'bundles' else 'load_database_corpora'
    monkeypatch.setattr(corpus_selection, loader, fail)
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--data-dir', str(tmp_path), '--query', 'tasks', '--source', source,
        '--database-url', 'postgresql+psycopg://liblens:liblens-local@127.0.0.1:55432/liblens',
    ])
    assert cli.main() == 1
    report = json.loads(capsys.readouterr().err)
    assert report['error'] == 'UserFacingError: Run liblens prepare-embeddings first.'


def test_real_database_backend_error_is_structured_and_sanitized(tmp_path):
    result = run_search(
        tmp_path, '--source', 'database', '--query', 'tasks',
        '--database-url', 'not-a-database-url-reader-p%40ss%2Fword',
    )
    assert result.returncode == 1
    assert result.stdout == ''
    report = json.loads(result.stderr)
    assert report['outcome'] == 'failed'
    assert 'Database search failed' in report['error']
    assert 'reader' not in result.stderr
    assert 'p%40ss%2Fword' not in result.stderr
    assert 'p@ss/word' not in result.stderr
    assert_saved(report, tmp_path)


def test_report_write_failure_is_structured(monkeypatch, tmp_path, capsys):
    def fail(*args, **kwargs):
        raise PermissionError('Cannot write report')

    monkeypatch.setattr(cli, 'atomic_write', fail)
    monkeypatch.setattr(sys, 'argv', [
        'liblens', 'search', '--data-dir', str(tmp_path), '--query', 'tasks',
        '--bundle-dir', str(GOLDEN.parent),
    ])
    assert cli.main() == 1
    output = capsys.readouterr()
    assert output.out == ''
    report = json.loads(output.err)
    assert report['outcome'] == 'failed'
    assert report['report_saved'] is False
    assert 'PermissionError' in report['error']
    assert list(tmp_path.iterdir()) == []
