import json
import subprocess
from pathlib import Path

import pytest
from test_multilibrary import GOLDEN

from liblens.artifacts import install_bundle, save_capture
from liblens.cli import parser, selected_spec
from liblens.ingestion import rebuild


def test_help_exposes_scoped_commands():
    result = subprocess.run(['uv', 'run', 'liblens', '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    assert '{crawl,rebuild,import,export,verify,ingest,search,prepare-embeddings,serve}' in result.stdout
    assert 'headless Chromium' in result.stdout


def test_other_library_rejected_before_capture(tmp_path):
    result = subprocess.run(['uv', 'run', 'liblens', 'crawl', '--library', 'not-a-supported-library', '--data-dir', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'invalid choice' in result.stderr
    assert not list(tmp_path.iterdir())


def test_missing_capture_reports_failure(tmp_path):
    result = subprocess.run(['uv', 'run', 'liblens', 'rebuild', '--capture', str(tmp_path / 'missing.json'), '--data-dir', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1
    report = json.loads(result.stderr)
    assert report['outcome'] == 'failed'
    assert 'FileNotFoundError' in report['error']
    assert len(list((tmp_path / 'reports').glob('*.json'))) == 1


def test_explicit_source_conflict_precedes_network(tmp_path):
    result = subprocess.run(['uv', 'run', 'liblens', 'crawl', '--library', 'scrapy', '--sources', 'sources/libraries.toml', '--data-dir', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert 'conflicts with source library' in json.loads(result.stderr)['error']
    assert not (tmp_path / 'captures').exists()


def test_default_source_is_airflow():
    args = parser().parse_args(['crawl'])
    assert selected_spec(args).library.slug == 'airflow'
    assert args.sources == Path('sources/libraries.toml')


def test_rebuild_infers_frozen_library_and_checks_assertion(tmp_path):
    corpus, _ = install_bundle(GOLDEN, tmp_path)
    capture = corpus.manifest.capture
    library = capture.spec.library.model_copy(update={'slug': 'scrapy', 'package_name': 'Scrapy'})
    capture = capture.model_copy(update={'spec': capture.spec.model_copy(update={'library': library})})
    capture_path = save_capture(tmp_path, capture)
    bundle = rebuild(capture=capture_path, data_dir=tmp_path, out=tmp_path / 'bundles')
    args = parser().parse_args(['import', '--bundle', str(bundle)])
    assert selected_spec(args).library.slug == 'scrapy'
    args.library = 'airflow'
    with pytest.raises(ValueError, match='conflicts'):
        selected_spec(args)
