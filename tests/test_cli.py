import json
import subprocess


def test_help_exposes_scoped_commands():
    result = subprocess.run(['uv', 'run', 'liblens', '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    assert '{crawl,rebuild,import,export,verify,ingest}' in result.stdout
    assert 'headless Chromium' in result.stdout


def test_other_library_rejected_before_capture(tmp_path):
    result = subprocess.run(['uv', 'run', 'liblens', 'crawl', '--library', 'luigi', '--data-dir', str(tmp_path)], capture_output=True, text=True)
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
