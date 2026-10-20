import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize('libraries, expected', [(('airflow', 'scrapy'), True), (('airflow', 'airflow'), False)])
def test_acceptance_requires_distinct_explicit_libraries(tmp_path, monkeypatch, capsys, libraries, expected):
    spec = importlib.util.spec_from_file_location('acceptance', Path('scripts/acceptance.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snapshots = ('a' * 64, 'b' * 64)
    by_snapshot = dict(zip(snapshots, libraries, strict=True))
    calls = []

    def verify_one(**kwargs):
        calls.append(kwargs['snapshot_id'])
        return {'ok': True, 'library': by_snapshot[kwargs['snapshot_id']], 'snapshot_id': kwargs['snapshot_id']}

    monkeypatch.setattr(module, 'verify_one', verify_one)
    monkeypatch.setattr(sys, 'argv', ['acceptance', '--snapshot', snapshots[0], '--snapshot', snapshots[1], '--data-dir', str(tmp_path)])
    assert module.main() == (0 if expected else 1)
    summary = json.loads(capsys.readouterr().out)
    assert summary['ok'] is expected
    assert calls == list(snapshots)
    assert json.loads(Path(summary['report_path']).read_text()) == summary
    if expected:
        assert summary['snapshots'] == dict(zip(libraries, snapshots, strict=True))
