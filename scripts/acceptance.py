from __future__ import annotations

import argparse
import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import psycopg
from psycopg import sql
from sqlalchemy.engine import make_url

from liblens.artifacts import atomic_write, load_bundle, record_files
from liblens.ingestion import DEFAULT_DATABASE_URL, export_snapshot, import_bundle, rebuild
from liblens.models import canonical, utc_now
from liblens.verify import verify_snapshot


def verify_one(*, snapshot_id: str, data_dir: Path, database_url: str) -> dict:
    args = argparse.Namespace(snapshot=snapshot_id, data_dir=data_dir, database_url=database_url)
    run_id = str(uuid4())
    report = {'run_id': run_id, 'started_at': utc_now(), 'snapshot_id': args.snapshot, 'checks': [], 'ok': False}
    started = perf_counter()
    try:
        initial = verify_snapshot(snapshot_id=args.snapshot, database_url=args.database_url, data_dir=args.data_dir)
        assert initial['ok'], initial['failures']
        report['initial_verification'] = initial
        bundle = args.data_dir / 'bundles' / args.snapshot
        corpus = load_bundle(bundle)
        report['library'] = corpus.manifest.capture.spec.library.slug
        report['scope'] = corpus.manifest.scope
        capture_path = args.data_dir / 'acceptance' / run_id / 'capture.json'
        atomic_write(capture_path, canonical(corpus.manifest.capture) + b'\n')
        original_socket = socket.socket
        def no_network(*_args, **_kwargs):
            raise AssertionError('Offline replay attempted a network connection')
        socket.socket = no_network
        try:
            a = rebuild(capture=capture_path, data_dir=args.data_dir, out=args.data_dir / 'acceptance' / run_id / 'replay-a')
            b = rebuild(capture=capture_path, data_dir=args.data_dir, out=args.data_dir / 'acceptance' / run_id / 'replay-b')
        finally:
            socket.socket = original_socket
        assert a.name == b.name == args.snapshot
        assert record_files(load_bundle(a)) == record_files(load_bundle(b)) == record_files(corpus)
        report['checks'].append('Two socket-denied offline rebuilds match exact records and snapshot identity')
        one = import_bundle(bundle=bundle, data_dir=args.data_dir, database_url=args.database_url)
        two = import_bundle(bundle=bundle, data_dir=args.data_dir, database_url=args.database_url)
        assert one['snapshot_id'] == two['snapshot_id'] == args.snapshot
        report['repeat_imports'] = [one, two]
        report['checks'].append('Repeated imports preserve the published snapshot')
        url = make_url(args.database_url)
        second_name = 'liblens_acceptance_' + uuid4().hex[:12]
        admin = url.set(drivername='postgresql', database='postgres').render_as_string(hide_password=False)
        with psycopg.connect(admin, autocommit=True) as connection:
            connection.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(second_name)))
        second_url = url.set(database=second_name).render_as_string(hide_password=False)
        import os
        environment = {**os.environ, 'DATABASE_URL': second_url}
        migration = subprocess.run(['uv', 'run', 'alembic', 'upgrade', 'head'], env=environment, capture_output=True, text=True)
        assert migration.returncode == 0, migration.stderr
        second_data = args.data_dir / 'acceptance' / run_id / 'second-installation'
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(import_bundle, bundle=bundle, data_dir=second_data, database_url=second_url) for _ in range(2)]
            imports = [future.result() for future in futures]
        assert all(value['snapshot_id'] == args.snapshot for value in imports)
        assert sorted(value['outcome'] for value in imports) == ['already_present', 'published']
        report['concurrent_imports'] = imports
        left = export_snapshot(snapshot_id=args.snapshot, database_url=args.database_url, data_dir=args.data_dir, out=args.data_dir / 'acceptance' / run_id / 'export-primary')
        right = export_snapshot(snapshot_id=args.snapshot, database_url=second_url, data_dir=second_data, out=args.data_dir / 'acceptance' / run_id / 'export-secondary')
        assert load_bundle(left) == load_bundle(right) == corpus
        assert record_files(load_bundle(left)) == record_files(load_bundle(right))
        secondary = verify_snapshot(snapshot_id=args.snapshot, database_url=second_url, data_dir=second_data)
        assert secondary['ok'], secondary['failures']
        report['second_database'] = second_name
        report['second_verification'] = secondary
        report['checks'].append('Concurrent imports into a second empty migrated database converge')
        report['checks'].append('Both databases export identical normalized records and source provenance')
        report['ok'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    report['duration_seconds'] = perf_counter() - started
    report['finished_at'] = utc_now()
    path = args.data_dir / 'reports' / f'acceptance-{run_id}.json'
    report['report_path'] = str(path)
    atomic_write(path, canonical(report) + b'\n')
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description='Verify explicit library snapshots through offline replay and independent PostgreSQL import.')
    parser.add_argument('--snapshot', required=True, action='append', help='Explicit snapshot ID. Repeat once per library.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--database-url', default=DEFAULT_DATABASE_URL)
    args = parser.parse_args()
    reports = [verify_one(snapshot_id=snapshot, data_dir=args.data_dir, database_url=args.database_url) for snapshot in args.snapshot]
    libraries = [report.get('library') for report in reports]
    summary = {
        'run_id': str(uuid4()),
        'ok': all(report['ok'] for report in reports) and len(set(libraries)) == len(libraries),
        'snapshots': {report['library']: report['snapshot_id'] for report in reports if report.get('library')},
        'reports': reports,
    }
    path = args.data_dir / 'reports' / f"acceptance-summary-{summary['run_id']}.json"
    summary['report_path'] = str(path)
    atomic_write(path, canonical(summary) + b'\n')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
