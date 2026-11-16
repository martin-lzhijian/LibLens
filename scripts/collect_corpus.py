"""Capture configured sources and create an explicit, reproducible snapshot selection."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from liblens.models import SOURCE_FILES


def invoke(*args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, '-m', 'liblens.cli', *args], capture_output=True, text=True
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or 'command failed')
    try:
        report = json.loads(proc.stdout)
        if report.get('outcome') != 'succeeded':
            raise ValueError('operation did not succeed')
        return report['result']
    except (ValueError, KeyError) as exc:
        raise RuntimeError(f'Invalid command report: {exc}') from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libraries', nargs='+', choices=tuple(SOURCE_FILES), required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='New selection JSON path; existing files are never overwritten')
    args = parser.parse_args()
    if len(set(args.libraries)) != len(args.libraries):
        parser.error('each library may be selected only once')
    if args.out.exists():
        parser.error('output already exists; choose a new selection path')
    selection = {}
    failures = []
    for library in args.libraries:
        print(f'Capturing {library}...', file=sys.stderr, flush=True)
        try:
            capture = invoke('crawl', '--library', library)
            bundle = invoke('rebuild', '--capture', capture['capture_path'])
            selection[library] = bundle['snapshot_id']
            print(f'{library}: {bundle["snapshot_id"]}', file=sys.stderr, flush=True)
        except (RuntimeError, KeyError) as exc:
            failures.append(library)
            print(f'{library}: failed: {exc}', file=sys.stderr, flush=True)
    if failures:
        print('No selection written; failed: ' + ', '.join(failures), file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(selection, f, indent=2)
        f.write('\n')
    print(f'Wrote {len(selection)} snapshots to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
