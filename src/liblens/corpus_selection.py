from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import sqlalchemy as sa

from liblens import artifacts, storage
from liblens.models import Corpus


def _validate_snapshot_id(snapshot_id: str) -> None:
    if not isinstance(snapshot_id, str) or re.fullmatch(r"[0-9a-f]{64}", snapshot_id) is None:
        raise ValueError("Snapshot IDs must be lowercase SHA256 digests")


def _validate_selection(snapshot_ids: tuple[str, ...] | None) -> None:
    if snapshot_ids is None:
        return
    if not snapshot_ids:
        raise ValueError("Explicit snapshot selection cannot be empty")
    for snapshot_id in snapshot_ids:
        _validate_snapshot_id(snapshot_id)
    if len(set(snapshot_ids)) != len(snapshot_ids):
        raise ValueError("Duplicate snapshot IDs in selection")


def _finished_at(corpus: Corpus) -> datetime:
    stamp = corpus.manifest.capture.finished_at
    try:
        finished = datetime.fromisoformat(stamp)
        if finished.utcoffset() is None:
            raise ValueError("Missing timezone")
        return finished.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise artifacts.IntegrityError(
            f"Snapshot {corpus.snapshot_id} requires an aware ISO capture finished_at timestamp"
        ) from exc


def _select_corpora(
    candidates: Iterable[tuple[str, Corpus]], *, latest: bool
) -> tuple[Corpus, ...]:
    selected: dict[str, tuple[datetime, str, Corpus]] = {}
    for snapshot_id, corpus in candidates:
        if corpus.snapshot_id != snapshot_id:
            raise artifacts.IntegrityError(
                f"Loaded snapshot identity differs from requested snapshot {snapshot_id}"
            )
        finished = _finished_at(corpus)
        slug = corpus.manifest.capture.spec.library.slug
        previous = selected.get(slug)
        if previous is not None and not latest:
            raise ValueError(f"Multiple snapshots selected for library {slug}")
        if previous is None or (finished, snapshot_id) > previous[:2]:
            selected[slug] = (finished, snapshot_id, corpus)
    if not selected:
        raise ValueError("No corpus snapshots found")
    return tuple(selected[slug][2] for slug in sorted(selected))


def _bundle_snapshot_ids(bundle_dir: Path) -> tuple[str, ...]:
    snapshot_ids = []
    for candidate in sorted(bundle_dir.iterdir()):
        if candidate.is_symlink() or not candidate.is_dir():
            raise artifacts.IntegrityError(f"Invalid bundle candidate: {candidate.name}")
        if candidate.name.startswith(".pending-") and candidate.name != ".pending-":
            continue
        _validate_snapshot_id(candidate.name)
        snapshot_ids.append(candidate.name)
    return tuple(snapshot_ids)


def load_bundle_corpora(
    bundle_dir: Path, *, snapshot_ids: tuple[str, ...] | None = None
) -> tuple[Corpus, ...]:
    """Load explicit snapshots or the latest capture per library from frozen bundles."""
    _validate_selection(snapshot_ids)
    if bundle_dir.is_symlink():
        raise artifacts.IntegrityError("Symlink bundle directory")
    resolved = _bundle_snapshot_ids(bundle_dir) if snapshot_ids is None else snapshot_ids
    return _select_corpora(
        ((snapshot_id, artifacts.load_bundle(bundle_dir / snapshot_id)) for snapshot_id in resolved),
        latest=snapshot_ids is None,
    )


def _published_snapshot_ids(database_url: str) -> tuple[str, ...]:
    engine = sa.create_engine(database_url)
    try:
        with engine.connect() as conn:
            return tuple(
                conn.execute(
                    sa.select(storage.snapshots.c.snapshot_id)
                    .where(storage.snapshots.c.state == "published")
                    .order_by(storage.snapshots.c.snapshot_id)
                ).scalars()
            )
    finally:
        engine.dispose()


def load_database_corpora(
    *, database_url: str, snapshot_ids: tuple[str, ...] | None = None
) -> tuple[Corpus, ...]:
    """Load explicit published snapshots or the latest published capture per library."""
    _validate_selection(snapshot_ids)
    resolved = _published_snapshot_ids(database_url) if snapshot_ids is None else snapshot_ids
    return _select_corpora(
        (
            (snapshot_id, storage.read_published(snapshot_id, database_url=database_url))
            for snapshot_id in resolved
        ),
        latest=snapshot_ids is None,
    )
