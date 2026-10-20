from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from liblens.models import (
    ArtifactRef,
    CaptureManifest,
    Corpus,
    Document,
    FileDigest,
    Passage,
    SnapshotManifest,
    canonical,
    digest,
    identify,
    jsonl,
)


class IntegrityError(ValueError):
    pass


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, body: bytes, *, immutable: bool = True) -> None:
    for part in (path, *path.parents):
        if part.is_symlink():
            raise IntegrityError(f"Symlink destination: {part}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(body)
            output.flush()
            os.fsync(output.fileno())
        if immutable:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != body:
                    raise IntegrityError(f"Conflicting immutable file: {path}") from None
        else:
            os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def raw_path(data_dir: Path, sha256: str) -> Path:
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise IntegrityError("Invalid artifact digest")
    return data_dir / "raw" / "sha256" / sha256[:2] / sha256


def _safe_read(path: Path, root: Path) -> bytes:
    root = root.absolute()
    candidate = path.absolute()
    if not candidate.is_relative_to(root):
        raise IntegrityError("Path outside artifact root")
    for parent in (candidate, *candidate.parents):
        if parent == root.parent:
            break
        if parent.is_symlink():
            raise IntegrityError(f"Symlink input: {parent}")
    return candidate.read_bytes()


def put_artifact(data_dir: Path, body: bytes) -> ArtifactRef:
    ref = ArtifactRef(sha256=digest(body), size=len(body))
    atomic_write(raw_path(data_dir, ref.sha256), body)
    return ref


def read_artifact(data_dir: Path, ref: ArtifactRef) -> bytes:
    body = _safe_read(raw_path(data_dir, ref.sha256), data_dir)
    if len(body) != ref.size or digest(body) != ref.sha256:
        raise IntegrityError(f"Corrupt artifact: {ref.sha256}")
    return body


def artifact_refs(capture: CaptureManifest) -> tuple[ArtifactRef, ...]:
    refs = {}
    for use in (*capture.evidence, *(use for c in capture.captures for use in c.artifacts)):
        previous = refs.setdefault(use.artifact.sha256, use.artifact)
        if previous != use.artifact:
            raise IntegrityError("Conflicting artifact sizes")
    return tuple(refs[key] for key in sorted(refs))


def _json(body: bytes) -> Any:
    def reject_constant(value):
        raise IntegrityError(f"Nonfinite JSON value: {value}")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise IntegrityError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(body, object_pairs_hook=unique, parse_constant=reject_constant)


def save_capture(data_dir: Path, capture: CaptureManifest) -> Path:
    for ref in artifact_refs(capture):
        read_artifact(data_dir, ref)
    path = data_dir / "captures" / identify("capture-manifest-v1", capture) / "capture.json"
    atomic_write(path, canonical(capture) + b"\n")
    return path


def load_capture(path: Path, data_dir: Path) -> CaptureManifest:
    capture = CaptureManifest.model_validate(_json(_safe_read(path, path.parent)))
    for ref in artifact_refs(capture):
        read_artifact(data_dir, ref)
    return capture


def record_files(corpus: Corpus) -> dict[str, bytes]:
    return {
        "libraries.jsonl": jsonl([corpus.manifest.capture.spec.library]),
        "documents.jsonl": jsonl(sorted(corpus.documents, key=lambda d: d.page_key)),
        "passages.jsonl": jsonl(sorted(corpus.passages, key=lambda p: (p.document_id, p.ordinal))),
    }


def file_digests(files: dict[str, bytes]) -> tuple[FileDigest, ...]:
    return tuple(FileDigest(name=name, sha256=digest(body), size=len(body), count=len(body.splitlines())) for name, body in sorted(files.items()))


def validate_corpus(corpus: Corpus) -> None:
    manifest = corpus.manifest
    if manifest.transform != manifest.capture.spec.transform:
        raise IntegrityError("Snapshot transformation differs from frozen replay configuration")
    if file_digests(record_files(corpus)) != manifest.files:
        raise IntegrityError("Normalized file checksums do not match the manifest")
    capture_by_page = {c.page_key: c for c in manifest.capture.captures}
    documents = {d.id: d for d in corpus.documents}
    if len(documents) != len(corpus.documents) or {d.page_key for d in corpus.documents} != set(capture_by_page) or len(corpus.documents) != len(capture_by_page):
        raise IntegrityError("Document inventory mismatch")
    if len({p.id for p in corpus.passages}) != len(corpus.passages):
        raise IntegrityError("Duplicate passage identity")
    for document in corpus.documents:
        if document.library_slug != manifest.capture.spec.library.slug:
            raise IntegrityError("Document library differs from snapshot library")
        capture = capture_by_page[document.page_key]
        if document.capture_id != capture.id or document.source_url != capture.requested_url or document.final_url != capture.final_url:
            raise IntegrityError("Document provenance mismatch")
        allowed = {a.artifact.sha256 for a in capture.artifacts if a.role in {"rendered", "variant"}}
        def check_blocks(blocks, allowed_sources):
            for block in blocks:
                if block.source_sha256 not in allowed_sources:
                    raise IntegrityError("Block refers to unrelated source artifact")
                check_blocks(block.children, allowed_sources)
        check_blocks(document.blocks, allowed)
        if [b.ordinal for b in document.blocks] != list(range(len(document.blocks))):
            raise IntegrityError("Noncontiguous block order")
        passages = sorted((p for p in corpus.passages if p.document_id == document.id), key=lambda p: p.ordinal)
        if not passages or [p.ordinal for p in passages] != list(range(len(passages))):
            raise IntegrityError("Missing or noncontiguous passages")
        covered = []
        for passage in passages:
            if passage.block_end > len(document.blocks):
                raise IntegrityError("Passage exceeds document")
            covered.extend(i for i in range(passage.block_start, passage.block_end) if document.blocks[i].kind != "heading")
        expected = [b.ordinal for b in document.blocks if b.kind != "heading"]
        if covered != expected:
            raise IntegrityError("Passages do not cover document content exactly once")
    if any(p.document_id not in documents for p in corpus.passages):
        raise IntegrityError("Orphan passage")


def write_bundle(corpus: Corpus, data_dir: Path, out: Path) -> Path:
    validate_corpus(corpus)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / corpus.snapshot_id
    if destination.exists():
        if load_bundle(destination) != corpus:
            raise IntegrityError("Existing bundle identity conflict")
        return destination
    stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=out))
    for ref in artifact_refs(corpus.manifest.capture):
        put_artifact(stage, read_artifact(data_dir, ref))
    for name, body in record_files(corpus).items():
        atomic_write(stage / name, body)
    atomic_write(stage / "manifest.json", canonical(corpus.manifest) + b"\n")
    _sync_directory(stage)
    try:
        os.rename(stage, destination)
    except OSError:
        if not destination.exists() or load_bundle(destination) != corpus:
            raise
        shutil.rmtree(stage)
    _sync_directory(out)
    return destination


def load_bundle(path: Path) -> Corpus:
    manifest_bytes = _safe_read(path / "manifest.json", path)
    manifest = SnapshotManifest.model_validate(_json(manifest_bytes))
    if manifest_bytes != canonical(manifest) + b"\n":
        raise IntegrityError("Noncanonical manifest")
    files = {}
    for expected in manifest.files:
        body = _safe_read(path / expected.name, path)
        if digest(body) != expected.sha256 or len(body) != expected.size or len(body.splitlines()) != expected.count:
            raise IntegrityError(f"Corrupt record file: {expected.name}")
        files[expected.name] = body
    if set(files) != {"libraries.jsonl", "documents.jsonl", "passages.jsonl"} or len(manifest.files) != 3:
        raise IntegrityError("Incomplete normalized file inventory")
    documents = tuple(Document.model_validate(_json(line)) for line in files["documents.jsonl"].splitlines())
    passages = tuple(Passage.model_validate(_json(line)) for line in files["passages.jsonl"].splitlines())
    corpus = Corpus(manifest=manifest, documents=documents, passages=passages)
    validate_corpus(corpus)
    if record_files(corpus) != files:
        raise IntegrityError("Noncanonical normalized records")
    for ref in artifact_refs(manifest.capture):
        read_artifact(path, ref)
    return corpus


def install_bundle(path: Path, data_dir: Path) -> tuple[Corpus, Path]:
    corpus = load_bundle(path)
    for ref in artifact_refs(corpus.manifest.capture):
        put_artifact(data_dir, read_artifact(path, ref))
    installed = write_bundle(corpus, data_dir, data_dir / "bundles")
    return corpus, installed
