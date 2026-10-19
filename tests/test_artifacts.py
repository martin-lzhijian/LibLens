from concurrent.futures import ThreadPoolExecutor

import pytest

from liblens.artifacts import IntegrityError, atomic_write, put_artifact, raw_path, read_artifact


def test_artifacts_are_immutable_and_checksum_verified(tmp_path):
    body = b'original source\n'
    first = put_artifact(tmp_path, body)
    assert put_artifact(tmp_path, body) == first
    assert read_artifact(tmp_path, first) == body
    with pytest.raises(IntegrityError, match='Conflicting'):
        atomic_write(raw_path(tmp_path, first.sha256), b'different')
    raw_path(tmp_path, first.sha256).write_bytes(b'tampered')
    with pytest.raises(IntegrityError, match='Corrupt'):
        read_artifact(tmp_path, first)


def test_concurrent_artifact_install_converges(tmp_path):
    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = list(pool.map(lambda _: put_artifact(tmp_path, b'identical'), range(12)))
    assert len(set(refs)) == 1
    assert read_artifact(tmp_path, refs[0]) == b'identical'


def test_symlink_and_invalid_digest_rejected(tmp_path):
    with pytest.raises(IntegrityError):
        raw_path(tmp_path, '../escape')
    ref = put_artifact(tmp_path, b'target')
    path = raw_path(tmp_path, ref.sha256)
    outside = tmp_path / 'outside'
    outside.write_bytes(b'target')
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(IntegrityError, match='Symlink'):
        read_artifact(tmp_path, ref)
