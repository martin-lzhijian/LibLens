"""Replay the published captures and construct a runnable grader corpus."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from liblens.artifacts import artifact_refs, put_artifact, write_bundle
from liblens.embedding_cache import prepare_embeddings
from liblens.embeddings import BGEEncoder
from liblens.ingestion import compile_capture
from liblens.models import CaptureManifest

INPUT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rebuild(output, model_cache):
    selection = json.loads((INPUT / "selection.json").read_text())
    sources = {
        digest(path): path
        for directory in ("pages", "artifacts")
        for path in (INPUT / directory).rglob("*")
        if path.is_file()
    }
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch)
        root = stage / "liblens-grader-30"
        root.mkdir()
        for name in ("pages", "notices", "originals"):
            shutil.copytree(INPUT / name, root / name)
        for name in (
            "README.md",
            "run_grader.py",
            "source-inventory.json",
            "selection.json",
            "model-provenance.json",
        ):
            shutil.copyfile(INPUT / name, root / name)
        corpora = []
        for slug, snapshot in selection.items():
            capture = CaptureManifest.model_validate_json(
                (INPUT / "captures" / f"{slug}.json").read_bytes()
            )
            for ref in artifact_refs(capture):
                if put_artifact(stage, sources[ref.sha256].read_bytes()) != ref:
                    raise ValueError(f"Source integrity error in {slug}")
            corpus = compile_capture(capture, stage)
            if corpus.snapshot_id != snapshot or capture.spec.library.slug != slug:
                raise ValueError(f"Snapshot mismatch for {slug}")
            write_bundle(corpus, stage, root / "bundles")
            corpora.append(corpus)

        model = json.loads((root / "model-provenance.json").read_text())
        model_dir = (
            Path("models--" + model["model"].replace("/", "--")) / "snapshots" / model["revision"]
        )
        for item in model["files"]:
            name = item["file"]
            if model_cache:
                source = model_cache / model_dir / name
            else:
                source = Path(hf_hub_download(model["model"], name, revision=model["revision"]))
            if digest(source) != item["sha256"]:
                raise ValueError(f"Model file checksum mismatch for {name}")
            dest = root / "models" / model_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        prepare_embeddings(
            tuple(corpora),
            cache_dir=root / "embeddings",
            encoder=BGEEncoder(model_cache_dir=root / "models"),
        )
        with (root / "SHA256SUMS").open("w") as sums:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path != root / "SHA256SUMS":
                    sums.write(f"{digest(path)}  {path.relative_to(root).as_posix()}\n")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the assembled corpus")
    parser.add_argument(
        "--model-cache", type=Path, help="Existing models/ directory for an offline rebuild"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rebuild(args.output.resolve(), args.model_cache)
