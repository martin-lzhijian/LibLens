"""Start LibLens and serve its frozen evidence on loopback. Run with the LibLens environment."""
import argparse
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread

ROOT = Path(__file__).resolve().parent
EVIDENCE_PORT = 8765


class EvidenceHandler(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        self.send_error(404)
        return None

    def send_header(self, keyword, value):
        if keyword.lower() in {"content-type", "content-length"}:
            super().send_header(keyword, value)

    def log_message(self, format, *args):
        pass


def evidence_server():
    handler = partial(EvidenceHandler, directory=str(ROOT / "pages"))
    return ThreadingHTTPServer(("127.0.0.1", EVIDENCE_PORT), handler)


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        file = ROOT / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-cache", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    verify_files()
    if args.verify_only:
        print("Corpus file checksums verified.")
        return 0
    selection = json.loads((ROOT / "selection.json").read_text())
    command = [sys.executable, "-m", "liblens.cli", "serve", "--host", "127.0.0.1",
               "--port", str(args.port), "--bundle-dir", str(ROOT / "bundles"),
               "--embedding-cache", str(ROOT / "embeddings"), "--model-cache", str(args.model_cache)]
    for snapshot in selection.values():
        command.extend(["--snapshot", snapshot])
    with evidence_server() as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            print(f"LibLens http://127.0.0.1:{args.port}/   Evidence http://127.0.0.1:{EVIDENCE_PORT}/", flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            return subprocess.call(command, env=env)
        except KeyboardInterrupt:
            return 130
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
