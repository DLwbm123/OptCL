"""Losslessly package raw CSVs with deterministic gzip headers.

Original CSVs and metadata.json are never changed. The compressed manifest
records both byte-level hashes so remote-only compressed copies remain auditable.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    metadata_path = args.results / "metadata.json"
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    manifest = {"format": "gzip", "gzip_mtime": 0, "gzip_filename": "",
                "compression_level": 9, "metadata_sha256": sha(metadata_bytes), "files": {}}
    for name in ("identification.csv", "control.csv", "v08_reproduction.csv"):
        source = args.results / name
        raw = source.read_bytes()
        digest = sha(raw)
        if digest != metadata["files"][name]:
            raise ValueError(f"Original CSV hash disagrees with frozen metadata: {name}")
        buffer = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buffer, mtime=0) as packed:
            packed.write(raw)
        encoded = buffer.getvalue()
        target = args.results / (name + ".gz")
        target.write_bytes(encoded)
        manifest["files"][target.name] = {"compressed_bytes": len(encoded),
            "compressed_sha256": sha(encoded), "original_name": name,
            "original_bytes": len(raw), "original_sha256": digest}
        print(f"{target.name}: {len(encoded)} bytes (original {len(raw)})")
    (args.results / "compressed_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
