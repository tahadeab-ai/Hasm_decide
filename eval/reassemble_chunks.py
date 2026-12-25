"""Reassemble 50 MB binary ONNX chunks downloaded from Kaggle with SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reassemble_dir(target_dir: str | Path) -> list[str]:
    d = Path(target_dir)
    restored: list[str] = []
    sha_files = sorted(d.rglob("*.sha256"))
    for sha_file in sha_files:
        base_name = sha_file.name[: -len(".sha256")]
        parent = sha_file.parent
        parts = sorted(parent.glob(f"{base_name}.part*"))
        if not parts:
            continue
        out_file = parent / base_name
        with open(out_file, "wb") as out_fh:
            for part in parts:
                out_fh.write(part.read_bytes())
        expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
        actual = sha256_file(out_file)
        if actual != expected:
            out_file.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {out_file}: expected {expected}, got {actual}")
        restored.append(out_file.as_posix())
        print(f"Reassembled & verified {out_file.as_posix()} ({actual[:12]}...)")
    return restored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reassemble chunked ONNX files with SHA-256 check.")
    parser.add_argument("target_dir", help="Root directory containing .partXX and .sha256 files.")
    args = parser.parse_args(argv)
    restored = reassemble_dir(args.target_dir)
    if not restored:
        print("No chunked files found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
