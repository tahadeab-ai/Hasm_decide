"""Manifest builder capturing reproducibility metadata and SHA-256 digests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from hasm_decide.contracts import RunManifest


def compute_file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_info(cwd: str | Path | None = None) -> tuple[str, bool]:
    """Return (git_sha, git_dirty); falls back gracefully when outside a git repo."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "uncommitted", False

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status)
    except (subprocess.SubprocessError, FileNotFoundError):
        dirty = False

    return sha, dirty


def _get_package_versions(names: tuple[str, ...] = ("pydantic", "numpy", "pytest")) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def build_manifest(
    *,
    pack_name: str,
    dataset_path: str | Path,
    split: str,
    num_cases: int,
    metrics_file: str = "metrics.json",
    hf_repo: Optional[str] = None,
    hf_revision: Optional[str] = None,
    hardware: str | None = None,
    precision: str = "fp64-numpy",
    seed: int = 42,
    calibration: dict[str, float] | None = None,
    run_id: str | None = None,
) -> RunManifest:
    """Construct a validated RunManifest for an evaluation or dry-run execution."""
    dataset_path_obj = Path(dataset_path)
    dataset_sha256 = compute_file_sha256(dataset_path_obj)
    git_sha, git_dirty = get_git_info()
    now_utc = datetime.now(timezone.utc).isoformat()
    resolved_hardware = hardware or f"cpu ({platform.system()} {platform.machine()})"

    return RunManifest(
        schema_version="1.0.0",
        run_id=run_id or f"run-{uuid.uuid4().hex[:12]}",
        timestamp_utc=now_utc,
        git_sha=git_sha,
        git_dirty=git_dirty,
        pack_name=pack_name,
        hf_repo=hf_repo,
        hf_revision=hf_revision,
        dataset_path=str(dataset_path_obj.as_posix()),
        dataset_sha256=dataset_sha256,
        split=split,
        num_cases=num_cases,
        python_version=sys.version.split()[0],
        packages=_get_package_versions(),
        hardware=resolved_hardware,
        precision=precision,
        seed=seed,
        calibration=calibration or {"temperature": 1.0, "abstain_threshold": 0.60},
        metrics_file=metrics_file,
    )
