from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
from typing import Any, Iterable


EVAL_SCHEMA_VERSION = "eval-v4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    """Hash a file or directory without depending on its absolute location."""

    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    for item in files:
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def verify_frozen_frame(
    frame_path: Path,
    manifest_path: Path,
    *,
    expected_schema: str,
) -> dict[str, Any]:
    """Reject prediction inputs that were not frozen and hashed beforehand."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != expected_schema:
        raise ValueError(
            f"Expected {expected_schema} manifest, got {manifest.get('schema_version')}"
        )
    if manifest.get("frozen_before_prediction") is not True:
        raise ValueError("Frame manifest is not frozen before prediction")
    expected_hash = manifest.get("frame_sha256")
    if not expected_hash:
        raise ValueError("Frozen frame manifest has no frame_sha256")
    actual_hash = sha256_file(frame_path)
    if expected_hash != actual_hash:
        raise ValueError(
            f"Frozen frame hash mismatch: expected {expected_hash}, got {actual_hash}"
        )
    return manifest


def build_run_manifest(
    *,
    protocol: str,
    run_id: str,
    config: dict[str, Any],
    input_paths: Iterable[Path],
    source_snapshots: dict[str, Any],
    model_revisions: dict[str, str | None],
    seed: int,
    threshold: float | None,
    endpoint_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = tuple(input_paths)
    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "protocol": protocol,
        "run_id": run_id,
        "executed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "code_tree_sha256": _code_tree_sha256(),
        "python": platform.python_version(),
        "dependencies": {
            package: _version(package)
            for package in (
                "rdflib",
                "requests",
                "sentence-transformers",
                "transformers",
                "torch",
            )
        },
        "config": config,
        "inputs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in paths
        ],
        "source_snapshots": source_snapshots,
        "model_revisions": model_revisions,
        "seed": seed,
        "threshold": threshold,
        "endpoint_health": endpoint_health,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def artifact_directory(root: Path, protocol: str, run_id: str) -> Path:
    path = root / protocol / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _git_dirty() -> bool | None:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _code_tree_sha256() -> str:
    digest = hashlib.sha256()
    roots = (Path("src"), Path("scripts"))
    paths = sorted(
        path
        for root in roots
        if root.exists()
        for path in root.rglob("*.py")
        if path.is_file()
    )
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
