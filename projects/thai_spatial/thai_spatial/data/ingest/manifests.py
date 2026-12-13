"""Sealed preparation manifests: file hashes, the code revision and deterministic JSON output.

Every artifact the preparation path writes is described by one manifest that names the dataset
revision, the config hash, the seed, the code revision and the exact rows, so a sample can be
re-derived or audited later. Nothing here reads a clock: the same inputs produce byte-identical
manifests, which is what makes two preparation runs comparable.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from thai_spatial.paths import PROJECT_ROOT

#: The length of a Git revision hash a manifest records.
GIT_REVISION_LENGTH = 40


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, streamed so a multi-gigabyte image never has to fit in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: str | Path, *, base: str | Path | None = None) -> dict[str, Any]:
    """One manifest file entry: its path (relative to ``base`` when given), byte size and SHA-256."""
    target = Path(path)
    if base is not None:
        try:
            recorded = target.resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"{target} is not under the manifest base {base}") from exc
    else:
        recorded = target.name
    return {"path": recorded, "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def output_entries(base: str | Path, relative_paths: list[str]) -> list[dict[str, Any]]:
    """Manifest entries for the named files under ``base``, in the given order."""
    root = Path(base)
    entries = []
    for relative in relative_paths:
        target = root / relative
        if not target.is_file():
            raise ValueError(f"manifest names output {relative!r}, which {root} does not hold")
        entries.append(file_entry(target, base=root))
    return entries


def resolve_git_sha(start: str | Path | None = None) -> str | None:
    """The current commit of the checkout holding ``start`` (default: the project tree), or None.

    A run outside a Git checkout records null instead of pretending to know the revision; the
    manifest then says the code version is unknown rather than carrying a guess.
    """
    working_directory = Path(start) if start is not None else PROJECT_ROOT
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=working_directory,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = completed.stdout.strip()
    return revision if completed.returncode == 0 and len(revision) == GIT_REVISION_LENGTH else None


def write_manifest(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write one deterministic JSON manifest (sorted keys, UTF-8, one trailing newline)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def code_revision() -> dict[str, str | None]:
    """The code-revision block every manifest carries."""
    return {"git_sha": resolve_git_sha()}
