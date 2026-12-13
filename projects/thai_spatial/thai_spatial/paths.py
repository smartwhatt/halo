"""Resolve the project tree and the mutable data root.

Code lives in the repository; downloaded images, annotations, exports and run
records live outside version control under one data root. `THAI_SPATIAL_DATA_ROOT`
overrides the root, so the same commands run on a laptop and on a GPU host with
a large scratch disk. Nothing here writes outside the resolved root.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
PROMPT_DIR = PROJECT_ROOT / "prompts"
SCHEMA_DIR = PROJECT_ROOT / "schemas"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data_store"

# Sub-directories of the data root. Every writer goes through `data_path`, so a
# single root can be mounted or budgeted for as one unit.
IMAGES_DIR = "images"
ANNOTATIONS_DIR = "annotations"
QA_DIR = "qa"
MANIFESTS_DIR = "manifests"
ROLLOUTS_DIR = "rollouts"
EXPORTS_DIR = "exports"
RUNS_DIR = "runs"
THUMBNAILS_DIR = "thumbnails"
CACHE_DIR = "cache"

#: Minimum free space to keep on the data root while downloading, unless the
#: collection config overrides it.
DEFAULT_MIN_FREE_BYTES = 5 * 1024**3


def data_root() -> Path:
    """Return the mutable data root, creating it when absent."""
    root = Path(os.environ.get("THAI_SPATIAL_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_path(*parts: str) -> Path:
    """Resolve a path under the data root and create its parent directory."""
    path = data_root().joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def free_bytes(path: Path | None = None) -> int:
    """Return bytes available on the filesystem holding `path` (default: data root)."""
    target = path or data_root()
    return shutil.disk_usage(target).free


@dataclass(frozen=True)
class DiskBudget:
    """A byte budget for a collection run, checked before every download."""

    max_bytes: int
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES

    def can_write(self, incoming_bytes: int, used_bytes: int = 0) -> tuple[bool, str]:
        """Return whether `incoming_bytes` fit the run budget and the disk's free space."""
        if used_bytes + incoming_bytes > self.max_bytes:
            return False, f"run budget exceeded: {used_bytes + incoming_bytes} > {self.max_bytes} bytes"
        if free_bytes() - incoming_bytes < self.min_free_bytes:
            return False, f"disk headroom below {self.min_free_bytes} bytes"
        return True, ""
