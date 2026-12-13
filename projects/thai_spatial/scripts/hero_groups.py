"""Near-duplicate group resolution for the frozen real-image partition."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_GROUPS = Path("data/hero_frozen/near_duplicate_groups.json")
DEFAULT_PACKAGE = Path("data/hf_upload_v2")


def load_groups(path: Path = DEFAULT_GROUPS) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"near-duplicate group map is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = payload.get("groups") or {}
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"near-duplicate group map has no groups: {path}")
    return {str(image_id): str(group) for image_id, group in groups.items()}


def group_for(image_id: str, groups: dict[str, str]) -> str:
    group = groups.get(str(image_id))
    if not group:
        raise KeyError(f"image {image_id} has no near-duplicate group; refusing an unsafe split")
    return group
