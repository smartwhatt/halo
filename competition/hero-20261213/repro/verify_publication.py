"""Verify the published model repository against the handoff's publication.json.

Compares the recorded file list and byte sizes with the repository tree at the recorded
revision, checks every hash the handoff records (LFS object ids are the content SHA-256), confirms
the repository is private and that anonymous access is refused.

    python verify_publication.py --output model_repo_verification.json

`publication.json` records no per-file SHA-256, so hashes come from the sibling handoff files:
`verification.json` (adapter) and the model's own `training_manifest.json` merged_files block.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

#: The handoff directory holding publication.json, verification.json and manifest.json.
HANDOFF_DIR = Path(__file__).resolve().parents[2] / "handoff" / "combined-corrected"

#: The handoff files the verification reads.
PUBLICATION_FILE = "publication.json"
VERIFICATION_FILE = "verification.json"
MANIFEST_FILE = "manifest.json"


def _anonymous_status(url: str) -> int:
    """HTTP status of an unauthenticated request, to record that the repo refuses public access."""
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed https URL
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except urllib.error.URLError as error:
        return f"network-error: {error.reason}"


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Run the verification and write the machine-readable result."""
    parser = argparse.ArgumentParser(prog="verify_publication", description=__doc__.splitlines()[0])
    parser.add_argument("--handoff-dir", type=Path, default=HANDOFF_DIR)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/repro-publication-files"))
    args = parser.parse_args(argv)

    publication = json.loads((args.handoff_dir / PUBLICATION_FILE).read_text(encoding="utf-8"))
    verification = json.loads((args.handoff_dir / VERIFICATION_FILE).read_text(encoding="utf-8"))
    manifest = json.loads((args.handoff_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    repo_id = publication["repo_id"]
    revision = publication["revision"]

    api = HfApi()
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    heads = api.list_repo_refs(repo_id)
    tree = {item.rfilename: item for item in info.siblings or []}

    declared = {entry["path"]: int(entry["bytes"]) for entry in publication["files"]}
    tree_sizes = {path: int(item.size) if item.size is not None else None for path, item in tree.items()}
    tree_lfs = {path: item.lfs for path, item in tree.items()}

    # Hash expectations the handoff records: adapter (verification.json) and merged files (manifest.json).
    expected_hashes: dict[str, dict[str, Any]] = {}
    adapter = verification.get("adapter_expected") or verification.get("adapter_sha256")
    if adapter:
        expected_hashes["adapter/adapter_model.safetensors"] = {"sha256": adapter, "source": VERIFICATION_FILE}
    for path, block in (manifest.get("checkpoints", {}).get("artifact_manifest", {}).get("merged_files") or {}).items():
        expected_hashes.setdefault(path, {"sha256": block.get("sha256"), "source": f"{MANIFEST_FILE}.merged_files", "bytes": block.get("bytes")})

    args.download_dir.mkdir(parents=True, exist_ok=True)
    hash_checks: list[dict[str, Any]] = []
    for path, expected in sorted(expected_hashes.items()):
        if not expected.get("sha256"):
            continue
        lfs = tree_lfs.get(path)
        if lfs is not None:
            actual = lfs.sha256
            method = "lfs-object-id"
        else:
            downloaded = Path(hf_hub_download(repo_id, path, revision=revision, local_dir=str(args.download_dir / revision)))
            actual = _file_sha256(downloaded)
            method = "downloaded-sha256"
        hash_checks.append(
            {
                "path": path,
                "expected_sha256": expected["sha256"],
                "actual_sha256": actual,
                "match": actual == expected["sha256"],
                "method": method,
                "source": expected["source"],
                "expected_bytes": expected.get("bytes"),
                "repo_bytes": tree_sizes.get(path),
            }
        )

    declared_missing = sorted(set(declared) - set(tree_sizes))
    repo_extra = sorted(set(tree_sizes) - set(declared))
    size_mismatches = [
        {"path": path, "publication_bytes": declared[path], "repo_bytes": tree_sizes[path]}
        for path in sorted(set(declared) & set(tree_sizes))
        if tree_sizes[path] != declared[path]
    ]

    totals = {
        "publication_declared_files": len(declared),
        "publication_declared_bytes": sum(declared.values()),
        "repo_files": len(tree_sizes),
        "repo_bytes": sum(size for size in tree_sizes.values() if size is not None),
    }
    private = bool(info.private)
    anonymous = _anonymous_status(f"https://huggingface.co/api/models/{repo_id}")
    report = {
        "schema": "repro-publication-verification/1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_revision": info.sha,
        "publication_private_field": publication.get("private"),
        "repo_private": private,
        "anonymous_access_status": anonymous,
        "anonymous_access_refused": isinstance(anonymous, int) and anonymous in (401, 403, 404),
        "repo_heads_ref": [
            {"name": ref.name, "target_commit": ref.target_commit}
            for ref in (heads.branches or [])
        ],
        "totals": totals,
        "declared_missing_from_repo": declared_missing,
        "repo_extra_not_declared": repo_extra,
        "size_mismatches": size_mismatches,
        "file_list_and_sizes_match": not declared_missing and not repo_extra and not size_mismatches,
        "hash_checks": hash_checks,
        "hashes_match": all(check["match"] for check in hash_checks),
        "publication_claims": publication.get("verification"),
        "inconsistencies": [],
        "release_tag": publication.get("tag"),
    }

    readme_hashes = [check for check in hash_checks if check["path"] == "README.md"]
    if readme_hashes and readme_hashes[0]["expected_bytes"] != readme_hashes[0]["repo_bytes"]:
        report["inconsistencies"].append(
            {
                "kind": "handoff-hash-target",
                "path": "README.md",
                "detail": (
                    "publication.json lists the repository's 3,720-byte model card and matches it, while "
                    "verification.json and training_manifest.json record a 77,674-byte README from the local "
                    "merged directory; those hash rows verify the local merged copy, not the published repo file"
                ),
            }
        )
    print(json.dumps({key: report[key] for key in ("repo_id", "resolved_revision", "repo_private", "anonymous_access_status", "totals", "file_list_and_sizes_match", "hashes_match", "inconsistencies")}, indent=1))

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
