"""Publish and verify the unified package on the Hugging Face Hub. DRY RUN BY DEFAULT.

Without ``--confirm-publish`` the command only checks the local package (manifest present,
every recorded checksum matches) and prints what would be uploaded. With the flag it uploads
the package to a **private** dataset repository in size-bounded commits (a rerun resumes at
file granularity), records the immutable revision, verifies the published repository, and
writes ``metadata/publication.json``.

    python -m scripts.publish_unified_dataset --verify-only --revision <sha>
    python -m scripts.publish_unified_dataset --confirm-publish
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from thai_spatial.data.unified.package import verify_package_files
from thai_spatial.data.unified.publish import DEFAULT_BATCH_BYTES, publish_package, verify_published_package

#: The project directory that owns the built package.
PROJECT_DIR = Path(__file__).resolve().parents[1]

#: Default package directory and repository.
DEFAULT_PACKAGE_DIR = PROJECT_DIR / "data_store" / "unified_v1"
DEFAULT_REPO_ID = "SmartWhatt/thai-spatial-unified"


def build_parser() -> argparse.ArgumentParser:
    """The publish command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="publish_unified_dataset",
        description="Publish the built unified dataset package privately and verify the published revision.",
    )
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision-tag", default="v1.0.0", help="immutable tag to create on the uploaded commit")
    parser.add_argument("--commit-message", default="Publish thai-spatial-unified")
    parser.add_argument("--batch-bytes", type=int, default=DEFAULT_BATCH_BYTES, help="upload bytes per commit")
    parser.add_argument("--confirm-publish", action="store_true", help="actually upload (dry run otherwise)")
    parser.add_argument("--verify-only", action="store_true", help="verify an already published revision")
    parser.add_argument("--revision", default=None, help="revision for --verify-only")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the publish or verification command; returns 0 on success, 2 on a refused input or mismatch."""
    args = build_parser().parse_args(argv)
    package_dir = args.package_dir.expanduser().resolve()
    try:
        if args.verify_only:
            if not args.revision:
                raise ValueError("--verify-only needs --revision")
            verification = verify_published_package(package_dir, args.repo_id, args.revision)
            print(json.dumps(verification, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        verify_package_files(package_dir)
        if not args.confirm_publish:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "package_dir": str(package_dir),
                        "repo_id": args.repo_id,
                        "would_upload": len([path for path in package_dir.rglob("*") if path.is_file()]),
                        "note": "pass --confirm-publish to upload the package privately",
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        publication = publish_package(
            package_dir,
            args.repo_id,
            revision_tag=args.revision_tag,
            commit_message=args.commit_message,
            batch_bytes=args.batch_bytes,
            confirm_publish=True,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"publish_unified_dataset: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "repo_id": publication.repo_id,
                "url": f"https://huggingface.co/datasets/{publication.repo_id}",
                "revision": publication.revision,
                "tag": publication.tag,
                "private": publication.private,
                "uploaded_files": publication.uploaded_files,
                "skipped_files": publication.skipped_files,
                "verification": publication.verification,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
