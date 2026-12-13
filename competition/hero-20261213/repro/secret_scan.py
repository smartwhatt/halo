"""Scan a git tree for secrets, private paths and oversized files, without printing the values.

The scan reads the tree of one ref (default `hero/final-20261213`) and reports, per finding,
only `path`, `line` and the finding kind. A matched value is never written to the output, so the
report can be committed and read by anyone.

    python secret_scan.py --ref hero/final-20261213 --output secret_scan.json

Kinds:
  credential-pattern   a token/key shape (HuggingFace, OpenAI-style, GitHub, AWS, Google, Slack, PEM)
  credential-assignment  an assignment to a secret-sounding name with a long value
  env-file             a tracked `.env` or `.env.*` file
  private-path         an absolute host path such as ${HALO_DATA_ROOT}, /Users/<name>, /home/<name>
  large-file           a tracked file over 10 MB (the App leaves those out of the copies)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

#: Files over this size are left out of the App's copies of the private repository.
LARGE_FILE_BYTES = 10 * 1024 * 1024

#: Detection rules. A rule carries the finding kind, a rule name (reported, the value never is),
#: a POSIX extended regular expression (git grep -E), whether it matches case-insensitively and a
#: severity. The named private paths the competition rules care about are split from generic
#: container paths so the report stays actionable.
RULES: list[dict[str, object]] = [
    {"kind": "credential-pattern", "rule": "huggingface-token", "pattern": r"hf_[A-Za-z0-9]{30,}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "openai-style-key", "pattern": r"sk-[A-Za-z0-9]{20,}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "github-token", "pattern": r"ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "aws-access-key", "pattern": r"AKIA[0-9A-Z]{16}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "google-api-key", "pattern": r"AIza[0-9A-Za-z_-]{35}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "slack-token", "pattern": r"xox[baprs]-[A-Za-z0-9-]{10,}", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "private-key-pem", "pattern": r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----", "ignore_case": False, "severity": "high"},
    {"kind": "credential-pattern", "rule": "jwt-shape", "pattern": r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.", "ignore_case": False, "severity": "review"},
    {"kind": "credential-assignment", "rule": "secret-assignment", "pattern": r"(api[_-]?key|apikey|secret[_-]?key|access[_-]?key|client[_-]?secret|auth[_-]?token|password|passwd|secret|token)[[:space:]]*[:=][[:space:]]*[\"'][^\"'[:space:]]{12,}[\"']", "ignore_case": True, "severity": "review"},
    {"kind": "private-path", "rule": "halo-mount-path", "pattern": r"/mnt" "/halo", "ignore_case": False, "severity": "high"},
    {"kind": "private-path", "rule": "macos-user-home", "pattern": r"/Users/[A-Za-z0-9._-]+", "ignore_case": False, "severity": "high"},
    {"kind": "private-path", "rule": "linux-user-home", "pattern": r"/home/[A-Za-z0-9._-]+", "ignore_case": False, "severity": "review"},
    {"kind": "private-path", "rule": "container-home", "pattern": r"/root/", "ignore_case": False, "severity": "info"},
    {"kind": "private-path", "rule": "windows-user-home", "pattern": r"C:\\\\Users\\\\", "ignore_case": False, "severity": "review"},
]

#: A tracked path that is literally an env file.
ENV_FILE_RE = re.compile(r"(^|/)\.env(\.|$|/)")


def _git(git_repo: Path, *arguments: str) -> str:
    """Run one git command and return stdout, raising on failure."""
    completed = subprocess.run(["git", *arguments], cwd=str(git_repo), capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"git {' '.join(arguments)} failed: {completed.stderr.strip()}")
    return completed.stdout


def _tracked_files(git_repo: Path, ref: str) -> list[tuple[str, int]]:
    """Every tracked path in the tree with its size in bytes."""
    output = _git(git_repo, "ls-tree", "-r", "-l", ref)
    files: list[tuple[str, int]] = []
    for line in output.splitlines():
        # <mode> <type> <object> <size> <path>; a size of "-" means a non-blob entry.
        parts = line.split(maxsplit=4)
        if len(parts) != 5 or parts[1] != "blob":
            continue
        size = int(parts[3]) if parts[3].isdigit() else 0
        files.append((parts[4], size))
    return files


def _grep(git_repo: Path, ref: str, pattern: str, *, ignore_case: bool) -> list[tuple[str, int]]:
    """Match one extended regex over the tree; return (path, line) pairs only."""
    arguments = ["git", "grep", "-n", "-I", "-E"]
    if ignore_case:
        arguments.append("-i")
    arguments.extend(["-e", pattern, ref, "--", "."])
    completed = subprocess.run(
        arguments,
        cwd=str(git_repo),
        capture_output=True,
        text=True,
    )
    if completed.returncode not in (0, 1):
        raise SystemExit(f"git grep failed: {completed.stderr.strip()}")
    hits: list[tuple[str, int]] = []
    prefix = f"{ref}:"
    for line in completed.stdout.splitlines():
        if not line.startswith(prefix):
            continue
        remainder = line[len(prefix) :]
        path, _, rest = remainder.partition(":")
        number, _, _value = rest.partition(":")
        if number.isdigit():
            hits.append((path, int(number)))
    return hits


def main(argv: list[str] | None = None) -> int:
    """Run the scan over one ref and write the machine-readable report."""
    parser = argparse.ArgumentParser(prog="secret_scan", description=__doc__.splitlines()[0])
    parser.add_argument("--git-repo", type=Path, default=Path.cwd())
    parser.add_argument("--ref", default="hero/final-20261213")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    git_repo = args.git_repo.resolve()
    commit = _git(git_repo, "rev-parse", args.ref).strip()
    files = _tracked_files(git_repo, args.ref)

    findings: list[dict[str, object]] = []
    for rule in RULES:
        for path, line in _grep(git_repo, args.ref, str(rule["pattern"]), ignore_case=bool(rule["ignore_case"])):
            findings.append(
                {
                    "kind": rule["kind"],
                    "rule": rule["rule"],
                    "path": path,
                    "line": line,
                    "severity": rule["severity"],
                }
            )

    seen: set[tuple[str, int]] = set()
    deduped: list[dict[str, object]] = []
    for finding in sorted(findings, key=lambda item: (str(item["kind"]), str(item["rule"]), str(item["path"]), int(item["line"]))):
        key = (str(finding["path"]), int(finding["line"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(finding)

    env_files = [path for path, _size in files if ENV_FILE_RE.search(path)]
    large_files = [
        {"path": path, "bytes": size, "mib": round(size / (1024 * 1024), 2)}
        for path, size in sorted(files, key=lambda item: item[1], reverse=True)
        if size > LARGE_FILE_BYTES
    ]

    # `.secrets/` is deliberately not tracked and `pack_code.sh` excludes it from the code bundle.
    secrets_tree = [path for path, _size in files if path.startswith(".secrets/") or path == ".secrets"]
    secrets_history = _git(git_repo, "log", "--all", "--format=%H", "--", ".secrets").strip().splitlines()

    report = {
        "schema": "repro-secret-scan/1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ref": args.ref,
        "commit": commit,
        "tracked_files": len(files),
        "tracked_bytes": sum(size for _path, size in files),
        "findings": deduped,
        "summary": {
            "by_kind": dict(Counter(str(finding["kind"]) for finding in deduped)),
            "by_rule": dict(Counter(str(finding["rule"]) for finding in deduped)),
            "by_severity": dict(Counter(str(finding["severity"]) for finding in deduped)),
            "findings": len(deduped),
            "env_files": len(env_files),
            "large_files": len(large_files),
        },
        "env_files": env_files,
        "large_files": large_files,
        "exclusions": {
            ".secrets/": {
                "tracked_entries": len(secrets_tree),
                "commits_touching_it": len(secrets_history),
                "note": (
                    "the working checkout holds an untracked .secrets/ directory; it is not in this tree, has no "
                    "commit on any local branch, and projects/thai_spatial/hfjobs/pack_code.sh excludes it from "
                    "the code bundle. This scan covers tracked files only; an untracked local file must not be "
                    "committed."
                ),
            }
        },
        "scan_scope": {
            "rules": [rule["rule"] for rule in RULES],
            "kinds": sorted({str(rule["kind"]) for rule in RULES}),
            "large_file_threshold_bytes": LARGE_FILE_BYTES,
            "values_redacted": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    private_paths = [finding for finding in deduped if finding["kind"] == "private-path"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "ref": args.ref,
                "commit": commit,
                "tracked_files": len(files),
                "findings": len(deduped),
                "by_kind": report["summary"]["by_kind"],
                "private_path_files": sorted({str(finding["path"]) for finding in private_paths}),
                "env_files": env_files,
                "large_files": large_files,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
