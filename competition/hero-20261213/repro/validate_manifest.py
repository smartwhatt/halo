"""Validate a Halo Competition submission manifest against the official template.

The template is read from Halo's public `competition` branch, never from the candidate tree:
`git show halo/competition:competition/submission.yaml`. A candidate must parse as YAML, hold
exactly the template's keys at every mapping level (only `extra` accepts names of its own), keep
each value's template type, name a known track and partner list, and carry a 40-lowercase-hex
`base_commit` that is a Halo commit and an ancestor of the submitted branch.

    python validate_manifest.py --output validation.json
    python validate_manifest.py --candidate "draft tests the v2 manifest::gitref::origin/feat/thai-spatial-unified-rl-v2"

PyYAML is used when importable; otherwise a strict parser for the template's YAML subset runs, so
the check works on a bare Python install.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: The official template's home.
TEMPLATE_REF = "halo/competition"
TEMPLATE_GIT_PATH = "competition/submission.yaml"

#: The template's section comments fix these rosters.
TRACK_MODELS = ("gpt-oss", "gemma", "mistral", "inkling", "nemotron", "hf", "meta")
TRACK_KINDS = ("opt", "ft")
PARTNER_TRACKS = ("modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle")
HARDWARE_TYPES = ("H100", "H200", "B200", "B300", "RTX 6000 PRO")
OPTIMIZATION_CATEGORIES = ("data-processing", "tokenization", "sft-step-time", "async-rl", "weight-sync", "other")
TRACK_RE = re.compile(r"^(opt|ft)-(" + "|".join(re.escape(model) for model in TRACK_MODELS) + r")$")
BASE_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
URL_RE = re.compile(r"^https://\S+$")

#: Null in the template means "a number, or null until measured".
OPTIONAL_NUMBER_PATHS = frozenset(
    {
        "run.minutes",
        "result.baseline",
        "result.value",
        "result.repeats",
        "result.seed",
    }
)

#: An empty list in the template carries a fixed element shape that its comment states.
LIST_ELEMENT_SPECS: dict[str, str] = {
    "partner_tracks": "partner_track",
    "result.points": "point",
    "finetune.generated_with": "string",
    "trajectories": "string",
    "builds_on": "string",
    "artifacts": "string",
    "agents": "agent",
}

ERROR = "error"
WARNING = "warning"


class UniqueKeyLoader:
    """A YAML loader that refuses a repeated mapping key instead of silently keeping the last."""

    @staticmethod
    def load(text: str, source: str) -> Any:
        """Parse YAML text, raising `ValueError` on a duplicate key or malformed document."""
        import yaml

        class _Loader(yaml.SafeLoader):
            pass

        def _construct_mapping(loader: Any, node: Any, deep: bool = False) -> dict[Any, Any]:
            mapping: dict[Any, Any] = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise ValueError(f"{source}: duplicate key {key!r} at line {key_node.start_mark.line + 1}")
                mapping[key] = loader.construct_object(value_node, deep=deep)
            return mapping

        _Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
        document = yaml.load(text, Loader=_Loader)
        if not isinstance(document, dict):
            raise ValueError(f"{source}: the manifest must be a YAML mapping, got {type(document).__name__}")
        return document


class MinimalLoader:
    """A strict parser for the template's YAML subset, used only when PyYAML is absent.

    The template is block mappings nested by indentation plus scalar values, empty lists and
    empty mappings; that is exactly what this parser accepts, and it refuses anything else.
    """

    SCALAR_NULL = {"null", "~", ""}

    @classmethod
    def load(cls, text: str, source: str) -> Any:
        """Parse a block-mapping document; raise `ValueError` on anything outside the subset."""
        stack: list[tuple[int, dict[str, Any]]] = [(-1, {})]
        for line_number, raw in enumerate(text.splitlines(), start=1):
            stripped = cls._strip_comment(raw).rstrip()
            if not stripped.strip():
                continue
            indent = len(stripped) - len(stripped.lstrip(" "))
            key, separator, value_text = cls._split_key(stripped.strip(), source, line_number)
            if not separator:
                raise ValueError(f"{source}:{line_number}: expected 'key: value', got {stripped.strip()!r}")
            while stack and indent <= stack[-1][0]:
                stack.pop()
            if not stack:
                raise ValueError(f"{source}:{line_number}: inconsistent indentation")
            parent = stack[-1][1]
            if key in parent:
                raise ValueError(f"{source}:{line_number}: duplicate key {key!r}")
            if value_text.strip():
                parent[key] = cls._scalar(value_text.strip(), source, line_number)
            else:
                child: dict[str, Any] = {}
                parent[key] = child
                stack.append((indent, child))
        return stack[0][1]

    @classmethod
    def _strip_comment(cls, line: str) -> str:
        quote: str | None = None
        for index, character in enumerate(line):
            if quote is not None:
                if character == quote:
                    quote = None
                continue
            if character in "\"'":
                quote = character
            elif character == "#" and (index == 0 or line[index - 1] in " \t"):
                return line[:index]
        return line

    @classmethod
    def _split_key(cls, line: str, source: str, line_number: int) -> tuple[str, bool, str]:
        quote: str | None = None
        for index, character in enumerate(line):
            if quote is not None:
                if character == quote:
                    quote = None
                continue
            if character in "\"'":
                quote = character
            elif character == ":":
                return line[:index].strip(), True, line[index + 1 :]
        return line, False, ""

    @classmethod
    def _scalar(cls, text: str, source: str, line_number: int) -> Any:
        if text in ("[]",):
            return []
        if text in ("{}",):
            return {}
        if text.lower() in cls.SCALAR_NULL:
            return None
        if text.lower() in ("true", "false"):
            return text.lower() == "true"
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        if re.fullmatch(r"-?\d+\.\d+", text):
            return float(text)
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
            return text[1:-1]
        if text[0] in "\"'":
            raise ValueError(f"{source}:{line_number}: unmatched quote in {text!r}")
        return text


def load_manifest_text(text: str, source: str) -> tuple[Any, str]:
    """Parse manifest text with PyYAML when present, else the minimal parser; report the parser used."""
    try:
        import yaml  # noqa: F401
    except ImportError:
        return MinimalLoader.load(text, source), "minimal"
    return UniqueKeyLoader.load(text, source), "pyyaml"


def git_show(git_repo: Path, reference: str, git_path: str) -> str:
    """Read one file from a git reference."""
    completed = subprocess.run(
        ["git", "show", f"{reference}:{git_path}"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ValueError(f"cannot read {git_path} from {reference}: {completed.stderr.strip()}")
    return completed.stdout


def git_is_ancestor(git_repo: Path, commit: str, reference: str) -> bool:
    """Whether `commit` is an ancestor of `reference` in the repository."""
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, reference],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def git_release(git_repo: Path, commit: str) -> dict[str, Any]:
    """The Halo release at a commit, read from `pyproject.toml`."""
    completed = subprocess.run(
        ["git", "show", f"{commit}:pyproject.toml"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return {"available": False, "reason": completed.stderr.strip()}
    version = None
    for line in completed.stdout.splitlines():
        match = re.fullmatch(r'version\s*=\s*"([^"]+)"', line.strip())
        if match:
            version = match.group(1)
            break
    return {"available": True, "version": version, "source": "pyproject.toml"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_scalar(path: str, value: Any, template_value: Any) -> list[dict[str, str]]:
    """Check one non-container value against the template's type."""
    problems: list[dict[str, str]] = []

    def fail(message: str) -> None:
        problems.append({"level": ERROR, "path": path, "message": message})

    if template_value is None:
        if path in OPTIONAL_NUMBER_PATHS:
            if value is not None and not _is_number(value):
                fail(f"must be a number or null, got {type(value).__name__}")
        elif value is not None:
            fail(f"must be null, got {type(value).__name__}")
    elif isinstance(template_value, bool):
        if not isinstance(value, bool):
            fail(f"must be a boolean, got {type(value).__name__}")
    elif isinstance(template_value, int):
        if not isinstance(value, int) or isinstance(value, bool):
            fail(f"must be an integer, got {type(value).__name__} ({value!r})")
        elif template_value == 1 and value != 1:
            fail(f"schema must be exactly 1, got {value!r}")
    elif isinstance(template_value, str):
        if not isinstance(value, str):
            fail(f"must be a string, got {type(value).__name__} ({value!r})")
    return problems


def _check_list_elements(path: str, element_spec: str, values: list[Any]) -> list[dict[str, str]]:
    """Check the element shape of one list whose template default is empty."""
    problems: list[dict[str, str]] = []
    for index, value in enumerate(values):
        where = f"{path}[{index}]"
        if element_spec == "string":
            if not isinstance(value, str):
                problems.append({"level": ERROR, "path": where, "message": f"must be a string, got {type(value).__name__}"})
        elif element_spec == "partner_track":
            if not isinstance(value, str) or value not in PARTNER_TRACKS:
                problems.append({"level": ERROR, "path": where, "message": f"must be one of {PARTNER_TRACKS}, got {value!r}"})
        elif element_spec in ("point", "agent"):
            expected = ("label", "baseline", "value") if element_spec == "point" else ("name", "model")
            if not isinstance(value, dict):
                problems.append({"level": ERROR, "path": where, "message": f"must be a mapping, got {type(value).__name__}"})
                continue
            if set(value) != set(expected):
                problems.append(
                    {"level": ERROR, "path": where, "message": f"must hold exactly the keys {expected}, got {sorted(value)}"}
                )
            for key in expected:
                if key not in value:
                    continue
                if element_spec == "point" and key in ("baseline", "value"):
                    if not _is_number(value[key]):
                        problems.append({"level": ERROR, "path": f"{where}.{key}", "message": "must be a number"})
                elif not isinstance(value[key], str):
                    problems.append({"level": ERROR, "path": f"{where}.{key}", "message": "must be a string"})
    return problems


def compare_structure(candidate: Any, template: Any, path: str = "") -> list[dict[str, str]]:
    """Compare a candidate value with the template recursively; only `extra` admits new names."""
    problems: list[dict[str, str]] = []
    if isinstance(template, dict):
        if not isinstance(candidate, dict):
            return [{"level": ERROR, "path": path or "<document>", "message": f"must be a mapping, got {type(candidate).__name__}"}]
        if path == "extra":
            for key, value in candidate.items():
                if not isinstance(key, str):
                    problems.append({"level": ERROR, "path": "extra", "message": f"extra key {key!r} is not a string"})
                elif not isinstance(value, str):
                    problems.append({"level": ERROR, "path": f"extra.{key}", "message": f"extra values are quoted strings, got {type(value).__name__}"})
            return problems
        template_keys = set(template)
        unknown = sorted(set(candidate) - template_keys)
        missing = sorted(template_keys - set(candidate))
        for key in unknown:
            problems.append({"level": ERROR, "path": f"{path}.{key}".lstrip("."), "message": "key is not in the template"})
        for key in missing:
            problems.append({"level": ERROR, "path": f"{path}.{key}".lstrip("."), "message": "template key is missing"})
        for key in sorted(template_keys & set(candidate)):
            child_path = f"{path}.{key}".lstrip(".")
            problems.extend(compare_structure(candidate[key], template[key], child_path))
        return problems
    if isinstance(template, list):
        if not isinstance(candidate, list):
            return [{"level": ERROR, "path": path, "message": f"must be a list, got {type(candidate).__name__}"}]
        element_spec = LIST_ELEMENT_SPECS.get(path)
        if element_spec is not None:
            problems.extend(_check_list_elements(path, element_spec, candidate))
        elif template:
            problems.append({"level": WARNING, "path": path, "message": "template list is not empty; element types unchecked"})
        return problems
    if path == "extra":
        return problems
    return _check_scalar(path, candidate, template)


def check_semantics(manifest: dict[str, Any]) -> list[dict[str, str]]:
    """Check the rules the template's comments state but YAML typing cannot."""
    problems: list[dict[str, str]] = []

    def fail(path: str, message: str) -> None:
        problems.append({"level": ERROR, "path": path, "message": message})

    def warn(path: str, message: str) -> None:
        problems.append({"level": WARNING, "path": path, "message": message})

    track = manifest.get("track")
    kind = None
    if not isinstance(track, str) or not track:
        fail("track", "empty; the template names one track ID")
    elif not TRACK_RE.fullmatch(track):
        fail("track", f"{track!r} is not opt-<model> or ft-<model> for one of {TRACK_MODELS}")
    else:
        kind = track.split("-", 1)[0]

    partner_tracks = manifest.get("partner_tracks")
    partner = manifest.get("partner") if isinstance(manifest.get("partner"), dict) else {}
    if isinstance(partner_tracks, list) and partner_tracks and not isinstance(partner.get("used"), str):
        fail("partner.used", "partner_tracks is non-empty, so the platforms used must be described")
    elif partner_tracks == [] and partner.get("used"):
        warn("partner.used", "a partner use is described but partner_tracks is empty")

    run = manifest.get("run") or {}
    gpus = run.get("gpus")
    if not (isinstance(gpus, int) and not isinstance(gpus, bool) and 1 <= gpus <= 8):
        fail("run.gpus", f"must be an integer 1 to 8, got {gpus!r}")
    hardware = run.get("hardware")
    if hardware and hardware not in HARDWARE_TYPES:
        fail("run.hardware", f"must be one of {HARDWARE_TYPES}, got {hardware!r}")
    command = run.get("command")
    if not command:
        warn("run.command", "empty; a complete manifest carries the one reproduce command")
    for key in ("minutes",):
        value = run.get(key)
        if value is not None and not _is_number(value):
            fail(f"run.{key}", "must be a number or null")

    result = manifest.get("result") or {}
    repeats = result.get("repeats")
    if repeats is not None and (not _is_number(repeats) or repeats < 1):
        fail("result.repeats", f"must be a positive number or null, got {repeats!r}")
    elif _is_number(repeats) and repeats < 3 and (result.get("baseline") is not None or result.get("value") is not None):
        warn(
            "result.repeats",
            f"{repeats} measured pass(es) per side; the template asks for at least 3 (2 through relaxed_repeats.py "
            "on a row it lists), so the result numbers do not meet the repeat rule yet",
        )
    for key in ("baseline", "value"):
        value = result.get(key)
        if value is not None and not _is_number(value):
            fail(f"result.{key}", f"must be a number or null, got {value!r}")
    if result.get("metric") == "" and result.get("unit") == "" and result.get("baseline") is None:
        warn("result", "empty; a final submission reports its measured numbers")

    optimization = manifest.get("optimization") or {}
    finetune = manifest.get("finetune") or {}
    if kind == "opt":
        category = optimization.get("category")
        if category not in OPTIMIZATION_CATEGORIES:
            fail("optimization.category", f"must be one of {OPTIMIZATION_CATEGORIES}, got {category!r}")
        if not optimization.get("dataset"):
            warn("optimization.dataset", "empty; the measured dataset must be named")
    if kind == "ft":
        for key in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data"):
            if not finetune.get(key):
                warn(f"finetune.{key}", "empty; a post-training submission fills every one of these")

    final_review = manifest.get("final_review")
    if final_review:
        writeup = manifest.get("writeup")
        if not isinstance(writeup, str) or not URL_RE.fullmatch(writeup):
            fail("writeup", "final_review is true, so the writeup must be an https address")
        if kind == "ft":
            post = finetune.get("post")
            if not isinstance(post, str) or not URL_RE.fullmatch(post):
                fail("finetune.post", "final_review is true on a post-training track, so the X post address is required")
        for path in ("trajectories", "builds_on", "artifacts", "agents"):
            if not manifest.get(path):
                warn(path, "empty on a final submission")

    for key in ("title", "description"):
        if not manifest.get(key):
            warn(key, "empty; the judges read this field")
    return problems


def check_base_commit(manifest: dict[str, Any], git_repo: Path, ancestor_ref: str, expected_release: str | None) -> dict[str, Any]:
    """Check the base_commit format, Halo membership, ancestry and release."""
    base_commit = manifest.get("base_commit")
    block: dict[str, Any] = {"value": base_commit, "errors": [], "facts": {}}
    if not isinstance(base_commit, str) or not BASE_COMMIT_RE.fullmatch(base_commit):
        block["errors"].append("base_commit must be 40 lowercase hex characters")
        return block
    if not git_is_ancestor(git_repo, base_commit, "halo/competition") and not git_is_ancestor(git_repo, base_commit, "origin/competition"):
        block["errors"].append("base_commit is not a commit on halo/competition")
    block["facts"]["is_ancestor_of_submitted_branch"] = git_is_ancestor(git_repo, base_commit, ancestor_ref)
    if not block["facts"]["is_ancestor_of_submitted_branch"]:
        block["errors"].append(f"base_commit is not an ancestor of {ancestor_ref}")
    release = git_release(git_repo, base_commit)
    block["facts"]["release"] = release
    if expected_release is not None and release.get("version") != expected_release:
        block["errors"].append(
            f"base_commit is Halo {release.get('version')} but the runs were made on {expected_release}; "
            "the organizer reruns the reproduce command on the release base_commit names"
        )
    return block


def validate_candidate(
    *,
    label: str,
    text: str,
    template: Any,
    template_label: str,
    git_repo: Path,
    ancestor_ref: str,
    expected_release: str | None,
    official_base: str | None,
) -> dict[str, Any]:
    """Validate one candidate manifest text; returns its machine-readable result."""
    result: dict[str, Any] = {"candidate": label, "ok": False, "errors": [], "warnings": []}
    try:
        manifest, parser = load_manifest_text(text, label)
    except Exception as exc:  # noqa: BLE001 - a parse failure is a validation result
        result["errors"].append({"level": ERROR, "path": "<parse>", "message": f"{type(exc).__name__}: {exc}"})
        result["parser"] = None
        return result
    result["parser"] = parser
    result["structural"] = compare_structure(manifest, template)
    result["semantic"] = check_semantics(manifest)
    result["base_commit"] = check_base_commit(manifest, git_repo, ancestor_ref, expected_release)
    if official_base:
        base_commit = manifest.get("base_commit")
        result["base_commit"]["facts"]["equals_official_1_3_1_base"] = base_commit == official_base
        result["base_commit"]["facts"]["official_1_3_1_base"] = official_base
    result["errors"] = [item for item in result["structural"] + result["semantic"] if item["level"] == ERROR]
    result["errors"].extend({"level": ERROR, "path": "base_commit", "message": message} for message in result["base_commit"]["errors"])
    result["warnings"] = [item for item in result["structural"] + result["semantic"] if item["level"] == WARNING]
    result["ok"] = not result["errors"]
    result["manifest_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    result["manifest"] = manifest
    result["template"] = template_label
    return result


def _candidate_from_spec(spec: str, git_repo: Path) -> tuple[str, str]:
    """Resolve `label::gitref::path` or `label::file::path` into (label, text)."""
    parts = spec.split("::")
    if len(parts) == 3 and parts[1] == "gitref":
        return parts[0], git_show(git_repo, parts[2], TEMPLATE_GIT_PATH)
    if len(parts) == 3 and parts[1] == "file":
        return parts[0], Path(parts[2]).read_text(encoding="utf-8")
    if len(parts) == 4 and parts[1] == "gitref":
        return parts[0], git_show(git_repo, parts[2], parts[3])
    raise SystemExit(f"candidate spec must be label::gitref::path or label::file::path, got {spec!r}")


def main(argv: list[str] | None = None) -> int:
    """Validate the requested candidates and write the machine-readable result."""
    parser = argparse.ArgumentParser(prog="validate_manifest", description=__doc__.splitlines()[0])
    parser.add_argument("--git-repo", type=Path, default=Path.cwd())
    parser.add_argument("--template-ref", default=TEMPLATE_REF)
    parser.add_argument("--ancestor-ref", default="hero/final-20261213")
    parser.add_argument("--expected-release", default=None)
    parser.add_argument("--official-base", default=None, help="the official 40-hex base commit for that release")
    parser.add_argument("--candidate", action="append", default=[], help="label::gitref::path or label::file::path")
    parser.add_argument("--candidate-dir", type=Path, default=None, help="validate every *.yaml under this directory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    git_repo = args.git_repo.resolve()
    template_text = git_show(git_repo, args.template_ref, TEMPLATE_GIT_PATH)
    template, template_parser = load_manifest_text(template_text, f"{args.template_ref}:{TEMPLATE_GIT_PATH}")
    template_label = f"{args.template_ref}:{TEMPLATE_GIT_PATH}"
    template_commit = subprocess.run(["git", "rev-parse", args.template_ref], cwd=str(git_repo), capture_output=True, text=True).stdout.strip()

    candidates: list[dict[str, Any]] = []
    specs = list(args.candidate)
    if args.candidate_dir is not None and args.candidate_dir.is_dir():
        for path in sorted(args.candidate_dir.glob("*.yaml")):
            specs.append(f"{path.name}::file::{path}")
    if not specs:
        specs = [
            f"template ({template_label})::gitref::{args.template_ref}::{TEMPLATE_GIT_PATH}",
            "origin/feat/thai-spatial-unified-rl-v2::gitref::origin/feat/thai-spatial-unified-rl-v2",
        ]

    for spec in specs:
        label, text = _candidate_from_spec(spec, git_repo)
        candidates.append(
            validate_candidate(
                label=label,
                text=text,
                template=template,
                template_label=template_label,
                git_repo=git_repo,
                ancestor_ref=args.ancestor_ref,
                expected_release=args.expected_release,
                official_base=args.official_base,
            )
        )

    reference: dict[str, Any] = {}
    if args.official_base:
        reference = {
            "official_base": args.official_base,
            "format_ok": bool(BASE_COMMIT_RE.fullmatch(args.official_base)),
            "is_commit_on_halo_competition": git_is_ancestor(git_repo, args.official_base, args.template_ref)
            or git_is_ancestor(git_repo, args.official_base, "origin/competition"),
            "is_ancestor_of_ancestor_ref": git_is_ancestor(git_repo, args.official_base, args.ancestor_ref),
            "release": git_release(git_repo, args.official_base),
        }

    payload = {
        "schema": "repro-manifest-validation/1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "template": {
            "ref": args.template_ref,
            "commit": template_commit,
            "path": TEMPLATE_GIT_PATH,
            "sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
            "parsed_with": template_parser,
        },
        "policy": {
            "keys": "exactly the template's keys at every mapping level; only `extra` may add names",
            "types": "each value keeps the template's type; null means a number or null unless the path is a bool/string",
            "track_roster": list(TRACK_MODELS),
            "partner_tracks": list(PARTNER_TRACKS),
            "hardware": list(HARDWARE_TYPES),
            "base_commit": "40 lowercase hex, a commit on halo/competition, ancestor of --ancestor-ref",
            "expected_release": args.expected_release,
            "official_base": args.official_base,
        },
        "reference_base": reference,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "template_commit": template_commit,
        "candidates": [
            {"candidate": item["candidate"], "ok": item["ok"], "errors": len(item["errors"]), "warnings": len(item["warnings"])}
            for item in candidates
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
