#!/usr/bin/env python3
"""Validate one hero submission manifest against Halo's official manifest template.

The official template lives on Halo's `competition` branch, not in this checkout, so extract it first:

    git show halo/competition:competition/submission.yaml > /tmp/official_template.yaml
    python3 competition/hero-20261213/submissions/validate_manifests.py \
        /tmp/official_template.yaml competition/hero-20261213/submissions/ft-hf/submission.yaml

Checks, for every template key at every depth:
  * present            - the key exists in the candidate;
  * type               - the candidate value has the template's YAML type (bool/int/float/str/list/dict/null);
  * no extra top-level keys (own names are allowed only inside `extra`);
  * every `extra` value is a string;
  * every list element has a scalar type (str or dict) where the template shows one.

A skeleton package carries the literal placeholder "pending" in fields a hero agent must fill. With
--skeleton those fields are reported as PLACEHOLDER instead of as a type error; they still fail --strict.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path}: not a YAML mapping")
    return payload


def yaml_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    raise AssertionError(f"unexpected YAML type {type(value).__name__}")


def template_type(template: Any, candidate: Any) -> str:
    """The template's type for a value; null/empty slots take the candidate's type (a fill slot)."""
    kind = yaml_type(template)
    if kind == "null":
        return yaml_type(candidate)
    if isinstance(template, list) and template and candidate:
        first = template[0]
        if isinstance(first, dict) and isinstance(candidate[0], dict):
            return f"list[{','.join(sorted(first))}]"
    if isinstance(template, list) and not candidate:
        return "list"
    return kind


def walk(template: Any, candidate: Any, path: str, rows: list[dict[str, Any]], *, skeleton: bool) -> None:
    template_kind = yaml_type(template)
    # `extra` is the one mapping the template opens to names of the participant's own.
    open_mapping = path == "extra" or path.endswith(".extra")

    if template_kind == "dict":
        if not isinstance(candidate, dict):
            rows.append(_row(path, "dict", True, False, f"candidate is {yaml_type(candidate)}"))
            return
        extra = [] if open_mapping else sorted(set(candidate) - set(template))
        missing = sorted(set(template) - set(candidate))
        rows.append(
            _row(
                path,
                "dict",
                True,
                not extra and not missing,
                "open mapping (own names allowed)" if open_mapping else (
                    "keys match" if not extra and not missing else f"missing={missing} extra={extra}"
                ),
            )
        )
        for key in template:
            child = f"{path}.{key}" if path else key
            if key not in candidate:
                rows.append(_row(child, yaml_type(template[key]), False, False, "missing key"))
                continue
            walk(template[key], candidate[key], child, rows, skeleton=skeleton)
        return

    if template_kind == "list":
        if not isinstance(candidate, list):
            rows.append(_row(path, "list", True, False, f"candidate is {yaml_type(candidate)}"))
            return
        rows.append(_row(path, "list", True, True, f"{len(candidate)} item(s)"))
        if not candidate:
            return
        item_template = template[0] if template else None
        for index, item in enumerate(candidate):
            if item_template is not None:
                walk(item_template, item, f"{path}[{index}]", rows, skeleton=skeleton)
        return

    expected = template_type(template, candidate)
    actual = yaml_type(candidate)
    if skeleton and isinstance(candidate, str) and candidate.strip().lower() == "pending":
        row = _row(path, expected, True, False, "PLACEHOLDER: fill before submitting")
        row["placeholder"] = True
        rows.append(row)
        return
    if expected == "null":
        rows.append(_row(path, expected, True, True, actual))
        return
    if expected != actual:
        rows.append(_row(path, expected, True, False, f"candidate is {actual}"))
        return
    if isinstance(candidate, float) and isinstance(template, float) and candidate != candidate:
        rows.append(_row(path, expected, True, False, "NaN"))
        return
    rows.append(_row(path, expected, True, True, actual))


def _row(path: str, expected: str, present: bool, valid: bool, note: str) -> dict[str, Any]:
    return {"key": path, "type": expected, "present": present, "valid": valid, "note": note}


def extra_values_are_strings(candidate: dict[str, Any]) -> tuple[bool, str]:
    extra = candidate.get("extra")
    if extra is None:
        return True, "no extra"
    if not isinstance(extra, dict):
        return False, f"extra is {yaml_type(extra)}"
    bad = {key: yaml_type(value) for key, value in extra.items() if not isinstance(value, str)}
    if bad:
        return False, f"non-string extra values: {bad}"
    return True, f"{len(extra)} string value(s)"


def required_sections_filled(candidate: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """The template's own instruction: sections 1-3 and 7 every track, 5 for ft-*, 6 if partner_tracks."""
    checks: list[tuple[str, bool, str]] = []
    track = candidate.get("track")
    ft = isinstance(track, str) and track.startswith("ft-")
    partner = candidate.get("partner_tracks") or []
    run = candidate.get("run") or {}
    result = candidate.get("result") or {}
    finetune = candidate.get("finetune") or {}

    checks.append(("track", isinstance(track, str) and bool(track.strip()), "non-empty string"))
    checks.append(("title", bool(str(candidate.get("title") or "").strip()), "non-empty string"))
    checks.append(("description", bool(str(candidate.get("description") or "").strip()), "non-empty string"))
    checks.append(("base_commit", _is_sha(candidate.get("base_commit")), "40 lowercase hex characters"))
    checks.append(("run.command", bool(str(run.get("command") or "").strip()), "non-empty string"))
    checks.append(("run.hardware", run.get("hardware") in {"H100", "H200", "B200", "B300", "RTX 6000 PRO"},
                   "one of the manifest's GPU names"))
    checks.append(("result.metric", bool(str(result.get("metric") or "").strip()), "non-empty string"))
    checks.append(("result.conditions", bool(str(result.get("conditions") or "").strip()), "non-empty string"))
    if ft:
        for field in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data"):
            checks.append((f"finetune.{field}", bool(str(finetune.get(field) or "").strip()), "non-empty string"))
    if partner:
        checks.append(("partner.used", bool(str((candidate.get("partner") or {}).get("used") or "").strip()),
                       "required when partner_tracks is not empty"))
    return checks


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(char in "0123456789abcdef" for char in value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("template", type=Path, help="official competition/submission.yaml from halo/competition")
    parser.add_argument("candidate", type=Path, help="the hero package's submission.yaml")
    parser.add_argument("--skeleton", action="store_true", help="accept the literal placeholder 'pending'")
    parser.add_argument("--strict", action="store_true", help="exit non-zero when any row is invalid")
    args = parser.parse_args(argv)

    template = load_yaml(args.template)
    candidate = load_yaml(args.candidate)

    rows: list[dict[str, Any]] = []
    walk(template, candidate, "", rows, skeleton=args.skeleton)  # type: ignore[arg-type]
    rows = [row for row in rows if row["key"]]  # drop the root row

    extra_ok, extra_note = extra_values_are_strings(candidate)
    checks = required_sections_filled(candidate)
    placeholders = [row for row in rows if row.get("placeholder")]
    invalid = [row for row in rows if not row["valid"] and not row.get("placeholder")]
    failed_checks = [name for name, ok, _ in checks if not ok]

    print(f"template : {args.template}")
    print(f"candidate: {args.candidate}")
    print(f"keys     : {len(rows)} template key/value pairs checked")
    print()
    print(f"{'key':<34} {'type':<22} {'present':<8} {'valid':<6} note")
    print("-" * 110)
    for row in rows:
        print(
            f"{row['key']:<34} {row['type']:<22} {str(row['present']):<8} {str(row['valid']):<6} {row['note']}"
        )
    print()
    print("extra values:", "OK" if extra_ok else "INVALID", f"({extra_note})")
    print()
    print(f"{'required section':<26} {'filled':<8} rule")
    print("-" * 90)
    for name, ok, rule in checks:
        print(f"{name:<26} {str(ok):<8} {rule}")
    print()
    placeholder_note = f", {len(placeholders)} placeholder(s) pending" if placeholders else ""
    print(
        f"SUMMARY: keys {'OK' if not invalid else 'MISMATCH'}{placeholder_note}, "
        f"extra {'OK' if extra_ok else 'INVALID'}, "
        f"required sections {'OK' if not failed_checks else 'MISSING ' + str(failed_checks)}"
    )
    if invalid:
        print("invalid rows:", [row["key"] for row in invalid])
    code = 0
    if args.strict and (invalid or not extra_ok or failed_checks):
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
