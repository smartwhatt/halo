"""Human-labeling QC interface for validator diagnostics.

The validator pipeline rejects and selects spatial QA candidates with ten ordered
stages; deciding whether those decisions are right needs a human looking at the image
next to the proposed question. `build` turns the candidate pool CSV plus the
per-candidate run artifacts into a self-contained static bundle (one preview per image,
one record per candidate with all ten stage decisions), `serve` runs the bundle behind a
stdlib HTTP server that appends human labels to `labels.jsonl`, and `export` writes the
CSV `scripts/validator_metrics.py` consumes.

    python -m scripts.validator_qc build --csv "qc_comparison_ratings (3).csv" \
        --out data/qc_validator --run baseline_glm_6=data/vlm_ablation_glm/candidates_6 \
        --run contract_6=data/vlm_variant_contract \
        --image-index data/vlm_pilot/pilot_images.jsonl
    python -m scripts.validator_qc serve --bundle data/qc_validator --port 8770
    python -m scripts.validator_qc export --bundle data/qc_validator --out labels.csv

A candidate record merged from a run artifact carries every stage decision, rejection
code, critic dimension and blind-solver answer. A row with no matching artifact (an
older pipeline revision, or a CSV-only pool) still builds: each stage it cannot record
is marked `not_recorded` with the reason, so the reviewer sees a documented placeholder
instead of a guessed verdict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, ImageOps

from thai_spatial.vlm.funnel import (
    STAGE_LABELS,
    STAGE_ORDER,
    Stage,
    classify_code,
    recoverability,
)

# The embedded one-page HTML keeps its CSS/JS lines unwrapped on purpose.
# ruff: noqa: E501

#: Default port for the label server; the task asks for an unused port around 8770.
DEFAULT_PORT = 8770
CANDIDATES_FILE = "candidates.json"
MANIFEST_FILE = "manifest.json"
LABELS_FILE = "labels.jsonl"
INDEX_FILE = "index.html"
README_FILE = "README.md"
PREVIEW_DIR = "images"
#: Longest side of the image preview written into the bundle.
PREVIEW_PIXELS = 1400
PREVIEW_QUALITY = 88
#: Largest request body the label endpoint accepts.
MAX_LABEL_BYTES = 1_000_000
#: Longest free-form note the label endpoint accepts.
MAX_NOTES_CHARS = 8000

STATUS_VALUES = ("selected", "rejected", "image_rejected")
VERDICT_VALUES = ("correct", "incorrect", "unsure")
AMBIGUOUS_VALUES = ("yes", "no")
THAI_QUALITY_VALUES = (1, 2, 3, 4, 5)
DIFFICULTY_VALUES = ("easy", "medium", "hard")
TRI_STATE_VALUES = ("yes", "no")

CSV_REQUIRED_COLUMNS = (
    "pair_id",
    "image_id",
    "new_question",
    "new_answer_th",
    "status",
    "difficulty_band",
    "task_type",
)

#: Columns of the exported label CSV (the join `scripts/validator_metrics.py` reads).
EXPORT_FIELDS = (
    "candidate_id",
    "pair_id",
    "qa_id",
    "image_id",
    "config",
    "status",
    "question",
    "answer_th",
    "answer_symbolic",
    "difficulty_declared",
    "task_type",
    "domain",
    "verdict",
    "ambiguous",
    "thai_quality",
    "actual_difficulty",
    "grounding_ok",
    "reference_ok",
    "notes",
    "updated_at",
    "automated_status",
    "automated_deciding_stage",
    "automated_stage_codes",
    "automated_rejection_reasons",
    "solver_agreement",
    "solver_confidence",
    "critic_overall_pass",
    "critic_mean_score",
    "critic_failed_dimensions",
    "difficulty_supported_band",
    "difficulty_accepted",
    "answer_contract_clean",
    "cost_usd",
)

_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_WHITESPACE_RE = re.compile(r"\s+")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

#: Short explanation for structural/skill codes that carry no artifact prose.
_STRUCTURAL_REASONS = {
    "missing_operation_steps": "the question carries no operation steps",
    "existence_question": "an existence question is a recognition task, not spatial reasoning",
    "recognition_only": "the operation chain only recognizes entities",
    "unconstrained_counting": "the count has no spatial constraint or grouping",
    "answer_leakage": "the natural answer is spelled out in the question",
    "tautological": "both sides of the either/or question ask the same thing",
    "skill_not_requested": "the question's spatial skill is outside the requested skill set",
    "skill_not_supported_by_any_requested": "no requested skill supports the question's spatial skill",
}


@dataclass(frozen=True, kw_only=True)
class RunArtifacts:
    """One configuration's candidate artifact: every candidate plus image-level rejections."""

    label: str
    candidates_path: Path
    candidates: tuple[dict[str, Any], ...]
    by_key: Mapping[tuple[str, str], tuple[dict[str, Any], ...]]
    image_rejections: Mapping[str, dict[str, Any]]
    capabilities: Mapping[str, bool]


# ---------------------------------------------------------------------------
# Small value helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    """UTC timestamp the label log and bundle manifest record."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _text(value: object) -> str:
    """A scalar field as stripped text; empty for a missing or structured value."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return ""


def _optional_text(value: object) -> str | None:
    text = _text(value)
    return text or None


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _string_list(value: object) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _boolean(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_question(value: object) -> str:
    """Whitespace-normalized question text used to join CSV rows to candidate artifacts."""
    return _WHITESPACE_RE.sub(" ", _text(value)).strip()


def _parse_json_cell(value: object) -> tuple[Any, str | None]:
    """Parse a JSON-valued CSV cell; return the value (None when empty) and an error note."""
    text = _text(value)
    if not text or text == "—":
        return None, None
    try:
        return json.loads(text), None
    except json.JSONDecodeError as error:
        return None, f"unparseable JSON cell ({error.msg})"


def _json_cell(value: object) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _safe_stem(value: str) -> str:
    stem = _UNSAFE_STEM_CHARS.sub("_", value).strip("._")
    return stem or "candidate"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line; a malformed line fails loud with its line number."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# Candidate pool and run artifacts
# ---------------------------------------------------------------------------


def load_pool(path: Path) -> list[dict[str, str]]:
    """Read the candidate pool CSV and validate its rows and required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"{path}: candidate pool CSV not found")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        missing = [column for column in CSV_REQUIRED_COLUMNS if column not in columns]
        if missing:
            raise ValueError(f"{path}: candidate pool CSV lacks required columns: {', '.join(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"{path}: candidate pool CSV holds no rows")
    seen: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        candidate_id = _text(row.get("pair_id"))
        if not candidate_id:
            raise ValueError(f"{path}:{line_number}: empty pair_id")
        if candidate_id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate pair_id {candidate_id!r}")
        seen.add(candidate_id)
        status = _text(row.get("status"))
        if status not in STATUS_VALUES:
            raise ValueError(f"{path}:{line_number}: status {status!r} is not one of {', '.join(STATUS_VALUES)}")
    return rows


def _parse_run_spec(spec: str) -> tuple[str, Path]:
    """Split one `LABEL=PATH` run argument; PATH may be a run directory or a JSONL file."""
    label, separator, raw_path = spec.partition("=")
    label = label.strip()
    path = raw_path.strip()
    if not separator or not label or not path:
        raise ValueError(f"--run {spec!r} must be LABEL=DIR (a run directory or its vlm_candidates.jsonl)")
    return label, Path(path)


def _stage_evidence(stage: Stage, record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The artifact block that decided one stage for one candidate, or None when absent."""
    if record is None:
        return None
    critic = _mapping(record.get("critic"))
    dimensions = _mapping(critic.get("dimensions"))
    solver = _mapping(record.get("solver_answer"))
    verification = _mapping(record.get("verification"))
    if stage is Stage.GENERATION:
        return {
            "candidate_index": record.get("candidate_index"),
            "candidates_generated": record.get("candidates_generated"),
        }
    if stage is Stage.ANSWER_CONTRACT:
        block = _mapping(record.get("answer_contract"))
        return dict(block) if block else None
    if stage is Stage.DIFFICULTY:
        axes = _mapping(record.get("difficulty_axes"))
        if not axes:
            return None
        return {
            "declared_band": axes.get("declared_band") or record.get("difficulty_band"),
            "supported_band": axes.get("supported_band"),
            "accepted": axes.get("accepted"),
            "blocking_codes": _string_list(axes.get("blocking_codes")),
            "policy_version": axes.get("policy_version"),
            "axes": _mapping(axes.get("axes")),
        }
    if stage is Stage.SPATIAL_SKILL:
        if record.get("operation_steps") is None and not record.get("task_type"):
            return None
        return {
            "requested_skill": record.get("requested_skill"),
            "requested_difficulty": record.get("requested_difficulty"),
            "task_type": record.get("task_type"),
            "reasoning_primitives": _string_list(record.get("reasoning_primitives")),
            "operation_steps": record.get("operation_steps") or [],
        }
    if stage is Stage.THAI_LINGUISTIC:
        dimension = _mapping(dimensions.get("thai_quality"))
        return dict(dimension) if dimension else None
    if stage is Stage.SOLVER:
        runs = verification.get("solver_runs")
        if not solver and not verification and not record.get("agreement"):
            return None
        return {
            "agreement": record.get("agreement"),
            "answer_th": solver.get("answer_th"),
            "answer_symbolic": solver.get("answer_symbolic"),
            "confidence": _number(solver.get("confidence")),
            "reasoning_th": solver.get("reasoning_th"),
            "ambiguity_flags": _string_list(solver.get("ambiguity_flags")),
            "verification_accepted": verification.get("accepted"),
            "escalation_reason": verification.get("escalation_reason"),
            "solver_runs": runs if isinstance(runs, list) else [],
        }
    if stage is Stage.ENTITY_REFERENCE:
        reference = _mapping(record.get("reference_grounding"))
        crosscheck = _mapping(record.get("crosscheck"))
        if not reference and not crosscheck:
            return None
        return {"reference_grounding": reference, "crosscheck": crosscheck}
    if stage is Stage.AMBIGUITY:
        sources: dict[str, Any] = {}
        flags = _string_list(solver.get("ambiguity_flags"))
        if flags:
            sources["solver_ambiguity_flags"] = flags
        evidence = verification.get("ambiguity_evidence")
        if evidence:
            sources["verification_ambiguity_evidence"] = evidence
        dimension = _mapping(dimensions.get("ambiguity"))
        if dimension:
            sources["critic_ambiguity"] = dict(dimension)
        return sources or None
    if stage is Stage.CRITIC:
        if not critic:
            return None
        mean_score = _mean(
            [value for value in (_number(item.get("score")) for item in dimensions.values()) if value is not None]
        )
        return {
            "overall_pass": critic.get("overall_pass"),
            "rejection_codes": _string_list(critic.get("rejection_codes")),
            "mean_score": mean_score,
            "failed_dimensions": [
                str(name) for name, item in dimensions.items() if _boolean(_mapping(item).get("passed")) is False
            ],
            "dimensions": {str(name): _mapping(item) for name, item in dimensions.items()},
        }
    if stage is Stage.SELECTION:
        return {
            "status": record.get("status"),
            "candidate_index": record.get("candidate_index"),
            "candidates_generated": record.get("candidates_generated"),
            "scores": _mapping(record.get("scores")),
        }
    return None


def _run_capabilities(records: Sequence[dict[str, Any]]) -> dict[str, bool]:
    """Which stages this run's artifact actually records, per stage value."""
    capabilities: dict[str, bool] = {}
    for stage in STAGE_ORDER:
        recorded = any(_stage_evidence(stage, record) is not None for record in records)
        if not recorded:
            recorded = any(
                classify_code(code) is stage
                for record in records
                for code in _string_list(record.get("rejection_codes"))
            )
        capabilities[stage.value] = recorded
    capabilities[Stage.GENERATION.value] = True
    capabilities[Stage.SELECTION.value] = True
    return capabilities


def load_run_artifacts(label: str, path: Path) -> RunArtifacts:
    """Load one run's candidate artifact plus its image-level rejections."""
    candidates_path = path / "vlm_candidates.jsonl" if path.is_dir() else path
    if not candidates_path.is_file():
        raise FileNotFoundError(
            f"run {label!r}: {candidates_path} not found; pass --run {label}=<run dir or vlm_candidates.jsonl>"
        )
    candidates = tuple(_read_jsonl(candidates_path))
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in candidates:
        key = (_text(record.get("image_id")), _normalize_question(record.get("question_th")))
        by_key.setdefault(key, []).append(record)
    image_rejections: dict[str, dict[str, Any]] = {}
    rejections_path = candidates_path.parent / "vlm_image_rejections.jsonl"
    if rejections_path.is_file():
        for record in _read_jsonl(rejections_path):
            image_id = _text(record.get("image_id"))
            if image_id:
                image_rejections[image_id] = record
    return RunArtifacts(
        label=label,
        candidates_path=candidates_path,
        candidates=candidates,
        by_key={key: tuple(value) for key, value in by_key.items()},
        image_rejections=image_rejections,
        capabilities=_run_capabilities(candidates),
    )


def _candidate_config(row: Mapping[str, str]) -> str:
    """The configuration label of one pool row (image-level rows carry it only in the id)."""
    config = _text(row.get("config"))
    if config:
        return config
    pair_id = _text(row.get("pair_id"))
    prefix = pair_id.split("::", 1)[0] if "::" in pair_id else ""
    return prefix


def _match_candidate(run: RunArtifacts, row: Mapping[str, str]) -> tuple[dict[str, Any] | None, str | None]:
    """Join one pool row to its candidate record by image id and question, preferring the status."""
    key = (_text(row.get("image_id")), _normalize_question(row.get("new_question")))
    matches = list(run.by_key.get(key, ()))
    if not matches:
        return None, None
    if len(matches) > 1:
        status = _text(row.get("status"))
        same_status = [record for record in matches if _text(record.get("status")) == status]
        if len(same_status) == 1:
            return same_status[0], "image_question_status"
    matched_by = "image_question" if len(matches) == 1 else "image_question_first"
    return matches[0], matched_by


# ---------------------------------------------------------------------------
# Image previews
# ---------------------------------------------------------------------------


class ImageResolver:
    """Resolve one pool image id to a readable file from artifact paths, indexes and roots."""

    def __init__(self, *, roots: Sequence[Path], indexes: Sequence[Path]) -> None:
        self._roots = [root for root in roots]
        self._indexes: list[tuple[Path, dict[str, dict[str, Any]]]] = []
        for path in indexes:
            rows = _read_jsonl(path)
            self._indexes.append(
                (path.parent, {_text(row.get("image_id")): row for row in rows if _text(row.get("image_id"))})
            )
        self._cache: dict[str, tuple[Path | None, str | None, dict[str, Any]]] = {}

    def resolve(self, image_id: str, hints: Sequence[str | None]) -> tuple[Path | None, str | None, dict[str, Any]]:
        """Return (path, missing reason, index image record) for one image id."""
        if image_id in self._cache:
            return self._cache[image_id]
        tried: list[str] = []
        for hint in hints:
            text = _text(hint)
            if not text:
                continue
            path = Path(text)
            tried.append(text)
            if path.is_file():
                result = (path, None, self._image_record(image_id))
                self._cache[image_id] = result
                return result
        for base, rows in self._indexes:
            row = rows.get(image_id)
            if not row:
                continue
            for field in ("thumb", "full"):
                value = _text(row.get(field))
                if not value:
                    continue
                for candidate in (base / value, Path(value)):
                    tried.append(str(candidate))
                    if candidate.is_file():
                        result = (candidate, None, _mapping(row.get("image")))
                        self._cache[image_id] = result
                        return result
        for root in self._roots:
            for sub in ("", "images", "full"):
                for suffix in _IMAGE_SUFFIXES:
                    candidate = root / sub / f"{image_id}{suffix}"
                    tried.append(str(candidate))
                    if candidate.is_file():
                        result = (candidate, None, self._image_record(image_id))
                        self._cache[image_id] = result
                        return result
        reason = (
            "no readable image found; tried: " + ", ".join(dict.fromkeys(tried)) if tried else "no image path recorded"
        )
        result = (None, reason, self._image_record(image_id))
        self._cache[image_id] = result
        return result

    def _image_record(self, image_id: str) -> dict[str, Any]:
        for _base, rows in self._indexes:
            if image_id in rows:
                return _mapping(rows[image_id].get("image"))
        return {}


def _write_preview(source: Path, target: Path, pixels: int, quality: int) -> None:
    """Write a bounded JPEG preview of one image; raises when the source cannot be read."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as picture:
        preview = ImageOps.exif_transpose(picture).convert("RGB")
        preview.thumbnail((pixels, pixels))
        preview.save(target, "JPEG", quality=quality)


# ---------------------------------------------------------------------------
# Stage decisions
# ---------------------------------------------------------------------------


def _rejection_profile(
    record: Mapping[str, Any] | None,
    *,
    status: str,
    image_rejection: Mapping[str, Any] | None,
) -> tuple[list[str], Stage | None]:
    """The codes that decide one candidate and the earliest funnel stage among them."""
    if status == "image_rejected":
        code = _text(_mapping(image_rejection).get("code")) or "image_rejected"
        return [code], classify_code(code) or Stage.GENERATION
    codes = _string_list(_mapping(record).get("rejection_codes"))
    if not codes and status == "rejected":
        codes = ["not_selected"]
    stages = [stage for stage in (classify_code(code) for code in codes) if stage is not None]
    deciding = min(stages, key=STAGE_ORDER.index) if stages else None
    return codes, deciding


def _recovery_text(code: str) -> dict[str, Any]:
    try:
        recovery = recoverability(code)
    except (ValueError, TypeError):
        return {"recoverable": None, "action": "", "wording_repairable": False}
    return {
        "recoverable": recovery.recoverable,
        "action": recovery.action,
        "wording_repairable": recovery.wording_repairable,
    }


def _finding_detail(findings: object, code: str) -> str:
    """The artifact prose behind one `family:code` finding, "" when the artifact has none."""
    base = code.split(":", 1)[1] if ":" in code else code
    for finding in findings if isinstance(findings, list) else []:
        entry = _mapping(finding)
        entry_code = _text(entry.get("code"))
        if entry_code in (base, code):
            return _text(entry.get("detail")) or _text(entry.get("reason"))
    return ""


def _critic_dimension(record: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    return _mapping(_mapping(_mapping(record).get("critic")).get("dimensions")).get(name) or {}


def _stage_reason(
    stage: Stage,
    decision: str,
    *,
    codes: Sequence[str],
    evidence: Mapping[str, Any] | None,
    record: Mapping[str, Any] | None,
    image_rejection: Mapping[str, Any] | None,
    deciding_stage: Stage | None,
) -> str:
    """The human-readable mechanism behind one stage decision."""
    block = evidence or {}
    if decision == "not_recorded":
        if record is None:
            return "no candidate artifact was merged for this row; run `build --run LABEL=DIR` with the run's vlm_candidates.jsonl to record this stage"
        return f"the artifact revision does not record the {STAGE_LABELS[stage]} stage for this candidate"
    if decision == "not_reached":
        earlier = STAGE_LABELS[deciding_stage] if deciding_stage is not None else "an earlier stage"
        return f"the validator rejected the candidate earlier at {earlier}"
    if decision == "unresolved":
        return "the artifact carries rejection codes that no validation stage maps"
    if decision == "rejected":
        if stage is Stage.GENERATION:
            if image_rejection is not None:
                return _text(image_rejection.get("detail")) or f"the image was rejected at generation ({codes[0]})"
            return (
                _text(_mapping(_mapping(record).get("scores")).get("record_invalid"))
                or "generation or schema validation failed"
            )
        if stage is Stage.ANSWER_CONTRACT:
            contract = _mapping(_mapping(record).get("answer_contract"))
            details = [
                _finding_detail(contract.get("findings"), code) or _text(contract.get("roundtrip_detail"))
                for code in codes
            ]
            return "answer contract rejected: " + "; ".join(dict.fromkeys(item for item in details if item))
        if stage is Stage.DIFFICULTY:
            axes = _mapping(_mapping(record).get("difficulty_axes"))
            declared = _text(axes.get("declared_band")) or _text(_mapping(record).get("difficulty_band"))
            supported = _text(axes.get("supported_band"))
            structural = _mapping(_mapping(axes.get("axes")).get("structural"))
            justification = _text(structural.get("justification")) or _text(
                _mapping(record).get("scores", {}).get("difficulty")
            )
            pieces = [
                f"declared {declared}" if declared else "",
                f"supported {supported}" if supported else "",
                justification,
            ]
            return "difficulty policy rejected: " + " · ".join(piece for piece in pieces if piece)
        if stage is Stage.SPATIAL_SKILL:
            details = [_STRUCTURAL_REASONS.get(code.rsplit(":", 1)[-1], code.rsplit(":", 1)[-1]) for code in codes]
            return "spatial skill / structure rejected: " + "; ".join(dict.fromkeys(item for item in details if item))
        if stage is Stage.THAI_LINGUISTIC:
            dimension = _critic_dimension(record, "thai_quality")
            return _text(dimension.get("reason")) or "the critic rejected Thai linguistic quality"
        if stage is Stage.SOLVER:
            return _solver_reason(record, codes)
        if stage is Stage.ENTITY_REFERENCE:
            reference = _mapping(_mapping(record).get("reference_grounding"))
            findings = [
                _text(_mapping(item).get("detail"))
                for item in reference.get("findings") or []
                if isinstance(item, dict)
            ]
            crosscheck = _mapping(_mapping(record).get("crosscheck"))
            reason = _text(crosscheck.get("reason"))
            joined = "; ".join(item for item in dict.fromkeys([*findings, reason]) if item)
            return "entity/reference disagreement: " + joined if joined else "entity/reference disagreement"
        if stage is Stage.AMBIGUITY:
            flags = _string_list(_mapping(block.get("solver_ambiguity_flags")))
            critic = _text(_mapping(block.get("critic_ambiguity")).get("reason"))
            pieces = []
            if flags:
                pieces.append("solver ambiguity flags: " + ", ".join(flags))
            evidence_flags = [
                _text(item) for item in block.get("verification_ambiguity_evidence") or [] if _text(item)
            ]
            if evidence_flags:
                pieces.append("; ".join(evidence_flags))
            if critic:
                pieces.append(critic)
            return (
                "ambiguity rejected: " + " · ".join(pieces)
                if pieces
                else "the validator flagged the question as ambiguous"
            )
        if stage is Stage.CRITIC:
            dimensions = _mapping(block.get("dimensions"))
            failed = [
                f"{name} ({_text(_mapping(item).get('reason'))})"
                for name, item in dimensions.items()
                if _boolean(_mapping(item).get("passed")) is False
            ]
            if failed:
                return "critic failed " + "; ".join(failed)
            return "the critic's overall verdict is fail"
        if stage is Stage.SELECTION:
            if record is None:
                return "the CSV records status rejected but carries no rejection codes or per-stage evidence (merge the run's artifact for the mechanism)"
            return "the candidate passed every gate but was not selected by the final diversity/tier policy"
    if decision == "passed":
        if not block and stage not in (Stage.GENERATION, Stage.SELECTION):
            return f"passed to a later stage (the artifact records no per-candidate {STAGE_LABELS[stage]} evidence)"
        if stage is Stage.GENERATION:
            return "the candidate generated and parsed into a candidate record"
        if stage is Stage.ANSWER_CONTRACT:
            expected = ", ".join(_string_list(_mapping(block).get("expected_answer_types"))) or "the expected type"
            return f"answer contract clean (expected {expected}; round-trip ok)"
        if stage is Stage.DIFFICULTY:
            supported = _text(block.get("supported_band"))
            return (
                f"difficulty axes accept the declared band (supported {supported})"
                if supported
                else "difficulty axes accept the declared band"
            )
        if stage is Stage.SPATIAL_SKILL:
            requested = _text(block.get("requested_skill")) or "none"
            served = _text(block.get("task_type")) or "unknown"
            return f"requested skill {requested} served as {served}"
        if stage is Stage.THAI_LINGUISTIC:
            score = _number(block.get("score"))
            return (
                f"critic Thai quality passed (score {score:g})" if score is not None else "critic Thai quality passed"
            )
        if stage is Stage.SOLVER:
            agreement = _text(block.get("agreement")) or "unrecorded"
            confidence = _number(block.get("confidence"))
            suffix = f" (confidence {confidence:g})" if confidence is not None else ""
            return f"blind solver {agreement}{suffix}"
        if stage is Stage.ENTITY_REFERENCE:
            crosscheck = _mapping(block.get("crosscheck"))
            if crosscheck:
                checked = _boolean(crosscheck.get("checked"))
                passed = _boolean(crosscheck.get("passed"))
                if checked is True and passed is True:
                    return "deterministic cross-check passed"
                if checked is False:
                    return (
                        "no scene graph to cross-check (" + (_text(crosscheck.get("reason")) or "not applicable") + ")"
                    )
            return "entity references consistent"
        if stage is Stage.AMBIGUITY:
            return "no ambiguity flagged by the solver or critic"
        if stage is Stage.CRITIC:
            mean_score = _number(block.get("mean_score"))
            return f"critic passed every axis (mean {mean_score:g})" if mean_score is not None else "critic passed"
        if stage is Stage.SELECTION:
            return "selected by the validator policy"
    return ""


def _solver_reason(record: Mapping[str, Any] | None, codes: Sequence[str]) -> str:
    """Why the solver stage rejected a candidate (disagreement, failure, low confidence)."""
    data = _mapping(record)
    solver = _mapping(data.get("solver_answer"))
    if "solver_failed" in codes or "secondary_solver_failed" in codes:
        return "the blind solver call failed"
    if "solver_disagreement" in codes or "secondary_solver_disagreement" in codes:
        expected = _mapping(data.get("answer_symbolic"))
        answered = _mapping(solver.get("answer_symbolic"))
        return f"expected {_describe_symbolic(expected)} but the blind solver answered {_describe_symbolic(answered)}"
    if "solver_low_confidence" in codes or "secondary_solver_low_confidence" in codes:
        confidence = _number(solver.get("confidence"))
        return (
            f"the blind solver's confidence {confidence:g} is below the policy threshold"
            if confidence is not None
            else "the blind solver's confidence is below the policy threshold"
        )
    if "solver_ambiguity" in codes or "secondary_solver_ambiguity" in codes:
        flags = _string_list(solver.get("ambiguity_flags"))
        return "solver ambiguity flags: " + ", ".join(flags) if flags else "the blind solver flagged ambiguity"
    return "the blind solver did not verify the candidate"


def _describe_symbolic(answer: Mapping[str, Any]) -> str:
    if not answer:
        return "no answer"
    answer_type = _text(answer.get("type")) or "unknown"
    value = answer.get("value")
    return f"{answer_type}={value}"


def build_stages(
    record: Mapping[str, Any] | None,
    *,
    status: str,
    capabilities: Mapping[str, bool],
    image_rejection: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[str], Stage | None]:
    """One decision row for every ordered validation stage, plus the deciding profile."""
    codes, deciding_stage = _rejection_profile(record, status=status, image_rejection=image_rejection)
    stages: list[dict[str, Any]] = []
    deciding_index = STAGE_ORDER.index(deciding_stage) if deciding_stage is not None else None
    for index, stage in enumerate(STAGE_ORDER):
        stage_codes = [code for code in codes if classify_code(code) is stage]
        evidence = _stage_evidence(stage, record)
        capable = bool(capabilities.get(stage.value, False))
        decision = "not_recorded"
        if stage_codes:
            decision = "rejected"
        elif status == "image_rejected":
            decision = "not_reached"
        elif record is None:
            if stage is Stage.SELECTION:
                decision = "passed" if status == "selected" else "rejected"
            else:
                decision = "not_recorded"
        elif status == "selected":
            reached = stage in (Stage.GENERATION, Stage.SELECTION) or evidence is not None or capable
            decision = "passed" if reached else "not_recorded"
        elif deciding_index is None:
            decision = "rejected" if stage is Stage.SELECTION else "unresolved" if codes else "not_recorded"
        elif index < deciding_index:
            decision = "passed" if evidence is not None or capable else "not_recorded"
        elif index == deciding_index:
            decision = "rejected"
        else:
            decision = "not_reached"
        reason = _stage_reason(
            stage,
            decision,
            codes=stage_codes,
            evidence=evidence,
            record=record,
            image_rejection=image_rejection,
            deciding_stage=deciding_stage,
        )
        stages.append(
            {
                "stage": stage.value,
                "label": STAGE_LABELS[stage],
                "decision": decision,
                "codes": stage_codes,
                "reason": reason,
                "evidence": evidence,
            }
        )
    return stages, codes, deciding_stage


def _critic_summary(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    critic = _mapping(_mapping(record).get("critic"))
    if not critic:
        return None
    dimensions = _mapping(critic.get("dimensions"))
    scores = [
        value for value in (_number(_mapping(item).get("score")) for item in dimensions.values()) if value is not None
    ]
    return {
        "overall_pass": _boolean(critic.get("overall_pass")),
        "rejection_codes": _string_list(critic.get("rejection_codes")),
        "mean_score": _mean(scores),
        "failed_dimensions": [
            str(name) for name, item in dimensions.items() if _boolean(_mapping(item).get("passed")) is False
        ],
        "dimensions": {
            str(name): {
                "passed": _boolean(_mapping(item).get("passed")),
                "score": _number(_mapping(item).get("score")),
                "reason": _text(_mapping(item).get("reason")),
            }
            for name, item in dimensions.items()
        },
    }


def _solver_summary(record: Mapping[str, Any] | None, row: Mapping[str, str]) -> dict[str, Any] | None:
    solver = _mapping(_mapping(record).get("solver_answer"))
    if not solver:
        parsed, error = _parse_json_cell(row.get("solver_answer"))
        solver = _mapping(parsed)
        if not solver:
            if error is None:
                return None
            return {"parse_error": error}
    verification = _mapping(_mapping(record).get("verification"))
    runs = verification.get("solver_runs")
    return {
        "agreement": _text(_mapping(record).get("agreement")) or None,
        "answer_th": _text(solver.get("answer_th")),
        "answer_symbolic": solver.get("answer_symbolic"),
        "confidence": _number(solver.get("confidence")),
        "reasoning_th": _text(solver.get("reasoning_th")),
        "ambiguity_flags": _string_list(solver.get("ambiguity_flags")),
        "referenced_entities": _mapping(solver.get("referenced_entities")),
        "verification": {
            "accepted": _boolean(verification.get("accepted")),
            "escalation_reason": _text(verification.get("escalation_reason")) or None,
            "critic_passed": _boolean(verification.get("critic_passed")),
        }
        if verification
        else None,
        "runs": [
            {
                "role": _text(_mapping(run).get("role")),
                "model": _text(_mapping(run).get("model")),
                "agreement": _text(_mapping(run).get("agreement")),
                "agreement_reason": _text(_mapping(run).get("agreement_reason")),
                "answer_th": _text(_mapping(run).get("answer_th")),
                "confidence": _number(_mapping(run).get("confidence")),
            }
            for run in (runs if isinstance(runs, list) else [])
            if isinstance(run, dict)
        ],
    }


def _difficulty_summary(record: Mapping[str, Any] | None, row: Mapping[str, str]) -> dict[str, Any]:
    axes = _mapping(_mapping(record).get("difficulty_axes"))
    declared = _text(axes.get("declared_band")) or _text(row.get("difficulty_band"))
    supported = _text(axes.get("supported_band"))
    summary: dict[str, Any] = {
        "declared": declared or None,
        "supported": supported or None,
        "accepted": _boolean(axes.get("accepted")),
        "requested_tier": _text(_mapping(record).get("requested_difficulty")) or None,
        "requested_skill": _text(_mapping(record).get("requested_skill")) or None,
        "blocking_codes": _string_list(axes.get("blocking_codes")),
        "axes": _mapping(axes.get("axes")),
    }
    if not axes:
        summary["note"] = "the CSV declares the band; no difficulty-axis artifact was merged"
    return summary


def _cost_usd(record: Mapping[str, Any] | None) -> float | None:
    """Per-candidate verification spend (solver + critic); generation cost is image-scoped."""
    data = _mapping(record)
    solver = _number(data.get("solver_cost_usd"))
    critic = _number(data.get("critic_cost_usd"))
    if solver is None and critic is None:
        return None
    return round((solver or 0.0) + (critic or 0.0), 6)


# ---------------------------------------------------------------------------
# Bundle build
# ---------------------------------------------------------------------------


def _stratified_sample(
    rows: Sequence[Mapping[str, str]], *, limit: int | None, seed: int
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Stratify the pool by (config, status), then sample proportionally when limited."""
    pool = [dict(row) for row in rows]
    strata: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in pool:
        key = (_candidate_config(row) or "(image-level)", _text(row.get("status")))
        strata.setdefault(key, []).append(row)
    rng = random.Random(seed)
    ordered_keys = sorted(strata)
    shuffled = {key: strata[key] for key in ordered_keys}
    for key in ordered_keys:
        rng.shuffle(shuffled[key])
    if limit is None or limit >= len(pool):
        quotas = {key: len(values) for key, values in shuffled.items()}
        selected_count = len(pool)
    elif limit <= len(ordered_keys):
        quotas = {key: 0 for key in ordered_keys}
        for key in ordered_keys[:limit]:
            quotas[key] = 1
        selected_count = limit
    else:
        quotas = {key: 1 for key in ordered_keys}
        remaining = limit - len(ordered_keys)
        sizes = {key: len(values) for key, values in shuffled.items()}
        total = sum(sizes.values())
        fractions: list[tuple[float, str]] = []
        for key in ordered_keys:
            ideal = remaining * sizes[key] / total
            base = int(ideal)
            quotas[key] += min(base, sizes[key] - 1)
            fractions.append((ideal - base, key))
        left = limit - sum(quotas.values())
        fractions.sort(key=lambda item: (-item[0], item[1]))
        while left > 0:
            progressed = False
            for _fraction, key in fractions:
                if left <= 0:
                    break
                if quotas[key] < sizes[key]:
                    quotas[key] += 1
                    left -= 1
                    progressed = True
            if not progressed:
                break
        selected_count = sum(quotas.values())
    picked = {key: shuffled[key][: quotas[key]] for key in ordered_keys}
    sample: list[dict[str, str]] = []
    positions = {key: 0 for key in ordered_keys}
    while len(sample) < selected_count:
        progressed = False
        for key in ordered_keys:
            if positions[key] < len(picked[key]):
                sample.append(picked[key][positions[key]])
                positions[key] += 1
                progressed = True
                if len(sample) >= selected_count:
                    break
        if not progressed:
            break
    report = {
        "requested_limit": limit,
        "seed": seed,
        "pool_size": len(pool),
        "selected": len(sample),
        "strata": {
            f"{config} / {status}": {"pool": len(values), "selected": quotas[(config, status)]}
            for (config, status), values in sorted(strata.items())
        },
    }
    return sample, report


def _image_bundle_entry(
    *,
    image_id: str,
    hints: Sequence[str | None],
    resolver: ImageResolver,
    previews_dir: Path,
    pixels: int,
) -> dict[str, Any]:
    """Resolve, preview and describe one pool image (shared by every candidate of that image)."""
    source, missing_reason, image_record = resolver.resolve(image_id, hints)
    entry: dict[str, Any] = {
        "preview": None,
        "source": str(source) if source is not None else None,
        "missing_reason": missing_reason,
        "license": _text(_mapping(image_record.get("license")).get("id")),
        "attribution": _text(_mapping(image_record.get("attribution")).get("author")),
        "source_url": _text(image_record.get("source_url")),
    }
    if source is None:
        return entry
    target = previews_dir / f"{_safe_stem(image_id)}.jpg"
    try:
        if not target.is_file():
            _write_preview(source, target, pixels, PREVIEW_QUALITY)
    except OSError as error:
        entry["missing_reason"] = f"image could not be read ({error}); source {source}"
        return entry
    entry["preview"] = f"{PREVIEW_DIR}/{target.name}"
    return entry


def build_candidate_record(
    row: Mapping[str, str],
    *,
    runs: Mapping[str, RunArtifacts],
    resolver: ImageResolver,
    previews_dir: Path,
    image_cache: dict[str, dict[str, Any]],
    pixels: int,
) -> dict[str, Any]:
    """Merge one CSV pool row with its candidate artifact into one bundle record."""
    candidate_id = _text(row.get("pair_id"))
    config = _candidate_config(row)
    status = _text(row.get("status"))
    image_id = _text(row.get("image_id"))
    run = runs.get(config)
    record: dict[str, Any] | None = None
    matched_by: str | None = None
    image_rejection: dict[str, Any] | None = None
    capabilities: Mapping[str, bool] = {}
    if run is not None:
        capabilities = run.capabilities
        if status == "image_rejected":
            image_rejection = run.image_rejections.get(image_id)
        else:
            record, matched_by = _match_candidate(run, row)
    answer_symbolic, symbolic_error = _parse_json_cell(row.get("new_answer_symbolic"))
    stages, codes, deciding_stage = build_stages(
        record, status=status, capabilities=capabilities, image_rejection=image_rejection
    )
    solver = _solver_summary(record, row)
    critic = _critic_summary(record)
    difficulty = _difficulty_summary(record, row)
    answer_contract = _mapping(_mapping(record).get("answer_contract")) or None
    rejection_reasons = []
    for stage_entry in stages:
        for code in stage_entry["codes"]:
            recovery = _recovery_text(code)
            rejection_reasons.append(
                {
                    "stage": stage_entry["stage"],
                    "code": code,
                    "reason": stage_entry["reason"],
                    "recoverable": recovery["recoverable"],
                    "action": recovery["action"],
                }
            )
    if image_rejection is not None and status == "image_rejected":
        rejection_reasons = [
            {
                "stage": Stage.GENERATION.value,
                "code": _text(image_rejection.get("code")),
                "reason": _text(image_rejection.get("detail")) or "image-level rejection",
                "recoverable": False,
                "action": "",
            }
        ]
    if record is not None and status == "rejected" and not codes:
        rejection_reasons = [
            {
                "stage": Stage.SELECTION.value,
                "code": "not_selected",
                "reason": "not selected by the final diversity/tier policy",
                "recoverable": True,
                "action": "diversify_selection",
            }
        ]
    if image_id not in image_cache:
        image_cache[image_id] = _image_bundle_entry(
            image_id=image_id,
            hints=[
                _text(row.get("image_path")),
                _text(_mapping(record).get("image_path")),
                str(Path(row.get("image_path")) / f"{image_id}.jpg") if _text(row.get("image_path")) else None,
            ],
            resolver=resolver,
            previews_dir=previews_dir,
            pixels=pixels,
        )
    image = dict(image_cache[image_id])
    if not image["license"]:
        image["license"] = _text(row.get("license"))
    if not image["attribution"]:
        image["attribution"] = _text(row.get("attribution"))
    if not image["source_url"]:
        image["source_url"] = _text(row.get("source_url"))
    if record is not None or image_rejection is not None:
        merge_source = f"artifact:{run.label}"
    elif run is None:
        merge_source = "csv"
    else:
        merge_source = "artifact-unmatched"
    merge = {
        "source": merge_source,
        "candidates_path": str(run.candidates_path) if record is not None else None,
        "matched_by": matched_by,
        "image_rejection": f"artifact:{run.label}" if image_rejection is not None else None,
        "capabilities": dict(capabilities),
    }
    automated = {
        "status": status,
        "accepted": status == "selected",
        "deciding_stage": deciding_stage.value if deciding_stage is not None else "",
        "codes": codes,
        "solver_agreement": (solver or {}).get("agreement") or "",
        "solver_confidence": (solver or {}).get("confidence"),
        "critic_overall_pass": (critic or {}).get("overall_pass"),
        "critic_mean_score": (critic or {}).get("mean_score"),
        "critic_failed_dimensions": (critic or {}).get("failed_dimensions") or [],
        "difficulty_supported_band": difficulty.get("supported"),
        "difficulty_accepted": difficulty.get("accepted"),
        "answer_contract_clean": _boolean(answer_contract.get("clean")) if answer_contract else None,
        "cost_usd": _cost_usd(record),
    }
    return {
        "candidate_id": candidate_id,
        "pair_id": candidate_id,
        "qa_id": None,
        "config": config,
        "image_id": image_id,
        "status": status,
        "domain": _text(row.get("domain")),
        "task_type": _text(row.get("task_type")),
        "skill": _text(row.get("skill")) or _text(row.get("task_type")),
        "difficulty_band": _text(row.get("difficulty_band")),
        "question": _text(row.get("new_question")),
        "answer_th": _text(row.get("new_answer_th")),
        "answer_symbolic": answer_symbolic,
        "answer_symbolic_raw": _text(row.get("new_answer_symbolic")),
        "answer_symbolic_error": symbolic_error,
        "reasoning_primitives": _text(row.get("reasoning_primitives")),
        "operation_steps": _text(row.get("operation_steps")),
        "generator_reasoning": _text(row.get("generator_reasoning")),
        "models": {
            "generator": _text(row.get("generator_model")),
            "solver": _text(row.get("solver_model")),
            "critic": _text(row.get("critic_model")),
        },
        "solver": solver,
        "critic": critic,
        "difficulty": difficulty,
        "answer_contract": answer_contract,
        "verification": _mapping(_mapping(record).get("verification")) or None,
        "reference_grounding": _mapping(_mapping(record).get("reference_grounding")) or None,
        "affordance": _mapping(_mapping(record).get("affordance")) or None,
        "repair": _mapping(_mapping(record).get("repair")) or None,
        "soft_quality": _mapping(_mapping(record).get("soft_quality")) or None,
        "reclassified": _mapping(_mapping(record).get("reclassified")) or None,
        "uncertainty_flags": _string_list(_mapping(record).get("uncertainty_flags")),
        "visual_evidence": _string_list(_mapping(record).get("visual_evidence")),
        "grounded_labels": _string_list(_mapping(record).get("grounded_labels")),
        "image": image,
        "stages": stages,
        "rejection": {
            "codes": codes,
            "deciding_stage": deciding_stage.value if deciding_stage is not None else "",
            "reasons": rejection_reasons,
            "image_rejection": image_rejection,
        },
        "automated": automated,
        "merge": merge,
        "csv": {key: _text(value) for key, value in row.items()},
    }


def _readme(manifest: Mapping[str, Any]) -> str:
    """The bundle README: how to serve it, what the labels mean and what the export holds."""
    counts = _mapping(manifest.get("counts"))
    return f"""# Validator QC bundle

Human-labeling interface for validator diagnostics over **{counts.get("candidates", 0)} candidates**
from {counts.get("configs", 0)} configuration(s). The bundle is static: `index.html` reads
`candidates.json`, images live under `images/`, and the label server appends to `labels.jsonl`.

## Serve

    python -m scripts.validator_qc serve --bundle {manifest.get("bundle", ".")} --port {DEFAULT_PORT}

Open `http://127.0.0.1:{DEFAULT_PORT}/`. Labels append to `labels.jsonl`; the header links the
CSV export. `python -m scripts.validator_qc export --bundle <this dir> --out labels.csv`
writes the same CSV offline.

## Human labels

For every candidate the reviewer records:

| field | values | meaning |
|---|---|---|
| `verdict` | correct / incorrect / unsure | is the proposed Thai answer right for this image? |
| `ambiguous` | yes / no | does the image/question admit more than one defensible answer? |
| `thai_quality` | 1-5 | naturalness and correctness of the Thai wording |
| `actual_difficulty` | easy / medium / hard | the difficulty the question actually requires |
| `grounding_ok` / `reference_ok` | yes / no / blank | optional: are the referenced entities identifiable and correctly named? |
| `notes` | free text | anything the metrics cannot capture |

Accepted candidates are the validator's positive decisions; rejected candidates are its
negative decisions. Labeling both is what makes `scripts/validator_metrics.py` able to
compute false-accept and false-reject rates; leave a field blank only when it cannot be
judged.

## Validation stages

Every candidate carries a decision for each of the ten ordered stages
(`generation_schema` ... `final_selection`) with the rejection codes that fired and the
mechanism behind the decision. Stage decisions can be:

- `rejected` - this stage rejected the candidate (codes shown);
- `passed` - the candidate reached this stage and survived it;
- `not_reached` - an earlier stage rejected the candidate, so this one never ran;
- `not_recorded` - the merged artifact revision does not record this stage for this
  candidate (for example the pre-answer-contract baseline); the UI shows a documented
  placeholder rather than a guessed verdict.

Rows merged from the CSV only (no `--run LABEL=DIR` artifact) are marked `csv` in their
`merge.source` and show `not_recorded` for every stage the CSV cannot decide.

## Export columns

`/api/export.csv` (and `export --out`) carries one row per candidate: identity
(`candidate_id` = original `pair_id`, `pair_id`, `qa_id`, `image_id`, `config`, `status`),
content (`question`, `answer_th`, `answer_symbolic`, `difficulty_declared`, `task_type`,
`domain`), the latest human label (`verdict`, `ambiguous` 0/1, `thai_quality`,
`actual_difficulty`, `grounding_ok`/`reference_ok` 0/1/blank, `notes`, `updated_at`), and the
automated decision (`automated_status`, `automated_deciding_stage`,
`automated_stage_codes`, `automated_rejection_reasons`, `solver_agreement`,
`solver_confidence`, `critic_overall_pass`, `critic_mean_score`,
`critic_failed_dimensions`, `difficulty_supported_band`, `difficulty_accepted`,
`answer_contract_clean`, `cost_usd`). `cost_usd` is the candidate's solver+critic spend;
generation cost is image-scoped and not attributed per candidate. `verdict` keeps
`unsure` separate from `incorrect` so uncertainty is never scored as a validator error.
"""


def build_bundle(
    pool_path: Path,
    out_dir: Path,
    *,
    runs: Mapping[str, RunArtifacts] | None = None,
    image_roots: Sequence[Path] = (),
    image_indexes: Sequence[Path] = (),
    limit: int | None = None,
    seed: int = 13,
    preview_pixels: int = PREVIEW_PIXELS,
    force: bool = False,
) -> dict[str, Any]:
    """Build the static label bundle; returns its manifest."""
    rows = load_pool(pool_path)
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer")
    if out_dir.exists() and out_dir.is_dir() and (out_dir / CANDIDATES_FILE).is_file() and not force:
        raise FileExistsError(f"{out_dir} already holds a bundle; pass --force to rebuild it (labels.jsonl is kept)")
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / PREVIEW_DIR
    previews_dir.mkdir(parents=True, exist_ok=True)
    resolver = ImageResolver(roots=list(image_roots), indexes=list(image_indexes))
    sample, sampling = _stratified_sample(rows, limit=limit, seed=seed)
    loaded_runs = dict(runs or {})
    image_cache: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for row in sample:
        candidates.append(
            build_candidate_record(
                row,
                runs=loaded_runs,
                resolver=resolver,
                previews_dir=previews_dir,
                image_cache=image_cache,
                pixels=preview_pixels,
            )
        )
    status_counts = Counter(candidate["status"] for candidate in candidates)
    config_counts = Counter(candidate["config"] or "(image-level)" for candidate in candidates)
    previews = sum(1 for image in image_cache.values() if image["preview"])
    missing_images = [
        {"image_id": image_id, "reason": image["missing_reason"]}
        for image_id, image in sorted(image_cache.items())
        if image["preview"] is None
    ]
    csv_only = [candidate["candidate_id"] for candidate in candidates if candidate["merge"]["source"] == "csv"]
    unmatched = [
        candidate["candidate_id"] for candidate in candidates if candidate["merge"]["source"] == "artifact-unmatched"
    ]
    stage_coverage: dict[str, dict[str, bool]] = {}
    for label, run in loaded_runs.items():
        stage_coverage[label] = dict(run.capabilities)
    generated_at = _now()
    manifest: dict[str, Any] = {
        "generated_at": generated_at,
        "bundle": str(out_dir),
        "source": {
            "csv": str(pool_path),
            "sha256": _sha256(pool_path),
            "rows": len(rows),
        },
        "runs": {
            label: {
                "candidates_path": str(run.candidates_path),
                "candidates": len(run.candidates),
                "capabilities": dict(run.capabilities),
            }
            for label, run in loaded_runs.items()
        },
        "sampling": sampling,
        "counts": {
            "pool": len(rows),
            "candidates": len(candidates),
            "selected": status_counts.get("selected", 0),
            "rejected": status_counts.get("rejected", 0),
            "image_rejected": status_counts.get("image_rejected", 0),
            "configs": len(config_counts),
            "by_config": dict(sorted(config_counts.items())),
            "images": len(image_cache),
            "previews": previews,
        },
        "missing": {
            "images": missing_images,
            "csv_only": csv_only,
            "unmatched": unmatched,
        },
        "stage_coverage": stage_coverage,
        "label_columns": list(EXPORT_FIELDS),
        "commands": {
            "serve": f"python -m scripts.validator_qc serve --bundle {out_dir} --port {DEFAULT_PORT}",
            "export": f"python -m scripts.validator_qc export --bundle {out_dir} --out labels.csv",
        },
    }
    (out_dir / CANDIDATES_FILE).write_text(
        json.dumps({"generated_at": generated_at, "manifest": manifest, "candidates": candidates}, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / INDEX_FILE).write_text(_PAGE, encoding="utf-8")
    (out_dir / README_FILE).write_text(_readme(manifest), encoding="utf-8")
    return manifest


def load_bundle(bundle_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a built bundle's candidate records and manifest; fail loud when missing."""
    path = bundle_dir / CANDIDATES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run scripts.validator_qc build first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"{path} carries no candidates")
    manifest_path = bundle_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    return candidates, manifest


# ---------------------------------------------------------------------------
# Label store and CSV export
# ---------------------------------------------------------------------------


def _validated_verdict(value: object) -> str:
    if not isinstance(value, str) or value not in VERDICT_VALUES:
        raise ValueError(f"verdict must be one of {', '.join(VERDICT_VALUES)}")
    return value


def _validated_ambiguous(value: object) -> int:
    if value in ("yes", "no"):
        return 1 if value == "yes" else 0
    if isinstance(value, bool):
        return int(value)
    if value in (0, 1):
        return int(value)
    raise ValueError("ambiguous must be yes/no (or 0/1)")


def _validated_thai_quality(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("thai_quality must be an integer 1-5")
    if isinstance(value, int):
        quality = value
    elif isinstance(value, str) and value.strip().isdigit():
        quality = int(value.strip())
    else:
        raise ValueError("thai_quality must be an integer 1-5")
    if quality not in THAI_QUALITY_VALUES:
        raise ValueError("thai_quality must be an integer 1-5")
    return quality


def _validated_difficulty(value: object) -> str:
    if not isinstance(value, str) or value not in DIFFICULTY_VALUES:
        raise ValueError(f"actual_difficulty must be one of {', '.join(DIFFICULTY_VALUES)}")
    return value


def _validated_tri_state(value: object, field: str) -> int | None:
    if value in (None, "", "unset"):
        return None
    if value in ("yes", "no"):
        return 1 if value == "yes" else 0
    if isinstance(value, bool):
        return int(value)
    if value in (0, 1):
        return int(value)
    raise ValueError(f"{field} must be yes/no or blank")


def _validated_notes(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("notes must be a string")
    if len(value) > MAX_NOTES_CHARS:
        raise ValueError(f"notes must be at most {MAX_NOTES_CHARS} characters")
    return value.strip()


class LabelStore:
    """Append-only human labels; the latest entry per candidate id wins on read and export."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._total = 0
        if path.is_file():
            self._load()

    def _load(self) -> None:
        for line_number, record in enumerate(_read_jsonl(self.path), start=1):
            candidate_id = _text(record.get("candidate_id"))
            if not candidate_id:
                raise ValueError(f"{self.path}:{line_number}: label entry lacks candidate_id")
            self._entries[candidate_id] = record
            self._total += 1

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {key: dict(value) for key, value in self._entries.items()}

    def total(self) -> int:
        with self._lock:
            return self._total

    def append(self, entry: dict[str, Any]) -> dict[str, Any]:
        candidate_id = _text(entry.get("candidate_id"))
        if not candidate_id:
            raise ValueError("label entry lacks candidate_id")
        record = {**entry, "candidate_id": candidate_id, "updated_at": _now()}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            self._entries[candidate_id] = record
            self._total += 1
        return record


def _label_payload(payload: Mapping[str, Any], candidates: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Validate one POSTed label against the bundle's candidates."""
    candidate_id = payload.get("candidate_id")
    if not isinstance(candidate_id, str) or candidate_id not in candidates:
        raise ValueError("unknown candidate_id")
    candidate = candidates[candidate_id]
    return {
        "candidate_id": candidate_id,
        "pair_id": candidate.get("pair_id") or candidate_id,
        "qa_id": candidate.get("qa_id") or "",
        "config": candidate.get("config") or "",
        "image_id": candidate.get("image_id") or "",
        "question": candidate.get("question") or "",
        "status": candidate.get("status") or "",
        "verdict": _validated_verdict(payload.get("verdict")),
        "ambiguous": _validated_ambiguous(payload.get("ambiguous")),
        "thai_quality": _validated_thai_quality(payload.get("thai_quality")),
        "actual_difficulty": _validated_difficulty(payload.get("actual_difficulty")),
        "grounding_ok": _validated_tri_state(payload.get("grounding_ok"), "grounding_ok"),
        "reference_ok": _validated_tri_state(payload.get("reference_ok"), "reference_ok"),
        "notes": _validated_notes(payload.get("notes")),
    }


def _export_row(candidate: Mapping[str, Any], label: Mapping[str, Any]) -> dict[str, str]:
    automated = _mapping(candidate.get("automated"))
    rejection = _mapping(candidate.get("rejection"))
    reasons = "; ".join(
        f"{_text(_mapping(item).get('code'))}: {_text(_mapping(item).get('reason'))}"
        for item in rejection.get("reasons") or []
    )

    def flag(value: object) -> str:
        number = _number(value)
        return "" if number is None else f"{number:g}"

    def boolean(value: object) -> str:
        parsed = _boolean(value)
        return "" if parsed is None else ("true" if parsed else "false")

    def integer(value: object) -> str:
        return "" if value is None else str(int(value))

    return {
        "candidate_id": _text(candidate.get("candidate_id")),
        "pair_id": _text(candidate.get("pair_id")),
        "qa_id": _text(candidate.get("qa_id")),
        "image_id": _text(candidate.get("image_id")),
        "config": _text(candidate.get("config")),
        "status": _text(candidate.get("status")),
        "question": _text(candidate.get("question")),
        "answer_th": _text(candidate.get("answer_th")),
        "answer_symbolic": _json_cell(candidate.get("answer_symbolic")),
        "difficulty_declared": _text(candidate.get("difficulty_band")),
        "task_type": _text(candidate.get("task_type")),
        "domain": _text(candidate.get("domain")),
        "verdict": _text(label.get("verdict")),
        "ambiguous": integer(_validated_ambiguous(label["ambiguous"]) if label.get("ambiguous") is not None else None),
        "thai_quality": integer(label.get("thai_quality")),
        "actual_difficulty": _text(label.get("actual_difficulty")),
        "grounding_ok": integer(label.get("grounding_ok")),
        "reference_ok": integer(label.get("reference_ok")),
        "notes": _text(label.get("notes")),
        "updated_at": _text(label.get("updated_at")),
        "automated_status": _text(automated.get("status")) or _text(candidate.get("status")),
        "automated_deciding_stage": _text(automated.get("deciding_stage")),
        "automated_stage_codes": ";".join(_string_list(automated.get("codes"))),
        "automated_rejection_reasons": reasons,
        "solver_agreement": _text(automated.get("solver_agreement")),
        "solver_confidence": flag(automated.get("solver_confidence")),
        "critic_overall_pass": boolean(automated.get("critic_overall_pass")),
        "critic_mean_score": flag(automated.get("critic_mean_score")),
        "critic_failed_dimensions": ";".join(_string_list(automated.get("critic_failed_dimensions"))),
        "difficulty_supported_band": _text(automated.get("difficulty_supported_band")),
        "difficulty_accepted": boolean(automated.get("difficulty_accepted")),
        "answer_contract_clean": boolean(automated.get("answer_contract_clean")),
        "cost_usd": flag(automated.get("cost_usd")),
    }


def render_export_csv(
    candidates: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    *,
    labeled_only: bool = False,
) -> str:
    """Join the latest label of every candidate into the CSV `scripts/validator_metrics.py` reads."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(EXPORT_FIELDS), extrasaction="ignore")
    writer.writeheader()
    for candidate in candidates:
        label = labels.get(_text(candidate.get("candidate_id")), {})
        if labeled_only and not label:
            continue
        writer.writerow(_export_row(candidate, label))
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    server_version = "thai-spatial-validator-qc/0.1"
    bundle_dir: Path
    candidates: list[dict[str, Any]]
    manifest: dict[str, Any]
    store: LabelStore
    page: bytes

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, status: HTTPStatus, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _serve_file(self, relative: str) -> None:
        target = (self.bundle_dir / unquote(relative)).resolve()
        if not target.is_relative_to(self.bundle_dir.resolve()) or not target.is_file():
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        content_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(target.suffix.lower(), "application/octet-stream")
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, self.page, "text/html; charset=utf-8")
            return
        if path == "/api/candidates":
            self._send_json(
                HTTPStatus.OK,
                {
                    "generated_at": self.manifest.get("generated_at"),
                    "manifest": self.manifest,
                    "candidates": self.candidates,
                    "labels": self.store.snapshot(),
                    "label_rows": self.store.total(),
                },
            )
            return
        if path == "/api/labels":
            self._send_json(HTTPStatus.OK, {"labels": self.store.snapshot(), "label_rows": self.store.total()})
            return
        if path == "/api/export.csv":
            body = render_export_csv(self.candidates, self.store.snapshot()).encode("utf-8-sig")
            self._send(
                HTTPStatus.OK,
                body,
                "text/csv; charset=utf-8",
                {"Content-Disposition": 'attachment; filename="validator_labels.csv"'},
            )
            return
        self._serve_file(path.lstrip("/"))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/labels":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(HTTPStatus.BAD_REQUEST, b"invalid Content-Length", "text/plain")
            return
        if length > MAX_LABEL_BYTES:
            self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"label payload too large", "text/plain")
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(HTTPStatus.BAD_REQUEST, b"invalid JSON", "text/plain")
            return
        if not isinstance(payload, dict):
            self._send(HTTPStatus.BAD_REQUEST, b"label payload must be an object", "text/plain")
            return
        candidates = {_text(candidate.get("candidate_id")): candidate for candidate in self.candidates}
        try:
            entry = _label_payload(payload, candidates)
        except ValueError as error:
            self._send(HTTPStatus.BAD_REQUEST, str(error).encode("utf-8"), "text/plain")
            return
        saved = self.store.append(entry)
        self._send_json(HTTPStatus.OK, {"entry": saved})


def serve(bundle_dir: Path, host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> None:
    """Serve one built bundle until interrupted, appending labels to labels.jsonl."""
    candidates, manifest = load_bundle(bundle_dir)
    page_path = bundle_dir / INDEX_FILE
    if not page_path.is_file():
        raise FileNotFoundError(f"{page_path} does not exist; rebuild the bundle")
    handler = type("ValidatorQCHandler", (_Handler,), {})
    handler.bundle_dir = bundle_dir
    handler.candidates = candidates
    handler.manifest = manifest
    handler.store = LabelStore(bundle_dir / LABELS_FILE)
    handler.page = page_path.read_bytes()
    server = ThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    counts = Counter(candidate.get("status") for candidate in candidates)
    print(
        f"validator QC server: http://{host}:{actual_port}/  "
        f"({len(candidates)} candidates: {counts.get('selected', 0)} accepted, "
        f"{counts.get('rejected', 0)} rejected, {counts.get('image_rejected', 0)} image-level; "
        f"labels: {bundle_dir / LABELS_FILE})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

_PAGE = r"""<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Validator QC — human labeling</title>
<style>
:root{--bg:#f7f5f1;--card:#fff;--line:#e4ded3;--ink:#241f1a;--muted:#7a7168;--accent:#3f6f4f;--warn:#a76f21;--bad:#a33b32;--soft:#6b7280}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Noto Sans Thai",sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:10;background:var(--card);border-bottom:1px solid var(--line);padding:8px 14px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header h1{font-size:15px;margin:0 6px 0 0;font-weight:700;white-space:nowrap}
.progress{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--muted)}
.bar{width:120px;height:7px;background:#eee7dc;border-radius:99px;overflow:hidden}
.bar>span{display:block;height:100%;background:var(--accent);width:0;transition:width .2s}
select,input,textarea,button{font:inherit}
select,input[type=text]{padding:4px 8px;border:1px solid var(--line);border-radius:8px;background:#fff;font-size:13px}
input[type=text]{min-width:190px}
a.export{font-size:13px;color:#3d6b8f}
label.check{display:flex;gap:5px;align-items:center;font-size:12.5px;color:var(--muted)}
#statusMsg{margin-left:auto;font-size:12px;color:var(--muted);max-width:420px;text-align:right}
main{display:grid;grid-template-columns:300px minmax(0,1fr);gap:14px;padding:14px;max-width:1700px;margin:0 auto}
@media (max-width:1000px){main{grid-template-columns:1fr} #listPane{max-height:220px}}
#listPane{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column;max-height:calc(100vh - 170px)}
#queue{overflow:auto;padding:6px}
.queueItem{padding:6px 8px;border-radius:8px;cursor:pointer;font-size:12px;line-height:1.35;border:1px solid transparent;margin-bottom:3px}
.queueItem:hover{background:#f5f1ea}
.queueItem.active{background:#eaf3ec;border-color:#b8d3c0}
.queueItem.saved{box-shadow:inset 3px 0 0 var(--accent)}
.queueItem .qline{color:var(--ink);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.queueItem .tline{color:var(--muted);font-size:10.5px;margin-top:2px;display:flex;gap:5px;flex-wrap:wrap}
.badge{display:inline-block;border-radius:999px;padding:0 7px;font-size:10.5px;font-weight:650;line-height:17px;white-space:nowrap}
.badge.selected,.badge.passed{background:#eaf3ec;color:#24512f}
.badge.rejected{background:#fae9e7;color:#7a2620}
.badge.image_rejected{background:#fbf1e0;color:#6a4a12}
.badge.not_reached{background:#f1ede5;color:#7a7168}
.badge.not_recorded{background:#fbf6ea;color:#8a6d2f;border:1px dashed #d8c48e}
.badge.unresolved{background:#efe9f6;color:#5a3d7a}
.badge.agree,.badge.correct,.badge.yes{background:#eaf3ec;color:#24512f}
.badge.disagree,.badge.incorrect,.badge.no{background:#fae9e7;color:#7a2620}
.badge.unsure,.badge.unverified{background:#fbf1e0;color:#6a4a12}
#detailPane{display:flex;flex-direction:column;gap:12px;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.card h3{font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:var(--muted);margin:0 0 8px}
#cPhoto{width:100%;max-height:430px;object-fit:contain;border-radius:10px;background:#eee;display:block;cursor:zoom-in}
.immissing{border:1px dashed #d8c48e;background:#fbf6ea;color:#8a6d2f;border-radius:10px;padding:18px;font-size:13px;line-height:1.5}
.meta{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;font-size:12px;color:var(--muted);margin-top:10px;word-break:break-word}
.meta b{color:var(--ink);font-weight:600}
.meta .mono,.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px}
.q{font-size:19px;font-weight:650;line-height:1.55;margin:2px 0 8px}
.a{font-size:15px;margin:0 0 4px}
.a b{background:#eaf3ec;padding:2px 8px;border-radius:8px}
.pre{white-space:pre-wrap;background:#faf8f4;border:1px dashed var(--line);border-radius:9px;padding:9px;font-size:13px;line-height:1.55}
table.evidence{width:100%;border-collapse:collapse;font-size:12px;line-height:1.45}
table.evidence th{text-align:left;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);padding:4px 6px}
table.evidence td{border-bottom:1px solid #f0ece4;padding:5px 6px;vertical-align:top}
table.evidence tr:last-child td{border-bottom:0}
.stageId{font-size:10px;color:var(--muted)}
.code{display:inline-block;background:#f4efe6;border:1px solid #e4dccd;border-radius:6px;padding:0 5px;margin:1px 3px 1px 0;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:10.5px}
.dim{display:grid;grid-template-columns:130px 60px 1fr;gap:4px 8px;font-size:12px;line-height:1.4}
.dim .name{color:var(--muted)}
details{margin-top:8px}
summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600}
details pre{background:#faf8f4;border:1px solid var(--line);border-radius:8px;padding:8px;overflow:auto;max-height:360px;font-size:11px;line-height:1.5}
footer{position:sticky;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:8px 14px 10px;z-index:9;box-shadow:0 -4px 16px rgba(0,0,0,.05)}
.formRow{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:5px 0}
.formRow .label{font-size:11px;text-transform:uppercase;letter-spacing:.4px;color:var(--muted);min-width:64px}
button.opt{padding:4px 11px;border-radius:999px;border:1px solid var(--line);background:#fff;cursor:pointer;font-size:13px}
button.opt:hover{background:#f5f1ea}
button.opt.on{background:#eaf3ec;border-color:#4d8a5f;color:#24512f;font-weight:600}
button.opt.on[data-v=incorrect],button.opt.on[data-a=yes]{background:#fae9e7;border-color:#b4534a;color:#7a2620}
button.opt.on[data-v=unsure]{background:#fbf1e0;border-color:#bd8a37;color:#6a4a12}
button.opt.on[data-q]{background:#fff4da;border-color:#c9922f;color:#6a4a12;font-weight:700}
button.opt.on[data-d]{background:#e9eef7;border-color:#5d7aa6;color:#243a5e;font-weight:600}
#notes{width:100%;min-height:46px;max-height:110px;border:1px solid var(--line);border-radius:9px;padding:7px;resize:vertical;font-size:13px}
button.save{padding:7px 20px;border-radius:10px;border:1px solid #2f5a3f;background:var(--accent);color:#fff;font-weight:650;cursor:pointer;font-size:14px}
button.save:hover{background:#365f45}
button.nav{padding:6px 13px;border-radius:9px;border:1px solid var(--line);background:#fff;cursor:pointer;font-size:13px}
button.nav:disabled{opacity:.4;cursor:default}
.hint{font-size:11px;color:var(--muted)}
#toast{position:fixed;right:16px;bottom:132px;background:#24512f;color:#fff;padding:8px 14px;border-radius:10px;font-size:13px;opacity:0;transition:opacity .2s;pointer-events:none;z-index:20}
#toast.show{opacity:1}
#zoom{position:fixed;inset:0;background:rgba(20,18,15,.9);z-index:30;display:flex;align-items:center;justify-content:center;padding:20px;cursor:zoom-out}
#zoom img{max-width:100%;max-height:100%;border-radius:6px}
[hidden]{display:none!important}
.err{color:var(--bad)}
</style>
</head>
<body>
<header>
  <h1>Validator QC</h1>
  <div class="progress"><div class="bar"><span id="bar"></span></div><span id="progressText">loading…</span></div>
  <select id="filterConfig" title="configuration"></select>
  <select id="filterStatus" title="validator status"></select>
  <select id="filterStage" title="deciding validation stage"></select>
  <input type="text" id="filterSearch" placeholder="search question / id / image">
  <label class="check"><input type="checkbox" id="filterUnlabeled"> unlabeled only</label>
  <a class="export" href="/api/export.csv">export labels CSV</a>
  <span id="statusMsg"></span>
</header>
<main>
  <aside id="listPane">
    <div id="queueCount" class="hint" style="padding:8px 10px 2px"></div>
    <div id="queue"></div>
  </aside>
  <section id="detailPane">
    <div class="card" id="photoCard"></div>
    <div class="card" id="candidateCard"></div>
    <div class="card" id="solverCard"></div>
    <div class="card" id="stagesCard"></div>
    <div class="card" id="criticCard"></div>
    <div class="card" id="rejectionCard"></div>
  </section>
</main>
<footer>
  <div class="formRow">
    <span class="label">verdict</span>
    <span id="verdictGroup"></span>
    <span class="label">ambiguous</span>
    <span id="ambiguousGroup"></span>
  </div>
  <div class="formRow">
    <span class="label">Thai quality</span>
    <span id="qualityGroup"></span>
    <span class="label">actual difficulty</span>
    <span id="difficultyGroup"></span>
    <span class="label">grounding</span>
    <select id="groundingSelect"><option value="">—</option><option value="yes">yes</option><option value="no">no</option></select>
    <span class="label">reference</span>
    <select id="referenceSelect"><option value="">—</option><option value="yes">yes</option><option value="no">no</option></select>
  </div>
  <div class="formRow">
    <textarea id="notes" placeholder="notes (optional)"></textarea>
  </div>
  <div class="formRow">
    <button class="nav" id="prevBtn">← prev</button>
    <button class="nav" id="nextBtn">next →</button>
    <button class="save" id="saveBtn">Save label ⏎</button>
    <label class="check"><input type="checkbox" id="autoAdvance" checked> auto-advance</label>
    <span class="hint" id="labelState"></span>
    <span class="hint" style="margin-left:auto">keys: c/i/u verdict · a ambiguous · 1-5 quality · e/m/h difficulty · ←/→ nav · ctrl+enter save</span>
  </div>
</footer>
<div id="toast"></div>
<div id="zoom" hidden><img id="zoomImg" alt=""></div>
<script>
"use strict";
const state = {candidates: [], labels: {}, labelRows: 0, manifest: {}, filtered: [], index: 0, drafts: {}};
const STAGE_ORDER = ["generation_schema","answer_contract","difficulty","spatial_skill","thai_linguistic","solver_disagreement","entity_reference","ambiguity","critic_rejection","final_selection"];
const VERDICTS = ["correct","incorrect","unsure"];
const DIFFICULTIES = ["easy","medium","hard"];
const $ = (id) => document.getElementById(id);
const esc = (value) => (value === null || value === undefined) ? "" : String(value).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/\"/g,"&quot;");
const fmt = (value) => (value === null || value === undefined || value === "") ? "—" : String(value);
const badge = (value, cls) => `<span class="badge ${esc(cls || value)}">${esc(value)}</span>`;
const yesNo = (value) => value === 1 || value === "yes" || value === true ? "yes" : value === 0 || value === "no" || value === false ? "no" : "—";

async function load() {
  const response = await fetch("/api/candidates");
  if (!response.ok) { $("statusMsg").innerHTML = '<span class="err">could not load candidates</span>'; return; }
  const data = await response.json();
  state.candidates = data.candidates || [];
  state.labels = data.labels || {};
  state.labelRows = data.label_rows || 0;
  state.manifest = data.manifest || {};
  buildFilters();
  applyFilters();
  showSavedMessage();
}
function buildFilters() {
  const configs = [...new Set(state.candidates.map((c) => c.config || "(image-level)"))].sort();
  $("filterConfig").innerHTML = `<option value="">all configs</option>` + configs.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  $("filterStatus").innerHTML = `<option value="">all statuses</option>` + ["selected","rejected","image_rejected"].map((s) => `<option value="${s}">${s === "selected" ? "accepted (selected)" : s}</option>`).join("");
  $("filterStage").innerHTML = `<option value="">any deciding stage</option>` + STAGE_ORDER.map((s) => `<option value="${s}">${esc((stageLabel(s)))}</option>`).join("");
}
function stageLabel(stage) {
  const found = (state.candidates.find((c) => c.stages.some((entry) => entry.stage === stage)) || {stages: []}).stages.find((entry) => entry.stage === stage);
  return found ? found.label : stage;
}
function applyFilters() {
  const config = $("filterConfig").value;
  const status = $("filterStatus").value;
  const stage = $("filterStage").value;
  const search = $("filterSearch").value.trim().toLowerCase();
  const unlabeled = $("filterUnlabeled").checked;
  state.filtered = state.candidates.filter((candidate) => {
    if (config && (candidate.config || "(image-level)") !== config) return false;
    if (status && candidate.status !== status) return false;
    if (stage && candidate.automated.deciding_stage !== stage) return false;
    if (unlabeled && state.labels[candidate.candidate_id]) return false;
    if (search) {
      const haystack = [candidate.question, candidate.candidate_id, candidate.image_id, candidate.answer_th].join(" ").toLowerCase();
      if (!haystack.includes(search)) return false;
    }
    return true;
  });
  state.index = Math.min(state.index, Math.max(0, state.filtered.length - 1));
  renderAll();
}
function current() { return state.filtered[state.index] || null; }
function draft(candidate) {
  if (!state.drafts[candidate.candidate_id]) {
    const saved = state.labels[candidate.candidate_id] || {};
    state.drafts[candidate.candidate_id] = {
      verdict: saved.verdict || "",
      ambiguous: yesNo(saved.ambiguous) === "—" ? "no" : yesNo(saved.ambiguous),
      thai_quality: saved.thai_quality || 0,
      actual_difficulty: saved.actual_difficulty || "",
      grounding_ok: saved.grounding_ok === 1 ? "yes" : saved.grounding_ok === 0 ? "no" : "",
      reference_ok: saved.reference_ok === 1 ? "yes" : saved.reference_ok === 0 ? "no" : "",
      notes: saved.notes || ""
    };
  }
  return state.drafts[candidate.candidate_id];
}
function renderAll() { renderProgress(); renderQueue(); renderDetail(); renderForm(); }
function renderProgress() {
  const total = state.candidates.length;
  const labeled = Object.keys(state.labels).length;
  const byStatus = (status) => state.candidates.filter((c) => c.status === status);
  const labeledIn = (rows) => rows.filter((c) => state.labels[c.candidate_id]).length;
  const counts = ["selected","rejected","image_rejected"].map((s) => `${s.replace("_"," ")} ${labeledIn(byStatus(s))}/${byStatus(s).length}`);
  $("bar").style.width = total ? `${Math.round(100 * labeled / total)}%` : "0";
  $("progressText").textContent = `${labeled}/${total} labeled · ${counts.join(" · ")}`;
}
function statusBadge(status) {
  const label = status === "selected" ? "accepted" : status === "rejected" ? "rejected" : status === "image_rejected" ? "image-level rejected" : status;
  return badge(label, status);
}
function renderQueue() {
  $("queueCount").textContent = `${state.filtered.length} candidate(s) in view · rows in label log: ${state.labelRows}`;
  $("queue").innerHTML = state.filtered.map((candidate, index) => {
    const saved = state.labels[candidate.candidate_id];
    return `<div class="queueItem ${index === state.index ? "active" : ""} ${saved ? "saved" : ""}" data-index="${index}">
      <div class="tline">${statusBadge(candidate.status)}<span>${esc(candidate.config || "image-level")}</span>${saved ? '<span class="badge passed">labeled</span>' : ""}</div>
      <div class="qline">${esc(candidate.question || "—")}</div>
      <div class="tline"><span class="mono">${esc(candidate.candidate_id)}</span></div>
    </div>`;
  }).join("");
  [...$("queue").querySelectorAll(".queueItem")].forEach((node) => {
    node.addEventListener("click", () => { state.index = Number(node.dataset.index); renderAll(); });
  });
}
function imageBlock(candidate) {
  const image = candidate.image || {};
  if (!image.preview) {
    return `<div class="immissing"><b>image not available in this bundle</b><br>${esc(image.missing_reason || "no image path recorded")}</div>`;
  }
  return `<img id="cPhoto" src="/${esc(image.preview)}" alt="">
    <div class="meta">
      <span>image</span><span class="mono">${esc(candidate.image_id)}</span>
      <span>source</span><span>${image.source_url ? `<a href="${esc(image.source_url)}" target="_blank" rel="noopener">${esc(image.license || "source")}</a>` : esc(image.license || "—")}</span>
      <span>attribution</span><span>${esc(image.attribution || "—")}</span>
    </div>`;
}
function renderDetail() {
  const candidate = current();
  if (!candidate) {
    $("photoCard").innerHTML = "<h3>no candidate in view</h3><p class=\"hint\">Adjust the filters or load a bundle with the build command.</p>";
    ["candidateCard","solverCard","stagesCard","criticCard","rejectionCard"].forEach((id) => $(id).innerHTML = "");
    return;
  }
  $("photoCard").innerHTML = imageBlock(candidate);
  if ($("cPhoto")) $("cPhoto").addEventListener("click", () => { $("zoomImg").src = $("cPhoto").src; $("zoom").hidden = false; });
  const merged = candidate.merge || {};
  $("candidateCard").innerHTML = `
    <h3>candidate</h3>
    <div style="margin-bottom:6px">${statusBadge(candidate.status)} ${badge(candidate.config || "image-level", "not_reached")} ${candidate.merge.source === "csv" ? badge("CSV only", "not_recorded") : ""}</div>
    <div class="q">${esc(candidate.question || "—")}</div>
    <p class="a">proposed Thai answer: <b>${esc(candidate.answer_th || "—")}</b></p>
    <p class="hint mono">symbolic: ${candidate.answer_symbolic ? esc(JSON.stringify(candidate.answer_symbolic)) : esc(candidate.answer_symbolic_raw || "—")}${candidate.answer_symbolic_error ? " · " + esc(candidate.answer_symbolic_error) : ""}</p>
    <div class="meta">
      <span>candidate id</span><span class="mono">${esc(candidate.candidate_id)}</span>
      <span>task / skill</span><span>${esc(candidate.task_type || "—")} / ${esc(candidate.skill || "—")}</span>
      <span>declared difficulty</span><span>${esc(candidate.difficulty_band || "—")}${candidate.difficulty.supported ? " · supported: " + esc(candidate.difficulty.supported) : ""}</span>
      <span>models</span><span>generator ${esc(candidate.models.generator || "—")} · solver ${esc(candidate.models.solver || "—")} · critic ${esc(candidate.models.critic || "—")}</span>
      <span>artifact merge</span><span class="mono">${esc(merged.source || "—")}${merged.matched_by ? " (" + esc(merged.matched_by) + ")" : ""}</span>
    </div>
    <h3 style="margin-top:12px">generator reasoning</h3>
    <div class="pre">${esc(candidate.generator_reasoning || "—")}</div>
    ${candidate.visual_evidence && candidate.visual_evidence.length ? `<details><summary>visual evidence (${candidate.visual_evidence.length})</summary><pre>${esc(candidate.visual_evidence.join("\n"))}</pre></details>` : ""}
    ${candidate.uncertainty_flags && candidate.uncertainty_flags.length ? `<p class="hint">uncertainty flags: ${esc(candidate.uncertainty_flags.join(", "))}</p>` : ""}`;
  renderSolver(candidate);
  renderStages(candidate);
  renderCritic(candidate);
  renderRejection(candidate);
}
function renderSolver(candidate) {
  const solver = candidate.solver;
  if (!solver) {
    $("solverCard").innerHTML = `<h3>blind solver</h3><div class="pre">not recorded in this artifact (the candidate was rejected before the solver stage, or the revision predates it)</div>`;
    return;
  }
  if (solver.parse_error) {
    $("solverCard").innerHTML = `<h3>blind solver</h3><div class="pre err">${esc(solver.parse_error)}</div>`;
    return;
  }
  const runs = (solver.runs || []).map((run) => `<tr><td>${esc(run.role || "—")}</td><td>${esc(run.model || "—")}</td><td>${run.agreement ? badge(run.agreement) : "—"}</td><td>${esc(run.answer_th || "—")}</td><td>${run.confidence === null || run.confidence === undefined ? "—" : esc(run.confidence)}</td></tr>`).join("");
  $("solverCard").innerHTML = `
    <h3>blind solver ${solver.agreement ? badge(solver.agreement) : ""}</h3>
    <p class="a">solver answer: <b>${esc(solver.answer_th || "—")}</b></p>
    <p class="hint mono">symbolic: ${solver.answer_symbolic ? esc(JSON.stringify(solver.answer_symbolic)) : "—"} · confidence ${fmt(solver.confidence)}${solver.ambiguity_flags && solver.ambiguity_flags.length ? " · ambiguity flags: " + esc(solver.ambiguity_flags.join(", ")) : ""}</p>
    <div class="pre">${esc(solver.reasoning_th || "—")}</div>
    ${runs ? `<table class="evidence" style="margin-top:8px"><thead><tr><th>role</th><th>model</th><th>agreement</th><th>answer</th><th>conf</th></tr></thead><tbody>${runs}</tbody></table>` : ""}
    ${solver.verification ? `<p class="hint">verification accepted: ${fmt(solver.verification.accepted)}${solver.verification.escalation_reason ? " · escalation: " + esc(solver.verification.escalation_reason) : ""}</p>` : ""}`;
}
function renderStages(candidate) {
  const rows = (candidate.stages || []).map((stage) => {
    const codes = (stage.codes || []).map((code) => `<span class="code">${esc(code)}</span>`).join(" ") || "—";
    const evidence = stage.evidence ? `<details><summary>evidence</summary><pre>${esc(JSON.stringify(stage.evidence, null, 1))}</pre></details>` : "";
    return `<tr><td><b>${esc(stage.label)}</b><div class="stageId">${esc(stage.stage)}</div></td>
      <td>${badge(stage.decision)}</td><td>${codes}</td>
      <td>${esc(stage.reason || "—")}${evidence}</td></tr>`;
  }).join("");
  $("stagesCard").innerHTML = `
    <h3>validation stages — every ordered decision</h3>
    <table class="evidence"><thead><tr><th>stage</th><th>decision</th><th>codes</th><th>reason</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="hint">not_recorded = the merged artifact revision has no evidence for this stage (documented placeholder, not a guessed verdict); not_reached = an earlier stage rejected the candidate.</p>`;
}
function renderCritic(candidate) {
  const critic = candidate.critic;
  if (!critic) {
    $("criticCard").innerHTML = `<h3>critic</h3><div class="pre">not recorded in this artifact (the candidate was rejected before the critic stage, or the revision predates it)</div>`;
    return;
  }
  const dims = Object.entries(critic.dimensions || {}).map(([name, dimension]) => {
    const passed = dimension.passed === true ? badge("pass", "passed") : dimension.passed === false ? badge("fail", "rejected") : "—";
    return `<div class="name">${esc(name)}</div><div>${passed} ${dimension.score === null || dimension.score === undefined ? "" : esc(dimension.score)}</div><div>${esc(dimension.reason || "")}</div>`;
  }).join("");
  $("criticCard").innerHTML = `
    <h3>critic ${critic.overall_pass === true ? badge("overall pass", "passed") : critic.overall_pass === false ? badge("overall fail", "rejected") : ""} · mean ${fmt(critic.mean_score)}</h3>
    <div class="dim">${dims}</div>`;
}
function renderRejection(candidate) {
  const rejection = candidate.rejection || {};
  const reasons = (rejection.reasons || []).map((reason) => `<tr><td><span class="code">${esc(reason.code)}</span></td><td>${esc(reason.stage)}</td><td>${reason.recoverable === true ? badge("recoverable", "passed") : reason.recoverable === false ? badge("blocking", "rejected") : "—"} ${reason.action ? esc(reason.action) : ""}</td><td>${esc(reason.reason || "")}</td></tr>`).join("");
  const imageRejection = rejection.image_rejection;
  $("rejectionCard").innerHTML = `
    <h3>rejection summary</h3>
    <p>deciding stage: <b>${esc(rejection.deciding_stage || "none (candidate survived or was selected)")}</b> · codes: ${(rejection.codes || []).map((code) => `<span class="code">${esc(code)}</span>`).join(" ") || "none"}</p>
    ${imageRejection ? `<div class="pre">image-level rejection ${esc(imageRejection.code || "")}: ${esc(imageRejection.detail || "")}</div>` : ""}
    ${reasons ? `<table class="evidence" style="margin-top:8px"><thead><tr><th>code</th><th>stage</th><th>recovery</th><th>mechanism</th></tr></thead><tbody>${reasons}</tbody></table>` : ""}
    <details><summary>raw candidate record (JSON)</summary><pre>${esc(JSON.stringify(candidate, null, 1))}</pre></details>`;
}
function renderForm() {
  const candidate = current();
  const disabled = !candidate;
  const data = disabled ? null : draft(candidate);
  $("verdictGroup").innerHTML = VERDICTS.map((value) => `<button class="opt ${data && data.verdict === value ? "on" : ""}" data-v="${value}" ${disabled ? "disabled" : ""}>${value}</button>`).join(" ");
  $("ambiguousGroup").innerHTML = ["yes","no"].map((value) => `<button class="opt ${data && data.ambiguous === value ? "on" : ""}" data-a="${value}" ${disabled ? "disabled" : ""}>${value}</button>`).join(" ");
  $("qualityGroup").innerHTML = [1,2,3,4,5].map((value) => `<button class="opt ${data && data.thai_quality === value ? "on" : ""}" data-q="${value}" ${disabled ? "disabled" : ""}>${value}</button>`).join(" ");
  $("difficultyGroup").innerHTML = DIFFICULTIES.map((value) => `<button class="opt ${data && data.actual_difficulty === value ? "on" : ""}" data-d="${value}" ${disabled ? "disabled" : ""}>${value}</button>`).join(" ");
  if (data) {
    $("groundingSelect").value = data.grounding_ok; $("referenceSelect").value = data.reference_ok; $("notes").value = data.notes;
  }
  $("prevBtn").disabled = disabled || state.index === 0;
  $("nextBtn").disabled = disabled || state.index >= state.filtered.length - 1;
  $("saveBtn").disabled = disabled;
  $("labelState").textContent = disabled ? "" : (state.labels[candidate.candidate_id] ? "already labeled — saving appends a new row (latest wins)" : "not labeled yet");
  [...$("verdictGroup").querySelectorAll("button")].forEach((button) => button.addEventListener("click", () => { data.verdict = button.dataset.v; renderForm(); }));
  [...$("ambiguousGroup").querySelectorAll("button")].forEach((button) => button.addEventListener("click", () => { data.ambiguous = button.dataset.a; renderForm(); }));
  [...$("qualityGroup").querySelectorAll("button")].forEach((button) => button.addEventListener("click", () => { data.thai_quality = Number(button.dataset.q); renderForm(); }));
  [...$("difficultyGroup").querySelectorAll("button")].forEach((button) => button.addEventListener("click", () => { data.actual_difficulty = button.dataset.d; renderForm(); }));
}
function saveLabel(advance) {
  const candidate = current();
  if (!candidate) return;
  const data = draft(candidate);
  if (!data.verdict) { showError("pick a verdict (correct / incorrect / unsure)"); return; }
  if (!data.thai_quality) { showError("pick Thai quality 1-5"); return; }
  if (!data.actual_difficulty) { showError("pick actual difficulty easy/medium/hard"); return; }
  const payload = {
    candidate_id: candidate.candidate_id, verdict: data.verdict, ambiguous: data.ambiguous,
    thai_quality: data.thai_quality, actual_difficulty: data.actual_difficulty,
    grounding_ok: $("groundingSelect").value, reference_ok: $("referenceSelect").value, notes: $("notes").value
  };
  fetch("/api/labels", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)})
    .then(async (response) => {
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    })
    .then((data) => {
      state.labels[candidate.candidate_id] = data.entry;
      state.labelRows += 1;
      delete state.drafts[candidate.candidate_id];
      toast("label saved");
      renderAll();
      if (advance && $("autoAdvance").checked) nextUnlabeled();
    })
    .catch((error) => showError(error.message));
}
function nextUnlabeled() {
  const start = state.index + 1;
  for (let offset = 0; offset < state.filtered.length; offset += 1) {
    const position = (start + offset) % state.filtered.length;
    const candidate = state.filtered[position];
    if (!state.labels[candidate.candidate_id]) { state.index = position; renderAll(); return; }
  }
  if (state.index + 1 < state.filtered.length) { state.index += 1; renderAll(); }
}
function showError(message) { $("statusMsg").innerHTML = `<span class="err">${esc(message)}</span>`; }
function showSavedMessage() { $("statusMsg").textContent = "label log: append-only · export for validator_metrics.py"; }
let toastTimer = null;
function toast(message) {
  const node = $("toast"); node.textContent = message; node.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => node.classList.remove("show"), 1400);
}
$("filterConfig").addEventListener("change", () => { state.index = 0; applyFilters(); });
$("filterStatus").addEventListener("change", () => { state.index = 0; applyFilters(); });
$("filterStage").addEventListener("change", () => { state.index = 0; applyFilters(); });
$("filterSearch").addEventListener("input", () => { state.index = 0; applyFilters(); });
$("filterUnlabeled").addEventListener("change", () => { state.index = 0; applyFilters(); });
$("groundingSelect").addEventListener("change", () => { const c = current(); if (c) draft(c).grounding_ok = $("groundingSelect").value; });
$("referenceSelect").addEventListener("change", () => { const c = current(); if (c) draft(c).reference_ok = $("referenceSelect").value; });
$("notes").addEventListener("input", () => { const c = current(); if (c) draft(c).notes = $("notes").value; });
$("prevBtn").addEventListener("click", () => { if (state.index > 0) { state.index -= 1; renderAll(); } });
$("nextBtn").addEventListener("click", () => { if (state.index + 1 < state.filtered.length) { state.index += 1; renderAll(); } });
$("saveBtn").addEventListener("click", () => saveLabel(true));
$("zoom").addEventListener("click", () => { $("zoom").hidden = true; });
document.addEventListener("keydown", (event) => {
  const tag = (event.target && event.target.tagName) || "";
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); saveLabel(true); return; }
  if (["INPUT","TEXTAREA","SELECT"].includes(tag)) return;
  if (event.key === "ArrowLeft") { $("prevBtn").click(); return; }
  if (event.key === "ArrowRight") { $("nextBtn").click(); return; }
  const candidate = current(); if (!candidate) return;
  const data = draft(candidate);
  if (event.key === "c") { data.verdict = "correct"; renderForm(); }
  else if (event.key === "i") { data.verdict = "incorrect"; renderForm(); }
  else if (event.key === "u") { data.verdict = "unsure"; renderForm(); }
  else if (event.key === "a") { data.ambiguous = data.ambiguous === "yes" ? "no" : "yes"; renderForm(); }
  else if (["1","2","3","4","5"].includes(event.key)) { data.thai_quality = Number(event.key); renderForm(); }
  else if (event.key === "e") { data.actual_difficulty = "easy"; renderForm(); }
  else if (event.key === "m") { data.actual_difficulty = "medium"; renderForm(); }
  else if (event.key === "h") { data.actual_difficulty = "hard"; renderForm(); }
});
load();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build the static label bundle")
    build.add_argument(
        "--csv", type=Path, required=True, help="candidate pool CSV (e.g. the comparison ratings export)"
    )
    build.add_argument("--out", type=Path, required=True, help="bundle directory to write")
    build.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="config label mapped to a run directory holding vlm_candidates.jsonl (or that file); repeatable",
    )
    build.add_argument(
        "--image-root",
        type=Path,
        action="append",
        default=[],
        help="directory searched as ROOT/<image_id>.jpg, ROOT/images/..., ROOT/full/...; repeatable",
    )
    build.add_argument(
        "--image-index",
        type=Path,
        action="append",
        default=[],
        help="JSONL image index (image_id + thumb/full paths, e.g. pilot_images.jsonl); repeatable",
    )
    build.add_argument("--limit", type=int, default=None, help="stratified sample size (default: every pool row)")
    build.add_argument("--seed", type=int, default=13, help="sampling seed")
    build.add_argument("--preview-pixels", type=int, default=PREVIEW_PIXELS, help="longest side of bundle previews")
    build.add_argument("--force", action="store_true", help="rebuild over an existing bundle (labels.jsonl is kept)")
    serve_parser = commands.add_parser("serve", help="serve a built bundle and append labels")
    serve_parser.add_argument(
        "--bundle", type=Path, required=True, help="bundle directory built by scripts.validator_qc build"
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    export = commands.add_parser("export", help="write the joined human/automated label CSV")
    export.add_argument(
        "--bundle", type=Path, required=True, help="bundle directory built by scripts.validator_qc build"
    )
    export.add_argument("--out", type=Path, required=True, help="CSV path to write")
    export.add_argument("--labeled-only", action="store_true", help="skip candidates without a human label")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build":
        runs = dict(_parse_run_spec(spec) for spec in args.run)
        loaded = {label: load_run_artifacts(label, path) for label, path in runs.items()}
        manifest = build_bundle(
            args.csv,
            args.out,
            runs=loaded,
            image_roots=args.image_root,
            image_indexes=args.image_index,
            limit=args.limit,
            seed=args.seed,
            preview_pixels=args.preview_pixels,
            force=args.force,
        )
        counts = manifest["counts"]
        print(
            f"bundle: {args.out}  ({counts['candidates']} candidates · {counts['selected']} accepted · "
            f"{counts['rejected']} rejected · {counts['image_rejected']} image-level · "
            f"{counts['previews']}/{counts['images']} previews)"
        )
        if manifest["missing"]["images"]:
            print(f"warning: {len(manifest['missing']['images'])} image(s) could not be resolved", file=sys.stderr)
        print("serve with: " + manifest["commands"]["serve"])
        return 0
    if args.command == "serve":
        serve(args.bundle.resolve(), host=args.host, port=args.port)
        return 0
    candidates, _manifest = load_bundle(args.bundle.resolve())
    store = LabelStore(args.bundle.resolve() / LABELS_FILE)
    csv_text = render_export_csv(candidates, store.snapshot(), labeled_only=args.labeled_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(csv_text, encoding="utf-8-sig")
    labeled = sum(1 for candidate in candidates if candidate["candidate_id"] in store.snapshot())
    print(f"exported {len(candidates)} candidate(s), {labeled} labeled, to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
