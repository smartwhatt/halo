"""Controlled blind-solver comparison on a frozen VLM candidate pool.

Every frozen candidate is re-solved by two independent blind solvers on the same image +
question: GLM-5.3-Flash on Baseten and Qwen4 on OpenRouter by default. Nothing is
regenerated and no validation setting changes: the pool is only read. The prompt is the
standard blind-solver contract, which already asks each solver for its Thai answer, the
symbolic answer, confidence, ambiguity flags and its independently resolved
`referenced_entities`; the generator's answer, reasoning, labels and evidence never reach
a solver.

The pool comes either from frozen candidate artifacts (`--candidate-file`) or, for the
current QC comparison, from the exported ratings CSV (`--candidate-csv`): CSV rows become
candidates verbatim, `image_rejected` rows without a question are skipped, and the CSV
sha256 plus the ordered pair ids identify the pool. The CSV has no `grounded_labels`
column, so generator entities are reconstructed from the row's operation steps unless
`--entity-source` reads the frozen comparison artifacts' metadata.

Per candidate the run records the generator question/answer/entities/operation chain,
each solver's answer, confidence, ambiguity flags and entities, exact symbolic agreement
(`compare_answers`), normalized agreement through the reward normalizer
(`parse_answer`/`answers_equal`), entity-reference agreement against the generator's
entities, ambiguity, and token/cost/latency accounting. It writes `results.jsonl`,
`summary.json` (per solver, per configuration, plus the `--focus-config` subgroup
diagnostic) and a `human_qc.csv` of disagreements and ambiguous cases.

    python -m scripts.vlm_solver_comparison --dry-run
    python -m scripts.vlm_solver_comparison --candidate-csv ~/qc_comparison_ratings.csv \\
        --out-dir data/vlm_solver_comparison_current --concurrency 2 --max-cost-usd 3.0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.rewards.normalization import answers_equal, clean_surface, parse_answer
from thai_spatial.schemas import AnswerType, DifficultyBand, Direction, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import (
    SUPPORTED_ANSWER_TYPES,
    Agreement,
    SolverAnswer,
    StructuredVisionClient,
    VisionProviderError,
    VisionRequest,
    VlmOutputError,
    VlmQuestion,
    loads_provider_json,
    solver_from_payload,
)
from thai_spatial.vlm.providers import (
    PROVIDER_KEY_ENVS,
    ProviderConfig,
    VisionProviderConfigError,
    build_client,
)
from thai_spatial.vlm.solver import (
    LOW_CONFIDENCE_THRESHOLD,
    build_solve_prompt,
    compare_answers,
    is_ambiguous,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT_DIR = Path("data/vlm_solver_comparison")
#: The three frozen pilot configurations; labels default to the parent directory name.
_DEFAULT_CANDIDATE_FILES = (
    "data/vlm_revised_pilot/vlm_candidates.jsonl",
    "data/vlm_variant_contract/vlm_candidates.jsonl",
    "data/vlm_variant_skills/vlm_candidates.jsonl",
)
_DEFAULT_SOLVERS = (
    "glm=baseten:zai-org/GLM-5.3-Flash",
    "qwen=openrouter:qwen/qwen4-35b-a3b",
)
#: Cost estimate in USD per 1M (input, output) tokens, used only for accounting.
_PRICING: dict[tuple[str, str], tuple[float, float]] = {
    ("baseten", "zai-org/GLM-5.3-Flash"): (0.06, 0.36),
    ("openrouter", "qwen/qwen4-35b-a3b"): (0.024, 0.144),
}
_PRICING_SOURCE: dict[tuple[str, str], str] = {
    ("baseten", "zai-org/GLM-5.3-Flash"): "configs/data/vlm_generation.yaml price table (verified 2026-12-09)",
    ("openrouter", "qwen/qwen4-35b-a3b"): "OpenRouter /api/v1/models pricing (fetched 2026-12-09)",
}
#: Rough per-call token counts for the dry-run estimate only.
_ESTIMATED_INPUT_TOKENS = 1600
_ESTIMATED_OUTPUT_TOKENS = 450
_DEFAULT_MAX_TOKENS = 900
#: Shorter Vietnamese/Thai label fragments are ambiguous under substring matching.
_MIN_CONTAINMENT_CHARS = 3
_EXAMPLE_LIMIT = 10
_PROGRESS_EVERY = 10

#: CSV columns a frozen-pool row must carry to become a candidate.
_CSV_REQUIRED_FIELDS = (
    "pair_id",
    "image_id",
    "config",
    "task_type",
    "difficulty_band",
    "new_question",
    "new_answer_th",
    "new_answer_symbolic",
    "operation_steps",
    "reasoning_primitives",
    "solver_answer",
    "status",
    "image_path",
    "generator_model",
    "skill",
)
_CSV_IMAGE_REJECTED = "image_rejected"
#: Cell values the QC export uses for an absent question field.
_EMPTY_CELLS = frozenset({"", "-", "—"})
#: Operation-step primitives whose target describes a frame, not a visible object.
_NON_ENTITY_PRIMITIVES = frozenset({"TRANSFORM"})
#: Layout of the frozen comparison artifacts read by `--entity-source`.
_FROZEN_COMPARISON_FILE = "comparison.jsonl"
_FROZEN_METADATA_VARIANT = "variant_b"
#: Format of one flattened operation step: `N PRIMITIVE target[: detail][ <- N: detail]`.
_OPERATION_STEP_RE = re.compile(r"^(?P<step>\d+)\s+(?P<primitive>[A-Z_]+)\s+(?P<body>.+)$")


@dataclass(frozen=True, kw_only=True)
class SolverSpec:
    """One blind-solver backend and the price table used for its cost estimate."""

    name: str
    provider: str
    model: str
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "price_input_per_mtok": self.price_input_per_mtok,
            "price_output_per_mtok": self.price_output_per_mtok,
            "price_source": _PRICING_SOURCE.get(
                (self.provider, self.model), "not in the recorded price table; cost estimate is zero"
            ),
        }


@dataclass(frozen=True, kw_only=True)
class CallSettings:
    """One provider call policy: token cap, temperature and maximal attempts per solver."""

    max_tokens: int = _DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    attempts: int = 2


@dataclass(frozen=True, kw_only=True)
class Reference:
    """One object the solver independently identified in the question's image."""

    surface_th: str
    label_th: str
    attributes: tuple[str, ...]
    bbox: tuple[float, float, float, float] | None
    point: tuple[float, float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_th": self.surface_th,
            "label_th": self.label_th,
            "attributes": list(self.attributes),
            "bbox": None if self.bbox is None else list(self.bbox),
            "point": None if self.point is None else list(self.point),
        }


@dataclass(frozen=True, kw_only=True)
class ReferenceAgreement:
    """How a solver's references line up with the generator's grounded labels."""

    generator_labels: tuple[str, ...]
    matched: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]
    unmatched_references: tuple[str, ...]
    recall: float | None
    precision: float | None
    f1: float | None
    entity_agreement: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator_labels": list(self.generator_labels),
            "matched": [list(pair) for pair in self.matched],
            "missing": list(self.missing),
            "unmatched_references": list(self.unmatched_references),
            "recall": _rounded(self.recall),
            "precision": _rounded(self.precision),
            "f1": _rounded(self.f1),
            "entity_agreement": self.entity_agreement,
        }


@dataclass(frozen=True, kw_only=True)
class FrozenCandidate:
    """One already-generated candidate plus the question object comparison needs."""

    config: str
    pair_id: str
    image_id: str
    image_path: str
    question: VlmQuestion
    record: Mapping[str, Any]


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 3)


def _iso_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list | tuple):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


def _clean_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _load_secret_env(path: Path) -> None:
    """Load KEY=VALUE lines from the gitignored project secret file into os.environ."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_existing_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            print(f"warning: ignoring unreadable line {line_number} of {path}", file=sys.stderr)
            continue
        if isinstance(record, dict) and record.get("pair_id"):
            records.append(record)
    return records


def _parse_symbolic(value: object) -> SymbolicAnswer | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return SymbolicAnswer.from_dict(dict(value))
    except (TypeError, ValueError):
        return None


def _symbolic_equivalent(first: object, second: object) -> bool | None:
    """Whether two recorded symbolic answers are equal by the answer ontology's rule."""
    expected = _parse_symbolic(first)
    actual = _parse_symbolic(second)
    if expected is None or actual is None:
        return None
    if expected.type is not actual.type:
        return False
    if expected.type is AnswerType.DIRECTION:
        try:
            return Direction(str(expected.value)) is Direction(str(actual.value))
        except ValueError:
            return False
    return answers_equal(actual, expected)


def _normalized_equivalent(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Whether either answer's Thai surface normalizes to the other's symbolic answer."""
    pairs = (
        (first.get("answer_th"), second.get("answer_symbolic")),
        (second.get("answer_th"), first.get("answer_symbolic")),
    )
    for text, gold in pairs:
        gold_answer = _parse_symbolic(gold)
        if gold_answer is None or not isinstance(text, str):
            continue
        try:
            answer_type = AnswerType(gold_answer.type)
        except (TypeError, ValueError):
            continue
        parsed = parse_answer(text, answer_type)
        if parsed is not None and answers_equal(parsed, gold_answer):
            return True
    return False


def _format_symbolic(value: object) -> str:
    """Render a recorded symbolic answer compactly for the QC sheet."""
    if not isinstance(value, Mapping):
        return ""
    answer_type = str(value.get("type") or "")
    raw = value.get("value")
    if answer_type == "label":
        return f"label:{value.get('label_th') or raw}"
    if isinstance(raw, list):
        return f"{answer_type}:{'|'.join(str(item) for item in raw)}"
    return f"{answer_type}:{raw}"


def _format_references(references: object) -> str:
    if not isinstance(references, list):
        return ""
    rendered: list[str] = []
    for reference in references:
        if not isinstance(reference, Mapping):
            continue
        label = _clean_text(reference.get("label_th")) or _clean_text(reference.get("surface_th"))
        attributes = _string_list(reference.get("attributes"))
        bbox = reference.get("bbox")
        suffix = f" ({', '.join(attributes)})" if attributes else ""
        box = ""
        if isinstance(bbox, list) and len(bbox) == 4:
            box = " [" + ",".join(f"{float(value):.2f}" for value in bbox) + "]"
        rendered.append(f"{label}{suffix}{box}")
    return " | ".join(rendered)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def answer_schema_hint(answer_type: AnswerType) -> str:
    """Return the symbolic-shape hint `build_solve_prompt` expects for one answer type."""
    match answer_type:
        case AnswerType.BOOLEAN:
            return '{"type": "boolean", "value": true or false}'
        case AnswerType.COUNT:
            return '{"type": "count", "value": <non-negative integer>}'
        case AnswerType.DIRECTION:
            directions = ", ".join(member.value for member in Direction)
            return f'{{"type": "direction", "value": "<one of: {directions}>"}}'
        case AnswerType.LABEL:
            return '{"type": "label", "value": "<object label>", "label_th": "<Thai surface>"}'
        case AnswerType.ORDERED:
            return '{"type": "ordered", "value": ["<Thai surface of item 1>", "<Thai surface of item 2>"]}'
        case _:
            raise ValueError(f"the blind solver has no answer shape for {answer_type!r}")


# ---------------------------------------------------------------------------
# Frozen candidates
# ---------------------------------------------------------------------------


def question_from_candidate(record: Mapping[str, Any]) -> VlmQuestion:
    """Build the question object comparison needs from one frozen candidate record.

    Only the fields `compare_answers` and the blind prompt use are filled; the candidate's
    answer, labels and reasoning stay inside the record and never reach a solver.
    """
    symbolic = record.get("answer_symbolic")
    if not isinstance(symbolic, Mapping):
        raise ValueError("candidate has no answer_symbolic mapping")
    try:
        task_type = TaskType(str(record.get("task_type")))
    except ValueError:
        task_type = TaskType.RELATIVE_POSITION
    try:
        difficulty_band = DifficultyBand(str(record.get("difficulty_band")))
    except ValueError:
        difficulty_band = DifficultyBand.EASY
    try:
        reference_frame = ReferenceFrame(str(record.get("reference_frame")))
    except ValueError:
        reference_frame = ReferenceFrame.IMAGE
    answer_th = str(record.get("answer_th") or "")
    return VlmQuestion(
        question_th=str(record.get("question_th") or ""),
        answer_th=answer_th,
        answer_symbolic=SymbolicAnswer.from_dict(dict(symbolic)),
        task_type=task_type,
        difficulty_band=difficulty_band,
        reference_frame=reference_frame,
        visual_evidence=_string_list(record.get("visual_evidence")),
        spatial_operations=_string_list(record.get("reasoning_primitives")),
        reasoning_th=str(record.get("reasoning_th") or ""),
        grounded_labels=_string_list(record.get("grounded_labels")),
        uncertainty_flags=_string_list(record.get("uncertainty_flags")),
    )


def load_candidates(sources: Sequence[tuple[str | None, Path]]) -> tuple[list[FrozenCandidate], list[dict[str, Any]]]:
    """Read the frozen candidate artifacts; returns the candidates and their file metadata.

    `sources` pairs an optional config label with the artifact path. The label defaults to
    the artifact's parent directory name. Duplicate pair ids across sources raise, so one
    candidate can never be evaluated twice under the same identity.
    """
    candidates: list[FrozenCandidate] = []
    file_info: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    for label, path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"candidate artifact {path} does not exist; run the frozen VLM pilot first")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        config = label or path.parent.name
        file_info.append({"path": str(path), "config": config, "sha256": _sha256(path), "candidates": len(rows)})
        for index, record in enumerate(rows):
            if not isinstance(record, dict):
                raise ValueError(f"{path}: line {index + 1} is not a JSON object")
            image_id = str(record.get("image_id") or "")
            candidate_index = record.get("candidate_index", index)
            pair_id = f"{config}:{image_id}:{candidate_index}"
            if pair_id in seen_pair_ids:
                raise ValueError(f"duplicate candidate pair id {pair_id!r} across the frozen artifacts")
            seen_pair_ids.add(pair_id)
            try:
                question = question_from_candidate(record)
            except ValueError as error:
                raise ValueError(f"{path}: candidate {pair_id} is not a usable frozen candidate: {error}") from error
            candidates.append(
                FrozenCandidate(
                    config=config,
                    pair_id=pair_id,
                    image_id=image_id,
                    image_path=str(record.get("image_path") or ""),
                    question=question,
                    record=record,
                )
            )
    if not candidates:
        raise ValueError("the frozen candidate artifacts hold no candidates")
    return candidates, file_info


def candidate_sources(values: Sequence[str]) -> list[tuple[str | None, Path]]:
    """Parse `--candidate-file` values as `[LABEL=]PATH`."""
    sources: list[tuple[str | None, Path]] = []
    for value in values:
        label, separator, raw = value.partition("=")
        if separator and label and raw:
            sources.append((label.strip(), Path(raw).expanduser()))
        else:
            sources.append((None, Path(value).expanduser()))
    return sources


# ---------------------------------------------------------------------------
# Frozen candidates from the QC comparison CSV
# ---------------------------------------------------------------------------


def _csv_cell(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


def _parse_operation_steps(text: str) -> list[dict[str, Any]]:
    """Parse the CSV's flattened `N PRIMITIVE target[: detail] [<- N: detail]` chain."""
    steps: list[dict[str, Any]] = []
    for part in (piece.strip() for piece in text.split(" | ")):
        match = _OPERATION_STEP_RE.match(part) if part else None
        if match is None:
            continue
        chain, separator, dependency_text = match.group("body").partition(" <- ")
        target, _, detail = chain.partition(": ")
        depends_on: list[int] = []
        if separator:
            dependencies, _, dependency_detail = dependency_text.partition(": ")
            depends_on = [int(item) for item in re.findall(r"\d+", dependencies)]
            detail = dependency_detail
        steps.append(
            {
                "step": int(match.group("step")),
                "primitive": match.group("primitive"),
                "target": target.strip(),
                "depends_on": depends_on,
                "detail": detail.strip(),
            }
        )
    return steps


def _reconstructed_entities(steps: Sequence[Mapping[str, Any]]) -> list[str]:
    """Reconstruct the generator's grounded entities from operation-step targets.

    The QC CSV exports no `grounded_labels` column, so a target phrase (for example
    `ล้อหน้าซ้ายกับล้อหลังซ้าย`) is the row's only entity evidence; `TRANSFORM` targets
    describe a reference frame rather than a visible object.
    """
    entities: list[str] = []
    seen: set[str] = set()
    for step in steps:
        if step.get("primitive") in _NON_ENTITY_PRIMITIVES:
            continue
        target = step.get("target")
        if not isinstance(target, str):
            continue
        cleaned = " ".join(target.split())
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            entities.append(cleaned)
    return entities


def _parse_original_solver_answer(value: object) -> dict[str, Any] | None:
    """Parse the CSV's recorded original-pipeline solver answer, or None when absent."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return dict(payload) if isinstance(payload, dict) else None


def _pool_fingerprint(pair_ids: Sequence[str]) -> str:
    """One digest over the ordered pair ids, so the evaluated pool is identifiable."""
    digest = hashlib.sha256()
    digest.update("\n".join(pair_ids).encode("utf-8"))
    return digest.hexdigest()


def _enrich_candidates_from_frozen_metadata(candidates: Sequence[FrozenCandidate], root: Path) -> dict[str, Any]:
    """Fill grounded labels and evidence from the frozen comparison artifacts under `root`.

    Reads `<root>/<config>/comparison.jsonl` and matches records to candidates by the
    `<config>::<pair_id>` identity. A candidate without a matching record keeps its
    operation-step entities, so enrichment never changes which rows the pool holds.
    """
    by_pair = {candidate.pair_id: candidate for candidate in candidates}
    sources: list[dict[str, Any]] = []
    matched: set[str] = set()
    records = 0
    for config in dict.fromkeys(candidate.config for candidate in candidates):
        path = root / config / _FROZEN_COMPARISON_FILE
        if not path.is_file():
            sources.append({"config": config, "path": str(path), "found": False, "records": 0})
            continue
        found = 0
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}: line {line_number} is not valid JSON") from error
            if not isinstance(record, dict):
                continue
            candidate = by_pair.get(f"{config}::{record.get('pair_id')}")
            if candidate is None:
                continue
            metadata = (record.get(_FROZEN_METADATA_VARIANT) or {}).get("metadata")
            if not isinstance(metadata, Mapping):
                continue
            found += 1
            labels = _string_list(metadata.get("grounded_labels"))
            if labels:
                candidate.question.grounded_labels = labels
                candidate.record["grounded_labels"] = labels
                candidate.record["entity_source"] = "frozen_metadata"
                matched.add(candidate.pair_id)
            evidence = _string_list(metadata.get("visual_evidence"))
            if evidence:
                candidate.question.visual_evidence = evidence
            flags = _string_list(metadata.get("uncertainty_flags"))
            if flags:
                candidate.question.uncertainty_flags = flags
            steps = metadata.get("operation_steps")
            if isinstance(steps, list) and steps:
                candidate.record["operation_steps"] = list(steps)
        records += found
        sources.append({"config": config, "path": str(path), "found": True, "records": found})
    return {
        "kind": "frozen_metadata",
        "path": str(root),
        "records": records,
        "matched": len(matched),
        "missing": len(candidates) - len(matched),
        "configs": sources,
    }


def load_candidates_from_csv(
    path: Path,
    *,
    image_root: Path | None = None,
    entity_source: Path | None = None,
) -> tuple[list[FrozenCandidate], list[dict[str, Any]]]:
    """Convert QC comparison CSV rows into the frozen candidates one comparison evaluates.

    Each row keeps its CSV `pair_id`, config, image id, question, answer and status verbatim,
    so the CSV sha256 plus the ordered pair ids identify the exact pool. Rows that carry no
    question are skipped only when the image itself was rejected; any other unusable row
    raises. `image_root` rewrites the recorded LANTA image paths to a local root, and
    `entity_source` fills grounded labels from frozen comparison metadata when present.
    """
    if not path.is_file():
        raise FileNotFoundError(f"candidate CSV {path} does not exist")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        rows = [{key: value for key, value in raw.items() if isinstance(key, str)} for raw in reader]
    missing = [field for field in _CSV_REQUIRED_FIELDS if field not in fields]
    if missing:
        raise ValueError(f"candidate CSV {path} is missing columns: {', '.join(missing)}")
    candidates: list[FrozenCandidate] = []
    skipped: list[dict[str, str]] = []
    seen_pair_ids: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        pair_id = _csv_cell(row, "pair_id")
        if not pair_id:
            raise ValueError(f"{path}: line {line_number} has no pair_id")
        if pair_id in seen_pair_ids:
            raise ValueError(f"duplicate candidate pair id {pair_id!r} in {path}")
        seen_pair_ids.add(pair_id)
        status = _csv_cell(row, "status")
        question_th = _csv_cell(row, "new_question")
        if not question_th or question_th in _EMPTY_CELLS:
            if status == _CSV_IMAGE_REJECTED:
                skipped.append({"pair_id": pair_id, "status": status, "reason": "image_rejected without a question"})
                continue
            raise ValueError(f"{path}: candidate {pair_id} has no new_question")
        parts = pair_id.split("::")
        config = _csv_cell(row, "config") or (parts[0] if parts else "")
        if not config:
            raise ValueError(f"{path}: candidate {pair_id} has no config")
        image_id = _csv_cell(row, "image_id") or (parts[1] if len(parts) > 1 else "")
        if not image_id:
            raise ValueError(f"{path}: candidate {pair_id} has no image_id")
        image_path = _csv_cell(row, "image_path")
        if not image_path:
            raise ValueError(f"{path}: active candidate {pair_id} has no image_path")
        if image_root is not None:
            image_path = str(image_root.expanduser() / Path(image_path).name)
        symbolic_text = _csv_cell(row, "new_answer_symbolic")
        try:
            symbolic = json.loads(symbolic_text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: candidate {pair_id} has an unreadable new_answer_symbolic") from error
        if not isinstance(symbolic, dict):
            raise ValueError(f"{path}: candidate {pair_id} has a non-object new_answer_symbolic")
        steps = _parse_operation_steps(_csv_cell(row, "operation_steps"))
        record: dict[str, Any] = {
            **row,
            "question_th": question_th,
            "answer_th": _csv_cell(row, "new_answer_th"),
            "answer_symbolic": symbolic,
            "task_type": _csv_cell(row, "task_type"),
            "difficulty_band": _csv_cell(row, "difficulty_band"),
            "reference_frame": ReferenceFrame.IMAGE.value,
            "reasoning_primitives": [
                item.strip() for item in _csv_cell(row, "reasoning_primitives").split(";") if item.strip()
            ],
            "operation_steps": steps,
            "grounded_labels": _reconstructed_entities(steps),
            "visual_evidence": [],
            "reasoning_th": _csv_cell(row, "generator_reasoning"),
            "uncertainty_flags": [],
            "status": status,
            "selected": status == "selected",
            "requested_skill": _csv_cell(row, "skill") or None,
            "generator_model": _csv_cell(row, "generator_model") or None,
            "original_solver_answer": _parse_original_solver_answer(row.get("solver_answer")),
            "entity_source": "operation_steps",
        }
        try:
            question = question_from_candidate(record)
        except ValueError as error:
            raise ValueError(f"{path}: candidate {pair_id} is not usable: {error}") from error
        candidates.append(
            FrozenCandidate(
                config=config,
                pair_id=pair_id,
                image_id=image_id,
                image_path=image_path,
                question=question,
                record=record,
            )
        )
    if not candidates:
        raise ValueError(f"candidate CSV {path} holds no runnable candidates")
    info: dict[str, Any] = {
        "kind": "candidate_csv",
        "path": str(path),
        "sha256": _sha256(path),
        "rows": len(rows),
        "candidates": len(candidates),
        "skipped_rows": len(skipped),
        "skipped": skipped,
        "per_config": dict(Counter(candidate.config for candidate in candidates)),
        "selected": dict(Counter(candidate.config for candidate in candidates if candidate.record["selected"])),
        "original_solver_present": dict(
            Counter(
                candidate.config for candidate in candidates if candidate.record["original_solver_answer"] is not None
            )
        ),
        "pool_fingerprint": _pool_fingerprint([candidate.pair_id for candidate in candidates]),
        "entity_source": {"kind": "operation_steps", "matched": len(candidates), "missing": 0},
    }
    if entity_source is not None:
        info["entity_source"] = _enrich_candidates_from_frozen_metadata(candidates, entity_source.expanduser())
    return candidates, [info]


# ---------------------------------------------------------------------------
# Solver references
# ---------------------------------------------------------------------------


def _normalized_bbox(raw: object, index: int) -> tuple[tuple[float, float, float, float] | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, list | tuple) or len(raw) != 4:
        return None, f"references[{index}].bbox must be 4 numbers"
    values = [float(value) for value in raw if isinstance(value, int | float) and not isinstance(value, bool)]
    if len(values) != 4:
        return None, f"references[{index}].bbox must be 4 numbers"
    x1, y1, x2, y2 = values
    if not all(0.0 <= value <= 1.0 for value in values) or x2 <= x1 or y2 <= y1:
        return None, f"references[{index}].bbox is not a normalized non-empty box"
    return (x1, y1, x2, y2), None


def _normalized_point(raw: object, index: int) -> tuple[tuple[float, float] | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, list | tuple) or len(raw) != 2:
        return None, f"references[{index}].point must be 2 numbers"
    values = [float(value) for value in raw if isinstance(value, int | float) and not isinstance(value, bool)]
    if len(values) != 2 or not all(0.0 <= value <= 1.0 for value in values):
        return None, f"references[{index}].point is not a normalized image point"
    return (values[0], values[1]), None


def _reference_attributes(raw: object, index: int) -> tuple[list[str], list[str]]:
    if raw is None:
        return [], []
    if isinstance(raw, str):
        return _string_list(raw), []
    if not isinstance(raw, list | tuple):
        return [], [f"references[{index}].attributes must be a list of strings"]
    values = [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]
    return values, []


def parse_references(payload: Mapping[str, Any]) -> tuple[list[Reference], list[str]]:
    """Parse the solver's independent `referenced_entities` report; malformed boxes become issues.

    A missing or non-list `referenced_entities` field is reported as an issue and yields no
    references; a malformed bbox/point keeps the entity, drops the geometry and records
    the reason so overall response validity stays separate from entity agreement. The
    pre-canonical `references` key is read as a fallback for recorded older runs.
    """
    raw = payload.get("referenced_entities")
    field = "referenced_entities"
    if raw is None and "references" in payload:
        raw = payload.get("references")
        field = "references"
    if raw is None:
        return [], [f"{field} field is missing"]
    if not isinstance(raw, list):
        return [], [f"{field} must be a list"]
    references: list[Reference] = []
    issues: list[str] = []
    for index, entry in enumerate(raw, start=1):
        if not isinstance(entry, Mapping):
            issues.append(f"{field}[{index}] is not an object")
            continue
        label = _clean_text(entry.get("label_th")) or _clean_text(entry.get("surface_th"))
        if not label:
            issues.append(f"{field}[{index}] has neither label_th nor surface_th")
            continue
        attributes, attribute_issues = _reference_attributes(entry.get("attributes"), index)
        issues.extend(attribute_issues)
        bbox, bbox_issue = _normalized_bbox(entry.get("bbox"), index)
        if bbox_issue:
            issues.append(bbox_issue)
        point, point_issue = _normalized_point(entry.get("point"), index)
        if point_issue:
            issues.append(point_issue)
        references.append(
            Reference(
                surface_th=_clean_text(entry.get("surface_th")),
                label_th=label,
                attributes=tuple(attributes),
                bbox=bbox,
                point=point,
            )
        )
    return references, issues


def parse_solver_reply(payload: Mapping[str, Any]) -> tuple[SolverAnswer, list[Reference], list[str]]:
    """Parse one blind-solver payload into its answer contract plus reference report."""
    if not isinstance(payload, Mapping):
        raise VlmOutputError("solver output must be a JSON object")
    answer = solver_from_payload(dict(payload))
    references, issues = parse_references(payload)
    return answer, references, issues


def reference_key(text: str) -> str:
    """One comparable key for a Thai surface: cleaned, case-folded, no politeness noise."""
    return clean_surface(text).casefold()


def _reference_keys(reference: Reference) -> list[str]:
    keys: list[str] = []
    for surface in (reference.label_th, reference.surface_th, *reference.attributes):
        key = reference_key(surface)
        if key and key not in keys:
            keys.append(key)
    return keys


def _key_match(generator_key: str, reference_key_value: str) -> int:
    """2 on exact equality, 1 on a long-enough substring overlap, 0 otherwise."""
    if not generator_key or not reference_key_value:
        return 0
    if generator_key == reference_key_value:
        return 2
    if len(generator_key) < _MIN_CONTAINMENT_CHARS or len(reference_key_value) < _MIN_CONTAINMENT_CHARS:
        return 0
    if generator_key in reference_key_value or reference_key_value in generator_key:
        return 1
    return 0


def match_references(generator_labels: Sequence[str], references: Sequence[Reference]) -> ReferenceAgreement:
    """Match the generator's grounded labels one-to-one against the solver's references.

    Exact normalized equality wins over a substring overlap; an overlap counts only when
    both surfaces hold at least three characters. A reference's attributes count as its
    own surfaces, so a generator label like `รถสีแดง` matches the reference `รถ` whose
    attribute is `สีแดง`. Unmatched labels/references expose the mismatches a human
    reviews (for example fish sauce versus soy sauce).
    """
    labels: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label in generator_labels:
        key = reference_key(label)
        if key and key not in seen:
            seen.add(key)
            labels.append((label, key))
    scored: list[tuple[int, int, int]] = []
    for label_index, (_, label_key) in enumerate(labels):
        for reference_index, reference in enumerate(references):
            best = max((_key_match(label_key, key) for key in _reference_keys(reference)), default=0)
            if best:
                scored.append((best, label_index, reference_index))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_labels: set[int] = set()
    matched_references: set[int] = set()
    matched: list[tuple[str, str]] = []
    for _, label_index, reference_index in scored:
        if label_index in matched_labels or reference_index in matched_references:
            continue
        matched_labels.add(label_index)
        matched_references.add(reference_index)
        matched.append((labels[label_index][0], references[reference_index].label_th))
    missing = [label for index, (label, _) in enumerate(labels) if index not in matched_labels]
    unmatched = [reference.label_th for index, reference in enumerate(references) if index not in matched_references]
    recall = len(matched) / len(labels) if labels else None
    precision = len(matched) / len(references) if references else None
    if recall is not None and precision is not None:
        f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    else:
        f1 = None
    entity_agreement = None if recall is None else recall == 1.0 and (precision is None or precision == 1.0)
    return ReferenceAgreement(
        generator_labels=tuple(label for label, _ in labels),
        matched=tuple(matched),
        missing=tuple(missing),
        unmatched_references=tuple(unmatched),
        recall=recall,
        precision=precision,
        f1=f1,
        entity_agreement=entity_agreement,
    )


# ---------------------------------------------------------------------------
# One solver call
# ---------------------------------------------------------------------------


def _blank_evaluation(spec: SolverSpec, *, attempts: int, error: str | None, skipped: bool = False) -> dict[str, Any]:
    """The per-solver record before (or instead of) a successful answer."""
    return {
        "solver": spec.name,
        "provider": spec.provider,
        "model": spec.model,
        "valid": False,
        "skipped": skipped,
        "attempts": attempts,
        "error": error,
        "answer_th": None,
        "answer_symbolic": None,
        "confidence": None,
        "ambiguity_flags": [],
        "references": [],
        "reference_issues": [],
        "references_valid": False,
        "reference_agreement": None,
        "agreement": None,
        "agreement_reason": None,
        "normalized_agreement": False,
        "normalized_value": None,
        "explicit_mismatches": [],
        "ambiguous": None,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "latency_seconds": 0.0,
    }


def _question_answer_type(question: VlmQuestion) -> AnswerType:
    try:
        answer_type = AnswerType(question.answer_symbolic.type)
    except (TypeError, ValueError) as error:
        raise VlmOutputError(
            f"generator answer type {question.answer_symbolic.type!r} is not in the answer ontology"
        ) from error
    if answer_type.value not in SUPPORTED_ANSWER_TYPES:
        raise VlmOutputError(f"the blind solver does not support answer type {answer_type.value!r}")
    return answer_type


def _normalized_agreement(question: VlmQuestion, answer: SolverAnswer) -> tuple[bool, dict[str, Any] | None]:
    """Whether the solver's Thai answer normalizes to the generator's symbolic answer."""
    expected = question.answer_symbolic
    try:
        answer_type = AnswerType(expected.type)
    except (TypeError, ValueError):
        return False, None
    parsed = parse_answer(answer.answer_th, answer_type)
    if parsed is None:
        return False, None
    return answers_equal(parsed, expected), parsed.to_dict()


def _explicit_mismatches(question: VlmQuestion, answer: SolverAnswer) -> list[dict[str, str]]:
    """Name a concrete label-answer contradiction, e.g. the generator saw fish sauce."""
    expected = question.answer_symbolic
    actual = answer.answer_symbolic
    if expected.type is not AnswerType.LABEL:
        return []
    expected_surface = expected.label_th or str(expected.value)
    actual_surface = actual.label_th or str(actual.value)
    if reference_key(expected_surface) == reference_key(actual_surface):
        return []
    return [{"kind": "label_answer", "generator": expected_surface, "solver": actual_surface}]


def _solver_request(candidate: FrozenCandidate, spec: SolverSpec, settings: CallSettings) -> VisionRequest:
    answer_type = _question_answer_type(candidate.question)
    system_prompt, user_prompt = build_solve_prompt(
        candidate.question.question_th,
        candidate.question.task_type.value,
        answer_schema_hint(answer_type),
    )
    return VisionRequest(
        model=spec.model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=candidate.image_path,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        metadata={"stage": "solver_comparison", "pair_id": candidate.pair_id, "solver": spec.name},
    )


def evaluate_solver(
    client: StructuredVisionClient,
    candidate: FrozenCandidate,
    spec: SolverSpec,
    settings: CallSettings,
) -> dict[str, Any]:
    """Run one blind solve against one candidate and return its comparison record.

    Only a transport/contract failure and nothing about the image or question is retried,
    at most `settings.attempts` times in total. The generator's answer, reasoning, labels
    and evidence never reach the provider.
    """
    request = _solver_request(candidate, spec, settings)
    attempts = 0
    tokens_in = 0
    tokens_out = 0
    cost_usd = 0.0
    latency_seconds = 0.0
    last_error = "solver was not attempted"
    while attempts < settings.attempts:
        attempts += 1
        try:
            response = client.complete(request)
        except VisionProviderError as error:
            last_error = f"provider error: {error}"
            continue
        tokens_in += response.tokens_in
        tokens_out += response.tokens_out
        cost_usd += response.cost_usd
        latency_seconds += response.latency_seconds
        try:
            payload = response.payload if response.payload is not None else loads_provider_json(response.text)
            answer, references, reference_issues = parse_solver_reply(payload)
        except VlmOutputError as error:
            last_error = f"contract error: {error}"
            continue
        agreement, agreement_reason = compare_answers(candidate.question, answer)
        normalized, normalized_value = _normalized_agreement(candidate.question, answer)
        reference_agreement = match_references(candidate.question.grounded_labels, references)
        evaluation = _blank_evaluation(spec, attempts=attempts, error=None)
        evaluation.update(
            {
                "valid": True,
                "answer_th": answer.answer_th,
                "answer_symbolic": answer.answer_symbolic.to_dict(),
                "confidence": answer.confidence,
                "ambiguity_flags": list(answer.ambiguity_flags),
                "references": [reference.to_dict() for reference in references],
                "reference_issues": list(reference_issues),
                "references_valid": not reference_issues,
                "reference_agreement": reference_agreement.to_dict(),
                "agreement": agreement.value,
                "agreement_reason": agreement_reason,
                "normalized_agreement": normalized,
                "normalized_value": normalized_value,
                "explicit_mismatches": _explicit_mismatches(candidate.question, answer),
                "ambiguous": is_ambiguous(answer),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_seconds": latency_seconds,
            }
        )
        return evaluation
    return _blank_evaluation(spec, attempts=attempts, error=last_error)


# ---------------------------------------------------------------------------
# One candidate pair
# ---------------------------------------------------------------------------


def _original_solver_record(candidate: FrozenCandidate) -> dict[str, Any]:
    """The original pipeline's recorded solver answer compared on the same question.

    The QC CSV stores a solver answer only for the rows the original pipeline solved; the
    comparison keeps that gap visible instead of reading a missing answer as a failure.
    """
    payload = candidate.record.get("original_solver_answer")
    block: dict[str, Any] = {
        "present": payload is not None,
        "valid": False,
        "error": None,
        "answer_th": None,
        "answer_symbolic": None,
        "confidence": None,
        "ambiguity_flags": [],
        "agreement": None,
        "agreement_reason": None,
        "normalized_agreement": False,
        "ambiguous": None,
    }
    if not isinstance(payload, Mapping):
        return block
    try:
        answer = solver_from_payload(dict(payload))
    except (VlmOutputError, TypeError) as error:
        block["error"] = f"recorded solver answer is not a valid solver payload: {error}"
        return block
    agreement, reason = compare_answers(candidate.question, answer)
    normalized, _ = _normalized_agreement(candidate.question, answer)
    block.update(
        {
            "valid": True,
            "answer_th": answer.answer_th,
            "answer_symbolic": answer.answer_symbolic.to_dict(),
            "confidence": answer.confidence,
            "ambiguity_flags": list(answer.ambiguity_flags),
            "agreement": agreement.value,
            "agreement_reason": reason,
            "normalized_agreement": normalized,
            "ambiguous": is_ambiguous(answer),
        }
    )
    return block


def build_pair_record(
    candidate: FrozenCandidate,
    solvers: Sequence[SolverSpec],
    evaluations: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble one candidate's generator block, both solver records and the comparison."""
    record = candidate.record
    generator = {
        "answer_th": record.get("answer_th"),
        "answer_symbolic": record.get("answer_symbolic"),
        "grounded_labels": _string_list(record.get("grounded_labels")),
        "entity_source": record.get("entity_source"),
        "operation_chain": record.get("operation_steps") or [],
        "uncertainty_flags": _string_list(record.get("uncertainty_flags")),
        "status": record.get("status"),
        "rejection_codes": _string_list(record.get("rejection_codes")),
        "generator_model": record.get("generator_model"),
    }
    solver_records = {spec.name: evaluations[spec.name] for spec in solvers}
    comparison = _comparison_block(candidate, solvers, solver_records)
    return {
        "pair_id": candidate.pair_id,
        "config": candidate.config,
        "image_id": candidate.image_id,
        "image_path": candidate.image_path,
        "domain": record.get("domain"),
        "question_th": candidate.question.question_th,
        "task_type": candidate.question.task_type.value,
        "difficulty_band": candidate.question.difficulty_band.value,
        "reference_frame": candidate.question.reference_frame.value,
        "status": record.get("status"),
        "selected": bool(record.get("selected")),
        "requested_skill": record.get("requested_skill") or record.get("skill"),
        "generator": generator,
        "original_solver": _original_solver_record(candidate),
        "solvers": solver_records,
        "comparison": comparison,
    }


def _comparison_block(
    candidate: FrozenCandidate,
    solvers: Sequence[SolverSpec],
    solver_records: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[str] = []
    for spec in solvers:
        evaluation = solver_records.get(spec.name) or {}
        if not evaluation.get("valid"):
            reasons.append(f"invalid_solver_response:{spec.name}")
            continue
        agreement = evaluation.get("agreement")
        if agreement == Agreement.DISAGREE.value:
            reasons.append(f"solver_disagrees:{spec.name}")
        elif agreement == Agreement.UNVERIFIED.value:
            reasons.append(f"solver_unverified:{spec.name}")
        if evaluation.get("ambiguous"):
            reasons.append(f"solver_ambiguous:{spec.name}")
        if evaluation.get("explicit_mismatches"):
            reasons.append(f"explicit_label_mismatch:{spec.name}")
    solver_pair: dict[str, Any] = {}
    names = [spec.name for spec in solvers]
    if len(names) >= 2:
        first, second = solver_records.get(names[0]) or {}, solver_records.get(names[1]) or {}
        if first.get("valid") and second.get("valid"):
            equivalent = _symbolic_equivalent(first.get("answer_symbolic"), second.get("answer_symbolic"))
            normalized = _normalized_equivalent(first, second)
            solver_pair = {
                "solvers": [names[0], names[1]],
                "symbolic_agreement": equivalent,
                "normalized_agreement": normalized,
            }
            if equivalent is False:
                reasons.append("solvers_disagree_with_each_other")
            elif normalized is False:
                reasons.append("solvers_normalized_answers_disagree")
    ambiguous = any((solver_records.get(spec.name) or {}).get("ambiguous") for spec in solvers)
    return {"solver_pair": solver_pair, "ambiguous": ambiguous, "review_reasons": reasons}


# ---------------------------------------------------------------------------
# Pool execution
# ---------------------------------------------------------------------------


def _skipped_evaluation(spec: SolverSpec, reason: str) -> dict[str, Any]:
    return _blank_evaluation(spec, attempts=0, error=reason, skipped=True)


def evaluate_pool(
    candidates: Sequence[FrozenCandidate],
    solvers: Sequence[SolverSpec],
    clients: Mapping[str, StructuredVisionClient],
    *,
    settings: CallSettings,
    concurrency: int = 4,
    max_cost_usd: float | None = None,
    results_path: Path | None = None,
    skip_pair_ids: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], int]:
    """Blind-solve every candidate that is not in `skip_pair_ids`, both solvers each.

    Returns the pair records (completion order) and the number of calls not attempted
    because the cost cap was reached. Records are appended to `results_path` as soon as
    both solvers of one candidate are done, so a partial run stays readable.
    """
    for spec in solvers:
        if spec.name not in clients:
            raise ValueError(f"no client was provided for solver {spec.name!r}")
    ordered = [candidate for candidate in candidates if candidate.pair_id not in skip_pair_ids]
    total_pairs = len(ordered)
    records: list[dict[str, Any]] = []
    buffers: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    pending: deque[tuple[FrozenCandidate, SolverSpec]] = deque(
        (candidate, spec) for candidate in ordered for spec in solvers
    )
    in_flight: dict[Future[dict[str, Any]], tuple[FrozenCandidate, SolverSpec]] = {}
    spent = 0.0
    skipped_calls = 0
    cap_reached = max_cost_usd is not None and max_cost_usd <= 0.0
    handle = None
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        handle = results_path.open("a" if skip_pair_ids else "w", encoding="utf-8")

    def emit(record: dict[str, Any]) -> None:
        records.append(record)
        if handle is not None:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        if _PROGRESS_EVERY and (len(records) % _PROGRESS_EVERY == 0 or len(records) == total_pairs):
            print(f"[solver-comparison] {len(records)}/{total_pairs} candidates evaluated", flush=True)

    def finalize(candidate: FrozenCandidate) -> int:
        unfinished = 0
        evaluations = buffers.pop(candidate.pair_id, {})
        for spec in solvers:
            if spec.name not in evaluations:
                evaluations[spec.name] = _skipped_evaluation(spec, "cost_cap_exceeded")
                unfinished += 1
        emit(build_pair_record(candidate, solvers, evaluations))
        return unfinished

    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            while pending or in_flight:
                while pending and len(in_flight) < max(1, concurrency) and not cap_reached:
                    candidate, spec = pending.popleft()
                    future = pool.submit(evaluate_solver, clients[spec.name], candidate, spec, settings)
                    in_flight[future] = (candidate, spec)
                if not in_flight:
                    break
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    candidate, spec = in_flight.pop(future)
                    try:
                        evaluation = future.result()
                    except Exception as error:  # keep the batch alive; the failure is recorded per candidate
                        print(
                            f"warning: solver {spec.name} crashed on {candidate.pair_id}: "
                            f"{type(error).__name__}: {error}",
                            file=sys.stderr,
                        )
                        evaluation = _blank_evaluation(
                            spec, attempts=0, error=f"internal error: {type(error).__name__}: {error}"
                        )
                    buffers[candidate.pair_id][spec.name] = evaluation
                    spent += float(evaluation.get("cost_usd") or 0.0)
                    if len(buffers[candidate.pair_id]) == len(solvers):
                        finalize(candidate)
                    if max_cost_usd is not None and spent >= max_cost_usd:
                        cap_reached = True
        completed = {record["pair_id"] for record in records}
        for candidate in ordered:
            if candidate.pair_id in completed:
                continue
            skipped_calls += finalize(candidate)
    finally:
        if handle is not None:
            handle.close()
    return records, skipped_calls


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _solver_metrics(records: Sequence[Mapping[str, Any]], solver_name: str) -> dict[str, Any]:
    """One solver's rates and cost over a set of candidate pair records."""
    evaluations = [(record.get("solvers") or {}).get(solver_name) or {} for record in records]
    valid = [evaluation for evaluation in evaluations if evaluation.get("valid")]
    agreements = Counter(str(evaluation.get("agreement")) for evaluation in valid)
    references = [
        evaluation["reference_agreement"]
        for evaluation in valid
        if isinstance(evaluation.get("reference_agreement"), Mapping)
    ]
    confidence_values = [
        float(evaluation["confidence"])
        for evaluation in valid
        if isinstance(evaluation.get("confidence"), int | float) and not isinstance(evaluation.get("confidence"), bool)
    ]
    latency_values = [
        float(evaluation["latency_seconds"])
        for evaluation in valid
        if isinstance(evaluation.get("latency_seconds"), int | float) and evaluation["latency_seconds"] > 0
    ]
    recall_values = [float(reference["recall"]) for reference in references if reference.get("recall") is not None]
    precision_values = [
        float(reference["precision"]) for reference in references if reference.get("precision") is not None
    ]
    f1_values = [float(reference["f1"]) for reference in references if reference.get("f1") is not None]
    ambiguity = sum(1 for evaluation in valid if evaluation.get("ambiguous"))
    flagged = sum(1 for evaluation in valid if evaluation.get("ambiguity_flags"))
    low_confidence = sum(
        1
        for evaluation in valid
        if isinstance(evaluation.get("confidence"), int | float)
        and float(evaluation["confidence"]) < LOW_CONFIDENCE_THRESHOLD
    )
    cost_usd = sum(float(evaluation.get("cost_usd") or 0.0) for evaluation in evaluations)
    tokens_in = sum(int(evaluation.get("tokens_in") or 0) for evaluation in evaluations)
    tokens_out = sum(int(evaluation.get("tokens_out") or 0) for evaluation in evaluations)
    return {
        "candidates": len(records),
        "valid_responses": len(valid),
        "validity_rate": _rate(len(valid), len(records)),
        "invalid_responses": len(records) - len(valid),
        "skipped_responses": sum(1 for evaluation in evaluations if evaluation.get("skipped")),
        "calls_attempted": sum(int(evaluation.get("attempts") or 0) for evaluation in evaluations),
        "exact_agree": agreements.get(Agreement.AGREE.value, 0),
        "exact_disagree": agreements.get(Agreement.DISAGREE.value, 0),
        "exact_unverified": agreements.get(Agreement.UNVERIFIED.value, 0),
        "exact_agreement_rate": _rate(agreements.get(Agreement.AGREE.value, 0), len(valid)),
        "exact_disagreement_rate": _rate(agreements.get(Agreement.DISAGREE.value, 0), len(valid)),
        "normalized_agree": sum(1 for evaluation in valid if evaluation.get("normalized_agreement")),
        "normalized_agreement_rate": _rate(
            sum(1 for evaluation in valid if evaluation.get("normalized_agreement")), len(valid)
        ),
        "reference_scored": len(references),
        "reference_validity_rate": _rate(
            sum(1 for evaluation in valid if evaluation.get("references_valid")), len(valid)
        ),
        "reference_recall_mean": _mean(recall_values),
        "reference_precision_mean": _mean(precision_values),
        "reference_f1_mean": _mean(f1_values),
        "reference_full_recall_rate": _rate(sum(1 for value in recall_values if value == 1.0), len(recall_values)),
        "entity_agreement_rate": _rate(
            sum(1 for reference in references if reference.get("entity_agreement")), len(references)
        ),
        "ambiguous": ambiguity,
        "ambiguity_rate": _rate(ambiguity, len(valid)),
        "ambiguity_flag_rate": _rate(flagged, len(valid)),
        "low_confidence_rate": _rate(low_confidence, len(valid)),
        "mean_confidence": _mean(confidence_values),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": round(cost_usd, 6),
        "cost_per_candidate": round(cost_usd / len(records), 6) if records else None,
        "mean_latency_seconds": _mean(latency_values),
        "p95_latency_seconds": _percentile(latency_values, 0.95),
    }


def _pairwise_metrics(records: Sequence[Mapping[str, Any]], solver_names: Sequence[str]) -> dict[str, Any]:
    """Agreement between the first two configured solvers over one set of records."""
    if len(solver_names) < 2:
        return {}
    first_name, second_name = solver_names[0], solver_names[1]
    both: list[tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
    one_invalid = 0
    for record in records:
        solvers = record.get("solvers") or {}
        first = solvers.get(first_name) or {}
        second = solvers.get(second_name) or {}
        if bool(first.get("valid")) != bool(second.get("valid")):
            one_invalid += 1
        if first.get("valid") and second.get("valid"):
            both.append((record, first, second))
    symbolic = 0
    normalized = 0
    ambiguity_split = 0
    both_agree = 0
    one_agrees = 0
    neither = 0
    for _, first, second in both:
        if _symbolic_equivalent(first.get("answer_symbolic"), second.get("answer_symbolic")):
            symbolic += 1
        if _normalized_equivalent(first, second):
            normalized += 1
        if bool(first.get("ambiguous")) != bool(second.get("ambiguous")):
            ambiguity_split += 1
        agreements = {first.get("agreement"), second.get("agreement")}
        if agreements == {Agreement.AGREE.value}:
            both_agree += 1
        elif Agreement.AGREE.value in agreements:
            one_agrees += 1
        else:
            neither += 1
    return {
        "solvers": [first_name, second_name],
        "both_valid": len(both),
        "one_invalid": one_invalid,
        "symbolic_agreement": symbolic,
        "symbolic_agreement_rate": _rate(symbolic, len(both)),
        "normalized_agreement": normalized,
        "normalized_agreement_rate": _rate(normalized, len(both)),
        "both_agree_with_generator": both_agree,
        "one_agrees_with_generator": one_agrees,
        "neither_agrees_with_generator": neither,
        "ambiguity_disagreement": ambiguity_split,
    }


def _examples(records: Sequence[Mapping[str, Any]], solver_names: Sequence[str]) -> dict[str, Any]:
    """A bounded set of concrete disagreement and ambiguity cases for the report."""
    disagreements: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ambiguities: dict[str, list[dict[str, Any]]] = defaultdict(list)
    entity_mismatches: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        solvers = record.get("solvers") or {}
        for name in solver_names:
            evaluation = solvers.get(name) or {}
            if evaluation.get("agreement") == Agreement.DISAGREE.value and len(disagreements[name]) < _EXAMPLE_LIMIT:
                disagreements[name].append(
                    {
                        "pair_id": record.get("pair_id"),
                        "config": record.get("config"),
                        "question_th": record.get("question_th"),
                        "generator_answer": (record.get("generator") or {}).get("answer_th"),
                        "solver_answer": evaluation.get("answer_th"),
                        "solver_symbolic": evaluation.get("answer_symbolic"),
                        "reason": evaluation.get("agreement_reason"),
                    }
                )
            if evaluation.get("ambiguous") and len(ambiguities[name]) < _EXAMPLE_LIMIT:
                ambiguities[name].append(
                    {
                        "pair_id": record.get("pair_id"),
                        "config": record.get("config"),
                        "question_th": record.get("question_th"),
                        "confidence": evaluation.get("confidence"),
                        "ambiguity_flags": evaluation.get("ambiguity_flags"),
                        "answer_th": evaluation.get("answer_th"),
                    }
                )
            reference = evaluation.get("reference_agreement")
            if (
                evaluation.get("valid")
                and isinstance(reference, Mapping)
                and (reference.get("missing") or reference.get("unmatched_references"))
                and len(entity_mismatches[name]) < _EXAMPLE_LIMIT
            ):
                entity_mismatches[name].append(
                    {
                        "pair_id": record.get("pair_id"),
                        "config": record.get("config"),
                        "question_th": record.get("question_th"),
                        "generator_labels": (record.get("generator") or {}).get("grounded_labels"),
                        "solver_references": [
                            item.get("label_th")
                            for item in evaluation.get("references") or []
                            if isinstance(item, Mapping)
                        ],
                        "missing_generator_labels": reference.get("missing"),
                        "unmatched_solver_references": reference.get("unmatched_references"),
                    }
                )
    return {
        "disagreements": dict(disagreements),
        "ambiguities": dict(ambiguities),
        "entity_reference_mismatches": dict(entity_mismatches),
    }


def _original_solver_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Coverage and generator agreement of the original pipeline's recorded solver answer."""
    evaluations = [record.get("original_solver") or {} for record in records]
    present = [evaluation for evaluation in evaluations if evaluation.get("present")]
    valid = [evaluation for evaluation in present if evaluation.get("valid")]
    agreements = Counter(str(evaluation.get("agreement")) for evaluation in valid)
    confidence_values = [
        float(evaluation["confidence"])
        for evaluation in valid
        if isinstance(evaluation.get("confidence"), int | float) and not isinstance(evaluation.get("confidence"), bool)
    ]
    ambiguous = sum(1 for evaluation in valid if evaluation.get("ambiguous"))
    return {
        "present": len(present),
        "present_rate": _rate(len(present), len(records)),
        "valid": len(valid),
        "validity_rate": _rate(len(valid), len(present)),
        "exact_agree": agreements.get(Agreement.AGREE.value, 0),
        "exact_disagree": agreements.get(Agreement.DISAGREE.value, 0),
        "exact_agreement_rate": _rate(agreements.get(Agreement.AGREE.value, 0), len(valid)),
        "exact_disagreement_rate": _rate(agreements.get(Agreement.DISAGREE.value, 0), len(valid)),
        "normalized_agreement_rate": _rate(
            sum(1 for evaluation in valid if evaluation.get("normalized_agreement")), len(valid)
        ),
        "ambiguous": ambiguous,
        "ambiguity_rate": _rate(ambiguous, len(valid)),
        "mean_confidence": _mean(confidence_values),
    }


def _coverage_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How many candidates one set holds, was selected, and the original pipeline had solved."""
    selected = sum(1 for record in records if record.get("selected"))
    solved = sum(1 for record in records if (record.get("original_solver") or {}).get("present"))
    return {
        "candidates": len(records),
        "images": len({str(record.get("image_id")) for record in records}),
        "selected": selected,
        "original_solver_present": solved,
        "selected_with_original_solver": sum(
            1 for record in records if record.get("selected") and (record.get("original_solver") or {}).get("present")
        ),
    }


def _subgroup_metrics(records: Sequence[Mapping[str, Any]], solver_names: Sequence[str]) -> dict[str, Any]:
    """Every primary metric over one named subset of the pool."""
    return {
        "coverage": _coverage_counts(records),
        "per_solver": {name: _solver_metrics(records, name) for name in solver_names},
        "between_solvers": _pairwise_metrics(records, solver_names),
        "original_solver": _original_solver_metrics(records),
    }


def _split_metrics(records: Sequence[Mapping[str, Any]], solver_names: Sequence[str]) -> dict[str, Any]:
    """Split one set by original-pipeline solver coverage and by the QC selection verdict."""
    present = [record for record in records if (record.get("original_solver") or {}).get("present")]
    absent = [record for record in records if not (record.get("original_solver") or {}).get("present")]
    selected = [record for record in records if record.get("selected")]
    unselected = [record for record in records if not record.get("selected")]
    return {
        "coverage": _coverage_counts(records),
        "original_solver_present": {
            "yes": _subgroup_metrics(present, solver_names),
            "no": _subgroup_metrics(absent, solver_names),
        },
        "selected": {
            "yes": _subgroup_metrics(selected, solver_names),
            "no": _subgroup_metrics(unselected, solver_names),
        },
    }


def _focus_row(record: Mapping[str, Any], solver_names: Sequence[str]) -> dict[str, Any]:
    """One compact row of the focus-configuration comparison for the QC summary."""
    original = record.get("original_solver") or {}
    row: dict[str, Any] = {
        "pair_id": record.get("pair_id"),
        "status": record.get("status"),
        "selected": bool(record.get("selected")),
        "question_th": record.get("question_th"),
        "generator_answer_th": (record.get("generator") or {}).get("answer_th"),
        "original_solver_present": bool(original.get("present")),
        "original_solver_answer_th": original.get("answer_th"),
        "original_solver_agreement": original.get("agreement"),
    }
    for name in solver_names:
        evaluation = (record.get("solvers") or {}).get(name) or {}
        row[f"{name}_answer_th"] = evaluation.get("answer_th")
        row[f"{name}_agreement"] = evaluation.get("agreement")
        row[f"{name}_confidence"] = evaluation.get("confidence")
        row[f"{name}_ambiguous"] = evaluation.get("ambiguous")
    return row


def aggregate(
    records: Sequence[Mapping[str, Any]],
    *,
    solvers: Sequence[SolverSpec],
    file_info: Sequence[Mapping[str, Any]],
    config_order: Sequence[str],
    pool_size: int,
    started_at: str,
    elapsed_seconds: float,
    skipped_calls: int,
    out_dir: Path,
    focus_config: str | None = None,
) -> dict[str, Any]:
    """Build the per-solver, per-configuration, subgroup and focus-configuration summary."""
    solver_names = [spec.name for spec in solvers]
    per_solver = {name: _solver_metrics(records, name) for name in solver_names}
    per_config: dict[str, Any] = {}
    for config in config_order:
        subset = [record for record in records if record.get("config") == config]
        if not subset:
            continue
        per_config[config] = {
            "candidates": len(subset),
            "coverage": _coverage_counts(subset),
            "per_solver": {name: _solver_metrics(subset, name) for name in solver_names},
            "between_solvers": _pairwise_metrics(subset, solver_names),
            "original_solver": _original_solver_metrics(subset),
            "splits": _split_metrics(subset, solver_names),
            "answer_types": dict(
                Counter(
                    str(((record.get("generator") or {}).get("answer_symbolic") or {}).get("type"))
                    for record in subset
                )
            ),
        }
    source = str(file_info[0].get("kind")) if len(file_info) == 1 else "candidate_artifacts"
    frozen_pool: dict[str, Any] = {
        "source": source,
        "available_candidates": pool_size,
        "evaluated_candidates": len(records),
        "images": len({str(record.get("image_id")) for record in records}),
        "per_config": dict(Counter(str(record.get("config")) for record in records)),
        "files": [dict(info) for info in file_info],
    }
    if source == "candidate_csv":
        info = file_info[0]
        frozen_pool.update(
            {
                "csv_sha256": info.get("sha256"),
                "csv_rows": info.get("rows"),
                "skipped_rows": info.get("skipped_rows"),
                "skipped": info.get("skipped"),
                "pool_fingerprint": info.get("pool_fingerprint"),
                "entity_source": info.get("entity_source"),
            }
        )
    focus: dict[str, Any] | None = None
    if focus_config is not None:
        focus_records = [record for record in records if record.get("config") == focus_config]
        if not focus_records:
            raise ValueError(f"focus configuration {focus_config!r} is not in the evaluated pool")
        focus = {
            "config": focus_config,
            "coverage": _coverage_counts(focus_records),
            "splits": _split_metrics(focus_records, solver_names),
            "candidates": [_focus_row(record, solver_names) for record in focus_records],
        }
    any_ambiguity = sum(
        1
        for record in records
        if any((record.get("solvers") or {}).get(name, {}).get("ambiguous") for name in solver_names)
    )
    generator_uncertainty = sum(1 for record in records if (record.get("generator") or {}).get("uncertainty_flags"))
    notes = [
        "No candidate was regenerated: the frozen pool was only read.",
        "Solver cost is estimated from the recorded provider price table, not from billing.",
        "Entity-reference matching is normalized Thai label equality first, then a "
        f"substring overlap of at least {_MIN_CONTAINMENT_CHARS} characters; attributes count "
        "as the reference's own surfaces.",
        "Exact agreement is `compare_answers`; normalized agreement is "
        "`parse_answer`/`answers_equal` over the solver's Thai answer.",
    ]
    if source == "candidate_csv":
        entity_source = (frozen_pool.get("entity_source") or {}).get("kind", "operation_steps")
        notes.extend(
            [
                "The evaluated pool is exactly the frozen QC comparison CSV rows: pair ids are kept "
                "verbatim, image_rejected rows without a question are skipped, and the CSV sha256 "
                "plus the ordered pair-id fingerprint identify the pool.",
                f"Generator grounded entities come from {entity_source}; the CSV itself exports no "
                "grounded_labels column, so operation-step targets are the fallback.",
                "`original_solver` is the solver answer the original pipeline recorded in the CSV; "
                "its presence is pipeline coverage, not a success verdict, and the independent "
                "run solves every candidate regardless.",
            ]
        )
    return {
        "generated_at": _iso_now(),
        "started_at": started_at,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "out_dir": str(out_dir),
        "frozen_pool": frozen_pool,
        "solvers": [spec.to_dict() for spec in solvers],
        "calls": {
            "attempted": sum(int(metrics["calls_attempted"]) for metrics in per_solver.values()),
            "valid": sum(int(metrics["valid_responses"]) for metrics in per_solver.values()),
            "invalid": sum(int(metrics["invalid_responses"]) for metrics in per_solver.values()),
            "skipped": skipped_calls,
        },
        "per_solver": per_solver,
        "per_config": per_config,
        "subgroups": _split_metrics(records, solver_names),
        "focus_config": focus,
        "between_solvers": _pairwise_metrics(records, solver_names),
        "ambiguity": {
            "candidates": len(records),
            "any_solver_ambiguity": any_ambiguity,
            "any_solver_ambiguity_rate": _rate(any_ambiguity, len(records)),
            "generator_uncertainty": generator_uncertainty,
            "generator_uncertainty_rate": _rate(generator_uncertainty, len(records)),
        },
        "examples": _examples(records, solver_names),
        "paths": {
            "results": str(out_dir / "results.jsonl"),
            "summary": str(out_dir / "summary.json"),
            "human_qc": str(out_dir / "human_qc.csv"),
        },
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Human QC export
# ---------------------------------------------------------------------------


def _qc_fieldnames(solver_names: Sequence[str]) -> list[str]:
    fields = [
        "pair_id",
        "config",
        "image_id",
        "image_path",
        "question_th",
        "task_type",
        "difficulty_band",
        "status",
        "selected",
        "generator_answer_th",
        "generator_answer_symbolic",
        "generator_entities",
        "generator_uncertainty_flags",
        "original_solver_present",
        "original_solver_answer_th",
        "original_solver_answer_symbolic",
        "original_solver_agreement",
    ]
    for name in solver_names:
        fields.extend(
            [
                f"{name}_answer_th",
                f"{name}_answer_symbolic",
                f"{name}_confidence",
                f"{name}_ambiguity_flags",
                f"{name}_entities",
                f"{name}_agreement",
            ]
        )
    fields.extend(["agreement_between_solvers", "ambiguous", "review_reasons"])
    return fields


def _between_label(solver_pair: object) -> str:
    if not isinstance(solver_pair, Mapping) or not solver_pair:
        return "insufficient"
    if solver_pair.get("symbolic_agreement") is True:
        return "agree"
    if solver_pair.get("normalized_agreement") is True:
        return "agree_normalized"
    return "disagree"


def human_qc_rows(
    records: Sequence[Mapping[str, Any]],
    solver_names: Sequence[str],
    *,
    focus_config: str | None = None,
) -> list[dict[str, str]]:
    """One CSV row per candidate with a disagreement, invalid answer or ambiguity.

    Every selected or originally-solved candidate of `focus_config` is included as well,
    marked `focus_config_diagnostic` when it has no review reason, so the focus
    comparison is reviewable from the same sheet.
    """
    rows: list[dict[str, str]] = []
    for record in records:
        comparison = record.get("comparison") or {}
        reasons = [str(reason) for reason in comparison.get("review_reasons") or []]
        original = record.get("original_solver") or {}
        focus_diagnostic = bool(
            focus_config is not None
            and record.get("config") == focus_config
            and (record.get("selected") or original.get("present"))
        )
        if not reasons and not focus_diagnostic:
            continue
        generator = record.get("generator") or {}
        row: dict[str, str] = {
            "pair_id": str(record.get("pair_id") or ""),
            "config": str(record.get("config") or ""),
            "image_id": str(record.get("image_id") or ""),
            "image_path": str(record.get("image_path") or ""),
            "question_th": str(record.get("question_th") or ""),
            "task_type": str(record.get("task_type") or ""),
            "difficulty_band": str(record.get("difficulty_band") or ""),
            "status": str(record.get("status") or ""),
            "selected": "yes" if record.get("selected") else "no",
            "generator_answer_th": str(generator.get("answer_th") or ""),
            "generator_answer_symbolic": _format_symbolic(generator.get("answer_symbolic")),
            "generator_entities": " | ".join(_string_list(generator.get("grounded_labels"))),
            "generator_uncertainty_flags": " | ".join(_string_list(generator.get("uncertainty_flags"))),
            "original_solver_present": "yes" if original.get("present") else "no",
            "original_solver_answer_th": str(original.get("answer_th") or ""),
            "original_solver_answer_symbolic": _format_symbolic(original.get("answer_symbolic")),
            "original_solver_agreement": str(original.get("agreement") or original.get("error") or ""),
            "agreement_between_solvers": _between_label(comparison.get("solver_pair")),
            "ambiguous": "yes" if comparison.get("ambiguous") else "no",
            "review_reasons": " | ".join(reasons) if reasons else "focus_config_diagnostic",
        }
        solvers = record.get("solvers") or {}
        for name in solver_names:
            evaluation = solvers.get(name) or {}
            confidence = evaluation.get("confidence")
            row[f"{name}_answer_th"] = str(evaluation.get("answer_th") or "")
            row[f"{name}_answer_symbolic"] = _format_symbolic(evaluation.get("answer_symbolic"))
            row[f"{name}_confidence"] = "" if confidence is None else f"{float(confidence):.2f}"
            row[f"{name}_ambiguity_flags"] = " | ".join(_string_list(evaluation.get("ambiguity_flags")))
            row[f"{name}_entities"] = _format_references(evaluation.get("references"))
            row[f"{name}_agreement"] = str(evaluation.get("agreement") or evaluation.get("error") or "")
        rows.append(row)
    return rows


def write_human_qc(path: Path, rows: Sequence[Mapping[str, str]], solver_names: Sequence[str]) -> None:
    """Write the review sheet as UTF-8 with BOM so spreadsheet tools read Thai correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_qc_fieldnames(solver_names), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_solver_spec(value: str) -> tuple[str, str, str]:
    """Parse `NAME=PROVIDER:MODEL` into its three parts."""
    name, separator, rest = value.partition("=")
    provider, colon, model = rest.partition(":")
    if not separator or not name.strip() or not colon or not provider.strip() or not model.strip():
        raise ValueError(f"solver {value!r} must be NAME=PROVIDER:MODEL, e.g. glm=baseten:zai-org/GLM-5.3-Flash")
    return name.strip(), provider.strip(), model.strip()


def _price_overrides(values: Sequence[str]) -> dict[str, tuple[float, float]]:
    overrides: dict[str, tuple[float, float]] = {}
    for value in values:
        name, separator, rest = value.partition("=")
        price_in, colon, price_out = rest.partition(":")
        if not separator or not colon:
            raise ValueError(f"price {value!r} must be NAME=INPUT:OUTPUT in USD per 1M tokens")
        overrides[name.strip()] = (float(price_in), float(price_out))
    return overrides


def resolve_solvers(values: Sequence[str], prices: Sequence[str]) -> list[SolverSpec]:
    """Build the solver specs, applying the recorded price table and CLI overrides."""
    overrides = _price_overrides(prices)
    solvers: list[SolverSpec] = []
    seen: set[str] = set()
    for value in values:
        name, provider, model = parse_solver_spec(value)
        if name in seen:
            raise ValueError(f"solver name {name!r} is configured twice")
        seen.add(name)
        price_in, price_out = overrides.get(name, _PRICING.get((provider.lower(), model), (0.0, 0.0)))
        solvers.append(
            SolverSpec(
                name=name,
                provider=provider,
                model=model,
                price_input_per_mtok=price_in,
                price_output_per_mtok=price_out,
            )
        )
    return solvers


def _require_provider_keys(solvers: Sequence[SolverSpec]) -> None:
    missing: list[str] = []
    for spec in solvers:
        key_env = PROVIDER_KEY_ENVS.get(spec.provider.lower(), "")
        if key_env and not os.environ.get(key_env):
            missing.append(f"{spec.name} ({spec.provider}) needs {key_env}")
    if missing:
        raise VisionProviderConfigError(
            "missing provider key(s): " + "; ".join(missing) + "; export them or put them in .secrets/vlm.env"
        )


def _build_solver_clients(
    solvers: Sequence[SolverSpec], args: argparse.Namespace
) -> dict[str, StructuredVisionClient]:
    clients: dict[str, StructuredVisionClient] = {}
    for spec in solvers:
        config = ProviderConfig(
            name=spec.provider,
            model=spec.model,
            price_input_per_mtok=spec.price_input_per_mtok,
            price_output_per_mtok=spec.price_output_per_mtok,
            supports_json_schema=True,
            reasoning_enabled=False,
            max_retries=args.max_retries,
            timeout_seconds=args.timeout_seconds,
        )
        clients[spec.name] = build_client(config)
    return clients


def _estimate_cost(candidates: int, solvers: Sequence[SolverSpec]) -> float:
    total = 0.0
    for spec in solvers:
        per_call = (
            _ESTIMATED_INPUT_TOKENS / 1_000_000 * spec.price_input_per_mtok
            + _ESTIMATED_OUTPUT_TOKENS / 1_000_000 * spec.price_output_per_mtok
        )
        total += per_call * candidates
    return round(total, 4)


def _dry_run_summary(
    args: argparse.Namespace,
    candidates: Sequence[FrozenCandidate],
    file_info: Sequence[Mapping[str, Any]],
    solvers: Sequence[SolverSpec],
) -> dict[str, Any]:
    source = str(file_info[0].get("kind")) if len(file_info) == 1 else "candidate_artifacts"
    frozen_pool: dict[str, Any] = {
        "source": source,
        "candidates": len(candidates),
        "images": len({candidate.image_id for candidate in candidates}),
        "files": [dict(info) for info in file_info],
        "per_config": dict(Counter(candidate.config for candidate in candidates)),
    }
    if source == "candidate_csv":
        info = file_info[0]
        frozen_pool.update(
            {
                "csv_rows": info.get("rows"),
                "skipped_rows": info.get("skipped_rows"),
                "pool_fingerprint": info.get("pool_fingerprint"),
                "entity_source": info.get("entity_source"),
            }
        )
    return {
        "dry_run": True,
        "out_dir": str(args.out_dir),
        "frozen_pool": frozen_pool,
        "solvers": [spec.to_dict() for spec in solvers],
        "planned_candidates": len(candidates),
        "planned_calls": len(candidates) * len(solvers),
        "estimated_cost_usd": _estimate_cost(len(candidates), solvers),
        "max_cost_usd": args.max_cost_usd,
    }


def _headline(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The short summary printed after a live run; the full one is in summary.json."""
    per_solver = summary.get("per_solver") or {}
    focus = summary.get("focus_config") or None
    return {
        "out_dir": summary.get("out_dir"),
        "evaluated_candidates": (summary.get("frozen_pool") or {}).get("evaluated_candidates"),
        "pool": {
            "source": (summary.get("frozen_pool") or {}).get("source"),
            "csv_sha256": (summary.get("frozen_pool") or {}).get("csv_sha256"),
            "pool_fingerprint": (summary.get("frozen_pool") or {}).get("pool_fingerprint"),
            "entity_source": (summary.get("frozen_pool") or {}).get("entity_source"),
        },
        "coverage": (summary.get("subgroups") or {}).get("coverage"),
        "solvers": {
            name: {
                "validity_rate": metrics.get("validity_rate"),
                "exact_agreement_rate": metrics.get("exact_agreement_rate"),
                "normalized_agreement_rate": metrics.get("normalized_agreement_rate"),
                "entity_agreement_rate": metrics.get("entity_agreement_rate"),
                "ambiguity_rate": metrics.get("ambiguity_rate"),
                "mean_confidence": metrics.get("mean_confidence"),
                "cost_usd": metrics.get("cost_usd"),
            }
            for name, metrics in per_solver.items()
        },
        "between_solvers": summary.get("between_solvers"),
        "focus_config": None if not focus else {"config": focus.get("config"), "coverage": focus.get("coverage")},
        "human_qc_rows": (summary.get("human_qc") or {}).get("rows"),
        "paths": summary.get("paths"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--candidate-file",
        action="append",
        metavar="[LABEL=]PATH",
        default=None,
        help="frozen candidate artifact, repeatable; the label defaults to the parent directory name",
    )
    parser.add_argument(
        "--candidate-csv",
        type=Path,
        default=None,
        metavar="PATH",
        help="frozen QC comparison CSV; every row becomes one candidate and image_rejected "
        "rows without a question are skipped",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        metavar="DIR",
        help="rewrite the candidate CSV's recorded image paths to this directory (base name kept)",
    )
    parser.add_argument(
        "--entity-source",
        type=Path,
        default=None,
        metavar="DIR",
        help="frozen comparison artifact root holding <config>/comparison.jsonl; its metadata "
        "supplies grounded labels when the CSV has none",
    )
    parser.add_argument(
        "--focus-config",
        default=None,
        metavar="CONFIG",
        help="configuration to analyse as the diagnostic subgroup, e.g. affordance_6",
    )
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR, help="results directory")
    parser.add_argument(
        "--solver",
        action="append",
        metavar="NAME=PROVIDER:MODEL",
        default=None,
        help="blind solver backend, repeatable",
    )
    parser.add_argument(
        "--price",
        action="append",
        metavar="NAME=INPUT:OUTPUT",
        default=[],
        help="cost estimate override in USD per 1M tokens for one solver",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N frozen candidates")
    parser.add_argument(
        "--concurrency", type=int, default=2, help="max simultaneous provider calls (Baseten rate-limits bursts)"
    )
    parser.add_argument("--max-cost-usd", type=float, default=3.0, help="stop launching calls above this estimate")
    parser.add_argument("--max-tokens", type=int, default=_DEFAULT_MAX_TOKENS, help="per-solver answer token cap")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--attempts", type=int, default=2, help="maximal calls per solver/candidate")
    parser.add_argument(
        "--max-retries", type=int, default=4, help="transport/rate-limit retries inside one provider call"
    )
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true", help="skip pair ids already present in results.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="resolve the frozen pool and estimate cost only")
    return parser


def run(args: argparse.Namespace, *, clients: Mapping[str, StructuredVisionClient] | None = None) -> dict[str, Any]:
    """Execute the comparison described by `args`; returns the written summary.

    `clients` injects the per-solver clients for tests; when omitted the provider clients
    are built from the environment (or `.secrets/vlm.env`) and a missing key raises
    `VisionProviderConfigError`.
    """
    if args.concurrency < 1:
        raise ValueError(f"--concurrency must be positive, got {args.concurrency}")
    if args.attempts < 1:
        raise ValueError(f"--attempts must be positive, got {args.attempts}")
    if args.limit is not None and args.limit < 1:
        raise ValueError(f"--limit must be positive, got {args.limit}")
    started = time.perf_counter()
    started_at = _iso_now()
    solvers = resolve_solvers(args.solver or _DEFAULT_SOLVERS, args.price)
    if args.candidate_csv is not None and args.candidate_file:
        raise ValueError("--candidate-csv cannot be combined with --candidate-file")
    if args.candidate_csv is not None:
        candidates, file_info = load_candidates_from_csv(
            args.candidate_csv,
            image_root=args.image_root,
            entity_source=args.entity_source,
        )
        config_order = list(dict.fromkeys(candidate.config for candidate in candidates))
    else:
        if args.image_root is not None or args.entity_source is not None:
            raise ValueError("--image-root and --entity-source apply only to --candidate-csv")
        default_files = [str(_PROJECT_ROOT / name) for name in _DEFAULT_CANDIDATE_FILES]
        sources = candidate_sources(args.candidate_file or default_files)
        candidates, file_info = load_candidates(sources)
        config_order = [str(info["config"]) for info in file_info]
    pool_size = len(candidates)
    if args.limit is not None:
        candidates = candidates[: args.limit]
    if args.dry_run:
        return _dry_run_summary(args, candidates, file_info, solvers)
    if clients is None:
        _load_secret_env(_PROJECT_ROOT / ".secrets" / "vlm.env")
        _require_provider_keys(solvers)
        clients = _build_solver_clients(solvers, args)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    existing = _read_existing_records(results_path) if args.resume and results_path.is_file() else []
    skip_pair_ids = frozenset(str(record.get("pair_id")) for record in existing)
    settings = CallSettings(max_tokens=args.max_tokens, temperature=args.temperature, attempts=args.attempts)
    new_records, skipped_calls = evaluate_pool(
        candidates,
        solvers,
        clients,
        settings=settings,
        concurrency=args.concurrency,
        max_cost_usd=args.max_cost_usd,
        results_path=results_path,
        skip_pair_ids=skip_pair_ids,
    )
    all_records = [*existing, *new_records]
    order = {candidate.pair_id: index for index, candidate in enumerate(candidates)}
    all_records.sort(key=lambda record: order.get(str(record.get("pair_id")), len(order)))
    _write_jsonl(results_path, all_records)
    solver_names = [spec.name for spec in solvers]
    qc_rows = human_qc_rows(all_records, solver_names, focus_config=args.focus_config)
    human_qc_path = out_dir / "human_qc.csv"
    write_human_qc(human_qc_path, qc_rows, solver_names)
    summary = aggregate(
        all_records,
        solvers=solvers,
        file_info=file_info,
        config_order=config_order,
        pool_size=pool_size,
        started_at=started_at,
        elapsed_seconds=time.perf_counter() - started,
        skipped_calls=skipped_calls,
        out_dir=out_dir,
        focus_config=args.focus_config,
    )
    summary["human_qc"] = {
        "path": str(human_qc_path),
        "rows": len(qc_rows),
        "disagreement_rows": sum(1 for row in qc_rows if "disagree" in row["review_reasons"]),
        "ambiguous_rows": sum(1 for row in qc_rows if row["ambiguous"] == "yes"),
        "original_solver_rows": sum(1 for row in qc_rows if row["original_solver_present"] == "yes"),
        "focus_rows": sum(
            1 for row in qc_rows if args.focus_config is not None and row["config"] == args.focus_config
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run(args)
    except (FileNotFoundError, VisionProviderConfigError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=1))
    else:
        print(json.dumps(_headline(summary), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
