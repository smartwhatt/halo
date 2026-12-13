"""Fixed-manifest offline scoring of a combined real + rendered Thai spatial model.

A saved predictions JSONL is joined to a frozen `build_eval_manifest` selection and
scored under the training answer contract, split by source, answer type, task type,
structural band and spatial skill. Everything here is pure CPU: no server, no GPU, no
randomness, and the sealed test split is refused unless the caller asks for the final
evaluation explicitly.
"""

from __future__ import annotations

import copy
import json
import math
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.data.unified import contract
from thai_spatial.data.unified.evaluation import (
    EVAL_CREATED_FOR,
    EVAL_MANIFEST_SCHEMA_VERSION,
    EvalSelection,
    verify_manifest,
)
from thai_spatial.evaluation.leniency import recover_lenient_answer
from thai_spatial.evaluation.metrics import percentile
from thai_spatial.evaluation.predictions import THAI_CONSISTENCY_MIN_SCORE
from thai_spatial.rewards.extraction import ExtractionConfig, ExtractionResult, extract_final_answer
from thai_spatial.rewards.language import LanguageConfig, language_consistency
from thai_spatial.rewards.normalization import answers_equal, parse_answer, strip_reasoning_tokens
from thai_spatial.rewards.rendered import rendered_verdict
from thai_spatial.schemas import AnswerType, SymbolicAnswer

try:  # The combined training reward is authored separately; probe it when it is importable.
    from thai_spatial.rewards.combined import score_combined_correctness as _score_combined_correctness
except ImportError:  # pragma: no cover - the harness scores without it.
    _score_combined_correctness = None

#: File-schema name of a saved evaluation-manifest document (builder manifest plus its rows).
EVAL_MANIFEST_FILE_SCHEMA_VERSION = "combined-eval-manifest/1.0"

#: Schema name of the metrics document a combined evaluation run writes.
COMBINED_METRICS_SCHEMA_VERSION = "combined-eval-metrics/1.0"

#: Default character budget that marks a completion as truncated when a run sets none.
DEFAULT_MAX_COMPLETION_CHARS = 4096

#: Keys every metric summary carries, in report order.
METRIC_KEYS: tuple[str, ...] = (
    "count",
    "symbolic_accuracy",
    "lenient_accuracy",
    "compliance_rate",
    "reasoning_language_rate",
    "format_valid_rate",
    "truncation_rate",
)

#: The training answer contract: one well-formed, bounded `<answer>` block; fallbacks are not compliant.
_STRICT_EXTRACTION = ExtractionConfig()

#: Evaluation-only policy that still recovers an answer from a repeated block or a fallback form.
_LENIENT_EXTRACTION = ExtractionConfig(require_single=False, fallbacks_compliant=True)

#: The language expectations of `score_reasoning_language`: no minimum reasoning length.
_LANGUAGE_CONFIG = LanguageConfig(min_chars=0)

#: Tag forms the output-format check counts, independent of any extraction policy.
_ANSWER_OPEN_RE = re.compile(r"<\s*answer\s*>", re.IGNORECASE)
_ANSWER_CLOSE_RE = re.compile(r"</\s*answer\s*>", re.IGNORECASE)

#: Unified answer `kind` to the normalizer's answer type.
_CONTRACT_KIND_TO_ANSWER_TYPE: dict[str, AnswerType] = {
    "boolean": AnswerType.BOOLEAN,
    "count": AnswerType.COUNT,
    "direction": AnswerType.DIRECTION,
    "label": AnswerType.LABEL,
    "ordered": AnswerType.ORDERED,
    "set": AnswerType.SET,
}

#: Answer types the rendered comparator settles; the real partition uses the Thai normalizer.
_RENDERED_ANSWER_TYPES = frozenset({"direction", "ordered", "set"})


@dataclass(frozen=True)
class PredictionRow:
    """One saved model completion for one fixed-manifest question."""

    question_id: str
    source: str
    split: str
    completion: str
    sampled_seed: int | None = None


@dataclass(frozen=True)
class CombinedMetrics:
    """The fixed-manifest metrics one predictions file produced, ready for JSON."""

    overall: dict[str, float]
    by_source: dict[str, dict[str, float]]
    by_answer_type: dict[str, dict[str, float]]
    by_task_type: dict[str, dict[str, float]]
    by_structural_difficulty: dict[str, dict[str, float]]
    by_skill: dict[str, dict[str, float]]
    macro_skill_accuracy: dict[str, float]
    lengths: dict[str, float]
    manifest: dict[str, object]

    def to_dict(self) -> dict[str, Any]:
        """Return the metrics as JSON-safe primitives, manifest included."""
        return {
            "overall": dict(self.overall),
            "by_source": {key: dict(value) for key, value in self.by_source.items()},
            "by_answer_type": {key: dict(value) for key, value in self.by_answer_type.items()},
            "by_task_type": {key: dict(value) for key, value in self.by_task_type.items()},
            "by_structural_difficulty": {key: dict(value) for key, value in self.by_structural_difficulty.items()},
            "by_skill": {key: dict(value) for key, value in self.by_skill.items()},
            "macro_skill_accuracy": dict(self.macro_skill_accuracy),
            "lengths": dict(self.lengths),
            "manifest": copy.deepcopy(self.manifest),
        }


@dataclass(frozen=True)
class _ScoredRow:
    """One prediction joined to its fixed-manifest gold and scored."""

    question_id: str
    source: str
    task_type: str
    answer_type: str
    structural_difficulty: str
    skills: tuple[str, ...]
    correct: bool
    correct_lenient: bool
    compliant: bool
    thai_consistent: bool
    format_valid: bool
    truncated: bool
    length_chars: int


def _question_id(owner: Mapping[str, Any]) -> str:
    value = owner.get("question_id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"a QA row needs a non-empty string question_id, got {value!r}")
    return value


def _require_text(owner: Mapping[str, Any], field: str) -> str:
    value = owner.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"question {_question_id(owner)!r}: {field} must be a non-empty string, got {value!r}")
    return value


def _json_object(owner: Mapping[str, Any], column: str) -> dict[str, Any]:
    """Decode one required unified JSON-object column."""
    value = owner.get(column)
    if value is None:
        raise ValueError(f"question {_question_id(owner)!r}: {column} is missing")
    if not isinstance(value, str):
        raise ValueError(f"question {_question_id(owner)!r}: {column} must be a JSON string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"question {_question_id(owner)!r}: {column} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise ValueError(f"question {_question_id(owner)!r}: {column} must decode to a JSON object")
    return dict(decoded)


def _optional_json_object(owner: Mapping[str, Any], column: str) -> dict[str, Any] | None:
    """Decode one unified JSON-object column, returning `None` for a null cell."""
    return None if owner.get(column) is None else _json_object(owner, column)


def _json_list(owner: Mapping[str, Any], column: str) -> list[Any]:
    """Decode one unified JSON-list column."""
    value = owner.get(column)
    if not isinstance(value, str):
        raise ValueError(f"question {_question_id(owner)!r}: {column} must be a JSON string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"question {_question_id(owner)!r}: {column} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, list):
        raise ValueError(f"question {_question_id(owner)!r}: {column} must decode to a JSON list")
    return decoded


def _manifest_selection(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return an evaluation-manifest document's builder manifest and selected QA rows.

    The document is `{"file_schema_version", "manifest", "rows"}`; a bare builder
    manifest is refused because it holds no question ids and nothing to join against.
    """
    if not isinstance(manifest, Mapping):
        raise ValueError(f"an evaluation manifest must be a mapping, got {type(manifest).__name__}")
    file_schema = manifest.get("file_schema_version")
    if file_schema != EVAL_MANIFEST_FILE_SCHEMA_VERSION:
        if manifest.get("schema_version") == EVAL_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                "the manifest file records no selected QA rows; save the selection with save_eval_manifest "
                "(CLI --save-manifest) so predictions can be joined to it"
            )
        raise ValueError(
            f"not a combined evaluation-manifest document: file_schema_version {file_schema!r} is not "
            f"{EVAL_MANIFEST_FILE_SCHEMA_VERSION!r}"
        )
    builder = manifest.get("manifest")
    rows = manifest.get("rows")
    if not isinstance(builder, Mapping):
        raise ValueError("evaluation-manifest document field 'manifest' must be a mapping")
    if builder.get("schema_version") != EVAL_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"manifest schema_version {builder.get('schema_version')!r} is not {EVAL_MANIFEST_SCHEMA_VERSION!r}"
        )
    if builder.get("created_for") != EVAL_CREATED_FOR:
        raise ValueError(f"manifest created_for {builder.get('created_for')!r} is not {EVAL_CREATED_FOR!r}")
    if not isinstance(rows, list) or not rows:
        raise ValueError("evaluation-manifest document field 'rows' must be a non-empty list")
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"a selected QA row must be a mapping, got {type(row).__name__}")
        question_id = _question_id(row)
        if question_id in seen:
            raise ValueError(f"the evaluation-manifest selection repeats question_id {question_id!r}")
        seen.add(question_id)
        _require_text(row, "source")
        _require_text(row, "split")
        selected.append(dict(row))
    return dict(builder), selected


def _verify_fixed_manifest(
    builder: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    corpus_rows: Iterable[Mapping[str, Any]] | None = None,
) -> None:
    """Re-check a fixed selection against itself, or against the corpus it was cut from."""
    selection = EvalSelection(rows=[dict(row) for row in rows], manifest=dict(builder))
    verify_manifest(selection, rows if corpus_rows is None else corpus_rows)


def _refuse_test(builder: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], allow_test: bool) -> None:
    """Raise unless the caller explicitly allowed the sealed final evaluation."""
    if allow_test:
        return
    if builder.get("split") == "test" or builder.get("sealed") or any(row.get("split") == "test" for row in rows):
        raise ValueError(
            "this evaluation manifest selects the test split, which is scored only by the sealed final "
            "evaluation; pass allow_test=True (CLI: --allow-test --final) when that is intended"
        )


def _gold_rows_for_selection(
    rows: Sequence[Mapping[str, Any]], qa_rows_by_id: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Return a copy of every selected QA row, raising when the gold mapping is incomplete."""
    if not isinstance(qa_rows_by_id, Mapping):
        raise ValueError(f"qa_rows_by_id must be a mapping, got {type(qa_rows_by_id).__name__}")
    gold: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for row in rows:
        question_id = _question_id(row)
        qa_row = qa_rows_by_id.get(question_id)
        if qa_row is None:
            missing.append(question_id)
            continue
        if not isinstance(qa_row, Mapping):
            raise ValueError(f"qa_rows_by_id[{question_id!r}] must be a mapping, got {type(qa_row).__name__}")
        copied = dict(qa_row)
        if copied.get("question_id") != question_id:
            raise ValueError(f"qa_rows_by_id[{question_id!r}] carries question_id {copied.get('question_id')!r}")
        gold[question_id] = copied
    if missing:
        raise ValueError(f"qa_rows_by_id is missing {len(missing)} selected question(s): {missing[:5]}")
    return gold


def _prediction_index(
    predictions: Iterable[PredictionRow], rows: Sequence[Mapping[str, Any]]
) -> dict[str, PredictionRow]:
    """Index the one prediction per selected question; unknown, repeated or cross-split ids raise."""
    selection = {row["question_id"]: row for row in rows}
    index: dict[str, PredictionRow] = {}
    for prediction in predictions:
        if not isinstance(prediction, PredictionRow):
            raise ValueError(f"a prediction must be a PredictionRow, got {type(prediction).__name__}")
        question_id = prediction.question_id
        row = selection.get(question_id)
        if row is None:
            raise ValueError(f"prediction question_id {question_id!r} is not in the fixed evaluation manifest")
        if question_id in index:
            raise ValueError(f"predictions repeat question_id {question_id!r}; save one completion per question")
        if not isinstance(prediction.completion, str):
            raise ValueError(f"prediction {question_id!r} has a non-string completion")
        if prediction.source != row["source"]:
            raise ValueError(
                f"prediction {question_id!r} records source {prediction.source!r}, "
                f"but the manifest selects {row['source']!r}"
            )
        if prediction.split != row["split"]:
            raise ValueError(
                f"prediction {question_id!r} records split {prediction.split!r}, "
                f"but the manifest selects {row['split']!r}"
            )
        index[question_id] = prediction
    if not index:
        raise ValueError("no predictions to score")
    return index


def _skills(qa_row: Mapping[str, Any]) -> tuple[str, ...]:
    """Decode a row's spatial skills, preserving order and dropping repeats."""
    values = _json_list(qa_row, "spatial_skills_json")
    skills = [value for value in values if isinstance(value, str) and value.strip()]
    if not skills:
        raise ValueError(f"question {_question_id(qa_row)!r}: spatial_skills_json is empty")
    return tuple(dict.fromkeys(skills))


def _symbolic_surfaces(qa_row: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return the source metadata's item-to-surface map; the rendered partition has none."""
    metadata = _json_object(qa_row, "source_metadata_json")
    surfaces = metadata.get("symbolic_surfaces")
    if surfaces is None:
        return {}
    if not isinstance(surfaces, Mapping):
        raise ValueError(f"question {_question_id(qa_row)!r}: source_metadata.symbolic_surfaces is not a mapping")
    decoded: dict[str, list[str]] = {}
    for item, values in surfaces.items():
        if not isinstance(item, str) or not item:
            raise ValueError(f"question {_question_id(qa_row)!r}: symbolic_surfaces has a non-string item")
        if not isinstance(values, Sequence) or isinstance(values, str):
            raise ValueError(f"question {_question_id(qa_row)!r}: symbolic_surfaces[{item!r}] is not a list")
        accepted = [value for value in values if isinstance(value, str) and value.strip()]
        if not accepted:
            raise ValueError(f"question {_question_id(qa_row)!r}: symbolic_surfaces[{item!r}] is empty")
        decoded[item] = accepted
    return decoded


def _real_gold(qa_row: Mapping[str, Any]) -> SymbolicAnswer:
    """Decode the unified symbolic answer into the normalizer's `SymbolicAnswer`."""
    answer = _json_object(qa_row, "answer_symbolic")
    declared = _require_text(qa_row, "answer_type")
    kind = answer.get("kind")
    if kind != declared:
        raise ValueError(
            f"question {_question_id(qa_row)!r}: answer_symbolic kind {kind!r} does not match answer_type {declared!r}"
        )
    answer_type = _CONTRACT_KIND_TO_ANSWER_TYPE.get(str(kind))
    if answer_type is None:
        raise ValueError(f"question {_question_id(qa_row)!r}: unknown symbolic answer kind {kind!r}")
    value = answer.get("value")
    if answer_type is AnswerType.BOOLEAN:
        if not isinstance(value, bool):
            raise ValueError(f"question {_question_id(qa_row)!r}: a boolean answer needs a boolean value")
        return SymbolicAnswer(type=answer_type, value=value)
    if answer_type is AnswerType.COUNT:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"question {_question_id(qa_row)!r}: a count answer needs a non-negative integer")
        return SymbolicAnswer(type=answer_type, value=value)
    if answer_type is AnswerType.DIRECTION:
        if not isinstance(value, str) or not value:
            raise ValueError(f"question {_question_id(qa_row)!r}: a direction answer needs a string value")
        return SymbolicAnswer(type=answer_type, value=value)
    if answer_type is AnswerType.LABEL:
        label_th = answer.get("label_th")
        if not isinstance(value, str) or not value or not isinstance(label_th, str) or not label_th.strip():
            raise ValueError(f"question {_question_id(qa_row)!r}: a label answer needs value and label_th")
        return SymbolicAnswer(type=answer_type, value=value, label_th=label_th)
    items = answer.get("items")
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError(f"question {_question_id(qa_row)!r}: a {answer_type.value} answer needs at least two items")
    symbols: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"question {_question_id(qa_row)!r}: a {answer_type.value} item is not a mapping")
        symbol = item.get("symbolic")
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(f"question {_question_id(qa_row)!r}: a {answer_type.value} item has no symbolic id")
        symbols.append(symbol)
    return SymbolicAnswer(type=answer_type, value=symbols)


def _label_aliases(
    qa_row: Mapping[str, Any], gold: SymbolicAnswer, surfaces: Mapping[str, Sequence[str]]
) -> list[str] | None:
    """Return the accepted surfaces of a LABEL gold, canonical Thai form first."""
    if gold.type is not AnswerType.LABEL:
        return None
    candidates: list[str] = [gold.label_th or "", qa_row.get("answer_th") or ""]
    candidates.extend(surfaces.get(str(gold.value), ()))
    aliases = [candidate for candidate in candidates if isinstance(candidate, str) and candidate.strip()]
    return list(dict.fromkeys(aliases)) or None


def _real_matches(qa_row: Mapping[str, Any], text: str | None) -> bool:
    """Whether `text` parses to the row's real-image gold answer under the Thai normalizer."""
    if not isinstance(text, str) or not text.strip():
        return False
    gold = _real_gold(qa_row)
    surfaces = _symbolic_surfaces(qa_row)
    aliases = _label_aliases(qa_row, gold, surfaces)
    parsed = parse_answer(text, gold.type, aliases=aliases, symbolic_surfaces=surfaces)
    return answers_equal(parsed, gold, symbolic_surfaces=surfaces)


def _lenient_real_matches(qa_row: Mapping[str, Any], completion: str) -> bool:
    """Whether an undelimited natural Thai answer recovers to the row's real-image gold."""
    gold = _real_gold(qa_row)
    surfaces = _symbolic_surfaces(qa_row)
    aliases = _label_aliases(qa_row, gold, surfaces)
    extraction = extract_final_answer(completion, _LENIENT_EXTRACTION)
    recovered = recover_lenient_answer(
        completion,
        extraction,
        gold=gold,
        aliases=aliases,
        symbolic_surfaces=surfaces,
    )
    return recovered is not None and answers_equal(recovered.answer, gold, symbolic_surfaces=surfaces)


def _rendered_inputs(qa_row: Mapping[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any] | None, str]:
    """Return the answer type, gold answer, entities and task type the rendered comparator reads."""
    answer_type = _require_text(qa_row, "answer_type")
    if answer_type not in _RENDERED_ANSWER_TYPES:
        raise ValueError(
            f"question {_question_id(qa_row)!r}: rendered answers are direction/ordered/set, got {answer_type!r}"
        )
    gold = _json_object(qa_row, "answer_symbolic")
    entities = _optional_json_object(qa_row, "answer_entities_json")
    return answer_type, gold, entities, _require_text(qa_row, "task_type")


def _rendered_matches(qa_row: Mapping[str, Any], text: str) -> bool:
    """Whether the rendered comparator accepts `text` as the row's geometry-derived gold answer."""
    if not isinstance(text, str) or not text.strip():
        return False
    answer_type, gold, entities, task_type = _rendered_inputs(qa_row)
    try:
        verdict = rendered_verdict(text, answer_type=answer_type, gold=gold, entities=entities, task_type=task_type)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"question {_question_id(qa_row)!r}: the rendered answer comparator rejected the row: {exc}"
        ) from exc
    return verdict.correct


def _combined_verdict(qa_row: Mapping[str, Any], extraction: ExtractionResult) -> bool | None:
    """Return the separately authored combined reward's verdict, or `None` when it cannot score a unified row.

    That reward currently targets native `QARecord` objects while this harness holds unified
    QA row mappings (a mapping has no `.domain`), so the answer comparators below apply the
    same decision rule to the same unified gold. A reward that accepts mappings is picked up
    automatically.
    """
    if _score_combined_correctness is None:
        return None
    try:
        return bool(_score_combined_correctness(qa_row, extraction))
    except AttributeError:
        return None


def _correctness(qa_row: Mapping[str, Any], completion: str, strict: ExtractionResult) -> tuple[bool, bool]:
    """Return the strict (compliant-block) and lenient (evaluation recovery) correctness flags."""
    source = _require_text(qa_row, "source")
    if source == contract.SOURCE_REAL:
        strict_correct = _real_matches(qa_row, strict.text)
        lenient_correct = _lenient_real_matches(qa_row, completion)
    elif source == contract.SOURCE_RENDERED:
        strict_correct = lenient_correct = _rendered_matches(qa_row, completion)
    else:
        raise ValueError(f"question {_question_id(qa_row)!r}: unknown source {source!r}")
    combined = _combined_verdict(qa_row, strict)
    if combined is not None:
        strict_correct = combined
    return strict_correct, lenient_correct


def _format_valid(completion: str) -> bool:
    """Whether the completion carries exactly one well-formed `<answer>` block within the length bound."""
    text = strip_reasoning_tokens(completion)
    openings = list(_ANSWER_OPEN_RE.finditer(text))
    closings = list(_ANSWER_CLOSE_RE.finditer(text))
    if len(openings) != 1 or len(closings) != 1:
        return False
    opening, closing = openings[0], closings[0]
    if closing.start() < opening.end():
        return False
    content = text[opening.end() : closing.start()].strip()
    if not content or len(content) > _STRICT_EXTRACTION.max_answer_chars:
        return False
    return _ANSWER_OPEN_RE.search(content) is None and _ANSWER_CLOSE_RE.search(content) is None


def _thai_consistent(completion: str, extraction: ExtractionResult) -> bool:
    """Whether the completion reasons in Thai, with the final-answer region left out.

    A unified row has no `QARecord`, so the reward's entity-name allowance cannot be
    rebuilt; the reasoning text and the language thresholds are the reward's own.
    """
    reasoning = completion
    if extraction.raw:
        position = reasoning.rfind(extraction.raw)
        if position != -1:
            reasoning = reasoning[:position] + "\n" + reasoning[position + len(extraction.raw) :]
    for delimiter in _STRICT_EXTRACTION.delimiters:
        reasoning = reasoning.replace(delimiter, " ")
    return language_consistency(reasoning.replace("\\boxed", " "), _LANGUAGE_CONFIG) >= THAI_CONSISTENCY_MIN_SCORE


def detect_truncation(completion: str, max_completion_chars: int = DEFAULT_MAX_COMPLETION_CHARS) -> bool:
    """Return whether a completion used up the run's character budget (the truncation proxy).

    A saved predictions file carries no tokenizer or finish reason, so the budget is a
    character count; the CLI derives it from the recorded decoding flags.
    """
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a string, got {type(completion).__name__}")
    if isinstance(max_completion_chars, bool) or not isinstance(max_completion_chars, int) or max_completion_chars < 1:
        raise ValueError(f"max_completion_chars must be a positive integer, got {max_completion_chars!r}")
    return len(completion) >= max_completion_chars


def _score_row(prediction: PredictionRow, qa_row: Mapping[str, Any], max_completion_chars: int) -> _ScoredRow:
    """Score one prediction against its fixed-manifest gold; never raises on malformed output text."""
    completion = prediction.completion
    strict = extract_final_answer(completion, _STRICT_EXTRACTION)
    correct, correct_lenient = _correctness(qa_row, completion, strict)
    return _ScoredRow(
        question_id=prediction.question_id,
        source=_require_text(qa_row, "source"),
        task_type=_require_text(qa_row, "task_type"),
        answer_type=_require_text(qa_row, "answer_type"),
        structural_difficulty=_require_text(qa_row, "structural_difficulty"),
        skills=_skills(qa_row),
        correct=bool(strict.compliant and correct),
        correct_lenient=bool(correct_lenient),
        compliant=bool(strict.compliant),
        thai_consistent=_thai_consistent(completion, strict),
        format_valid=_format_valid(completion),
        truncated=detect_truncation(completion, max_completion_chars),
        length_chars=len(completion),
    )


def _score_rows(
    predictions: Iterable[PredictionRow],
    manifest: Mapping[str, Any],
    qa_rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    allow_test: bool,
    max_completion_chars: int,
) -> tuple[list[_ScoredRow], int, dict[str, Any]]:
    """Score every prediction present, returning scored rows, the manifest size and its builder manifest."""
    builder, rows = _manifest_selection(manifest)
    _refuse_test(builder, rows, allow_test)
    gold_rows = _gold_rows_for_selection(rows, qa_rows_by_id)
    _verify_fixed_manifest(builder, rows, list(gold_rows.values()))
    index = _prediction_index(predictions, rows)
    scored = [
        _score_row(index[row["question_id"]], gold_rows[row["question_id"]], max_completion_chars)
        for row in rows
        if row["question_id"] in index
    ]
    if not scored:
        raise ValueError("no prediction belongs to this fixed evaluation manifest")
    return scored, len(rows), builder


def _rate(rows: Sequence[_ScoredRow], field: str) -> float:
    return sum(1 for row in rows if getattr(row, field)) / len(rows)


def _summary(rows: Sequence[_ScoredRow]) -> dict[str, float]:
    """Summarize one non-empty slice with the metric keys every report carries."""
    if not rows:
        raise ValueError("cannot summarize an empty metric slice")
    return {
        "count": len(rows),
        "symbolic_accuracy": _rate(rows, "correct"),
        "lenient_accuracy": _rate(rows, "correct_lenient"),
        "compliance_rate": _rate(rows, "compliant"),
        "reasoning_language_rate": _rate(rows, "thai_consistent"),
        "format_valid_rate": _rate(rows, "format_valid"),
        "truncation_rate": _rate(rows, "truncated"),
    }


def _grouped(rows: Sequence[_ScoredRow], key_of: Callable[[_ScoredRow], str]) -> dict[str, dict[str, float]]:
    """Summarize rows per slice value, with sorted keys so the output is stable."""
    groups: dict[str, list[_ScoredRow]] = {}
    for row in rows:
        groups.setdefault(key_of(row), []).append(row)
    return {key: _summary(groups[key]) for key in sorted(groups)}


def _skill_groups(rows: Sequence[_ScoredRow]) -> dict[str, list[_ScoredRow]]:
    """Group rows by spatial skill; a row counts once per skill it exercises."""
    groups: dict[str, list[_ScoredRow]] = {}
    for row in rows:
        for skill in row.skills:
            groups.setdefault(skill, []).append(row)
    return groups


def _by_skill(rows: Sequence[_ScoredRow]) -> dict[str, dict[str, float]]:
    groups = _skill_groups(rows)
    return {skill: _summary(groups[skill]) for skill in sorted(groups)}


def _macro_accuracy(rows: Sequence[_ScoredRow]) -> float:
    """Mean of the per-skill strict accuracies, over the skills with at least one row."""
    groups = _skill_groups(rows)
    accuracies = [_summary(groups[skill])["symbolic_accuracy"] for skill in sorted(groups)]
    return math.fsum(accuracies) / len(accuracies)


def _macro_skill_accuracy(rows: Sequence[_ScoredRow]) -> dict[str, float]:
    """Macro-average the skill accuracy over the whole selection and over each source."""
    result = {"overall": _macro_accuracy(rows)}
    for source in contract.SOURCES:
        subset = [row for row in rows if row.source == source]
        if subset:
            result[source] = _macro_accuracy(subset)
    return result


def _lengths(rows: Sequence[_ScoredRow]) -> dict[str, float]:
    """Completion-length statistics over the scored rows, in characters."""
    lengths = sorted(row.length_chars for row in rows)
    return {
        "mean_chars": statistics.fmean(lengths),
        "median_chars": float(statistics.median(lengths)),
        "p95_chars": float(percentile(lengths, 0.95)),
        "max_chars": float(lengths[-1]),
        "truncation_rate": _rate(rows, "truncated"),
    }


def _build_metrics(scored: Sequence[_ScoredRow], manifest_count: int, builder: Mapping[str, Any]) -> CombinedMetrics:
    """Aggregate scored rows into the frozen metrics object."""
    overall = _summary(scored)
    overall["manifest_count"] = manifest_count
    overall["missing_count"] = manifest_count - len(scored)
    return CombinedMetrics(
        overall=overall,
        by_source=_grouped(scored, lambda row: row.source),
        by_answer_type=_grouped(scored, lambda row: row.answer_type),
        by_task_type=_grouped(scored, lambda row: row.task_type),
        by_structural_difficulty=_grouped(scored, lambda row: row.structural_difficulty),
        by_skill=_by_skill(scored),
        macro_skill_accuracy=_macro_skill_accuracy(scored),
        lengths=_lengths(scored),
        manifest=copy.deepcopy(dict(builder)),
    )


def _paired_block(pairs: Sequence[tuple[_ScoredRow, _ScoredRow]]) -> dict[str, float]:
    """Accuracy delta and discordant-pair counts for paired candidate/baseline rows."""
    if not pairs:
        raise ValueError("cannot summarize an empty paired slice")
    count = len(pairs)
    candidate_accuracy = sum(1 for candidate, _ in pairs if candidate.correct) / count
    baseline_accuracy = sum(1 for _, baseline in pairs if baseline.correct) / count
    candidate_accuracy_lenient = sum(1 for candidate, _ in pairs if candidate.correct_lenient) / count
    baseline_accuracy_lenient = sum(1 for _, baseline in pairs if baseline.correct_lenient) / count
    candidate_only = sum(1 for candidate, baseline in pairs if candidate.correct and not baseline.correct)
    baseline_only = sum(1 for candidate, baseline in pairs if baseline.correct and not candidate.correct)
    both = sum(1 for candidate, baseline in pairs if candidate.correct and baseline.correct)
    discordant = candidate_only + baseline_only
    statistic = 0.0 if discordant == 0 else (abs(candidate_only - baseline_only) - 1) ** 2 / discordant
    return {
        "count": count,
        "candidate_accuracy": candidate_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "delta": candidate_accuracy - baseline_accuracy,
        "candidate_accuracy_lenient": candidate_accuracy_lenient,
        "baseline_accuracy_lenient": baseline_accuracy_lenient,
        "delta_lenient": candidate_accuracy_lenient - baseline_accuracy_lenient,
        "candidate_only_correct": candidate_only,
        "baseline_only_correct": baseline_only,
        "both_correct": both,
        "neither_correct": count - candidate_only - baseline_only - both,
        "mcnemar_chi2": statistic,
    }


def _skill_paired_block(pairs: Sequence[tuple[_ScoredRow, _ScoredRow]]) -> dict[str, float]:
    """Strict accuracy delta for one skill's paired rows."""
    count = len(pairs)
    candidate_accuracy = sum(1 for candidate, _ in pairs if candidate.correct) / count
    baseline_accuracy = sum(1 for _, baseline in pairs if baseline.correct) / count
    return {
        "count": count,
        "candidate_accuracy": candidate_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "delta": candidate_accuracy - baseline_accuracy,
    }


def _pair_accuracy(pairs: Sequence[tuple[_ScoredRow, _ScoredRow]], *, candidate: bool) -> float:
    """Mean strict accuracy of one side of the paired rows."""
    side = 0 if candidate else 1
    return sum(1 for pair in pairs if pair[side].correct) / len(pairs)


def save_eval_manifest(path: str | Path, selection: EvalSelection) -> dict[str, Any]:
    """Write one fixed selection as a self-contained evaluation-manifest document.

    The document is `{"file_schema_version", "manifest", "rows"}` so a later run can
    join predictions and score gold answers without the whole dataset.
    """
    if not isinstance(selection, EvalSelection):
        raise TypeError(f"selection must be an EvalSelection, got {type(selection).__name__}")
    if not selection.rows:
        raise ValueError(
            "the evaluation selection is empty; the requested split and selection parameters froze no questions"
        )
    _verify_fixed_manifest(selection.manifest, selection.rows)
    document: dict[str, Any] = {
        "file_schema_version": EVAL_MANIFEST_FILE_SCHEMA_VERSION,
        "manifest": copy.deepcopy(selection.manifest),
        "rows": copy.deepcopy(selection.rows),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return document


def load_eval_manifest(path: str | Path) -> dict[str, Any]:
    """Read and verify an evaluation-manifest document written by `save_eval_manifest`."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source} is not valid JSON: {exc}") from exc
    builder, rows = _manifest_selection(payload)
    _verify_fixed_manifest(builder, rows)
    return dict(payload)


def load_predictions(
    path: str | Path, manifest: Mapping[str, Any], *, allow_test: bool = False
) -> list[PredictionRow]:
    """Read one predictions JSONL and join it to the fixed manifest selection.

    Rows are `{"question_id", "completion", "sample_index"?}`; `sampled_seed` records the
    saved sample index (0 for a single-sample run). A question id outside the manifest, a
    repeated id or a manifest selecting the test split without `allow_test` raises. Missing
    manifest ids are not an error: `score_predictions` records them, and
    `missing_question_ids` lists them.
    """
    source = Path(path)
    builder, rows = _manifest_selection(manifest)
    _refuse_test(builder, rows, allow_test)
    selection = {row["question_id"]: row for row in rows}
    parsed: dict[str, PredictionRow] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"{source}:{line_number} is not a JSON object")
            question_id = row.get("question_id")
            completion = row.get("completion")
            if not isinstance(question_id, str) or not question_id:
                raise ValueError(f"{source}:{line_number} has no non-empty string question_id")
            if not isinstance(completion, str):
                raise ValueError(f"{source}:{line_number} has no string completion")
            manifest_row = selection.get(question_id)
            if manifest_row is None:
                raise ValueError(f"{source}:{line_number} question_id {question_id!r} is not in the fixed manifest")
            if question_id in parsed:
                raise ValueError(
                    f"{source}:{line_number} repeats question_id {question_id!r}; save one completion per question"
                )
            sampled_seed = row.get("sampled_seed", row.get("sample_index", 0))
            if isinstance(sampled_seed, bool) or not isinstance(sampled_seed, int) or sampled_seed < 0:
                raise ValueError(f"{source}:{line_number} has a non-negative-integer sample_index")
            parsed[question_id] = PredictionRow(
                question_id=question_id,
                source=manifest_row["source"],
                split=manifest_row["split"],
                completion=completion,
                sampled_seed=sampled_seed,
            )
    if not parsed:
        raise ValueError(f"{source} holds no predictions")
    return [parsed[row["question_id"]] for row in rows if row["question_id"] in parsed]


def missing_question_ids(predictions: Iterable[PredictionRow], manifest: Mapping[str, Any]) -> list[str]:
    """Return the manifest ids a predictions set does not cover, in manifest order."""
    _, rows = _manifest_selection(manifest)
    covered = {prediction.question_id for prediction in predictions}
    return [row["question_id"] for row in rows if row["question_id"] not in covered]


def score_predictions(
    predictions: Iterable[PredictionRow],
    manifest: Mapping[str, Any],
    qa_rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    allow_test: bool = False,
    max_completion_chars: int = DEFAULT_MAX_COMPLETION_CHARS,
) -> CombinedMetrics:
    """Score one predictions set against the fixed manifest and return the combined metrics.

    Correctness is the training contract: only a compliant final-answer block counts
    as strict accuracy, and the lenient column adds a bare natural answer recovered for
    evaluation only. A malformed completion scores wrong and is counted; a malformed
    gold row raises instead, because that is a data bug.
    """
    scored, manifest_count, builder = _score_rows(
        predictions,
        manifest,
        qa_rows_by_id,
        allow_test=allow_test,
        max_completion_chars=max_completion_chars,
    )
    return _build_metrics(scored, manifest_count, builder)


def compare_predictions(
    candidate: Iterable[PredictionRow],
    baseline: Iterable[PredictionRow],
    manifest: Mapping[str, Any],
    qa_rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    allow_test: bool = False,
) -> dict[str, object]:
    """Paired candidate-vs-baseline comparison on the shared fixed-manifest ids.

    Reports the strict accuracy delta, the McNemar discordant counts, the lenient
    delta, and the same deltas per source and per skill. Deterministic.
    """
    candidate_rows, manifest_count, _ = _score_rows(
        candidate,
        manifest,
        qa_rows_by_id,
        allow_test=allow_test,
        max_completion_chars=DEFAULT_MAX_COMPLETION_CHARS,
    )
    baseline_rows, _, _ = _score_rows(
        baseline,
        manifest,
        qa_rows_by_id,
        allow_test=allow_test,
        max_completion_chars=DEFAULT_MAX_COMPLETION_CHARS,
    )
    baseline_by_id = {row.question_id: row for row in baseline_rows}
    pairs = [(row, baseline_by_id[row.question_id]) for row in candidate_rows if row.question_id in baseline_by_id]
    if not pairs:
        raise ValueError("candidate and baseline predictions share no question id of the fixed manifest")
    sources = sorted({candidate.source for candidate, _ in pairs})
    by_source = {source: _paired_block([pair for pair in pairs if pair[0].source == source]) for source in sources}
    skill_pairs: dict[str, list[tuple[_ScoredRow, _ScoredRow]]] = {}
    for pair in pairs:
        for skill in pair[0].skills:
            skill_pairs.setdefault(skill, []).append(pair)
    return {
        "manifest_count": manifest_count,
        "paired_count": len(pairs),
        "unpaired_count": manifest_count - len(pairs),
        "overall": _paired_block(pairs),
        "by_source": by_source,
        "by_skill": {skill: _skill_paired_block(skill_pairs[skill]) for skill in sorted(skill_pairs)},
    }


def control_deltas(
    real_predictions: Iterable[PredictionRow],
    control_predictions: Iterable[PredictionRow],
    manifest: Mapping[str, Any] | None = None,
    qa_rows_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    allow_test: bool = False,
) -> dict[str, float]:
    """Accuracy delta between the image run and an image-free or shuffled-image control.

    Both prediction sets are scored on the same fixed manifest gold rows; the delta is
    the image accuracy minus the control accuracy, overall and per source. A delta near
    zero means the model's accuracy does not depend on the image. The manifest and its
    gold rows are required: accuracy — not agreement between the two prediction sets —
    is what this control measures.
    """
    if manifest is None or qa_rows_by_id is None:
        raise ValueError(
            "control_deltas needs the fixed manifest and its gold rows (manifest=..., qa_rows_by_id=...): "
            "accuracy, not agreement between the two prediction sets, is what the control measures"
        )
    image_rows, _, _ = _score_rows(
        real_predictions,
        manifest,
        qa_rows_by_id,
        allow_test=allow_test,
        max_completion_chars=DEFAULT_MAX_COMPLETION_CHARS,
    )
    control_rows, _, _ = _score_rows(
        control_predictions,
        manifest,
        qa_rows_by_id,
        allow_test=allow_test,
        max_completion_chars=DEFAULT_MAX_COMPLETION_CHARS,
    )
    control_by_id = {row.question_id: row for row in control_rows}
    pairs = [(row, control_by_id[row.question_id]) for row in image_rows if row.question_id in control_by_id]
    if not pairs:
        raise ValueError("image and control predictions share no question id of the fixed manifest")
    deltas: dict[str, float] = {
        "image_accuracy_overall": _pair_accuracy(pairs, candidate=True),
        "control_accuracy_overall": _pair_accuracy(pairs, candidate=False),
        "delta_overall": _pair_accuracy(pairs, candidate=True) - _pair_accuracy(pairs, candidate=False),
    }
    for source in sorted({image.source for image, _ in pairs}):
        source_pairs = [pair for pair in pairs if pair[0].source == source]
        image_accuracy = _pair_accuracy(source_pairs, candidate=True)
        control_accuracy = _pair_accuracy(source_pairs, candidate=False)
        deltas[f"image_accuracy_{source}"] = image_accuracy
        deltas[f"control_accuracy_{source}"] = control_accuracy
        deltas[f"delta_{source}"] = image_accuracy - control_accuracy
    return deltas
