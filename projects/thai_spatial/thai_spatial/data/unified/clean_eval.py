"""Clean, well-posed evaluation manifests over the corrected unified dataset.

The corrected v1.1.0 release repaired questions whose v1.0.0 wording did not match their
answer type. A clean evaluation set must not contain a repaired question: it measures the
model on question wordings that were already well posed, so a change in score cannot come
from the repair rule. This module filters the corrected QA rows down to
``well_posed_original is True``, stratifies one fixed selection per split with
`thai_spatial.data.unified.evaluation.build_eval_manifest`, and wraps each selection in the
self-contained document shape `scripts/evaluate_combined.py` scores against.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from thai_spatial.evaluation.combined import EVAL_MANIFEST_FILE_SCHEMA_VERSION

from . import contract, corrections, evaluation

#: Schema version of the clean-evaluation summary document.
CLEAN_EVAL_SCHEMA_VERSION = "clean-eval/1.0.0"

#: The purpose the documents record, so a loader can tell them from the full evaluation sets.
PURPOSE = "clean_well_posed_evaluation"

#: Document names, which are also the output directory names the CLI writes.
VAL_DOCUMENT_NAME = "clean_combined_val"
TEST_DOCUMENT_NAME = "clean_combined_test"

#: The correction column that marks a v1.0.0 question as already well posed.
WELL_POSED_COLUMN = "well_posed_original"

#: The fields a clean evaluation question must carry non-empty text in.
_TEXT_COLUMNS = ("question_th", "answer_th")


@dataclass(frozen=True)
class CleanEval:
    """The two clean evaluation documents and the count/eligibility summary behind them."""

    documents: dict[str, dict[str, Any]]
    summary: dict[str, Any]


def native_qa_id(question_id: str) -> str:
    """The native QA id the unified recovery assigns: `qa_` plus the question id's sha256 prefix."""
    if not isinstance(question_id, str) or not question_id:
        raise ValueError(f"question_id must be a non-empty string, got {question_id!r}")
    return f"qa_{hashlib.sha256(question_id.encode('utf-8')).hexdigest()[:16]}"


def build_clean_eval_manifests(
    corrected_qa_rows: Iterable[dict[str, Any]],
    *,
    per_source: int = 400,
    seed: int = 42,
    val_split: str = "val",
    test_split: str = "test",
) -> CleanEval:
    """Build the clean validation and sealed clean test documents from corrected QA rows.

    Only rows with ``well_posed_original is True`` in the requested split are eligible; a
    repaired question is excluded from both clean sets. The skill-minimum top-up is disabled so
    scene-group uniqueness stays strict: the selection keeps at most one question per scene
    group. Raises `ValueError` when the rows are not corrected v1.1.0 rows, when a split cannot
    supply ``per_source`` eligible rows from either source, or when the pool cannot fill the
    selection without repeating a scene group.
    """
    if val_split not in contract.SPLITS or test_split not in contract.SPLITS:
        raise ValueError(f"splits must be one of {contract.SPLITS}, got {val_split!r} and {test_split!r}")
    if val_split == test_split:
        raise ValueError(f"the validation and test splits must differ, got {val_split!r} twice")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    pools, counts = _count_eligible(corrected_qa_rows, val_split=val_split, test_split=test_split)
    documents: dict[str, dict[str, Any]] = {}
    document_summaries: dict[str, dict[str, Any]] = {}
    for split, name, sealed in (
        (val_split, VAL_DOCUMENT_NAME, False),
        (test_split, TEST_DOCUMENT_NAME, True),
    ):
        selection = evaluation.build_eval_manifest(
            pools[split], per_source=per_source, seed=seed, split=split, test_seal=sealed, min_per_skill=0
        )
        manifest = selection.manifest
        if sealed and manifest["split"] != test_split:
            raise ValueError(
                f"the sealed clean test set must select the {test_split!r} split, but the selection used "
                f"{manifest['split']!r}"
            )
        _require_full_selection(manifest, pools[split], per_source, split)
        native_ids = {row["question_id"]: native_qa_id(row["question_id"]) for row in selection.rows}
        documents[name] = _document(name, split, sealed, manifest, selection.rows, native_ids)
        document_summaries[name] = _document_summary(manifest, selection.rows, native_ids)
    summary = _summary(counts, document_summaries, per_source, seed, val_split, test_split)
    return CleanEval(documents=documents, summary=summary)


def _count_eligible(
    corrected_qa_rows: Iterable[dict[str, Any]], *, val_split: str, test_split: str
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, dict[str, int]]]]:
    """Count every input row's outcome and keep the eligible pool of each requested split."""
    counters = {
        name: {split: dict.fromkeys(contract.SOURCES, 0) for split in contract.SPLITS}
        for name in ("rows", "answered", "well_posed", "repaired")
    }
    pools: dict[str, list[dict[str, Any]]] = {val_split: [], test_split: []}
    for row in corrected_qa_rows:
        _require_corrected_row(row)
        source = row["source"]
        split = row["split"]
        if source not in contract.SOURCES:
            raise ValueError(f"question {row['question_id']!r} has unknown source {source!r}")
        if split not in contract.SPLITS:
            raise ValueError(f"question {row['question_id']!r} has unknown split {split!r}")
        counters["rows"][split][source] += 1
        if not _has_answer_text(row):
            continue
        counters["answered"][split][source] += 1
        well_posed = row[WELL_POSED_COLUMN]
        if not isinstance(well_posed, bool):
            raise ValueError(f"question {row['question_id']!r}: {WELL_POSED_COLUMN} must be a boolean")
        if not well_posed:
            counters["repaired"][split][source] += 1
            continue
        counters["well_posed"][split][source] += 1
        if split in pools:
            pools[split].append(row)
    summary = {
        "rows_by_split_and_source": counters["rows"],
        "answered_by_split_and_source": counters["answered"],
        "well_posed_by_split_and_source": counters["well_posed"],
        "repaired_excluded_by_split_and_source": counters["repaired"],
    }
    return pools, summary


def _require_corrected_row(row: Any) -> None:
    """Raise unless the row is a mapping carrying every corrected-release audit column."""
    if not isinstance(row, Mapping):
        raise ValueError(f"a corrected QA row must be a mapping, got {type(row).__name__}")
    missing = [column for column in corrections.CORRECTION_COLUMNS if column not in row]
    if missing:
        raise ValueError(
            f"clean evaluation needs {corrections.SCHEMA_VERSION} corrected rows; "
            f"question {row.get('question_id')!r} is missing {missing}"
        )


def _has_answer_text(row: Mapping[str, Any]) -> bool:
    """Whether the row carries a non-empty question and gold answer."""
    for column in _TEXT_COLUMNS:
        value = row.get(column)
        if not isinstance(value, str) or not value.strip():
            return False
    return True


def _require_full_selection(
    manifest: Mapping[str, Any], pool: list[dict[str, Any]], per_source: int, split: str
) -> None:
    """Refuse a selection that falls short of ``per_source`` or relaxes scene-group uniqueness."""
    realized = dict(manifest["realized"])
    targets = {source: per_source for source in contract.SOURCES}
    if realized != targets:
        eligible = {source: sum(1 for row in pool if row["source"] == source) for source in contract.SOURCES}
        raise ValueError(
            f"{split}: realized {realized} but per_source={per_source}; eligible well-posed rows by source: {eligible}"
        )
    relaxed = {
        source: int(manifest["scene_counts"][source]["relaxation_level"])
        for source in contract.SOURCES
        if int(manifest["scene_counts"][source]["relaxation_level"]) > 0
    }
    if relaxed:
        raise ValueError(
            f"{split}: the eligible pool cannot fill per_source={per_source} with at most one question per scene "
            f"group, so the selection relaxed uniqueness (source to relaxation level: {relaxed}); lower per_source"
        )


def _document(
    name: str,
    split: str,
    sealed: bool,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    native_ids: Mapping[str, str],
) -> dict[str, Any]:
    """Wrap one selection in the self-contained document `scripts/evaluate_combined.py` scores."""
    return {
        "file_schema_version": EVAL_MANIFEST_FILE_SCHEMA_VERSION,
        "manifest": manifest,
        "rows": rows,
        "native_qa_ids": dict(native_ids),
        "name": name,
        "split": split,
        "sealed": sealed,
        "final_only": sealed,
        "purpose": PURPOSE,
    }


def _document_summary(
    manifest: Mapping[str, Any], rows: list[dict[str, Any]], native_ids: Mapping[str, str]
) -> dict[str, Any]:
    """The per-document counts, hashes and stratification summary."""
    return {
        "split": manifest["split"],
        "sealed": bool(manifest["sealed"]),
        "final_only": bool(manifest["sealed"]),
        "total": len(rows),
        "realized": dict(manifest["realized"]),
        "warnings": list(manifest["warnings"]),
        "selection_sha256": manifest["selection_sha256"],
        "question_ids_sha256": _ids_sha256(row["question_id"] for row in rows),
        "native_ids_sha256": _ids_sha256(native_ids.values()),
        "distributions": manifest["distributions"],
        "scene_counts": manifest["scene_counts"],
        "scene_group_unique": all(
            int(manifest["scene_counts"][source]["relaxation_level"]) == 0 for source in contract.SOURCES
        ),
    }


def _summary(
    counts: Mapping[str, Any],
    documents: Mapping[str, Any],
    per_source: int,
    seed: int,
    val_split: str,
    test_split: str,
) -> dict[str, Any]:
    """The clean-evaluation summary document."""
    return {
        "schema_version": CLEAN_EVAL_SCHEMA_VERSION,
        "purpose": PURPOSE,
        "seed": seed,
        "per_source": per_source,
        "val_split": val_split,
        "test_split": test_split,
        **{key: {split: dict(values) for split, values in counts[key].items()} for key in counts},
        "documents": {name: dict(block) for name, block in documents.items()},
    }


def _ids_sha256(ids: Iterable[str]) -> str:
    """A stable hash over sorted ids."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
