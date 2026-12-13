"""Offline combined-model evaluation: score saved predictions against a frozen manifest.

Build a fixed selection once (from the unified QA JSONL corpus) and score any number of
predictions files against it — no server, no GPU, no test-split tuning:

    # 1. Freeze the validation selection (add --test-seal --final for the final set).
    .venv/bin/python -m scripts.evaluate_combined --save-manifest eval_manifest.json \
        --qa dataset/qa.jsonl --split val --seed 42 --per-source 400

    # 2. Score one model, or compare a candidate against a baseline on the same ids.
    .venv/bin/python -m scripts.evaluate_combined --manifest eval_manifest.json \
        --qa dataset/qa.jsonl --predictions candidate.jsonl --output-dir runs/candidate \
        --model org/model --model-revision main --prompt-version eval_system_th/1

    .venv/bin/python -m scripts.evaluate_combined --manifest eval_manifest.json \
        --predictions candidate.jsonl --baseline baseline.jsonl --output-dir runs/compare \
        --model org/model

    .venv/bin/python -m scripts.evaluate_combined --manifest eval_manifest.json \
        --predictions image_run.jsonl --control image_free_run.jsonl --output-dir runs/control \
        --model org/model

The `--manifest` document is `{"file_schema_version", "manifest", "rows"}` where
`manifest` is `build_eval_manifest(...).manifest` and `rows` are the selected unified QA
rows (every QA column, as JSON). It is what `save_eval_manifest` writes and what
`--save-manifest` produces, so scoring needs no corpus; pass `--qa` (a JSONL file or a
directory holding `qa.jsonl`) to re-verify the selected rows against the corpus, and
`--images` only for its recorded hash (offline scoring never reads images). Each
predictions JSONL row is `{"question_id", "completion", "sample_index"?}` with the
manifest's namespaced `question_id`. The test split is refused unless `--final` and
`--allow-test` are both given, so no metric can be tuned on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.data.unified.evaluation import (
    DEFAULT_CONTROL_FRACTION,
    DEFAULT_MIN_PER_SKILL,
    DEFAULT_PER_SOURCE,
    build_eval_manifest,
)
from thai_spatial.evaluation.combined import (
    COMBINED_METRICS_SCHEMA_VERSION,
    DEFAULT_MAX_COMPLETION_CHARS,
    METRIC_KEYS,
    CombinedMetrics,
    compare_predictions,
    control_deltas,
    load_eval_manifest,
    load_predictions,
    save_eval_manifest,
    score_predictions,
)
from thai_spatial.paths import PROJECT_ROOT

RUN_RECORD_SCHEMA_VERSION = "combined_eval_run/1.0"
#: Characters-per-token estimate for deriving a truncation budget from `--max-tokens`.
_CHARS_PER_TOKEN = 4
_CHUNK_BYTES = 1 << 20
_MANIFEST_FILENAMES = ("eval_manifest.json", "manifest.json")
_QA_FILENAME = "qa.jsonl"
_IMAGES_FILENAME = "images.jsonl"
_PREDICTIONS_FILENAME = "predictions.jsonl"
_MODE_EVALUATE = "evaluate"
_MODE_COMPARE = "compare"
_MODE_CONTROL = "control"
_REPORT_HEADERS: dict[str, str] = {
    "count": "count",
    "symbolic_accuracy": "symbolic",
    "lenient_accuracy": "lenient",
    "compliance_rate": "compliance",
    "reasoning_language_rate": "thai",
    "format_valid_rate": "format",
    "truncation_rate": "trunc",
}


@dataclass(frozen=True)
class _ModelEntry:
    """One scored predictions file: its identity, input hash and combined metrics."""

    role: str
    label: str
    path: Path
    sha256: str
    rows: int
    metrics: CombinedMetrics

    def to_document(self) -> dict[str, Any]:
        """Return the entry as the JSON-safe object `metrics.json` holds."""
        return {
            "role": self.role,
            "label": self.label,
            "path": str(self.path),
            "sha256": self.sha256,
            "rows": self.rows,
            "metrics": self.metrics.to_dict(),
        }

    def to_input(self) -> dict[str, Any]:
        """Return the entry as one input record for `run_record.json`."""
        return {"role": self.role, "path": str(self.path), "sha256": self.sha256, "rows": self.rows}


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser; every path and model identity is an input."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.evaluate_combined",
        description="Score saved predictions against a fixed combined real+rendered evaluation manifest.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="evaluation-manifest document to score")
    parser.add_argument(
        "--save-manifest",
        type=Path,
        default=None,
        help="build a fixed selection from --qa and write it here instead of scoring",
    )
    parser.add_argument(
        "--qa", type=Path, default=None, help="unified QA JSONL corpus, or a directory holding qa.jsonl"
    )
    parser.add_argument("--images", type=Path, default=None, help="image JSONL whose hash is recorded (never read)")
    parser.add_argument(
        "--predictions",
        type=Path,
        action="append",
        default=None,
        help="predictions JSONL to score (repeat for several models; the first one is the candidate)",
    )
    parser.add_argument(
        "--baseline", type=Path, default=None, help="baseline predictions JSONL for a paired comparison"
    )
    parser.add_argument("--control", type=Path, default=None, help="image-free or shuffled-image predictions JSONL")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="directory for metrics.json, report.md and run_record.json"
    )
    parser.add_argument("--model", default=None, help="model id or local path recorded in the run record")
    parser.add_argument("--model-revision", default=None, help="model revision recorded in the run record")
    parser.add_argument("--prompt-version", default=None, help="prompt version recorded in the run record")
    parser.add_argument("--temperature", type=float, default=None, help="decoding temperature the predictions used")
    parser.add_argument("--top-p", type=float, default=None, help="decoding top_p the predictions used")
    parser.add_argument("--max-tokens", type=int, default=None, help="decoding max_tokens the predictions used")
    parser.add_argument(
        "--max-completion-chars",
        type=int,
        default=None,
        help="character budget that marks a completion truncated "
        f"(default: --max-tokens x {_CHARS_PER_TOKEN} when given, else {DEFAULT_MAX_COMPLETION_CHARS})",
    )
    parser.add_argument("--per-source", type=int, default=DEFAULT_PER_SOURCE, help="manifest rows per source")
    parser.add_argument("--seed", type=int, default=0, help="manifest selection seed")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"), help="manifest split")
    parser.add_argument("--min-per-skill", type=int, default=DEFAULT_MIN_PER_SKILL, help="manifest per-skill minimum")
    parser.add_argument(
        "--control-fraction", type=float, default=DEFAULT_CONTROL_FRACTION, help="manifest control-subset fraction"
    )
    parser.add_argument(
        "--test-seal",
        action="store_true",
        help="build the sealed test selection (requires --final)",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="allow scoring the sealed test manifest (requires --final)",
    )
    parser.add_argument("--final", action="store_true", help="this is the sealed final evaluation, not tuning")
    return parser


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _code_version() -> str:
    """Hash this CLI and the scoring module so a run record names the code that produced the metrics."""
    paths = sorted([Path(__file__), PROJECT_ROOT / "thai_spatial" / "evaluation" / "combined.py"])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_BYTES):
                digest.update(chunk)
    return f"combined-eval-code/{digest.hexdigest()[:16]}"


def _resolve_input_path(path: Path, filenames: Sequence[str], *, role: str) -> Path:
    """Resolve a file input, or a directory that holds one of the named files."""
    if path.is_dir():
        for filename in filenames:
            candidate = path / filename
            if candidate.is_file():
                return candidate
        raise ValueError(f"{role} directory {path} holds none of {list(filenames)}")
    if not path.is_file():
        raise ValueError(f"{role} input {path} is not a file")
    return path


def _iter_jsonl_objects(path: Path) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """Yield `(line_number, row)` for every non-blank JSON object line of a JSONL file."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield line_number, row


def _read_all_qa_rows(path: Path) -> list[dict[str, Any]]:
    """Read a unified QA JSONL corpus, refusing a repeated question id or an empty file."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, row in _iter_jsonl_objects(path):
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError(f"{path}:{line_number} has no non-empty string question_id")
        if question_id in seen:
            raise ValueError(f"{path}:{line_number} repeats question_id {question_id!r}")
        seen.add(question_id)
        rows.append(dict(row))
    if not rows:
        raise ValueError(f"{path} holds no unified QA rows")
    return rows


def _read_selected_qa_rows(path: Path, selected: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Read only the manifest-selected rows from a corpus, raising when one is absent."""
    wanted = [row["question_id"] for row in selected]
    wanted_set = set(wanted)
    found: dict[str, dict[str, Any]] = {}
    for line_number, row in _iter_jsonl_objects(path):
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError(f"{path}:{line_number} has no non-empty string question_id")
        if question_id not in wanted_set:
            continue
        if question_id in found:
            raise ValueError(f"{path}:{line_number} repeats question_id {question_id!r}")
        found[question_id] = dict(row)
    missing = [question_id for question_id in wanted if question_id not in found]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} selected question(s): {missing[:5]}")
    return found


def _load_corpus(path: Path | None, selected: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the selected gold rows from `--qa` when given, else from the manifest document itself."""
    if path is None:
        return {row["question_id"]: dict(row) for row in selected}
    resolved = _resolve_input_path(path, (_QA_FILENAME,), role="qa")
    return _read_selected_qa_rows(resolved, selected)


def _unique_label(path: Path, role: str, taken: set[str]) -> str:
    """A stable, readable model label for the report, unique within one run."""
    base = path.stem or role
    label = base
    index = 2
    while label in taken:
        label = f"{base}-{index}"
        index += 1
    taken.add(label)
    return label


def _format_rate(value: float) -> str:
    return f"{float(value):.4f}"


def _metric_table(groups: Mapping[str, Mapping[str, float]], lines: list[str]) -> None:
    """Append one markdown table of metric slices."""
    headers = " | ".join(_REPORT_HEADERS[key] for key in METRIC_KEYS)
    lines.append(f"| slice | {headers} |")
    lines.append("| --- | " + " | ".join("---:" for _ in METRIC_KEYS) + " |")
    for name in groups:
        summary = groups[name]
        cells = " | ".join(
            str(int(summary[key])) if key == "count" else _format_rate(summary[key]) for key in METRIC_KEYS
        )
        lines.append(f"| {name} | {cells} |")


def _format_model_section(entry: _ModelEntry, lines: list[str]) -> None:
    """Append one model's overall, sliced and skill metrics to the report."""
    metrics = entry.metrics
    lines.append(f"## Model {entry.label}")
    lines.append("")
    lines.append("### Overall")
    lines.append("")
    _metric_table({"overall": metrics.overall}, lines)
    lines.append("")
    missing = int(metrics.overall["missing_count"])
    lines.append(f"- missing predictions: {missing} of {int(metrics.overall['manifest_count'])} manifest questions")
    macro = ", ".join(f"{key}={_format_rate(value)}" for key, value in metrics.macro_skill_accuracy.items())
    lines.append(f"- macro skill accuracy (mean of per-skill strict accuracy): {macro}")
    lengths = metrics.lengths
    lines.append(
        f"- completion chars: mean={lengths['mean_chars']:.1f} median={lengths['median_chars']:.1f} "
        f"p95={lengths['p95_chars']:.1f} max={lengths['max_chars']:.1f}"
    )
    lines.append("")
    for title, groups in (
        ("By source", metrics.by_source),
        ("By answer type", metrics.by_answer_type),
        ("By task type", metrics.by_task_type),
        ("By structural difficulty", metrics.by_structural_difficulty),
        ("By spatial skill", metrics.by_skill),
    ):
        lines.append(f"### {title}")
        lines.append("")
        _metric_table(groups, lines)
        lines.append("")


def _format_comparison_section(comparison: Mapping[str, Any], lines: list[str]) -> None:
    """Append the paired candidate-vs-baseline comparison to the report."""
    lines.append("## Paired comparison vs baseline")
    lines.append("")
    lines.append(
        f"- paired={comparison['paired_count']} unpaired={comparison['unpaired_count']} "
        f"manifest={comparison['manifest_count']}"
    )
    lines.append("")
    lines.append(
        "| slice | count | candidate | baseline | delta | delta_lenient | candidate_only | baseline_only | "
        "both | neither | mcnemar_chi2 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    groups: dict[str, Mapping[str, Any]] = {"overall": comparison["overall"]}
    groups.update({f"source:{key}": value for key, value in comparison["by_source"].items()})
    for name, block in groups.items():
        lines.append(
            f"| {name} | {int(block['count'])} | {_format_rate(block['candidate_accuracy'])} | "
            f"{_format_rate(block['baseline_accuracy'])} | {_format_rate(block['delta'])} | "
            f"{_format_rate(block['delta_lenient'])} | {int(block['candidate_only_correct'])} | "
            f"{int(block['baseline_only_correct'])} | {int(block['both_correct'])} | "
            f"{int(block['neither_correct'])} | {float(block['mcnemar_chi2']):.4f} |"
        )
    lines.append("")
    if comparison["by_skill"]:
        lines.append("Per-skill strict delta:")
        lines.append("")
        lines.append("| skill | count | candidate | baseline | delta |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for skill, block in comparison["by_skill"].items():
            lines.append(
                f"| {skill} | {int(block['count'])} | {_format_rate(block['candidate_accuracy'])} | "
                f"{_format_rate(block['baseline_accuracy'])} | {_format_rate(block['delta'])} |"
            )
        lines.append("")


def _format_control_section(control: Mapping[str, float], lines: list[str]) -> None:
    """Append the image-vs-control accuracy delta to the report."""
    lines.append("## Image control")
    lines.append("")
    lines.append("| slice | image accuracy | control accuracy | delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| overall | {_format_rate(control['image_accuracy_overall'])} | "
        f"{_format_rate(control['control_accuracy_overall'])} | {_format_rate(control['delta_overall'])} |"
    )
    for key in sorted(control):
        if not key.startswith("delta_") or key == "delta_overall":
            continue
        source = key.removeprefix("delta_")
        lines.append(
            f"| {source} | {_format_rate(control[f'image_accuracy_{source}'])} | "
            f"{_format_rate(control[f'control_accuracy_{source}'])} | {_format_rate(control[key])} |"
        )
    lines.append("")


def _report_markdown(
    *,
    mode: str,
    manifest_path: Path,
    manifest_sha256: str,
    manifest_header: Mapping[str, Any],
    model: Mapping[str, Any],
    models: Sequence[_ModelEntry],
    comparison: Mapping[str, Any] | None,
    control: Mapping[str, float] | None,
) -> str:
    """Render the deterministic human report for one combined evaluation run."""
    lines = [
        "# Combined real + rendered evaluation",
        "",
        f"- mode: {mode}",
        f"- manifest: {manifest_path} (sha256 {manifest_sha256[:16]}, split {manifest_header['split']}, "
        f"sealed {manifest_header['sealed']}, total {manifest_header['total']})",
        f"- model: {model['id']} (revision {model['revision']})",
        "",
    ]
    for entry in models:
        _format_model_section(entry, lines)
    if comparison is not None:
        _format_comparison_section(comparison, lines)
    if control is not None:
        _format_control_section(control, lines)
    return "\n".join(lines).rstrip("\n") + "\n"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _manifest_header(manifest_path: Path, manifest_sha256: str, builder: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": str(manifest_path),
        "sha256": manifest_sha256,
        "split": builder["split"],
        "sealed": bool(builder["sealed"]),
        "total": builder["total"],
        "realized": builder["realized"],
        "selection_sha256": builder["selection_sha256"],
    }


def _truncation_chars(args: argparse.Namespace) -> int:
    """Resolve the completion character budget from the run's decoding flags."""
    if args.max_completion_chars is not None:
        if args.max_completion_chars < 1:
            raise ValueError(f"--max-completion-chars must be positive, got {args.max_completion_chars}")
        return args.max_completion_chars
    if args.max_tokens is not None:
        return args.max_tokens * _CHARS_PER_TOKEN
    return DEFAULT_MAX_COMPLETION_CHARS


def _require_scoring_args(args: argparse.Namespace) -> tuple[Path, list[Path], Path, int]:
    """Validate one scoring invocation and resolve its inputs and truncation budget."""
    if args.manifest is None:
        raise ValueError("--manifest is required to score predictions (or use --save-manifest to build one)")
    if not args.predictions:
        raise ValueError("scoring needs at least one --predictions JSONL file")
    if args.output_dir is None:
        raise ValueError("--output-dir is required")
    if not args.model:
        raise ValueError("--model is required: a metric without the model that produced it is not evidence")
    if args.baseline is not None and args.control is not None:
        raise ValueError("--baseline and --control are separate modes; run them one after the other")
    if (args.baseline is not None or args.control is not None) and len(args.predictions) != 1:
        raise ValueError("comparison and control modes score exactly one --predictions candidate")
    predictions = [
        _resolve_input_path(path, (_PREDICTIONS_FILENAME,), role="predictions") for path in args.predictions
    ]
    return (
        _resolve_input_path(args.manifest, _MANIFEST_FILENAMES, role="manifest"),
        predictions,
        args.output_dir,
        _truncation_chars(args),
    )


def _score_one(
    path: Path,
    *,
    role: str,
    document: Mapping[str, Any],
    qa_rows_by_id: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    max_completion_chars: int,
    taken: set[str],
) -> tuple[_ModelEntry, list[Any]]:
    """Load and score one predictions file, returning its run entry and its loaded rows."""
    predictions = load_predictions(path, document, allow_test=args.allow_test)
    metrics = score_predictions(
        predictions,
        document,
        qa_rows_by_id,
        allow_test=args.allow_test,
        max_completion_chars=max_completion_chars,
    )
    entry = _ModelEntry(
        role=role,
        label=_unique_label(path, role, taken),
        path=path,
        sha256=_sha256_file(path),
        rows=len(predictions),
        metrics=metrics,
    )
    return entry, predictions


def _run_save_manifest(args: argparse.Namespace) -> int:
    """Build a fixed selection from the QA corpus and write the evaluation-manifest document."""
    if args.qa is None:
        raise ValueError("--save-manifest needs --qa: the unified QA JSONL corpus to select from")
    if args.predictions or args.baseline is not None or args.control is not None:
        raise ValueError("--save-manifest builds a manifest; drop --predictions/--baseline/--control to score a run")
    if args.save_manifest is None:
        raise ValueError("--save-manifest needs an output path")
    qa_path = _resolve_input_path(args.qa, (_QA_FILENAME,), role="qa")
    rows = _read_all_qa_rows(qa_path)
    selection = build_eval_manifest(
        rows,
        per_source=args.per_source,
        seed=args.seed,
        split=args.split,
        min_per_skill=args.min_per_skill,
        control_fraction=args.control_fraction,
        test_seal=args.test_seal,
    )
    save_eval_manifest(args.save_manifest, selection)
    manifest = selection.manifest
    print(
        f"wrote {args.save_manifest}: split={manifest['split']} sealed={manifest['sealed']} "
        f"total={manifest['total']} realized={manifest['realized']} sha256={_sha256_file(args.save_manifest)}"
    )
    for warning in manifest["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def _run_scoring(args: argparse.Namespace) -> int:
    """Score predictions, write metrics.json, report.md and run_record.json, then print the summary."""
    manifest_path, prediction_paths, output_dir, max_completion_chars = _require_scoring_args(args)
    manifest_sha256 = _sha256_file(manifest_path)
    document = load_eval_manifest(manifest_path)
    builder = document["manifest"]
    selection_rows = document["rows"]
    qa_rows_by_id = _load_corpus(args.qa, selection_rows)
    manifest_header = _manifest_header(manifest_path, manifest_sha256, builder)
    if args.control is not None:
        mode = _MODE_CONTROL
    elif args.baseline is not None:
        mode = _MODE_COMPARE
    else:
        mode = _MODE_EVALUATE
    taken: set[str] = set()
    scored = [
        _score_one(
            path,
            role="candidate" if index == 0 else "additional",
            document=document,
            qa_rows_by_id=qa_rows_by_id,
            args=args,
            max_completion_chars=max_completion_chars,
            taken=taken,
        )
        for index, path in enumerate(prediction_paths)
    ]
    models = [entry for entry, _ in scored]
    candidate_predictions = scored[0][1]
    comparison: dict[str, object] | None = None
    control: dict[str, float] | None = None
    if args.baseline is not None:
        baseline_path = _resolve_input_path(args.baseline, (_PREDICTIONS_FILENAME,), role="baseline")
        baseline_entry, baseline_predictions = _score_one(
            baseline_path,
            role="baseline",
            document=document,
            qa_rows_by_id=qa_rows_by_id,
            args=args,
            max_completion_chars=max_completion_chars,
            taken=taken,
        )
        models.append(baseline_entry)
        comparison = compare_predictions(
            candidate_predictions,
            baseline_predictions,
            document,
            qa_rows_by_id,
            allow_test=args.allow_test,
        )
    if args.control is not None:
        control_path = _resolve_input_path(args.control, (_PREDICTIONS_FILENAME,), role="control")
        control_entry, control_predictions = _score_one(
            control_path,
            role="control",
            document=document,
            qa_rows_by_id=qa_rows_by_id,
            args=args,
            max_completion_chars=max_completion_chars,
            taken=taken,
        )
        models.append(control_entry)
        control = control_deltas(
            candidate_predictions,
            control_predictions,
            document,
            qa_rows_by_id,
            allow_test=args.allow_test,
        )

    metrics_document: dict[str, Any] = {
        "schema_version": COMBINED_METRICS_SCHEMA_VERSION,
        "mode": mode,
        "final_evaluation": bool(args.final),
        "manifest": manifest_header,
        "models": [entry.to_document() for entry in models],
        "comparison": comparison,
        "control": control,
    }
    _write_json(output_dir / "metrics.json", metrics_document)
    report = _report_markdown(
        mode=mode,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        manifest_header=manifest_header,
        model={"id": args.model, "revision": args.model_revision},
        models=models,
        comparison=comparison,
        control=control,
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    inputs: list[dict[str, Any]] = [{"role": "manifest", "path": str(manifest_path), "sha256": manifest_sha256}]
    if args.qa is not None:
        qa_path = _resolve_input_path(args.qa, (_QA_FILENAME,), role="qa")
        inputs.append({"role": "qa", "path": str(qa_path), "sha256": _sha256_file(qa_path)})
    if args.images is not None:
        images_path = _resolve_input_path(args.images, (_IMAGES_FILENAME,), role="images")
        inputs.append({"role": "images", "path": str(images_path), "sha256": _sha256_file(images_path)})
    inputs.extend(entry.to_input() for entry in models)
    run_record: dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "mode": mode,
        "final_evaluation": bool(args.final),
        "allow_test": bool(args.allow_test),
        "manifest": manifest_header,
        "model": {"id": args.model, "revision": args.model_revision},
        "prompt_version": args.prompt_version,
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "max_completion_chars": max_completion_chars,
        },
        "inputs": inputs,
        "code_version": _code_version(),
        "notes": [
            f"manifest_split: {builder['split']}",
            f"manifest_sealed: {bool(builder['sealed'])}",
            f"manifest_questions: {int(builder['total'])}",
            f"scored_predictions: {len(candidate_predictions)}",
            "completion lengths are characters; a predictions file carries no tokenizer or finish reason",
            "images are never read by offline scoring; an --images hash is provenance only",
        ],
    }
    _write_json(output_dir / "run_record.json", run_record)
    for entry in models:
        overall = entry.metrics.overall
        print(
            f"model {entry.label} ({entry.role}): "
            f"symbolic_accuracy={_format_rate(overall['symbolic_accuracy'])} "
            f"lenient_accuracy={_format_rate(overall['lenient_accuracy'])} "
            f"compliance_rate={_format_rate(overall['compliance_rate'])} "
            f"missing={int(overall['missing_count'])}"
        )
    if comparison is not None:
        overall_comparison = comparison["overall"]
        print(
            f"comparison: paired={comparison['paired_count']} delta={_format_rate(overall_comparison['delta'])} "
            f"candidate_only={int(overall_comparison['candidate_only_correct'])} "
            f"baseline_only={int(overall_comparison['baseline_only_correct'])}"
        )
    if control is not None:
        print(f"control: delta_overall={_format_rate(control['delta_overall'])}")
    print(f"wrote {output_dir / 'metrics.json'}, {output_dir / 'report.md'} and {output_dir / 'run_record.json'}")
    return 0


def run(args: argparse.Namespace) -> int:
    """Execute one manifest build or one scoring run."""
    if args.allow_test and not args.final:
        raise ValueError("--allow-test is only for the sealed final evaluation; pass --final too")
    if args.test_seal and not args.final:
        raise ValueError("--test-seal builds the sealed final selection; pass --final too")
    if args.temperature is not None and not 0.0 <= args.temperature <= 2.0:
        raise ValueError(f"--temperature must be in [0, 2], got {args.temperature}")
    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}")
    if args.max_tokens is not None and args.max_tokens < 1:
        raise ValueError(f"--max-tokens must be positive, got {args.max_tokens}")
    if args.save_manifest is not None:
        return _run_save_manifest(args)
    return _run_scoring(args)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the evaluation and map a data/config error to exit code 2."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
