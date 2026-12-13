"""Re-score an existing evaluation run under the semantic answer policy, without another GPU pass.

The strict metrics stay where the run wrote them. This tool reads that run's predictions, scores them
twice (the legacy canonical-surface policy and the question-aware semantic policy), and writes the
revised metrics next to the originals as ``rescored_metrics.json`` plus the semantic per-row file. The
semantic policy answers only over the extracted ``<answer>`` block: a direction word inside a short Thai
phrase, a yes/no answer to a yes/no-phrased question whose asserted relation is known, and a label
introduced by a Thai prefix. Format compliance and Thai language scores are reported unchanged.

    python -m scripts.rescore_answers --qa eval/val500/qa.jsonl \
        --predictions evaluation/eval-run/seed0/predictions.jsonl --split val \
        --text-only-predictions evaluation/eval-run/seed0/predictions_text_only.jsonl \
        --output-dir evaluation/eval-run/seed0/revised
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.evaluation.metrics import aggregate_results
from thai_spatial.evaluation.predictions import (
    CompletionScorer,
    check_images,
    load_completions,
    load_images,
    load_qa_records,
    score_predictions,
    train_gold_rows,
)
from thai_spatial.rewards.answer_matching import YES_NO_QUESTION_RE
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.extraction import ExtractionConfig
from thai_spatial.rewards.language import LanguageConfig


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments for a rescore pass."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qa", required=True, help="QA JSONL the run evaluated")
    parser.add_argument("--predictions", required=True, help="the run's predictions.jsonl")
    parser.add_argument("--images", default=None, help="image-record JSONL, to check image references")
    parser.add_argument("--text-only-predictions", default=None, help="optional image-free predictions JSONL")
    parser.add_argument("--split", default="val", help="split the run evaluated")
    parser.add_argument("--limit", type=int, default=None, help="same limit the run used, if any")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", required=True, help="directory for rescored_metrics.json and per-row file")
    parser.add_argument(
        "--original-metrics", default=None, help="optional original metrics.json to embed for provenance"
    )
    return parser


def _scorer(matching: str) -> CompletionScorer:
    extraction = ExtractionConfig()
    language = LanguageConfig(min_chars=0)
    return CompletionScorer(
        strict_extraction=extraction,
        lenient_extraction=ExtractionConfig(),
        language=language,
        reward=RewardConfig(extraction=extraction, language=language),
        score_lenient=True,
        answer_matching=matching,
    )


def _metrics(
    rows: list[dict[str, Any]],
    *,
    text_only_rows: list[dict[str, Any]] | None,
    qa_by_id: dict[str, Any],
    accuracy_modes: Sequence[str],
) -> dict[str, Any]:
    return aggregate_results(
        rows,
        text_only_rows=text_only_rows,
        train_rows=train_gold_rows(qa_by_id),
        accuracy_modes=accuracy_modes,
    )


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    return {
        "accuracy_strict": overall["accuracy"],
        "accuracy_ci95": overall.get("accuracy_ci95"),
        "accuracy_lenient": overall.get("accuracy_lenient"),
        "compliance_rate": overall["compliance_rate"],
        "thai_language_consistency_rate": overall["thai_language_consistency_rate"],
        "unparseable_answers": overall.get("unparseable_answers"),
        "num_rows": overall.get("num_rows"),
        "by_answer_type": {
            name: {
                "accuracy": block["accuracy"],
                "accuracy_lenient": block.get("accuracy_lenient"),
                "num_rows": block["num_rows"],
            }
            for name, block in metrics["by_answer_type"].items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the rescore pass; returns 0 on success, 2 on a refused input."""
    args = build_parser().parse_args(argv)
    try:
        qa_by_id = load_qa_records(args.qa)
        images = load_images(args.images) if args.images else {}
        if images:
            check_images(qa_by_id, images, args.split)
        completions = load_completions(args.predictions, sample_index=args.sample_index)
        text_only_completions = (
            load_completions(args.text_only_predictions, sample_index=args.sample_index)
            if args.text_only_predictions
            else None
        )
        strict_rows = score_predictions(
            qa_by_id=qa_by_id,
            completions=completions,
            split=args.split,
            scorer=_scorer("strict"),
            limit=args.limit,
        )
        semantic_rows = score_predictions(
            qa_by_id=qa_by_id,
            completions=completions,
            split=args.split,
            scorer=_scorer("semantic"),
            limit=args.limit,
        )
        text_only_strict: list[dict[str, Any]] | None = None
        text_only_semantic: list[dict[str, Any]] | None = None
        if text_only_completions is not None:
            text_only_strict = score_predictions(
                qa_by_id=qa_by_id,
                completions=text_only_completions,
                split=args.split,
                scorer=_scorer("strict"),
                limit=args.limit,
            )
            text_only_semantic = score_predictions(
                qa_by_id=qa_by_id,
                completions=text_only_completions,
                split=args.split,
                scorer=_scorer("semantic"),
                limit=args.limit,
            )
    except (ValueError, FileNotFoundError) as error:
        print(f"rescore_answers: {error}")
        return 2

    strict_metrics = _metrics(
        strict_rows, text_only_rows=text_only_strict, qa_by_id=qa_by_id, accuracy_modes=("strict", "lenient")
    )
    semantic_metrics = _metrics(
        semantic_rows, text_only_rows=text_only_semantic, qa_by_id=qa_by_id, accuracy_modes=("strict",)
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "semantic_per_row.jsonl").open("w", encoding="utf-8") as handle:
        for row in semantic_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    if text_only_semantic is not None:
        with (output_dir / "semantic_per_row_text_only.jsonl").open("w", encoding="utf-8") as handle:
            for row in text_only_semantic:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    original = None
    if args.original_metrics:
        original = json.loads(Path(args.original_metrics).read_text(encoding="utf-8"))
    payload = {
        "schema_version": "rescored_answers/1.0",
        "source": {
            "qa": args.qa,
            "predictions": args.predictions,
            "text_only_predictions": args.text_only_predictions,
            "split": args.split,
            "limit": args.limit,
            "sample_index": args.sample_index,
        },
        "policies": {
            "strict": "legacy canonical-surface correctness (unchanged)",
            "semantic": "question-aware matching over the extracted answer block",
        },
        "strict_metrics": strict_metrics,
        "semantic_metrics": semantic_metrics,
        "original_metrics": original,
        "summary": {
            "strict": _summary(strict_metrics),
            "semantic": _summary(semantic_metrics),
            "accuracy_delta": semantic_metrics["overall"]["accuracy"] - strict_metrics["overall"]["accuracy"],
            "yes_no_question_share": _yes_no_share(qa_by_id, args.split, args.limit),
        },
    }
    (output_dir / "rescored_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    summary = payload["summary"]
    print(
        json.dumps(
            {
                "rows": summary["strict"]["num_rows"],
                "strict": round(summary["strict"]["accuracy_strict"], 4),
                "semantic": round(summary["semantic"]["accuracy_strict"], 4),
                "delta": round(summary["accuracy_delta"], 4),
                "compliance": round(summary["strict"]["compliance_rate"], 4),
                "yes_no_question_share": round(summary["yes_no_question_share"], 4),
            }
        )
    )
    return 0


def _yes_no_share(qa_by_id: dict[str, Any], split: str, limit: int | None) -> float:
    """Share of questions whose Thai wording is yes/no-phrased and whose gold is a direction."""
    records = sorted(
        (record for record in qa_by_id.values() if record.split == split), key=lambda record: record.qa_id
    )
    if limit is not None:
        records = records[:limit]
    if not records:
        return 0.0
    direction_yes_no = [
        record
        for record in records
        if getattr(record.answer_symbolic.type, "value", record.answer_symbolic.type) == "direction"
        and YES_NO_QUESTION_RE.search(record.question_th or "") is not None
    ]
    return len(direction_yes_no) / len(records)


if __name__ == "__main__":
    raise SystemExit(main())
