"""Score a base VLM or a trained artifact on the Thai spatial eval set with one command.

Online mode talks to any OpenAI-compatible vision server:

    .venv/bin/python -m scripts.evaluate --model <hub-id> --base-url http://localhost:8000/v1 \
        --qa data/qa/eval.jsonl --images data/images/images.jsonl --split test --seed 0 \
        --output-dir /scratch/runs/base

Offline mode scores a predictions JSONL with no server and no GPU:

    .venv/bin/python -m scripts.evaluate --model <hub-id> --qa data/qa/eval.jsonl \
        --images data/images/images.jsonl --split test --seed 0 \
        --predictions preds.jsonl --output-dir /scratch/runs/base

The trained-vs-base comparison is the same command run twice, once with the base
model id and once with the post-trained artifact, over the same `--qa`,
`--images`, `--split` and `--seed`; the two `metrics.json` files are the result.
Run it for seeds 0, 1 and 2 and report the mean and spread. The train split of
`--qa` supplies the majority-answer prior; the eval data stays a plain public
input, so the judges may point `--qa`/`--images` at fresh items with the same
schema. Add `--text-only-baseline` (online) or `--text-only-predictions` (offline)
to measure how much accuracy the image adds. The command exits 0 once scoring
succeeds, even when accuracy is low.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.evaluation.config import EvalConfig, load_eval_config, with_overrides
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
from thai_spatial.evaluation.run_record import read_training_metrics, write_run_record
from thai_spatial.evaluation.runner import ModelRequestError, OpenAICompatibleVisionModel, evaluate_model
from thai_spatial.paths import CONFIG_DIR, PROJECT_ROOT, data_root

DEFAULT_CONFIG_PATH = CONFIG_DIR / "eval" / "eval.yaml"
_CHUNK_BYTES = 1 << 20


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser; every path is an input and no path is baked into the code."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.evaluate",
        description="Score one model against the Thai spatial eval set (online server or offline predictions).",
    )
    parser.add_argument("--model", required=True, help="model id or local path recorded in the run record")
    parser.add_argument(
        "--base-url", default=None, help="OpenAI-compatible server root, e.g. http://localhost:8000/v1"
    )
    parser.add_argument("--qa", required=True, type=Path, help="QA JSONL file holding the evaluation split")
    parser.add_argument("--images", type=Path, default=None, help="image-record JSONL file used by --qa")
    parser.add_argument("--split", default="test", help="QA split to score (default: test)")
    parser.add_argument("--seed", type=int, default=0, help="run seed: chat-completions seed and bootstrap seed")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="directory for predictions, metrics and run record"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="evaluation YAML (default: configs/eval/eval.yaml)"
    )
    parser.add_argument(
        "--extraction",
        choices=("strict", "lenient", "both"),
        default=None,
        help="accuracy columns to score: strict delimited policy, lenient recovery, or both (default from config)",
    )
    parser.add_argument(
        "--predictions", type=Path, default=None, help="offline predictions JSONL; disables the server"
    )
    parser.add_argument(
        "--text-only-predictions",
        type=Path,
        default=None,
        help="offline image-less predictions for the shortcut baseline",
    )
    parser.add_argument(
        "--text-only", action=argparse.BooleanOptionalAction, default=None, help="online: ask without images"
    )
    parser.add_argument(
        "--text-only-baseline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="online: run a second image-less pass and report the shortcut delta",
    )
    parser.add_argument("--limit", type=int, default=None, help="score only the first N rows of the split")
    parser.add_argument("--resume", action="store_true", help="skip qa_ids already present in predictions.jsonl")
    parser.add_argument(
        "--sample-index", type=int, default=0, help="offline: which sample of a predictions file to score"
    )
    parser.add_argument(
        "--data-root", type=Path, default=None, help="root of stored images (default: THAI_SPATIAL_DATA_ROOT)"
    )
    parser.add_argument("--dataset-version", default=None, help="dataset version recorded in the run record")
    parser.add_argument(
        "--dataset-manifest", type=Path, default=None, help="dataset manifest JSON recorded in the run record"
    )
    parser.add_argument(
        "--training-state", type=Path, default=None, help="Halo trainer_state.json to record training metrics"
    )
    parser.add_argument("--model-revision", default=None, help="model revision recorded in the run record")
    parser.add_argument("--served-model-name", default=None, help="name the server expects in the request body")
    parser.add_argument("--prompt-version", default=None, help="prompt version recorded in the run record")
    parser.add_argument("--code-version", default=None, help="code version recorded in the run record")
    parser.add_argument("--concurrency", type=int, default=None, help="online: concurrent requests")
    parser.add_argument("--temperature", type=float, default=None, help="decoding temperature override")
    parser.add_argument("--max-tokens", type=int, default=None, help="decoding max_tokens override")
    parser.add_argument("--timeout", type=float, default=None, help="request timeout override in seconds")
    return parser


def utc_now() -> str:
    """Return the current UTC time as the ISO-8601 `...Z` string the run record keeps."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fingerprint_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK_BYTES):
                digest.update(chunk)
    return digest.hexdigest()[:16]


def _code_version() -> str:
    """Hash the evaluation sources and the eval config so a metrics file names the code that scored it."""
    paths = sorted((PROJECT_ROOT / "thai_spatial" / "evaluation").glob("*.py"))
    paths += sorted((CONFIG_DIR / "eval").glob("*.yaml"))
    paths.append(Path(__file__))
    return f"eval-code/{_fingerprint_files(paths)}"


def _manifest_dataset_version(path: Path) -> str:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset manifest {path} is not valid JSON: {exc}") from exc
    version = manifest.get("dataset_version") if isinstance(manifest, Mapping) else None
    if not isinstance(version, str) or not version:
        raise ValueError(f"dataset manifest {path} has no string dataset_version")
    return version


def _dataset_version(args: argparse.Namespace, eval_data_version: str) -> str:
    if args.dataset_version:
        return str(args.dataset_version)
    if args.dataset_manifest is not None:
        return _manifest_dataset_version(args.dataset_manifest)
    return f"unversioned/{eval_data_version}"


def _overridden_config(args: argparse.Namespace) -> EvalConfig:
    config = load_eval_config(args.config)
    overrides: dict[str, Any] = {}
    if args.extraction is not None:
        overrides["extraction_mode"] = args.extraction
    if args.concurrency is not None:
        if args.concurrency < 1:
            raise ValueError(f"--concurrency must be positive, got {args.concurrency}")
        overrides["concurrency"] = args.concurrency
    if args.temperature is not None:
        if not 0.0 <= args.temperature <= 2.0:
            raise ValueError(f"--temperature must be in [0, 2], got {args.temperature}")
        overrides["temperature"] = args.temperature
    if args.max_tokens is not None:
        if args.max_tokens < 1:
            raise ValueError(f"--max-tokens must be positive, got {args.max_tokens}")
        overrides["max_tokens"] = args.max_tokens
    if args.timeout is not None:
        if args.timeout <= 0.0:
            raise ValueError(f"--timeout must be positive, got {args.timeout}")
        overrides["timeout_seconds"] = args.timeout
    return with_overrides(config, **overrides) if overrides else config


def _effective_config(args: argparse.Namespace, *, offline: bool) -> EvalConfig:
    config = _overridden_config(args)
    if offline:
        if args.text_only:
            raise ValueError(
                "offline scoring takes the predictions file as given; pass image-less predictions directly"
            )
        if args.text_only_baseline:
            raise ValueError("offline shortcut baseline needs --text-only-predictions, not --text-only-baseline")
        text_only = False
        text_only_baseline = args.text_only_predictions is not None
    else:
        text_only = config.text_only if args.text_only is None else args.text_only
        text_only_baseline = config.text_only_baseline if args.text_only_baseline is None else args.text_only_baseline
    return with_overrides(config, text_only=text_only, text_only_baseline=text_only_baseline)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_count(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _format_accuracy(strict: float | None, lenient: float | None) -> str:
    return f"accuracy_strict={_format_rate(strict)} accuracy_lenient={_format_rate(lenient)}"


def _format_metrics_table(metrics: Mapping[str, Any], group_by: Sequence[str]) -> str:
    overall = metrics["overall"]
    joint = (
        f"joint_strict={_format_rate(overall['joint_accuracy_and_compliance'])} "
        f"joint_lenient={_format_rate(overall['joint_accuracy_lenient_and_compliance'])}"
    )
    lines = [
        f"overall: {_format_accuracy(overall['accuracy_strict'], overall['accuracy_lenient'])} "
        f"rows={overall['num_rows']} images={overall['num_images']}",
        f"  compliance_rate={_format_rate(overall['compliance_rate'])} "
        f"thai_consistency={_format_rate(overall['thai_language_consistency_rate'])} {joint}",
    ]
    strict_ci = overall.get("accuracy_ci95")
    if strict_ci is not None:
        lines.append(f"  95%CI_strict=[{strict_ci[0]:.4f}, {strict_ci[1]:.4f}]")
    if overall.get("accuracy_ci95_lenient") is not None:
        low, high = overall["accuracy_ci95_lenient"]
        lines.append(f"  95%CI_lenient=[{low:.4f}, {high:.4f}]")
    lines.append(
        f"  unparseable={_format_count(overall['unparseable_answers'])} "
        f"unparseable_lenient={_format_count(overall['unparseable_answers_lenient'])}"
    )
    for name in group_by:
        groups = metrics.get(f"by_{name}") or {}
        if not groups:
            continue
        lines.append(f"{name}:")
        for key in sorted(groups):
            group = groups[key]
            lines.append(
                f"  {key:<32} {_format_accuracy(group['accuracy_strict'], group['accuracy_lenient'])} "
                f"n={group['num_rows']:>5} compliance={group['compliance_rate']:.4f}"
            )
    baselines = metrics.get("baselines") or {}
    prior = baselines.get("answer_prior") or {}
    prior_accuracy = "n/a" if prior.get("accuracy") is None else f"{prior['accuracy']:.4f}"
    lines.append(
        f"baselines: answer_prior={prior.get('answer')!r} accuracy={prior_accuracy} "
        f"train_rows={prior.get('train_rows', 0)}"
    )
    if baselines.get("text_only_accuracy") is None and baselines.get("text_only_accuracy_lenient") is None:
        lines.append("  text_only=not_run shortcut_delta=n/a")
    else:
        lines.append(
            f"  text_only rows={baselines['text_only_num_rows']} "
            f"accuracy_strict={_format_rate(baselines.get('text_only_accuracy'))} "
            f"delta_strict={_format_rate(baselines.get('text_only_shortcut_delta'))} "
            f"accuracy_lenient={_format_rate(baselines.get('text_only_accuracy_lenient'))} "
            f"delta_lenient={_format_rate(baselines.get('text_only_shortcut_delta_lenient'))}"
        )
    return "\n".join(lines)


def _write_run_record(
    args: argparse.Namespace,
    *,
    config: EvalConfig,
    metrics: Mapping[str, Any],
    started_at: str,
    eval_data_version: str,
    mode: str,
) -> None:
    training_metrics = read_training_metrics(args.training_state) if args.training_state is not None else None
    notes = [
        f"mode: {mode}",
        f"text_only: {config.text_only}",
        f"text_only_baseline: {config.text_only_baseline}",
        f"extraction_mode: {config.extraction_mode}",
        "base-vs-trained: rerun this command with the other --model over the same --qa/--images/--split/--seed",
    ]
    if args.limit is not None:
        notes.append(f"limit: {args.limit}")
    if args.resume:
        notes.append("resume: true")
    if mode == "offline":
        notes.append(f"sample_index: {args.sample_index}")
    write_run_record(
        Path(args.output_dir) / "run_record.json",
        dataset_version=_dataset_version(args, eval_data_version),
        dataset_manifest_path=args.dataset_manifest,
        eval_data_version=eval_data_version,
        split=args.split,
        seed=args.seed,
        model_id=args.model,
        model_revision=args.model_revision,
        served_model_name=args.served_model_name or args.model,
        base_url=args.base_url,
        prompt_version=args.prompt_version or config.prompt_version,
        config_hash=config.sha256,
        code_version=args.code_version or _code_version(),
        started_at=started_at,
        finished_at=utc_now(),
        metrics=metrics,
        notes=notes,
        training_metrics=training_metrics,
    )


def _run_offline(args: argparse.Namespace, config: EvalConfig, output_dir: Path) -> dict[str, Any]:
    qa_by_id = load_qa_records(args.qa)
    images = load_images(args.images) if args.images is not None else {}
    if images:
        check_images(qa_by_id, images, args.split)
    scorer = CompletionScorer.from_config(config)
    completions = load_completions(args.predictions, sample_index=args.sample_index)
    rows = score_predictions(
        qa_by_id=qa_by_id, completions=completions, split=args.split, scorer=scorer, limit=args.limit
    )
    text_only_rows = None
    if args.text_only_predictions is not None:
        text_only_completions = load_completions(args.text_only_predictions, sample_index=args.sample_index)
        text_only_rows = score_predictions(
            qa_by_id=qa_by_id, completions=text_only_completions, split=args.split, scorer=scorer, limit=args.limit
        )
        _write_jsonl(output_dir / "per_row_text_only.jsonl", text_only_rows)
        _write_jsonl(
            output_dir / "predictions_text_only.jsonl",
            [
                {
                    "qa_id": row["qa_id"],
                    "image_id": qa_by_id[row["qa_id"]].image_id,
                    "completion": text_only_completions[row["qa_id"]],
                    "sample_index": args.sample_index,
                    "split": args.split,
                    "text_only": True,
                }
                for row in text_only_rows
            ],
        )
    _write_jsonl(output_dir / "per_row.jsonl", rows)
    _write_jsonl(
        output_dir / "predictions.jsonl",
        [
            {
                "qa_id": row["qa_id"],
                "image_id": qa_by_id[row["qa_id"]].image_id,
                "completion": completions[row["qa_id"]],
                "sample_index": args.sample_index,
                "split": args.split,
                "text_only": False,
            }
            for row in rows
        ],
    )
    return aggregate_results(
        rows,
        seed=args.seed,
        bootstrap_samples=config.bootstrap_samples,
        ci_alpha=config.ci_alpha,
        text_only_rows=text_only_rows,
        train_rows=train_gold_rows(qa_by_id),
        accuracy_modes=config.accuracy_modes,
    )


def _run_online(args: argparse.Namespace, config: EvalConfig, output_dir: Path) -> dict[str, Any]:
    qa_by_id = load_qa_records(args.qa)
    images = load_images(args.images) if args.images is not None else {}
    model = OpenAICompatibleVisionModel.from_config(
        config, base_url=args.base_url, model=args.served_model_name or args.model
    )
    root = args.data_root if args.data_root is not None else data_root()
    return evaluate_model(
        model,
        qa_records=list(qa_by_id.values()),
        images=images,
        data_root=root,
        split=args.split,
        output_dir=output_dir,
        config=config,
        scorer=CompletionScorer.from_config(config),
        seed=args.seed,
        limit=args.limit,
        resume=args.resume,
        text_only=config.text_only,
        text_only_baseline=config.text_only_baseline,
    )


def run(args: argparse.Namespace) -> int:
    """Execute one evaluation, write the artifacts and print the summary table."""
    offline = args.predictions is not None
    if offline and args.base_url is not None:
        raise ValueError("--predictions and --base-url are mutually exclusive: choose offline or online mode")
    if not offline and args.base_url is None:
        raise ValueError("online mode needs --base-url (or pass --predictions for offline scoring)")
    if args.text_only_predictions is not None and not offline:
        raise ValueError("--text-only-predictions is an offline input; it needs --predictions")
    if offline and args.resume:
        raise ValueError("--resume applies to online runs; offline scoring always recomputes")
    if args.limit is not None and args.limit < 1:
        raise ValueError(f"--limit must be positive, got {args.limit}")

    config = _effective_config(args, offline=offline)
    if not offline and args.images is None and not config.text_only:
        raise ValueError("online image-mode evaluation needs --images (pass --text-only to score without images)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    metrics = _run_offline(args, config, output_dir) if offline else _run_online(args, config, output_dir)
    _write_json(output_dir / "metrics.json", metrics)
    fingerprint_inputs = [args.qa] if args.images is None else [args.qa, args.images]
    eval_data_version = _fingerprint_files(fingerprint_inputs)
    _write_run_record(
        args,
        config=config,
        metrics=metrics,
        started_at=started_at,
        eval_data_version=eval_data_version,
        mode="offline" if offline else "online",
    )
    print(_format_metrics_table(metrics, config.group_by))
    print(f"wrote {output_dir / 'metrics.json'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the evaluation and map a data/config error to exit code 2."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError, ModelRequestError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
