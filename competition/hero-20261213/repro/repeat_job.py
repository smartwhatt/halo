"""Three-repeat, three-seed base-vs-trained measurement on the clean-validation selection.

Both sides are measured with the same data, the same prompt, greedy decoding and the project's
evaluators, so the paired delta is a like-for-like comparison. Each repeat is a full independent
generation-and-scoring pass; greedy decoding makes the completions expected to agree, and the
per-repeat completion hash records whether they did. Every pass is scored by both protocols the
ft-hf package reports: `scripts.evaluate` (native metrics) and `scripts.evaluate_combined` (the
result block's symbolic accuracy, with its paired discordant counts and McNemar statistic).

    python repeat_job.py --clean-doc <dir>/clean_combined_val.json --image-dir <dir> \
        --trained-dir <dir> --base-dir <dir> --out-dir <dir> --limit 800 --seeds 0,1,2

A `--deadline-minutes` guard stops after a complete pass when the budget is exhausted, so a job
that runs short records the passes it finished instead of dying mid-measurement; the result file
and its upload are refreshed after every completed repeat, so a partial run still leaves evidence.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import repro_common as common

#: Native and combined metric keys the per-side statistics cover.
_NATIVE_METRIC_KEYS = ("accuracy_strict", "accuracy_lenient", "compliance_rate", "thai_language_consistency_rate", "unparseable_answers")
_COMBINED_METRIC_KEYS = ("symbolic_accuracy", "lenient_accuracy", "compliance_rate", "reasoning_language_rate", "format_valid_rate", "truncation_rate")
_PAIRED_KEYS = (
    "paired_count",
    "candidate_accuracy",
    "baseline_accuracy",
    "delta",
    "delta_lenient",
    "candidate_only_correct",
    "baseline_only_correct",
    "both_correct",
    "neither_correct",
    "mcnemar_chi2",
)


def _side(name: str, repo_id: str, revision: str, model_dir: Path) -> dict[str, Any]:
    """One measured side of the comparison."""
    return {"name": name, "repo_id": repo_id, "revision": revision, "model_dir": model_dir}


def _statistics(values: list[float]) -> dict[str, Any]:
    """Mean, population standard deviation and spread of one repeat series."""
    if not values:
        return {"n": 0, "mean": None, "stdev": None, "spread": None, "values": []}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "n": len(values),
        "mean": mean,
        "stdev": variance**0.5,
        "spread": max(values) - min(values),
        "values": values,
    }


def _seed_list(seeds: str, seed: int, repeats: int) -> list[int]:
    """The per-repeat seeds: `--seeds 0,1,2`, or the single `--seed` repeated `--repeats` times."""
    if not seeds.strip():
        return [seed] * repeats
    parsed = [int(value) for value in seeds.split(",") if value.strip()]
    if not parsed:
        raise SystemExit(f"--seeds parsed to no integers: {seeds!r}")
    return parsed


def _seed_everything(seed: int) -> None:
    """Seed the generation process; greedy decoding makes the seed a label rather than a branch."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _mcnemar(trained_correct: set[str], base_correct: set[str], total: int) -> dict[str, Any]:
    """Paired counts and the continuity-corrected McNemar chi-square of two correct-id sets.

    The statistic is computed exactly as `thai_spatial.evaluation.combined._paired_block` does, so
    the native paired record and the combined evaluator's paired block use one formula.
    """
    trained_only = len(trained_correct - base_correct)
    base_only = len(base_correct - trained_correct)
    discordant = trained_only + base_only
    return {
        "trained_only_correct": trained_only,
        "base_only_correct": base_only,
        "both_correct": len(trained_correct & base_correct),
        "neither_correct": total - len(trained_correct | base_correct),
        "mcnemar_chi2": 0.0 if not discordant else (abs(trained_only - base_only) - 1) ** 2 / discordant,
    }


def _combined_pair(
    *,
    clean_doc: Path,
    trained_predictions: Path,
    base_predictions: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Score one repeat's predictions with the combined evaluator, candidate against baseline.

    The evaluator's `models` block carries each side's strict/lenient/compliance/Thai rates and
    its `comparison` block the paired discordant counts and McNemar statistic the report quotes.
    """
    command, metrics = common.run_evaluate_combined(
        manifest=clean_doc,
        combined_predictions=trained_predictions,
        baseline_predictions=base_predictions,
        output_dir=output_dir,
        model_id=common.MODEL_REPO,
        model_revision=common.MODEL_REVISION,
    )
    by_role = {entry.get("role"): entry for entry in metrics.get("models") or []}

    def _overall(role: str) -> dict[str, Any] | None:
        entry = by_role.get(role)
        if entry is None:
            return None
        overall = (entry.get("metrics") or {}).get("overall") or {}
        return {key: overall.get(key) for key in _COMBINED_METRIC_KEYS + ("missing_count",)}

    comparison = metrics.get("comparison") or {}
    overall = comparison.get("overall") or {}
    return {
        "command": command,
        "trained": _overall("candidate"),
        "base": _overall("baseline"),
        "paired": {
            "paired_count": comparison.get("paired_count"),
            "unpaired_count": comparison.get("unpaired_count"),
            **{key: overall.get(key) for key in _PAIRED_KEYS if key != "paired_count"},
        },
    }


def _evaluate_pass(
    *,
    pass_dir: Path,
    native_qa: Path,
    native_predictions: Path,
    config_path: Path,
    model_id: str,
    model_revision: str,
    seed: int,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Score one pass with the native evaluator; returns its command, metrics and per-row records."""
    evaluate_command, metrics = common.run_evaluate(
        native_qa=native_qa,
        native_predictions=native_predictions,
        config_path=config_path,
        output_dir=pass_dir / "evaluate",
        model_id=model_id,
        model_revision=model_revision,
        seed=seed,
    )
    per_row = [json.loads(line) for line in (pass_dir / "evaluate" / "per_row.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return evaluate_command, metrics, per_row


def _per_side_blocks(passes: list[dict[str, Any]], sides: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-side native and combined metric statistics across the completed repeats."""
    per_side: dict[str, Any] = {}
    for side in sides:
        side_passes = [entry for entry in passes if entry["side"] == side["name"]]
        native = {
            key: _statistics([entry["summary"][key] for entry in side_passes if entry["summary"].get(key) is not None])
            for key in _NATIVE_METRIC_KEYS
        }
        combined = {
            key: _statistics(
                [entry["combined"][key] for entry in side_passes if (entry.get("combined") or {}).get(key) is not None]
            )
            for key in _COMBINED_METRIC_KEYS
        }
        per_side[side["name"]] = {
            "repo_id": side["repo_id"],
            "revision": side["revision"],
            "passes": len(side_passes),
            "seeds": [entry.get("seed") for entry in side_passes],
            "strict": native["accuracy_strict"],
            "lenient": native["accuracy_lenient"],
            "compliance": native["compliance_rate"],
            "thai": native["thai_language_consistency_rate"],
            "native": native,
            "combined": combined,
            "deterministic_completions": len({entry["completions_sha256"] for entry in side_passes}) == 1 if side_passes else None,
            "by_domain": side_passes[0]["by_domain"] if side_passes else None,
        }
    return per_side


def _build_report(
    *,
    args: argparse.Namespace,
    run_id: str,
    sides: list[dict[str, Any]],
    prompt: dict[str, Any],
    document: dict[str, Any],
    rows: list[dict[str, Any]],
    passes: list[dict[str, Any]],
    completed_repeats: int,
    seeds: list[int],
    started: float,
) -> dict[str, Any]:
    """The machine-readable repeat report, rebuilt after every completed repeat."""
    report: dict[str, Any] = {
        "schema": "repro-repeats/1.1",
        "run_id": run_id,
        "code_commit": args.code_commit,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": round(time.perf_counter() - started, 1),
        "gpu_seconds": round(sum(entry["seconds"] for entry in passes), 1),
        "image": "public.ecr.aws/whitecircle/halo:hopper",
        "gpu": "H200 (HF Jobs flavor h200)",
        "dataset": {"repo_id": common.DATASET_REPO, "revision": common.DATASET_REVISION, "tag": "v1.1.0"},
        "clean_selection": {
            "per_source": document["manifest"]["per_source"],
            "seed": document["manifest"]["seed"],
            "split": document["split"],
            "rows_in_document": len(document["rows"]),
            "selection_sha256": document["manifest"]["selection_sha256"],
        },
        "sample": {
            "definition": "fixed prefix of the frozen clean-validation document, in document order (400 real rows, then 400 rendered rows at limit 800)",
            "n": len(rows),
            "question_ids": [row["question_id"] for row in rows],
            "source_counts": {source: sum(1 for row in rows if row["source"] == source) for source in ("real", "rendered")},
            "domain_counts": {domain: sum(1 for row in rows if row["domain"] == domain) for domain in sorted({row["domain"] for row in rows})},
        },
        "prompt": {key: value for key, value in prompt.items() if key != "system_prompt"},
        "prompt_text": prompt["system_prompt"],
        "generation": {
            "do_sample": False,
            "temperature": common.TEMPERATURE,
            "max_new_tokens": common.MAX_NEW_TOKENS,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "seeds": seeds,
        },
        "models": [{key: value for key, value in side.items() if key != "model_dir"} for side in sides],
        "requested_repeats": args.repeats if not args.seeds.strip() else len(seeds),
        "completed_repeats": completed_repeats,
        "passes": passes,
    }
    per_side = _per_side_blocks(passes, sides)
    report["per_side"] = per_side
    paired_per_repeat = [entry["paired_combined"] for entry in passes if entry["side"] == "trained"]
    report["paired_per_repeat"] = paired_per_repeat
    if paired_per_repeat:
        report["paired"] = paired_per_repeat[0]
    trained_passes = [entry for entry in passes if entry["side"] == "trained"]
    base_passes = [entry for entry in passes if entry["side"] == "base"]
    if trained_passes and base_passes:
        report["paired_native_per_repeat"] = [entry["paired_native"] for entry in trained_passes]
        trained_correct = set(trained_passes[0]["correct_qa_ids"])
        base_correct = set(base_passes[0]["correct_qa_ids"])
        count = len(rows)
        report["paired_native"] = {
            "rows": count,
            "trained_accuracy": len(trained_correct) / count,
            "base_accuracy": len(base_correct) / count,
            "delta": (len(trained_correct) - len(base_correct)) / count,
            "trained_only_correct": len(trained_correct - base_correct),
            "base_only_correct": len(base_correct - trained_correct),
            "both_correct": len(trained_correct & base_correct),
        }
    return report


def _publish(*, out_dir: Path, run_id: str, report: dict[str, Any], no_upload: bool) -> None:
    """Write the report, upload the directory with it, then record where it went."""
    result_path = out_dir / "repeat_result.json"
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if not no_upload:
        try:
            report["upload"] = common.upload_results(out_dir, run_id)
        except Exception as exc:  # noqa: BLE001 - an upload failure must not hide the measured result
            print(f"[repeat] upload failed: {type(exc).__name__}: {exc}", flush=True)
            report["upload"] = {"error": f"{type(exc).__name__}: {exc}"}
        result_path.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Measure both sides for the requested repeats; write and upload the machine-readable result."""
    parser = argparse.ArgumentParser(prog="repeat_job", description=__doc__.splitlines()[0])
    parser.add_argument("--clean-doc", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--trained-dir", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=common.DEFAULT_CONFIG)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--stride", type=int, default=1, help="sample every Nth frozen row; 20 with --limit 40 mixes both sources")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=common.SEED)
    parser.add_argument("--seeds", default="", help="comma-separated per-repeat seeds, e.g. 0,1,2; overrides --repeats")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--deadline-minutes", type=float, default=16.0)
    parser.add_argument("--code-commit", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or "repeat-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    deadline = started + args.deadline_minutes * 60

    seeds = _seed_list(args.seeds, args.seed, args.repeats)
    prompt = common.prompt_identity(args.config)
    document = common.load_clean_document(args.clean_doc)
    rows = common.select_rows(document, args.limit, stride=args.stride)
    images = common.resolve_images(args.image_dir, {row["image_id"] for row in rows})
    native_ids = common.build_native_qa(rows, images, args.out_dir / "native_qa.jsonl")
    expected_ids = {row["question_id"]: document["native_qa_ids"][row["question_id"]] for row in rows}
    if native_ids != expected_ids:
        raise SystemExit("the rebuilt native qa ids disagree with the frozen document's native_qa_ids")
    print(
        f"[repeat] {len(rows)} rows, {len(images)} images, {len(seeds)} seeds {seeds}, "
        f"selection {document['manifest']['selection_sha256']}, batch {args.batch_size}",
        flush=True,
    )

    sides = [
        _side("trained", common.MODEL_REPO, common.MODEL_REVISION, args.trained_dir),
        _side("base", common.BASE_MODEL_REPO, common.BASE_MODEL_REVISION, args.base_dir),
    ]
    loaded = {side["name"]: common.load_model(side["model_dir"]) for side in sides}

    passes: list[dict[str, Any]] = []
    completed_repeats = 0
    for repeat, seed in enumerate(seeds):
        _seed_everything(seed)
        entries: dict[str, dict[str, Any]] = {}
        aborted = False
        for side in sides:
            if time.perf_counter() > deadline:
                print(f"[repeat] deadline reached before {side['name']} repeat {repeat} (seed {seed}); stopping", flush=True)
                aborted = True
                break
            processor, model = loaded[side["name"]]
            conversations = common.build_conversations(processor, rows, images, prompt["system_prompt"])
            pass_started = time.perf_counter()
            completions, timings = common.generate_completions(
                processor,
                model,
                conversations,
                batch_size=args.batch_size,
                max_new_tokens=common.MAX_NEW_TOKENS,
            )
            pass_dir = args.out_dir / f"{side['name']}-repeat{repeat}"
            pass_dir.mkdir(parents=True, exist_ok=True)
            native_predictions = pass_dir / "predictions_native.jsonl"
            combined_predictions = pass_dir / "predictions_combined.jsonl"
            common.write_predictions(
                rows,
                completions,
                native_ids,
                native_path=native_predictions,
                combined_path=combined_predictions,
            )
            evaluate_command, metrics, per_row = _evaluate_pass(
                pass_dir=pass_dir,
                native_qa=args.out_dir / "native_qa.jsonl",
                native_predictions=native_predictions,
                config_path=args.config,
                model_id=side["repo_id"],
                model_revision=side["revision"],
                seed=seed,
            )
            entries[side["name"]] = {
                "side": side["name"],
                "repeat": repeat,
                "seed": seed,
                "seconds": round(time.perf_counter() - pass_started, 1),
                "completions_sha256": common.sha256_file(native_predictions),
                "summary": common.aggregate_summary(metrics),
                "by_domain": {domain: common.aggregate_summary({"overall": block}) for domain, block in metrics.get("by_domain", {}).items()},
                "command": evaluate_command,
                "generation_tokens_per_second": round(sum(item["generated_tokens"] for item in timings) / max(sum(item["seconds"] for item in timings), 1e-9), 1),
                "correct_qa_ids": sorted(row["qa_id"] for row in per_row if row["correct"]),
            }
            print(
                "[repeat] seed={seed} side={side} repeat={repeat} rows={n} strict={strict} lenient={lenient} compliance={compliance}".format(
                    seed=seed,
                    side=side["name"],
                    repeat=repeat,
                    n=entries[side["name"]]["summary"]["num_rows"],
                    strict=entries[side["name"]]["summary"]["accuracy_strict"],
                    lenient=entries[side["name"]]["summary"]["accuracy_lenient"],
                    compliance=entries[side["name"]]["summary"]["compliance_rate"],
                ),
                flush=True,
            )
        if aborted:
            break

        combined = _combined_pair(
            clean_doc=args.clean_doc,
            trained_predictions=args.out_dir / f"trained-repeat{repeat}" / "predictions_combined.jsonl",
            base_predictions=args.out_dir / f"base-repeat{repeat}" / "predictions_combined.jsonl",
            output_dir=args.out_dir / f"combined-repeat{repeat}",
        )
        native_paired = _mcnemar(set(entries["trained"]["correct_qa_ids"]), set(entries["base"]["correct_qa_ids"]), len(rows))
        for name, entry in entries.items():
            entry["combined"] = combined[name]
            entry["paired_combined"] = combined["paired"]
            entry["paired_native"] = native_paired
            entry["combined_command"] = combined["command"]
        passes.extend([entries[side["name"]] for side in sides])
        completed_repeats += 1

        report = _build_report(
            args=args,
            run_id=run_id,
            sides=sides,
            prompt=prompt,
            document=document,
            rows=rows,
            passes=passes,
            completed_repeats=completed_repeats,
            seeds=seeds[: len(passes) // len(sides)],
            started=started,
        )
        _publish(out_dir=args.out_dir, run_id=run_id, report=report, no_upload=args.no_upload)
        print(
            f"[repeat] repeat {repeat} (seed {seed}) complete: "
            f"{completed_repeats}/{len(seeds)}; combined paired delta={combined['paired'].get('delta')}",
            flush=True,
        )

    report = _build_report(
        args=args,
        run_id=run_id,
        sides=sides,
        prompt=prompt,
        document=document,
        rows=rows,
        passes=passes,
        completed_repeats=completed_repeats,
        seeds=seeds[:completed_repeats],
        started=started,
    )
    _publish(out_dir=args.out_dir, run_id=run_id, report=report, no_upload=args.no_upload)
    print(
        "REPEAT_RESULT "
        + json.dumps(
            {
                key: report[key]
                for key in ("run_id", "completed_repeats", "per_side", "paired_per_repeat", "paired_native", "gpu_seconds", "duration_seconds")
                if key in report
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
