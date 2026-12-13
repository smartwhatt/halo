"""Three-repeat, three-seed base-versus-regression-adapter measurement on the fixed 200-row contract.

The ft-mistral submission's claim is a diagnosis: the round-1 offline-GRPO adapter drifts off the
project's instructed answer surface. This driver measures that claim under the competition's
three-pass rule. Both sides are generated independently three times at seeds 0, 1 and 2 over the
fixed 200-row mixed clean-validation manifest (100 real + 100 rendered) frozen by the diagnosis
run, with the same prompt, greedy decoding, image clamp and evaluator. Every pass is scored with
the strict symbolic comparator, the project's semantic answer policy, and a paired
base-versus-adapter classification.

Greedy decoding makes the three passes expected to agree; the per-pass completion hash records
whether they did, so a repeat is a real independent generation-and-scoring pass and never a copied
number.

    python -m hfjobs.ministral_repeat_eval --workdir /workspace/run/repeat \
        --manifest /workspace/competition/hero-20261213/submissions/ft-mistral/eval_manifest.json \
        --model-repo SmartWhatt/thai-spatial-ministral-drift --model-revision <sha> --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from hfjobs.ministral_common import (
    BASE_MODEL,
    DATASET_REPO,
    DATASET_REVISION,
    WORK_REPO,
    download_package,
    dump_qa_corpus,
    load_policy,
    log,
    prepare_data,
    release_policy,
    upload_evidence,
    upload_folder_to_dataset,
    write_json,
    read_json,
)
from hfjobs.ministral_diagnose import EVAL_MANIFEST_SHARDS, compact_paired, paired_classification
from hfjobs.ministral_hero import _compact, _run_evaluator, generate_predictions
from hfjobs.ministral_recover import semantic_rescore

#: The base checkpoint's immutable revision, the one both the adapter and the base were evaluated on.
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"

#: Manifest size and selection hash of the frozen contract the three repeats use.
EXPECTED_ROWS = 200
EXPECTED_PER_SOURCE = 100
EXPECTED_SELECTION_SHA256 = "556f38ae7b52af957046a2531baf98ea908ee762c73bbe275c8ef8d6cc412b33"

#: The adapter under test: the round-1 LoRA that produced the output-contract drift.
DEFAULT_MODEL_REPO = "SmartWhatt/thai-spatial-ministral-drift"

#: Appended to every evidence record so a reader knows which code produced it.
STATE_NAME = "repeat_evidence.json"


def _seed_everything(seed: int) -> None:
    """Seed the generation process; greedy decoding makes the seed a pass label rather than a branch."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    """Hex digest of one predictions file, so a pass's determinism can be checked."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download_model(repo_id: str, revision: str | None, target: Path) -> Path:
    """Download one adapter repository into the work directory."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target))
    return target


def _score(
    *,
    manifest_path: Path,
    corpus_path: Path,
    predictions: Path,
    output_dir: Path,
    label: str,
) -> dict[str, Any]:
    """Score one generation pass with the project's combined evaluator and return its compact block."""
    _run_evaluator(
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        predictions=predictions,
        output_dir=output_dir,
        model=label,
    )
    return _compact(read_json(output_dir / "metrics.json"))


def _statistics(values: list[float]) -> dict[str, Any]:
    """Mean, population standard deviation, spread and raw values of one repeat series."""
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


def _series(passes: list[dict[str, Any]], side: str, source: str, key: str) -> list[float]:
    """One metric's per-pass series, by side and source (``overall``, ``real`` or ``rendered``)."""
    values: list[float] = []
    for entry in passes:
        metrics = entry[side]["metrics"]
        block = metrics["overall"] if source == "overall" else metrics["by_source"].get(source, {})
        value = block.get(key)
        if value is not None:
            values.append(float(value))
    return values


def _check_manifest(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate the frozen 200-row contract and return its rows."""
    manifest = document.get("manifest") or {}
    rows = list(document.get("rows") or [])
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"the fixed manifest holds {len(rows)} rows, expected {EXPECTED_ROWS}")
    realized: dict[str, int] = {}
    for row in rows:
        realized[str(row["source"])] = realized.get(str(row["source"]), 0) + 1
    if realized != {"real": EXPECTED_PER_SOURCE, "rendered": EXPECTED_PER_SOURCE}:
        raise ValueError(f"the fixed manifest realized {realized}, expected 100 real + 100 rendered")
    if manifest.get("selection_sha256") != EXPECTED_SELECTION_SHA256:
        raise ValueError(
            f"manifest selection sha {manifest.get('selection_sha256')!r} is not the frozen "
            f"{EXPECTED_SELECTION_SHA256!r}"
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Measure both sides for every requested seed, then upload the machine-readable report."""
    parser = argparse.ArgumentParser(prog="ministral_repeat_eval")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="the frozen 200-row eval manifest")
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None, help="local adapter directory instead of the Hub repo")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated per-pass seeds")
    parser.add_argument("--limit", type=int, default=0, help="smoke only: score the first N sampled rows")
    parser.add_argument("--stride", type=int, default=1, help="smoke only: sample every Nth row")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)

    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise SystemExit(f"--seeds parsed to no integers: {args.seeds!r}")
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "repeat-eval",
        "model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter": {"repo": args.model_repo, "revision": args.model_revision},
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "generation": {
            "do_sample": False,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": 1024,
            "seeds": seeds,
            "note": "one full independent generation-and-scoring pass per seed, greedy decoding",
        },
        "manifest": {"path": str(args.manifest), "rows": EXPECTED_ROWS},
        "started_at": datetime.now(UTC).isoformat(),
    }

    def mark(stage: str, **payload: Any) -> None:
        evidence.setdefault("stages", {})[stage] = {"seconds": round(time.time() - started, 1), **payload}
        log(f"stage {stage} took {evidence['stages'][stage]['seconds']}s")

    try:
        document = read_json(args.manifest)
        rows = _check_manifest(document)
        evidence["manifest"].update(
            {
                "selection_sha256": document["manifest"]["selection_sha256"],
                "realized": {"real": EXPECTED_PER_SOURCE, "rendered": EXPECTED_PER_SOURCE},
                "sealed": document["manifest"].get("sealed"),
                "split": document["manifest"].get("split"),
            }
        )
        if args.limit:
            rows = [row for index, row in enumerate(rows) if index % max(args.stride, 1) == 0][: args.limit]
            evidence["smoke_sample"] = {
                "rows": len(rows),
                "real": sum(1 for row in rows if row["source"] == "real"),
                "rendered": sum(1 for row in rows if row["source"] == "rendered"),
                "stride": args.stride,
            }
            log(f"SMOKE SAMPLE: {len(rows)} rows at stride {args.stride}")

        package = download_package(workdir / "package", image_shards=EVAL_MANIFEST_SHARDS)
        prepared = prepare_data(package, workdir / "data")
        evidence["data"] = {"images": len(prepared.images), "qa": len(prepared.qa)}
        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, prepared.unified_rows)
        manifest_path = workdir / "eval" / "manifest.json"
        # A limited smoke pass scores a sample, so its evaluator and pairing see only the sampled
        # rows; the full measurement uses the frozen document unchanged.
        score_document = (
            {**document, "manifest": {**document.get("manifest", {}), "total": len(rows)}, "rows": rows}
            if args.limit
            else document
        )
        write_json(manifest_path, score_document)
        mark("prepare", images=len(prepared.images), qa=len(prepared.qa), corpus=str(corpus_path))

        if args.adapter_dir is not None:
            adapter_dir = args.adapter_dir.expanduser().resolve()
            evidence["adapter"]["local_path"] = str(adapter_dir)
        else:
            adapter_dir = _download_model(args.model_repo, args.model_revision, workdir / "adapter")
        evidence["adapter"]["path"] = str(adapter_dir)
        evidence["adapter"]["files"] = sorted(path.name for path in adapter_dir.iterdir() if path.is_file())
        mark("download_adapter")

        # ---- base: every seed, one model load ------------------------------------------------
        base_model, base_processor, _ = load_policy(revision=BASE_REVISION)
        base_passes: list[dict[str, Any]] = []
        for index, seed in enumerate(seeds):
            _seed_everything(seed)
            pass_dir = workdir / "eval" / f"base-repeat{index}"
            pass_dir.mkdir(parents=True, exist_ok=True)
            predictions = pass_dir / "predictions_combined.jsonl"
            generation_started = time.perf_counter()
            generate_predictions(base_model, base_processor, prepared, rows, predictions)
            generation_seconds = round(time.perf_counter() - generation_started, 1)
            metrics = _score(
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                predictions=predictions,
                output_dir=pass_dir / "metrics",
                label=f"{BASE_MODEL} (untouched base, seed {seed})",
            )
            base_passes.append(
                {
                    "repeat": index,
                    "seed": seed,
                    "generation_seconds": generation_seconds,
                    "predictions": str(predictions),
                    "completions_sha256": _sha256(predictions),
                    "metrics": metrics,
                }
            )
            log(f"base seed {seed}: strict {metrics['overall'].get('symbolic_accuracy')} ({generation_seconds}s)")
        release_policy(base_model)
        base_model = None
        mark("base_passes", passes=len(base_passes))

        # ---- adapter: every seed, one model load ---------------------------------------------
        trained_model, trained_processor, adapter_parameters = load_policy(
            adapter_dir=adapter_dir, revision=BASE_REVISION
        )
        evidence["adapter"]["parameters"] = adapter_parameters
        trained_passes: list[dict[str, Any]] = []
        for index, seed in enumerate(seeds):
            _seed_everything(seed)
            pass_dir = workdir / "eval" / f"drift-repeat{index}"
            pass_dir.mkdir(parents=True, exist_ok=True)
            predictions = pass_dir / "predictions_combined.jsonl"
            generation_started = time.perf_counter()
            generate_predictions(trained_model, trained_processor, prepared, rows, predictions)
            generation_seconds = round(time.perf_counter() - generation_started, 1)
            metrics = _score(
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                predictions=predictions,
                output_dir=pass_dir / "metrics",
                label=f"{BASE_MODEL} + drift adapter (seed {seed})",
            )
            trained_passes.append(
                {
                    "repeat": index,
                    "seed": seed,
                    "generation_seconds": generation_seconds,
                    "predictions": str(predictions),
                    "completions_sha256": _sha256(predictions),
                    "metrics": metrics,
                }
            )
            log(f"adapter seed {seed}: strict {metrics['overall'].get('symbolic_accuracy')} ({generation_seconds}s)")
        release_policy(trained_model)
        trained_model = None
        mark("adapter_passes", passes=len(trained_passes))

        # ---- paired and semantic reads on the identical per-pass predictions ------------------
        passes: list[dict[str, Any]] = []
        for base_entry, trained_entry in zip(base_passes, trained_passes, strict=True):
            paired = compact_paired(
                paired_classification(
                    manifest_path=manifest_path,
                    base_predictions=Path(base_entry["predictions"]),
                    trained_predictions=Path(trained_entry["predictions"]),
                )
            )
            semantic = semantic_rescore(
                rows, Path(base_entry["predictions"]), Path(trained_entry["predictions"])
            )
            passes.append(
                {
                    "repeat": base_entry["repeat"],
                    "seed": base_entry["seed"],
                    "base": base_entry,
                    "trained": trained_entry,
                    "paired": paired,
                    "semantic": semantic,
                }
            )
            log(
                f"seed {base_entry['seed']}: paired base_only={paired['counts'].get('base_only', 0)} "
                f"trained_only={paired['counts'].get('trained_only', 0)}"
            )
        mark("paired_semantic")

        per_side = {
            side: {
                source: {
                    key: _statistics(_series(passes, side, source, key))
                    for key in ("symbolic_accuracy", "lenient_accuracy", "compliance_rate")
                }
                for source in ("overall", "real", "rendered")
            }
            for side in ("base", "trained")
        }
        semantic_series = {
            side: {
                source: _statistics([float(entry["semantic"]["accuracy"][side][source]) for entry in passes])
                for source in ("overall", "real", "rendered")
            }
            for side in ("base", "trained")
        }
        paired_series = {
            key: _statistics([float(entry["paired"]["counts"].get(key, 0)) for entry in passes])
            for key in ("base_only", "trained_only", "both_correct", "neither")
        }
        deterministic = {
            side: len({entry[side]["completions_sha256"] for entry in passes}) == 1 for side in ("base", "trained")
        }
        evidence.update(
            {
                "rows": len(rows),
                "passes": passes,
                "paired_per_pass": [entry["paired"] for entry in passes],
                "semantic_per_pass": [entry["semantic"] for entry in passes],
                "per_side": per_side,
                "semantic": semantic_series,
                "paired": paired_series,
                "deterministic_completions": deterministic,
                "gpu_seconds": round(
                    sum(entry["base"]["generation_seconds"] + entry["trained"]["generation_seconds"] for entry in passes),
                    1,
                ),
                "repeats": len(passes),
                "seeds": seeds,
                "negative_pair": {
                    "strict": {
                        "baseline": per_side["base"]["overall"]["symbolic_accuracy"]["mean"],
                        "value": per_side["trained"]["overall"]["symbolic_accuracy"]["mean"],
                    },
                    "semantic": {
                        "baseline": semantic_series["base"]["overall"]["mean"],
                        "value": semantic_series["trained"]["overall"]["mean"],
                    },
                },
            }
        )
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"REPEAT EVAL FAILED: {evidence['error']}")

    evidence["seconds"] = round(time.time() - started, 1)
    evidence_path = write_json(workdir / STATE_NAME, evidence)
    if not args.no_upload:
        try:
            outcome = workdir / "outcome"
            if outcome.exists():
                shutil.rmtree(outcome)
            outcome.mkdir(parents=True)
            for pass_dir in sorted((workdir / "eval").glob("*-repeat*")):
                if not pass_dir.is_dir():
                    continue
                target = outcome / pass_dir.name
                target.mkdir()
                predictions = pass_dir / "predictions_combined.jsonl"
                if predictions.is_file():
                    shutil.copy2(predictions, target / predictions.name)
                metrics_file = pass_dir / "metrics" / "metrics.json"
                if metrics_file.is_file():
                    shutil.copy2(metrics_file, target / "metrics.json")
            shutil.copy2(evidence_path, outcome / STATE_NAME)
            revision = __import__("os").environ.get("CODE_REV", "unknown")[:8]
            evidence["outcome_url"] = upload_folder_to_dataset(
                WORK_REPO, outcome, f"artifacts/ministral-repeats-{revision}/outcome"
            )
            evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_repeats.json")
        except Exception as exc:  # noqa: BLE001 - an upload failure must not hide the measured result
            evidence["upload_error"] = f"{type(exc).__name__}: {exc}"
            log(f"upload failed: {evidence['upload_error']}")
        write_json(evidence_path, evidence)

    summary_keys = ("error", "repeats", "seeds", "rows", "per_side", "semantic", "paired", "deterministic_completions", "negative_pair", "gpu_seconds", "seconds", "stages")
    print("\n===== MINISTRAL 3 REPEAT EVAL =====", flush=True)
    print(json.dumps({key: evidence.get(key) for key in summary_keys}, ensure_ascii=False), flush=True)
    print("REPEAT_RESULT " + json.dumps({key: evidence.get(key) for key in summary_keys}, ensure_ascii=False), flush=True)
    return 0 if evidence.get("error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
