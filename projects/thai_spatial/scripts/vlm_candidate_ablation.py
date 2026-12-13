"""Compare 3/6/9-candidate generation configs on one fixed image subset.

Each configuration runs the full VLM-first pilot (generation, blind solve, critic,
deterministic selection), then this script reports accepted questions per image, cost
per accepted question, reasoning diversity, difficulty separation and builds one QC
comparison kit that filters by configuration.

    python -m scripts.vlm_candidate_ablation --pilot-file data/vlm_pilot/fixed_subset.jsonl \
        --data-root data --preview-dir data/vlm_pilot/images --out-dir data/vlm_ablation \
        --candidates 1,2,3
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize_run(
    stats: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    candidates_per_tier: int,
) -> dict[str, Any]:
    """Aggregate one pilot's candidate-level report from its stats and candidate artifact."""
    selected = [candidate for candidate in candidates if candidate.get("status") == "selected"]
    by_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in selected:
        by_band[str(candidate.get("difficulty_band", "unknown"))].append(candidate)
    difficulty: dict[str, Any] = {}
    for band, rows in sorted(by_band.items()):
        critic_scores = [
            float(row["critic"]["dimensions"]["spatial_difficulty"]["score"])
            for row in rows
            if isinstance(row.get("critic"), dict)
            and isinstance(row["critic"].get("dimensions"), dict)
            and isinstance(row["critic"]["dimensions"].get("spatial_difficulty"), dict)
        ]
        difficulty[band] = {
            "selected": len(rows),
            "mean_reasoning_depth": _mean([float(row.get("reasoning_depth", 0)) for row in rows]),
            "mean_spatial_difficulty_score": _mean(critic_scores),
        }
    rejected = [candidate for candidate in candidates if candidate.get("status") != "selected"]
    rejection_codes = Counter(str(code) for candidate in rejected for code in candidate.get("rejection_codes", []))
    accepted_questions = int(stats.get("accepted_questions", 0))
    images = int(stats.get("images_processed", 0))
    return {
        "candidates_per_tier": candidates_per_tier,
        "candidates_per_image": candidates_per_tier * 3,
        "images": images,
        "accepted_images": int(stats.get("accepted_images", 0)),
        "image_acceptance_rate": stats.get("image_acceptance_rate"),
        "accepted_questions": accepted_questions,
        "accepted_questions_per_image": round(accepted_questions / images, 3) if images else None,
        "candidates_generated": len(candidates),
        "candidates_selected": len(selected),
        "candidate_selection_rate": round(len(selected) / len(candidates), 4) if candidates else None,
        "cost_usd": stats.get("cost_usd"),
        "cost_per_accepted_question": (
            round(float(stats.get("cost_usd", 0)) / accepted_questions, 6) if accepted_questions else None
        ),
        "reasoning_diversity": stats.get("reasoning_diversity", len(stats.get("selected_reasoning_primitives", {}))),
        "selected_reasoning_primitives": stats.get("selected_reasoning_primitives", {}),
        "selected_task_types": stats.get("task_types", {}),
        "difficulty_separation": difficulty,
        "candidate_rejection_codes": dict(rejection_codes),
        "human_rated_correctness": None,
        "human_qc_note": "Pending manual review of the comparison kit.",
    }


def _run_generate(args: argparse.Namespace, *, candidates_per_tier: int, out_dir: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "scripts.vlm_generate",
        "--pilot-file",
        str(args.pilot_file),
        "--data-root",
        str(args.data_root),
        "--out-dir",
        str(out_dir),
        "--config",
        str(args.config),
        "--candidates-per-tier",
        str(candidates_per_tier),
        "--concurrency",
        str(args.concurrency),
        "--max-cost-usd",
        str(args.max_cost_usd),
    ]
    optional = (
        ("--preview-dir", args.preview_dir),
        ("--provider", args.provider),
        ("--model", args.model),
    )
    for flag, value in optional:
        if value:
            command.extend([flag, str(value)])
    if args.max_images is not None:
        command.extend(["--max-images", str(args.max_images)])
    subprocess.run(command, check=True)


def _build_comparison(args: argparse.Namespace, *, out_dir: Path, label: str) -> Path:
    comparison_path = out_dir / "compare" / "comparison.jsonl"
    command = [
        sys.executable,
        "-m",
        "scripts.vlm_build_comparison",
        "--pilot-dir",
        str(args.pilot_dir),
        "--old-qa",
        str(args.old_qa),
        "--new-qa",
        str(out_dir / "vlm_qa.jsonl"),
        "--outputs-dir",
        str(out_dir),
        "--candidates",
        str(out_dir / "vlm_candidates.jsonl"),
        "--config-label",
        label,
        "--out-dir",
        str(comparison_path.parent),
    ]
    subprocess.run(command, check=True)
    return comparison_path


def render_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Candidate-count ablation",
        "",
        "| config | images | accepted Q | accepted Q/image | candidates | selected | "
        "cost | cost/accepted Q | reasoning diversity |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            "| {label} | {images} | {accepted} | {per_image} | "
            "{generated} | {selected} | ${cost} | ${cost_q} | {diversity} |".format(
                label=result["config"],
                images=result["images"],
                accepted=result["accepted_questions"],
                per_image=result["accepted_questions_per_image"],
                generated=result["candidates_generated"],
                selected=result["candidates_selected"],
                cost=result["cost_usd"],
                cost_q=result["cost_per_accepted_question"],
                diversity=result["reasoning_diversity"],
            )
        )
    lines.append("")
    lines.append("Difficulty separation (selected candidates):")
    for result in results:
        bands = ", ".join(
            f"{band}: n={values['selected']}, depth={values['mean_reasoning_depth']}, "
            f"critic={values['mean_spatial_difficulty_score']}"
            for band, values in result["difficulty_separation"].items()
        )
        lines.append(f"- {result['config']}: {bands or 'no selected candidates'}")
    lines.append("")
    lines.append("Human-rated correctness is pending the comparison-kit review.")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot-file", type=Path, required=True, help="fixed pilot_images.jsonl subset")
    parser.add_argument("--pilot-dir", type=Path, required=True, help="pilot bundle (pilot_images.jsonl + images/)")
    parser.add_argument("--old-qa", type=Path, required=True, help="reviewed old QA rows for pairing")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--candidates", default="1,2,3", help="candidates per difficulty tier values")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-cost-usd", type=float, default=2.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiers = [int(value) for value in args.candidates.split(",") if value.strip()]
    results: list[dict[str, Any]] = []
    comparison_files: list[Path] = []
    for tier in tiers:
        label = f"candidates_{tier * 3}"
        out_dir = args.out_dir / label
        _run_generate(args, candidates_per_tier=tier, out_dir=out_dir)
        stats = _read_json(out_dir / "vlm_stats.json")
        candidates = _load_jsonl(out_dir / "vlm_candidates.jsonl")
        summary = summarize_run(stats, candidates, candidates_per_tier=tier)
        summary["config"] = label
        results.append(summary)
        comparison_files.append(_build_comparison(args, out_dir=out_dir, label=label))
    # Preview files live beside each per-config comparison file; the combined file
    # sits one level higher, so gather the preview trees at the combined root.
    for comparison_file in comparison_files:
        for name in ("thumb", "full"):
            source = comparison_file.parent / name
            if source.is_dir():
                shutil.copytree(source, args.out_dir / name, dirs_exist_ok=True)
    combined = args.out_dir / "comparison.jsonl"
    combined_rows: list[dict[str, Any]] = []
    for label, path in zip([f"candidates_{tier * 3}" for tier in tiers], comparison_files, strict=True):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            record["pair_id"] = f"{label}::{record['pair_id']}"
            combined_rows.append(record)
    combined.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined_rows),
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_qc_kit",
            "--comparison",
            str(combined),
            "--out",
            str(args.out_dir / "qc_kit"),
        ],
        check=True,
    )
    report = {"configs": results, "comparison": str(combined), "qc_kit": str(args.out_dir / "qc_kit")}
    (args.out_dir / "ablation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
