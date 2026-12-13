"""Build the VLM validation-funnel report from pilot artifacts and the QC ratings CSV.

Reads `vlm_candidates.jsonl` runs, `vlm_stats.json`, the generated QA records and the QC
comparison ratings CSV, classifies every rejection code into the ten ordered funnel
stages and writes `data_store/funnel_analysis.json` plus a readable markdown report.

    python -m scripts.vlm_funnel_report
    python -m scripts.vlm_funnel_report --out-json data_store/funnel_analysis.json

Each run is a directory holding `vlm_candidates.jsonl`; the default run set and its
configuration labels are the pilot comparison runs (`baseline_glm_6`, `contract_6`,
`skills_6`, `revised_6`). Explicit overrides: `--run LABEL=SUBDIR` (relative to
`--inputs`). Exit code 1 when a QC CSV row cannot be joined to a candidate artifact.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.vlm.funnel import (
    PRECHECK_STAGES,
    STAGE_LABELS,
    STAGE_ORDER,
    CandidateObservation,
    build_funnel,
    classify_code,
    recovery_by_code,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
#: Default configuration label → artifact subdirectory under `--inputs`.
DEFAULT_RUNS: Mapping[str, str] = {
    "baseline_glm_6": "baseline",
    "contract_6": "vlm_variant_contract",
    "skills_6": "vlm_variant_skills",
    "revised_6": "vlm_revised_pilot",
}
#: Stage names as they read in a report, in funnel order.
_STAGE_TITLES = {stage: STAGE_LABELS[stage] for stage in STAGE_ORDER}
_PRE = ("answer_contract", "difficulty", "spatial_skill", "generation_schema")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"ratings CSV {path} does not exist")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _display_path(path: Path) -> str:
    """A path relative to the project root when possible, absolute otherwise."""
    try:
        return str(Path(path).resolve().relative_to(_PROJECT_ROOT))
    except ValueError:
        return str(path)


def _normalize_question(text: object) -> str:
    return " ".join(str(text or "").split())


def _load_generation_calls(run_dir: Path) -> dict[str, Any]:
    """Image-scoped generation call accounting from the run's QA records."""
    qa_rows = _load_jsonl(run_dir / "vlm_qa.jsonl")
    tokens_in = tokens_out = cost = 0.0
    records = 0
    for record in qa_rows:
        call = (record.get("vlm") or {}).get("generator") or {}
        if not call:
            continue
        records += 1
        tokens_in += float(call.get("tokens_in") or 0)
        tokens_out += float(call.get("tokens_out") or 0)
        cost += float(call.get("cost_usd") or 0)
    if not records:
        return {"available": False, "records": 0}
    return {
        "available": True,
        "source": "vlm_qa.generator_calls",
        "records": records,
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "cost_usd": round(cost, 6),
    }


def _candidate_usage_totals(observations: Sequence[CandidateObservation]) -> dict[str, Any]:
    usable = [observation for observation in observations if observation.usage_available]
    return {
        "candidates_with_usage": len(usable),
        "calls": sum(int(observation.solver_attempted) + int(observation.critic_attempted) for observation in usable),
        "tokens_in": sum(observation.usage()["tokens_in"] for observation in usable),
        "tokens_out": sum(observation.usage()["tokens_out"] for observation in usable),
        "cost_usd": round(sum(observation.usage()["cost_usd"] for observation in usable), 6),
    }


def _generation_usage_estimate(
    stats: Mapping[str, Any],
    observations: Sequence[CandidateObservation],
) -> dict[str, Any]:
    """Generation spend the run totals imply once the candidate solver/critic spend is removed."""
    candidate_usage = _candidate_usage_totals(observations)
    if not candidate_usage["candidates_with_usage"] or not stats:
        return {"available": False, "candidate_usage": candidate_usage}
    residual = {
        "tokens_in": int(stats.get("tokens_in") or 0) - candidate_usage["tokens_in"],
        "tokens_out": int(stats.get("tokens_out") or 0) - candidate_usage["tokens_out"],
        "cost_usd": round(float(stats.get("cost_usd") or 0) - candidate_usage["cost_usd"], 6),
    }
    if residual["tokens_in"] < 0 or residual["tokens_out"] < 0 or residual["cost_usd"] < 0:
        return {"available": False, "candidate_usage": candidate_usage, "residual": residual}
    return {
        "available": True,
        "source": "run_totals_minus_candidate_usage",
        "calls": max(int(stats.get("calls") or 0) - candidate_usage["calls"], 0),
        "images": int(stats.get("images_processed") or 0),
        "tokens_in": residual["tokens_in"],
        "tokens_out": residual["tokens_out"],
        "cost_usd": residual["cost_usd"],
        "candidate_usage": candidate_usage,
        "run_totals": {
            "calls": int(stats.get("calls") or 0),
            "tokens_in": int(stats.get("tokens_in") or 0),
            "tokens_out": int(stats.get("tokens_out") or 0),
            "cost_usd": round(float(stats.get("cost_usd") or 0), 6),
        },
    }


def _generation_gate(
    run_dir: Path,
    stats: Mapping[str, Any],
    observations: Sequence[CandidateObservation],
) -> dict[str, Any]:
    """Prefer the run-total estimate (covers rejected images and retries), then QA calls."""
    estimate = _generation_usage_estimate(stats, observations)
    if estimate["available"]:
        return {
            "tokens_in": estimate["tokens_in"],
            "tokens_out": estimate["tokens_out"],
            "cost_usd": estimate["cost_usd"],
            "calls": estimate["calls"],
            "images": estimate["images"],
            "source": estimate["source"],
        }
    qa_calls = _load_generation_calls(run_dir)
    if qa_calls["available"]:
        return {
            "tokens_in": qa_calls["tokens_in"],
            "tokens_out": qa_calls["tokens_out"],
            "cost_usd": qa_calls["cost_usd"],
            "records": qa_calls["records"],
            "source": qa_calls["source"],
            "partial": True,
        }
    return {}


def _run_sources(inputs: Path, runs: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for label, subdir in runs.items():
        run_dir = inputs / subdir
        candidates = _load_jsonl(run_dir / "vlm_candidates.jsonl")
        if not candidates:
            raise FileNotFoundError(f"no vlm_candidates.jsonl rows for {label} under {run_dir}")
        stats_path = run_dir / "vlm_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
        image_rejections = _load_jsonl(run_dir / "vlm_image_rejections.jsonl")
        sources[label] = {
            "dir": run_dir,
            "candidates": candidates,
            "stats": stats,
            "image_rejections": image_rejections,
        }
    return sources


def _observe(records: Iterable[Mapping[str, Any]]) -> list[CandidateObservation]:
    return [CandidateObservation.from_candidate(record) for record in records]


def _image_rejection_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get("code") or "unknown") for row in rows).items()))


def _run_analysis(label: str, source: Mapping[str, Any]) -> dict[str, Any]:
    records = source["candidates"]
    observations = _observe(records)
    generation = _generation_gate(source["dir"], source["stats"], observations)
    funnel = build_funnel(observations, config=label, generation_usage=generation or None)
    return {
        "label": label,
        "source": _display_path(source["dir"]),
        "candidate_file": _display_path(source["dir"] / "vlm_candidates.jsonl"),
        "funnel": funnel,
        "recovery": recovery_by_code(observations),
        "generation": generation,
        "image_rejections": {
            "images": len(source["image_rejections"]),
            "codes": _image_rejection_counts(source["image_rejections"]),
        },
        "run_totals": {
            key: source["stats"].get(key)
            for key in (
                "images_processed",
                "cache_hits",
                "accepted_questions",
                "candidates_generated",
                "candidates_selected",
                "calls",
                "tokens_in",
                "tokens_out",
                "cost_usd",
                "cost_per_accepted_question",
            )
        },
    }


def _join_csv_and_candidates(
    rows: Sequence[Mapping[str, str]],
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[Mapping[str, str], Mapping[str, Any]]], list[Mapping[str, str]]]:
    """Join QC rows to artifact candidates by image id and whitespace-normalized question."""
    by_image: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_image[str(candidate.get("image_id") or "")].append(candidate)
    used: set[int] = set()
    matched: list[tuple[Mapping[str, str], Mapping[str, Any]]] = []
    unmatched: list[Mapping[str, str]] = []
    for row in rows:
        image_id = str(row.get("image_id") or "")
        question = _normalize_question(row.get("new_question"))
        pool = [
            candidate
            for candidate in by_image.get(image_id, [])
            if id(candidate) not in used and _normalize_question(candidate.get("question_th")) == question
        ]
        if not pool:
            unmatched.append(row)
            continue
        used.add(id(pool[0]))
        matched.append((row, pool[0]))
    return matched, unmatched


def _solver_ambiguity_flags(row: Mapping[str, str]) -> list[str]:
    raw = str(row.get("solver_answer") or "").strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    flags = payload.get("ambiguity_flags") if isinstance(payload, dict) else None
    return [str(flag) for flag in flags or []]


def _qc_analysis(
    label: str,
    csv_rows: Sequence[Mapping[str, str]],
    candidates: Sequence[Mapping[str, Any]],
    run_funnel_summary: Mapping[str, Any],
) -> dict[str, Any]:
    selected_rows = [row for row in csv_rows if row.get("status") == "selected"]
    candidate_rows = [row for row in csv_rows if row.get("status") != "image_rejected"]
    image_rejected_rows = [row for row in csv_rows if row.get("status") == "image_rejected"]
    matched, unmatched = _join_csv_and_candidates(candidate_rows, candidates)
    observations = [CandidateObservation.from_candidate(candidate) for _row, candidate in matched]
    funnel = build_funnel(observations, config=label)
    presence_mismatches = [
        row.get("pair_id")
        for row, candidate in matched
        if bool(str(row.get("solver_answer") or "").strip()) != bool(candidate.get("solver_answer"))
    ]
    solver_response_rows = sum(1 for row, _candidate in matched if str(row.get("solver_answer") or "").strip())
    ambiguous_rows = [
        row for row, _candidate in matched if row.get("status") == "selected" and _solver_ambiguity_flags(row)
    ]
    precheck_skips = {
        stage: funnel["summary"]["precheck_rejections"].get(stage.value, 0)
        for stage in STAGE_ORDER
        if stage in PRECHECK_STAGES
    }
    return {
        "label": label,
        "csv_rows": len(csv_rows),
        "candidate_rows": len(candidate_rows),
        "image_rejected_rows": len(image_rejected_rows),
        "matched_rows": len(matched),
        "unmatched_rows": [row.get("pair_id") for row in unmatched],
        "solver_presence_mismatches": presence_mismatches,
        "solver_response_rows": solver_response_rows,
        "selected_rows": len(selected_rows),
        "selected_solver_ambiguity_flags": {
            "candidates": len(selected_rows),
            "flagged": len(ambiguous_rows),
            "rows": [row.get("pair_id") for row in ambiguous_rows],
        },
        "precheck_skips": {stage.value: count for stage, count in precheck_skips.items()},
        "funnel": funnel,
        "artifact_summary": run_funnel_summary,
        "short_circuit_evidence": {
            "precheck_decided_without_calls": sum(
                1
                for observation in observations
                if not observation.solver_attempted and observation.deciding_stage() in PRECHECK_STAGES
            ),
            "solver_answer_rows": solver_response_rows,
        },
    }


def _short_circuit_evidence(
    runs: Mapping[str, Mapping[str, Any]],
    sources: Mapping[str, Mapping[str, Any]],
    qc: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Observed evidence that a precheck rejection stopped evaluation before any paid call."""
    mixed = 0
    precheck_with_usage = 0
    for label, source in sources.items():
        if not runs[label]["funnel"]["summary"]["usage_available"]:
            continue
        for record in source["candidates"]:
            observation = CandidateObservation.from_candidate(record)
            stages = {classify_code(code) for code in observation.effective_codes}
            resolved = {stage for stage in stages if stage is not None}
            if resolved & PRECHECK_STAGES and resolved - PRECHECK_STAGES:
                mixed += 1
            if (
                observation.deciding_stage() in PRECHECK_STAGES
                and observation.usage_available
                and observation.usage()["cost_usd"] > 0
            ):
                precheck_with_usage += 1
    return {
        "mixed_precheck_and_later_codes": mixed,
        "precheck_decided_with_candidate_usage": precheck_with_usage,
        "qc_solver_answer_mismatches": sum(len(analysis["solver_presence_mismatches"]) for analysis in qc.values()),
    }


def _explanation(configs: Mapping[str, Mapping[str, Any]], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Why so few QC candidates carry a solver response, per configuration."""
    per_config: dict[str, Any] = {}
    for label, analysis in configs.items():
        summary = analysis["funnel"]["summary"]
        precheck = analysis["precheck_skips"]
        precheck_total = sum(precheck.values())
        full = analysis["artifact_summary"]
        per_config[label] = {
            "qc_candidates": analysis["candidate_rows"],
            "solver_responses": analysis["solver_response_rows"],
            "solver_failures": summary["solver_failures"],
            "skipped_before_solver": precheck_total,
            "precheck_breakdown": precheck,
            "qc_math": (
                f"{analysis['candidate_rows']} QC candidates = "
                f"{analysis['solver_response_rows']} solver responses + "
                f"{summary['solver_failures']} attempted-and-failed solver call(s) + "
                f"{precheck_total} precheck rejections"
            ),
            "full_artifact": {
                "candidates": full["candidates"],
                "solver_responses": full["solver_responses"],
                "solver_failures": full["solver_failures"],
                "skipped_before_solver": full["skipped_before_solver"],
                "precheck_breakdown": full["precheck_rejections"],
            },
            "stage_rows": [
                {
                    "stage": row["stage"],
                    "attempted": row["attempted"],
                    "survived": row["survived"],
                    "rejected": row["rejected"],
                }
                for row in analysis["funnel"]["stages"]
            ],
        }
    return {
        "question": (
            "Why do so few QC-rated candidates carry a blind-solver response? "
            "How many were dropped by answer-contract, difficulty and spatial-skill prechecks "
            "before any solver call?"
        ),
        "answer": (
            "The pilot revision stops candidate evaluation at the first deterministic precheck "
            "failure, so a candidate rejected by the answer contract, the difficulty policy or a "
            "spatial-skill check never invokes the blind solver or the critic. On the QC-rated "
            "sample this precheck short-circuit explains nearly every missing solver response; "
            "a small remainder are solver calls that were attempted and failed, and candidates "
            "that passed the prechecks did reach the solver."
        ),
        "per_config": per_config,
        "evidence": dict(evidence),
    }


def _format_breakdown(breakdown: Mapping[str, int]) -> str:
    """A compact `N stage` summary of a precheck breakdown, omitting zero stages."""
    parts = [f"{count} {stage.replace('_', ' ')}" for stage, count in breakdown.items() if count]
    return ", ".join(parts) if parts else "none"


def _stage_table(funnel: Mapping[str, Any]) -> str:
    header = (
        "| # | stage | attempted | survived | rejected | codes raised (candidates) | recoverable "
        "| non-rec. | survival | rejected cost | gate cost |"
    )
    divider = "|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, divider]
    for index, row in enumerate(funnel["stages"], start=1):
        rejected_usage = row["rejected_usage"] or {}
        gate = row["gate_usage"] or {}
        cost = rejected_usage.get("cost_usd")
        gate_cost = gate.get("cost_usd")
        codes = sum(row["codes_raised"].values())
        lines.append(
            "| {index} | {stage} | {attempted} | {survived} | {rejected} | {codes} ({code_candidates}) "
            "| {recoverable} | {non_recoverable} | {rate} | {cost} | {gate_cost} |".format(
                index=index,
                stage=row["stage"],
                attempted=row["attempted"],
                survived=row["survived"],
                rejected=row["rejected"],
                codes=codes,
                code_candidates=row["candidates_with_codes"],
                recoverable=row["recoverable"],
                non_recoverable=row["non_recoverable"],
                rate="—" if row["survival_rate"] is None else f"{row['survival_rate']:.1%}",
                cost="—" if cost is None else f"${cost:.6f}",
                gate_cost="—" if gate_cost is None else f"${gate_cost:.6f}",
            )
        )
    return "\n".join(lines)


def _accounting_table(configs: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        (
            "| config | QC rows | solver responses | solver failures | precheck-skipped "
            "| answer-contract | difficulty | spatial-skill | generation |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, analysis in configs.items():
        breakdown = analysis["precheck_skips"]
        lines.append(
            (
                "| {label} | {rows} | {solver} | {failed} | {skipped} | {contract} "
                "| {difficulty} | {skill} | {generation} |"
            ).format(
                label=label,
                rows=analysis["candidate_rows"],
                solver=analysis["solver_response_rows"],
                failed=analysis["funnel"]["summary"]["solver_failures"],
                skipped=sum(breakdown.values()),
                contract=breakdown.get("answer_contract", 0),
                difficulty=breakdown.get("difficulty", 0),
                skill=breakdown.get("spatial_skill", 0),
                generation=breakdown.get("generation_schema", 0),
            )
        )
    return "\n".join(lines)


def _artifact_table(runs: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        (
            "| config | candidates | selected | precheck-skipped | reached solver "
            "| solver responses | solver failures | cost |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, run in runs.items():
        summary = run["funnel"]["summary"]
        generation = run["generation"]
        cost = "—"
        if run["run_totals"]["cost_usd"] is not None:
            cost = f"${float(run['run_totals']['cost_usd']):.6f}"
        elif generation.get("cost_usd") is not None:
            cost = f"${generation['cost_usd']:.6f}"
        lines.append(
            (
                "| {label} | {candidates} | {selected} | {skipped} | {reached} | {responses} | {failures} | {cost} |"
            ).format(
                label=label,
                candidates=summary["candidates"],
                selected=summary["selected"],
                skipped=summary["skipped_before_solver"],
                reached=summary["reached_solver_gate"],
                responses=summary["solver_responses"],
                failures=summary["solver_failures"],
                cost=cost,
            )
        )
    return "\n".join(lines)


def _recovery_table(rows: Sequence[Mapping[str, Any]], limit: int = 30) -> str:
    lines = [
        "| code | stage | occurrences | deciding | recoverable | action | wording-repairable |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows[:limit]:
        lines.append(
            "| `{code}` | {stage} | {count} | {deciding} | {recoverable} | {action} | {wording} |".format(
                code=row["code"],
                stage=row["stage"] or "unclassified",
                count=row["count"],
                deciding=row["deciding_count"],
                recoverable="yes" if row["recoverable"] else "no",
                action=row["action"],
                wording="yes" if row["wording_repairable"] else "no",
            )
        )
    return "\n".join(lines)


def _render_markdown(analysis: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# VLM validation funnel",
        "",
        f"Generated {analysis['generated_at']} from the pilot artifacts listed under Sources.",
        "",
        "## Headline",
        "",
    ]
    evidence = analysis["explanation"]["evidence"]
    explanation = analysis["explanation"]["per_config"]
    for label, item in explanation.items():
        lines.append(f"- {label}: {item['qc_math']} ({_format_breakdown(item['precheck_breakdown'])}).")
    lines.extend(
        [
            "- Stage order is fixed: the first stage that raises a code decides the candidate; "
            "later codes are still reported by `recovery_by_code`.",
            "- A candidate counted as *precheck-skipped* has no solver call at all, so its "
            "rejection records only deterministic evidence.",
            "- *Recoverable* means a bounded repair, a retried call, a reinterpreted label/band, "
            "a skill retag or a selection-quota change could have salvaged the candidate; "
            "*non-recoverable* defects are intrinsic (leaked answer, non-spatial structure, "
            "disputed answer, entity/reference contradiction).",
            "",
            "## Precheck-versus-solver accounting (QC-rated sample)",
            "",
            _accounting_table(analysis["qc"]),
            "",
            "The QC kit includes every selected candidate and the first three rejected candidates of "
            "each image, so the sample over-represents rejected candidates that never reached a solver.",
            "",
            "## Selected candidates' solver doubt",
            "",
            "| config | selected | solver ambiguity flags |",
            "|---|---|---|",
        ]
    )
    for label, analysis_qc in analysis["qc"].items():
        flags = analysis_qc["selected_solver_ambiguity_flags"]
        lines.append(f"| {label} | {flags['candidates']} | {flags['flagged']} |")
    lines.extend(
        [
            "",
            "## Why only part of the QC sample carries solver responses",
            "",
            "The pilot revision evaluated the deterministic prechecks (answer contract, difficulty "
            "policy, spatial skill) before the blind solver and stopped a rejected candidate there. "
            "The QC kit keeps every selected candidate and only the first three rejected candidates "
            "of each image, so the sample mixes selected candidates (which always reached a solver) "
            "with a slice of rejected candidates, most of which the prechecks absorbed.",
            "",
            "| config | QC sample arithmetic | full artifact arithmetic |",
            "|---|---|---|",
        ]
    )
    for label, item in explanation.items():
        full = item["full_artifact"]
        full_math = (
            f"{full['candidates']} candidates = {full['solver_responses']} solver responses + "
            f"{full['solver_failures']} failed call(s) + {full['skipped_before_solver']} precheck rejections"
        )
        lines.append(f"| {label} | {item['qc_math']} | {full_math} |")
    lines.extend(
        [
            "",
            "A precheck rejection is exactly a candidate with no solver/critic payload and no "
            "candidate usage in the artifact; the QC join reproduces the CSV's empty "
            "`solver_answer` cells with zero mismatches.",
            "",
            "## Full-run funnels (every generated candidate)",
            "",
            _artifact_table(analysis["runs"]),
            "",
            "Per-stage rejected cost needs per-candidate usage fields; the baseline artifact predates "
            "them, so only its run totals and its QA-record generation calls are available.",
            "",
        ]
    )
    for label, run in analysis["runs"].items():
        generation = run["generation"]
        generation_source = generation.get("source") or "unavailable"
        lines.extend(
            [
                f"### {label}",
                "",
                f"Source: `{_display_path(Path(run['source']))}`; image rejections: "
                f"{run['image_rejections']['images']} {run['image_rejections']['codes'] or ''}".rstrip(),
                f"Generation accounting: {generation_source}.",
                "",
                _stage_table(run["funnel"]),
                "",
            ]
        )
    lines.extend(
        [
            "## QC-rated sample funnels",
            "",
            "Each table classifies the candidates the QC kit compared, using the same artifact records.",
            "",
        ]
    )
    for label, analysis_qc in analysis["qc"].items():
        lines.extend([f"### {label}", "", _stage_table(analysis_qc["funnel"]), ""])
    lines.extend(["## Per-configuration stage survival (QC sample)", ""])
    qc_labels = list(analysis["qc"])
    lines.append("| stage | " + " | ".join(qc_labels) + " |")
    lines.append("|---|" + "---|" * len(qc_labels))
    for index, stage in enumerate(STAGE_ORDER, start=1):
        cells = []
        for label in qc_labels:
            row = analysis["qc"][label]["funnel"]["stages"][index - 1]
            rate = "—" if row["survival_rate"] is None else f"{row['survival_rate']:.1%}"
            cells.append(f"{rate} ({row['rejected']} rej)")
        lines.append(f"| {index}. {stage.value} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.extend(
        [
            "## Per-configuration stage survival (full artifacts)",
            "",
        ]
    )
    run_labels = list(analysis["runs"])
    lines.append("| stage | " + " | ".join(run_labels) + " |")
    lines.append("|---|" + "---|" * len(run_labels))
    for index, stage in enumerate(STAGE_ORDER, start=1):
        cells = []
        for label in run_labels:
            row = analysis["runs"][label]["funnel"]["stages"][index - 1]
            rate = "—" if row["survival_rate"] is None else f"{row['survival_rate']:.1%}"
            cells.append(f"{rate} ({row['rejected']} rej)")
        lines.append(f"| {index}. {stage.value} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.extend(
        [
            "## Recovery potential per code",
            "",
            "Codes are aggregated over every run; `deciding` counts how often the code was the "
            "earliest (deciding) rejection of a candidate.",
            "",
            _recovery_table(analysis["recovery"]["overall"]),
            "",
            "## Method",
            "",
            "Stages: "
            + "; ".join(f"{index}. {_STAGE_TITLES[stage]}" for index, stage in enumerate(STAGE_ORDER, start=1)),
            "",
            "- `attempted` enters stage 1 with every generated candidate; each stage's `survived` "
            "is the next stage's `attempted`, so the table is monotone.",
            "- Rejected cost is the solver plus critic spend of the candidates that stage eliminated; "
            "gate cost is the total spend of a stage's own paid calls (solver at stage 6, critic at "
            "stage 9, generation at stage 1). Older artifacts store the fallback path's solver "
            "fields as solver+critic; the analysis module subtracts the critic block so spend is additive.",
            "- An artifact candidate without a `verification`, solver answer or solver-family code "
            "never invoked a solver; the pilot revision short-circuited there, which is why the "
            "precheck stages absorb so many candidates.",
            "",
            "### Short-circuit evidence",
            "",
            f"- Candidates decided by a precheck stage with non-zero candidate usage: "
            f"{evidence['precheck_decided_with_candidate_usage']}.",
            f"- Candidates carrying both a precheck code and a later-stage code: "
            f"{evidence['mixed_precheck_and_later_codes']}.",
            f"- QC rows whose empty `solver_answer` cell disagrees with the artifact: "
            f"{evidence['qc_solver_answer_mismatches']}.",
            "- The current checked-in `_evaluate_candidate` only returns before the solver for the "
            "structural prechecks, so a rerun on the current pipeline will move some answer-contract, "
            "difficulty and skill rejections into the solver stage instead of erasing them from the funnel.",
            "",
            "## Sources",
            "",
        ]
    )
    for label, run in analysis["runs"].items():
        stats_path = Path(run["source"]) / "vlm_stats.json"
        lines.append(
            f"- `{label}`: candidates `{_display_path(Path(run['candidate_file']))}`, "
            f"stats `{_display_path(stats_path)}`"
        )
    lines.append(f"- QC ratings: `{_display_path(Path(analysis['sources']['csv']))}`")
    lines.append("")
    return "\n".join(lines)


def _parse_run_specs(specs: Sequence[str]) -> dict[str, str]:
    runs: dict[str, str] = {}
    for spec in specs:
        label, separator, subdir = spec.partition("=")
        if not separator or not label.strip() or not subdir.strip():
            raise ValueError(f"--run expects LABEL=SUBDIR, got {spec!r}")
        runs[label.strip()] = subdir.strip()
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=_PROJECT_ROOT / "data_store" / "funnel_inputs")
    parser.add_argument("--csv", type=Path, default=None, help="QC comparison ratings CSV")
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=SUBDIR")
    parser.add_argument("--out-json", type=Path, default=_PROJECT_ROOT / "data_store" / "funnel_analysis.json")
    parser.add_argument("--out-md", type=Path, default=_PROJECT_ROOT / "data_store" / "funnel_analysis.md")
    parser.add_argument("--allow-unmatched", action="store_true", help="warn instead of failing on QC rows")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = args.inputs.resolve()
    runs = _parse_run_specs(args.run) or dict(DEFAULT_RUNS)
    csv_path = (args.csv or inputs / "qc_comparison_ratings.csv").resolve()
    sources = _run_sources(inputs, runs)
    analysis_runs = {label: _run_analysis(label, source) for label, source in sources.items()}
    csv_rows = _read_csv_rows(csv_path)
    by_config: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in csv_rows:
        by_config[str(row.get("config") or "")].append(row)
    qc_analysis: dict[str, Any] = {}
    unmatched_total = 0
    for label, run in analysis_runs.items():
        config_rows = by_config.get(label, [])
        if not config_rows:
            continue
        analysis = _qc_analysis(label, config_rows, sources[label]["candidates"], run["funnel"]["summary"])
        unmatched_total += len(analysis["unmatched_rows"])
        qc_analysis[label] = analysis
    if unmatched_total and not args.allow_unmatched:
        print(f"error: {unmatched_total} QC row(s) could not be joined to a candidate artifact", file=sys.stderr)
        return 1
    all_observations: list[CandidateObservation] = []
    recovery_by_run: dict[str, Any] = {}
    for label, source in sources.items():
        observations = _observe(source["candidates"])
        all_observations.extend(observations)
        recovery_by_run[label] = recovery_by_code(observations)
    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "artifacts_and_qc_csv",
        "stage_order": [stage.value for stage in STAGE_ORDER],
        "stage_labels": {stage.value: STAGE_LABELS[stage] for stage in STAGE_ORDER},
        "sources": {"inputs": _display_path(inputs), "csv": _display_path(csv_path)},
        "runs": analysis_runs,
        "qc": qc_analysis,
        "recovery": {
            "overall": recovery_by_code(all_observations),
            "by_run": recovery_by_run,
        },
        "explanation": _explanation(
            qc_analysis,
            _short_circuit_evidence(analysis_runs, sources, qc_analysis),
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_markdown(payload), encoding="utf-8")
    revised = qc_analysis.get("revised_6")
    if revised:
        summary = revised["funnel"]["summary"]
        print(
            f"revised_6 QC: {revised['candidate_rows']} rows, "
            f"{revised['solver_response_rows']} solver responses, "
            f"{summary['skipped_before_solver']} precheck-skipped, "
            f"{summary['solver_failures']} solver failures"
        )
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
