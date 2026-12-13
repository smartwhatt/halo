"""Curate the Thai reasoning SFT mixture: ``thai_reasoning.jsonl``, ``thai_replay.jsonl``, manifest.

Run from the project root after downloading the pinned sources under one root:

    python -m scripts.curate_thai_reasoning \
        --source-root /data/thai-reasoning-sources --out-dir /data/thai-reasoning-curated \
        --reasoning-source thiraput --reasoning-source typhoon_s --replay-source typhoon_s \
        --revision thiraput=ad268efc7f55e616519984b9a7e3a1b561a692b3 \
        --revision typhoon_s=74d908cb2cf211edfc2cc5859b80c4ee1d220a79 \
        --max-reasoning-rows 1500 --max-replay-rows 500 --seed 20261212 \
        --benchmark-reference gsm8k=/data/bench/gsm8k_questions.jsonl \
        --benchmark-reference math=/data/bench/math_questions.jsonl

Every run setting is a flag: sources, their pinned revisions, row targets, the
trace budget, the seed, the benchmark references, the answer-format config and the
output directory. The manifest records all of them with the per-source verdicts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thai_spatial.config import ConfigError, load_yaml
from thai_spatial.data.curation.filters import FilterConfig
from thai_spatial.data.curation.pipeline import (
    MANIFEST_FILE,
    CurationConfig,
    CurationError,
    run_curation,
    sha256_file,
    write_curation,
)
from thai_spatial.data.curation.sources import SOURCES
from thai_spatial.data.curation.trace_budget import TraceBudget
from thai_spatial.paths import CONFIG_DIR, PROJECT_ROOT
from thai_spatial.rewards.extraction import ExtractionConfig

#: The reward parser's own extraction settings, the one home of the delimited answer format.
DEFAULT_REWARD_CONFIG = CONFIG_DIR / "rl" / "rewards.yaml"


def build_parser() -> argparse.ArgumentParser:
    """The curation command's argument parser; every run setting is an explicit flag."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.curate_thai_reasoning",
        description="Curate a licence-checked Thai reasoning SFT mixture in Halo's text-only chat shape.",
    )
    parser.add_argument("--source-root", required=True, type=Path, help="root holding <source-id>/ files")
    parser.add_argument("--out-dir", required=True, type=Path, help="output directory for the JSONL and manifest")
    parser.add_argument(
        "--reasoning-source",
        action="append",
        default=[],
        metavar="SOURCE_ID",
        help=f"source that supplies reasoning rows; known: {sorted(SOURCES)}",
    )
    parser.add_argument(
        "--replay-source",
        action="append",
        default=[],
        metavar="SOURCE_ID",
        help="source that supplies instruction replay rows",
    )
    parser.add_argument(
        "--revision",
        action="append",
        default=[],
        metavar="SOURCE_ID=SHA",
        help="the immutable revision the source was assessed at (required for every selected source)",
    )
    parser.add_argument("--max-reasoning-rows", required=True, type=int, help="reasoning row target")
    parser.add_argument("--max-replay-rows", required=True, type=int, help="replay row target")
    parser.add_argument("--seed", required=True, type=int, help="seed of the deterministic row selection")
    parser.add_argument(
        "--reward-config",
        type=Path,
        default=DEFAULT_REWARD_CONFIG,
        help="config owning `extraction` (delimiters, single-answer policy, max answer chars)",
    )
    parser.add_argument("--max-trace-tokens", type=int, default=1600, help="trace token-equivalent budget")
    parser.add_argument("--hard-max-trace-tokens", type=int, default=3200, help="traces above this are dropped")
    parser.add_argument("--min-kept-trace-tokens", type=int, default=200, help="a trim leaving less is a drop")
    parser.add_argument(
        "--benchmark-reference",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help='benchmark question JSONL (rows {"question": str}) for the contamination filter',
    )
    parser.add_argument(
        "--source-files",
        action="append",
        default=[],
        metavar="SOURCE_ID=GLOB",
        help="override the registry's file patterns for one source",
    )
    parser.add_argument(
        "--allow-source",
        action="append",
        default=[],
        metavar="SOURCE_ID",
        help="include a source whose licence verdict is incompatible (recorded in the manifest)",
    )
    parser.add_argument("--min-trace-thai-ratio", type=float, default=0.6, help="trace Thai-letter share floor")
    parser.add_argument("--min-question-thai-ratio", type=float, default=0.5, help="question Thai-letter share floor")
    parser.add_argument("--min-trace-chars", type=int, default=120, help="shortest acceptable trace")
    parser.add_argument("--min-question-chars", type=int, default=30, help="shortest acceptable question")
    parser.add_argument("--max-question-chars", type=int, default=2000, help="longest acceptable question")
    parser.add_argument(
        "--max-question-containment", type=float, default=0.5, help="trace n-gram share copied from the question"
    )
    parser.add_argument("--min-replay-answer-chars", type=int, default=40, help="shortest replay answer")
    parser.add_argument("--max-replay-answer-chars", type=int, default=4000, help="longest replay answer")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point; a bad source, revision or output contract exits through argparse with status 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = build_config(args)
        curation = run_curation(config)
        manifest = write_curation(curation, config.output_dir)
    except (ConfigError, CurationError, ValueError) as exc:
        parser.error(str(exc))
    _print_summary(manifest, args.out_dir)
    return 0


def build_config(args: argparse.Namespace) -> CurationConfig:
    """Resolve flags into one immutable run configuration, refusing unknown or unpinned sources."""
    reasoning_sources = tuple(args.reasoning_source)
    replay_sources = tuple(args.replay_source)
    selected = set(reasoning_sources) | set(replay_sources)
    if not selected:
        raise CurationError("select at least one --reasoning-source or --replay-source")
    revisions = _parse_pairs(args.revision, "--revision")
    unknown = set(revisions) - selected
    if unknown:
        raise CurationError(f"--revision names a source this run does not select: {sorted(unknown)}")
    missing = selected - set(revisions)
    if missing:
        raise CurationError(f"every selected source needs --revision <source>=<sha>: missing {sorted(missing)}")
    extraction = _load_extraction(args.reward_config)
    filters = FilterConfig(
        min_question_thai_ratio=args.min_question_thai_ratio,
        min_trace_thai_ratio=args.min_trace_thai_ratio,
        min_trace_chars=args.min_trace_chars,
        min_question_chars=args.min_question_chars,
        max_question_chars=args.max_question_chars,
        max_question_containment=args.max_question_containment,
        min_replay_assistant_chars=args.min_replay_answer_chars,
        max_replay_assistant_chars=args.max_replay_answer_chars,
    )
    budget = TraceBudget(
        max_tokens=args.max_trace_tokens,
        hard_max_tokens=args.hard_max_trace_tokens,
        min_kept_tokens=args.min_kept_trace_tokens,
    )
    return CurationConfig(
        source_root=args.source_root,
        output_dir=args.out_dir,
        reasoning_sources=reasoning_sources,
        replay_sources=replay_sources,
        revisions=revisions,
        max_reasoning_rows=args.max_reasoning_rows,
        max_replay_rows=args.max_replay_rows,
        seed=args.seed,
        extraction=extraction,
        filters=filters,
        budget=budget,
        benchmark_references=tuple(
            (name, Path(path))
            for name, path in _parse_pairs(args.benchmark_reference, "--benchmark-reference").items()
        ),
        source_files=_parse_source_files(args.source_files),
        allowed_sources=frozenset(args.allow_source),
        answer_format_source=_display_path(args.reward_config),
        answer_format_sha256=sha256_file(args.reward_config),
    )


def _load_extraction(path: Path) -> ExtractionConfig:
    data = load_yaml(path)
    extraction = data.get("extraction")
    if not isinstance(extraction, dict):
        raise ConfigError(f"{path} declares no `extraction` mapping for the answer format")
    return ExtractionConfig.from_mapping(extraction)


def _parse_pairs(values: list[str], flag: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise CurationError(f"{flag} {value!r} is not in NAME=VALUE form")
        name, raw = value.split("=", 1)
        if not name or not raw:
            raise CurationError(f"{flag} {value!r} needs a non-empty name and value")
        if name in pairs:
            raise CurationError(f"{flag} names {name!r} twice")
        pairs[name] = raw
    return pairs


def _parse_source_files(values: list[str]) -> dict[str, tuple[str, ...]]:
    patterns: dict[str, list[str]] = {}
    for name, pattern in _parse_pairs(values, "--source-files").items():
        patterns.setdefault(name, []).append(pattern)
    return {name: tuple(items) for name, items in patterns.items()}


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _print_summary(manifest: dict, output_dir: Path) -> None:
    print(f"sources ({len(manifest['sources'])}):")
    for source in manifest["sources"]:
        verdict = "included" if source["included"] else "excluded"
        detail = "" if source["included"] else f" ({'; '.join(source['exclusion_reasons'])})"
        print(f"  {source['source_id']:<12} {source['revision']}  {source['license']:<12} {verdict}{detail}")
        for role, accounting in source["role_accounting"].items():
            print(
                f"    {role}: rows {accounting['input_rows']} accepted {accounting['accepted']} "
                f"deduplicated {accounting['deduplicated']} selected {accounting['selected']}"
            )
    for split in ("reasoning", "replay"):
        output = manifest["outputs"][split]
        print(f"{split}: {output['rows']} rows (target {output['target_rows']}) sha256 {output['sha256']}")
    print(f"manifest: {output_dir / MANIFEST_FILE}")


__all__ = ["build_config", "build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
