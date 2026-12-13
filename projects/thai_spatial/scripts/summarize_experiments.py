"""Compare evaluated checkpoints and report their accuracy gain per GPU-hour and per USD.

Run from the project root:

    python -m scripts.summarize_experiments \
        --checkpoints configs/posttrain/experiments.yaml \
        --registry /runs/registry.jsonl \
        --output-dir /runs/analysis/experiments

The checkpoints manifest names each checkpoint, its evaluation output directory (or
directories, for repeated seeds) and the experiment that trained it; the Modal run
registry attributes GPU-hours, cost and peak memory to those experiments; each run
directory's `trainer_state/` supplies the learning curves. The command writes
`summary.json` (machine-readable) and `experiments.md` (the Markdown tables). It is
CPU-only, reads no clock and has no network access, so the same inputs give the same
report.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from thai_spatial.config import ConfigError
from thai_spatial.evaluation.comparison import (
    build_summary,
    load_checkpoints_manifest,
    read_registry,
    write_summary_files,
)

#: The default filename of the Markdown report inside `--output-dir`; `write_summary_files` owns it.
_REPORT_NAME = "experiments.md"


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser; every input and output path is a flag, none is baked into the code."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.summarize_experiments",
        description="Compare evaluated checkpoints against a base and attribute accuracy to compute.",
    )
    parser.add_argument(
        "--checkpoints",
        required=True,
        type=Path,
        help="checkpoints manifest YAML/JSON: base name, checkpoints, eval dirs, experiment ids",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Modal run registry JSONL (one finished stage per line); omit for an eval-only comparison",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        action="append",
        default=None,
        help="extra evaluation output directory to add as a checkpoint named after the directory (repeatable)",
    )
    parser.add_argument("--base", default=None, help="override the manifest's base checkpoint name")
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for summary.json and the report")
    return parser


def _console_summary(summary: dict, output_dir: Path) -> str:
    base = summary["base"]
    lines = [f"compared {len(summary['checkpoints'])} checkpoint(s) against {base!r}"]
    for checkpoint in summary["checkpoints"]:
        if checkpoint["is_base"]:
            continue
        metrics = checkpoint["metrics"]
        deltas = checkpoint["deltas"] or {}
        lines.append(
            f"  {checkpoint['name']}: accuracy_strict={metrics['accuracy_strict']} "
            f"delta_strict={deltas.get('accuracy_strict')} "
            f"accuracy_lenient={metrics['accuracy_lenient']} delta_lenient={deltas.get('accuracy_lenient')}"
        )
    totals = summary["compute"]["totals"]
    lines.append(
        f"compute: {totals['gpu_hours']} GPU-hour(s), {totals['estimated_cost_usd']} USD, "
        f"{len(summary['learning_curves'])} learning curve(s)"
    )
    if summary["warnings"]:
        lines.append(f"{len(summary['warnings'])} warning(s); see {output_dir / _REPORT_NAME} or summary.json")
    lines.append(f"wrote {output_dir / 'summary.json'}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Load the inputs, build the comparison and write both artifacts."""
    manifest = load_checkpoints_manifest(args.checkpoints)
    registry_entries = read_registry(args.registry) if args.registry is not None else []
    summary = build_summary(
        manifest,
        registry_entries=registry_entries,
        extra_eval_dirs=tuple(args.eval_dir or ()),
        base_name=args.base,
    )
    output_dir = Path(args.output_dir)
    write_summary_files(summary, output_dir)
    print(_console_summary(summary, output_dir))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the comparison and map a data/config error to exit code 2."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
