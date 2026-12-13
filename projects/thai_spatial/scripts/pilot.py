"""Bounded Thai + general collection pilot with a per-phase report.

    python -m scripts.pilot                    # run the phases of configs/data/pilot.yaml
    python -m scripts.pilot --dry-run          # print the resolved phases, no network or writes
    python -m scripts.pilot --limit-scale 0.05 # bounded smoke of the same plan

Each phase goes through the same plan/execute path as `scripts.collect`, so a
pilot is resumable: rerunning it into the same data root only adds images the
previous run had not already accepted or rejected. The report JSON records each
phase's manifest counts, license and rejection breakdown, elapsed time and
contact-sheet path, then the command prints the final table.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.collect import build_plan, execute_plan, plan_lines, resolve_data_root
from thai_spatial.config import ConfigError, ResolvedConfig, load_config
from thai_spatial.data.collectors.license import utc_now
from thai_spatial.paths import CONFIG_DIR, PROJECT_ROOT
from thai_spatial.schemas import CollectionManifest, ImageSource

DEFAULT_PILOT_CONFIG = CONFIG_DIR / "data" / "pilot.yaml"
DEFAULT_REPORT_PATH = "reports/pilot_report.json"
DEFAULT_CONTACT_SHEET_DIR = "reports/contact_sheets"
_TOP_LEVEL_KEYS = frozenset({"report", "contact_sheet_dir", "phases"})
_PHASE_KEYS = frozenset({"name", "source", "config", "limit", "domain"})


@dataclass(frozen=True, kw_only=True)
class PilotPhase:
    """One source/config/limit step of the pilot plan."""

    name: str
    source: ImageSource
    config_path: Path
    limit: int
    domain: str | None


@dataclass(frozen=True, kw_only=True)
class PilotPlan:
    """The parsed pilot config: its phases and the data-root-relative outputs."""

    config: ResolvedConfig
    phases: tuple[PilotPhase, ...]
    report_path: str
    contact_sheet_dir: str


@dataclass(frozen=True, kw_only=True)
class PhaseResult:
    """Outcome of one pilot phase; a phase whose source is unavailable is skipped."""

    phase: PilotPhase
    limit: int
    elapsed_seconds: float
    manifest: CollectionManifest | None = None
    manifest_path: Path | None = None
    contact_sheet_path: Path | None = None
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.phase.name,
            "source": self.phase.source.value,
            "config": str(self.phase.config_path),
            "domain": self.phase.domain,
            "limit": self.limit,
            "elapsed_seconds": self.elapsed_seconds,
        }
        if self.manifest is None:
            payload["skipped_reason"] = self.skipped_reason
            return payload
        payload.update(
            {
                "manifest": str(self.manifest_path) if self.manifest_path else None,
                "contact_sheet": str(self.contact_sheet_path) if self.contact_sheet_path else None,
                "counts": dict(self.manifest.counts),
                "bytes_accepted": self.manifest.bytes_accepted,
                "license_counts": dict(self.manifest.license_counts),
                "rejection_counts": dict(self.manifest.rejection_counts),
                "duration_seconds": self.manifest.duration_seconds,
                "errors": list(self.manifest.errors),
            }
        )
        return payload


def load_pilot_plan(path: str | Path) -> PilotPlan:
    """Load and validate a pilot config, resolving its phases against the project root."""
    resolved_path = Path(path).expanduser().resolve()
    if not resolved_path.is_file():
        raise ConfigError(f"pilot config not found: {resolved_path}")
    config = load_config(resolved_path)
    data = config.data
    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"{resolved_path}: unknown pilot config key(s): {unknown}")
    report_path = _relative_output(data.get("report", DEFAULT_REPORT_PATH), "report")
    contact_sheet_dir = _relative_output(data.get("contact_sheet_dir", DEFAULT_CONTACT_SHEET_DIR), "contact_sheet_dir")
    raw_phases = data.get("phases")
    if not isinstance(raw_phases, list) or not raw_phases:
        raise ConfigError(f"{resolved_path}: phases must be a non-empty list")
    phases = tuple(_parse_phase(entry, position, resolved_path) for position, entry in enumerate(raw_phases, start=1))
    return PilotPlan(config=config, phases=phases, report_path=report_path, contact_sheet_dir=contact_sheet_dir)


def _relative_output(value: object, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"pilot config {key} must be a non-empty path")
    if Path(value).is_absolute():
        raise ConfigError(f"pilot config {key} must be relative to the data root, got {value!r}")
    return value


def _parse_phase(entry: object, position: int, path: Path) -> PilotPhase:
    if not isinstance(entry, Mapping):
        raise ConfigError(f"{path}: phase {position} must be a mapping")
    unknown = sorted(set(entry) - _PHASE_KEYS)
    if unknown:
        raise ConfigError(f"{path}: phase {position} has unknown key(s): {unknown}")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ConfigError(f"{path}: phase {position} needs a non-empty name")
    if any(character in name for character in "/\\"):
        raise ConfigError(f"{path}: phase name {name!r} must be a plain directory name")
    raw_source = entry.get("source")
    if not isinstance(raw_source, str):
        raise ConfigError(f"{path}: phase {name!r} needs a source")
    try:
        source = ImageSource(raw_source)
    except ValueError as error:
        raise ConfigError(f"{path}: phase {name!r} has unknown source {raw_source!r}") from error
    raw_config = entry.get("config")
    if not isinstance(raw_config, str) or not raw_config:
        raise ConfigError(f"{path}: phase {name!r} needs a config path")
    config_path = Path(raw_config).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    limit = entry.get("limit")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ConfigError(f"{path}: phase {name!r} needs a positive integer limit")
    raw_domain = entry.get("domain")
    if raw_domain is not None and (not isinstance(raw_domain, str) or not raw_domain):
        raise ConfigError(f"{path}: phase {name!r} has an invalid domain override")
    return PilotPhase(name=name, source=source, config_path=config_path, limit=limit, domain=raw_domain)


def scaled_limit(limit: int, scale: float) -> int:
    """Return the bounded limit for one phase, never below one image."""
    if scale <= 0.0:
        raise ConfigError(f"--limit-scale must be positive, got {scale}")
    return max(1, math.ceil(limit * scale))


def run_phases(
    pilot: PilotPlan,
    *,
    data_root: str | Path | None,
    limit_scale: float,
    accept_opt_in: bool,
    run_id_prefix: str | None = None,
) -> tuple[list[PhaseResult], dict[str, Any]]:
    """Run every phase into the data root and write the pilot report; returns its payload."""
    root = resolve_data_root(data_root, create=True)
    prefix = run_id_prefix or f"pilot-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    results: list[PhaseResult] = []
    for phase in pilot.phases:
        phase_limit = scaled_limit(phase.limit, limit_scale)
        phase_started = time.monotonic()
        contact_sheet = root / pilot.contact_sheet_dir / f"{phase.name}.html"
        try:
            plan = build_plan(
                source=phase.source,
                config_path=phase.config_path,
                data_root=root,
                limit=phase_limit,
                accept_opt_in=accept_opt_in,
                run_id=f"{prefix}-{phase.name}",
                domain=phase.domain,
            )
            run = execute_plan(plan, contact_sheet=contact_sheet)
        except ConfigError as error:
            print(f"[{phase.name}] skipped: {error}")
            results.append(
                PhaseResult(
                    phase=phase,
                    limit=phase_limit,
                    elapsed_seconds=round(time.monotonic() - phase_started, 3),
                    skipped_reason=str(error),
                )
            )
            continue
        elapsed = round(time.monotonic() - phase_started, 3)
        results.append(
            PhaseResult(
                phase=phase,
                limit=phase_limit,
                elapsed_seconds=elapsed,
                manifest=run.manifest,
                manifest_path=run.manifest_path,
                contact_sheet_path=run.contact_sheet_path,
            )
        )
        print(f"[{phase.name}] accepted={run.manifest.counts.get('accepted', 0)} in {elapsed:.1f}s")
    finished = [result for result in results if result.manifest is not None]
    report: dict[str, Any] = {
        "created_at": utc_now(),
        "config": str(pilot.config.source),
        "config_hash": pilot.config.sha256,
        "data_root": str(root),
        "limit_scale": limit_scale,
        "accept_opt_in": accept_opt_in,
        "phases": [result.to_dict() for result in results],
        "totals": {
            "accepted": sum(result.manifest.counts.get("accepted", 0) for result in finished),
            "rejected": sum(sum(result.manifest.rejection_counts.values()) for result in finished),
            "bytes_accepted": sum(result.manifest.bytes_accepted for result in finished),
            "errors": sum(len(result.manifest.errors) for result in finished),
            "skipped_phases": len(results) - len(finished),
        },
    }
    report_path = root / pilot.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return results, report


def _print_table(results: list[PhaseResult], report: Mapping[str, Any]) -> None:
    header = f"{'phase':<22} {'source':<20} {'accepted':>8} {'rejected':>9} {'MiB':>8} {'elapsed':>9}  contact sheet"
    print(header)
    print("-" * len(header))
    for result in results:
        if result.manifest is None:
            print(f"{result.phase.name:<22} {result.phase.source.value:<20} {'skipped':>8}  {result.skipped_reason}")
            continue
        counts = result.manifest.counts
        print(
            f"{result.phase.name:<22} {result.phase.source.value:<20} {counts.get('accepted', 0):>8} "
            f"{sum(result.manifest.rejection_counts.values()):>9} {result.manifest.bytes_accepted / 1024**2:>8.1f} "
            f"{result.elapsed_seconds:>8.1f}s  {result.contact_sheet_path}"
        )
    totals = report["totals"]
    print("-" * len(header))
    print(
        f"{'total':<22} {'':<20} {totals['accepted']:>8} {totals['rejected']:>9} "
        f"{totals['bytes_accepted'] / 1024**2:>8.1f}"
    )
    print(f"report: {report['report_path']}")


def _print_dry_run(pilot: PilotPlan, *, limit_scale: float) -> None:
    total = 0
    for phase in pilot.phases:
        phase_limit = scaled_limit(phase.limit, limit_scale)
        total += phase_limit
        print(f"phase: {phase.name} (source {phase.source.value}, limit {phase_limit})")
        plan = build_plan(
            source=phase.source,
            config_path=phase.config_path,
            limit=phase_limit,
            domain=phase.domain,
            run_id=f"dry-run-{phase.name}",
            create_data_root=False,
        )
        for line in plan_lines(plan):
            print(f"  {line}")
    print(f"total planned images: {total}")


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for the bounded pilot."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.pilot",
        description="Run the bounded Thai+general collection pilot and write a per-phase report.",
    )
    parser.add_argument("--config", default=None, help="pilot config YAML (default: configs/data/pilot.yaml)")
    parser.add_argument("--data-root", default=None, help="writable data root (default: project data_store)")
    parser.add_argument("--limit-scale", type=float, default=1.0, help="scale every phase limit (bounded smoke)")
    parser.add_argument("--run-id", default=None, help="run id prefix shared by the phase manifests")
    parser.add_argument(
        "--accept-opt-in",
        action="store_true",
        help="admit CC BY-SA and aggregator-verified claims the policy marks as opt-in",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the resolved phases without a run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pilot CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    pilot_path = Path(args.config).expanduser() if args.config else DEFAULT_PILOT_CONFIG
    try:
        pilot = load_pilot_plan(pilot_path)
        if args.dry_run:
            _print_dry_run(pilot, limit_scale=args.limit_scale)
            return 0
        results, report = run_phases(
            pilot,
            data_root=args.data_root,
            limit_scale=args.limit_scale,
            accept_opt_in=args.accept_opt_in,
            run_id_prefix=args.run_id,
        )
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    _print_table(results, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
