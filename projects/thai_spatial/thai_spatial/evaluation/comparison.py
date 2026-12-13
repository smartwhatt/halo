"""Compare evaluated checkpoints and attribute their accuracy gains to training compute.

The comparison joins three inputs: evaluation output directories (each with `metrics.json`
and `run_record.json`), the Modal run registry (`registry.jsonl`, one finished stage per
line) and a checkpoints manifest that names each checkpoint, its evaluation directory or
directories and the experiment that trained it. It emits a checkpoint table with deltas
against a base row, per-slice deltas, learning curves recovered from the run directories'
`trainer_state/`, and compute totals with accuracy gain per GPU-hour and per USD.
Nothing here reads a clock, a model or the network, so the same inputs produce the same
summary and Markdown.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from thai_spatial.config import load_yaml
from thai_spatial.evaluation.metrics import percentile
from thai_spatial.evaluation.predictions import read_predictions

#: Schema version of the comparison summary.
SUMMARY_SCHEMA_VERSION = "experiment_summary/1.0"

#: Schema version of the checkpoints manifest this module accepts.
CHECKPOINTS_SCHEMA_VERSION = "checkpoints/1.0"

#: The slices whose accuracy is compared against the base checkpoint.
SLICE_KEYS: tuple[str, ...] = ("answer_type", "difficulty", "domain")

#: Overall metrics a checkpoint table carries and computes deltas for.
DELTA_METRICS: tuple[str, ...] = (
    "accuracy_strict",
    "accuracy_lenient",
    "compliance_rate",
    "thai_language_consistency_rate",
)

#: The directory the Modal driver copies trainer state into, under each run directory.
_TRAINER_STATE_DIR = "trainer_state"

_MANIFEST_KEYS = frozenset({"schema_version", "base", "checkpoints"})
_ENTRY_KEYS = frozenset({"name", "eval_dir", "eval_dirs", "experiment_id", "trainer_state"})
_REGISTRY_REQUIRED_KEYS = (
    "stage",
    "experiment_id",
    "started_at",
    "finished_at",
    "gpu_type",
    "gpu_count",
    "estimated_cost_usd",
    "run_dir",
)


@dataclass(frozen=True)
class EvalRun:
    """One evaluation output directory: its metrics, run record and completion lengths."""

    eval_dir: Path
    metrics: Mapping[str, Any] | None
    run_record: Mapping[str, Any] | None
    completion_chars: Mapping[str, float] | None
    missing: tuple[str, ...]


@dataclass(frozen=True)
class CheckpointSpec:
    """One checkpoint row of the manifest: its name, eval dirs and training experiment."""

    name: str
    eval_dirs: tuple[Path, ...]
    experiment_id: str | None
    trainer_states: tuple[Path, ...]


@dataclass(frozen=True)
class CheckpointsManifest:
    """The checkpoints manifest: the named checkpoints and the base row deltas use."""

    base: str | None
    checkpoints: tuple[CheckpointSpec, ...]


@dataclass(frozen=True)
class RegistryEntry:
    """One finished stage from the Modal run registry."""

    stage: str
    experiment_id: str
    gpu_type: str
    gpu_count: int
    started_at: datetime
    finished_at: datetime
    peak_gpu_memory_mib: float | None
    estimated_cost_usd: float
    run_dir: Path
    source_line: int

    @property
    def duration_seconds(self) -> float:
        """Wall-clock seconds the stage held its GPUs."""
        return (self.finished_at - self.started_at).total_seconds()

    @property
    def gpu_hours(self) -> float:
        """GPU-hours billed for this stage: wall-clock hours times the GPU count."""
        return self.duration_seconds * self.gpu_count / 3600.0


@dataclass(frozen=True)
class TrainingCurve:
    """The learning curve recovered from one checkpoint's `trainer_state.json`."""

    checkpoint: str
    step: int | None
    global_step: int | None
    loss: float | None
    eval_loss: float | None
    learning_rate: float | None
    points: tuple[dict[str, float], ...]


def _round(value: float) -> float:
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0.0 else rounded


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_mapping(name: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def _require_number(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return number


def _parse_timestamp(name: str, value: Any) -> datetime:
    text = _require_text(name, value)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} is not an ISO-8601 timestamp: {text!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must carry a timezone: {text!r}")
    return parsed


def _metric(metrics: Mapping[str, Any] | None, *path: str) -> float | None:
    """Read a numeric metric by key path; a missing key or a non-numeric value reads as `None`."""
    node: Any = metrics
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    if isinstance(node, bool) or not isinstance(node, int | float):
        return None
    return float(node)


def _delta(value: float | None, base: float | None) -> float | None:
    """The change vs the base checkpoint, or `None` when either side has no measurement."""
    if value is None or base is None:
        return None
    return _round(value - base)


def _lengths(values: Sequence[int]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    return {
        "p50": _round(percentile(ordered, 0.50)),
        "p90": _round(percentile(ordered, 0.90)),
        "max": _round(ordered[-1]),
    }


def _load_optional_mapping(path: Path) -> Mapping[str, Any] | None:
    """Load a JSON object, or return `None` when the file is absent; a malformed file raises."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return _require_mapping(str(path), payload)


def _completion_chars(eval_dir: Path) -> dict[str, float] | None:
    """Completion-length statistics from an eval directory's `predictions.jsonl`, when it has one."""
    predictions_path = eval_dir / "predictions.jsonl"
    if not predictions_path.is_file():
        return None
    predictions = read_predictions(predictions_path)
    return _lengths([len(prediction.completion) for prediction in predictions])


def load_eval_run(eval_dir: str | Path) -> EvalRun:
    """Read one evaluation output directory; a missing artifact is recorded, a malformed one raises."""
    directory = Path(eval_dir)
    missing: list[str] = []
    metrics = _load_optional_mapping(directory / "metrics.json")
    if metrics is None:
        missing.append("metrics.json")
    run_record = _load_optional_mapping(directory / "run_record.json")
    if run_record is None:
        missing.append("run_record.json")
    return EvalRun(
        eval_dir=directory,
        metrics=metrics,
        run_record=run_record,
        completion_chars=_completion_chars(directory),
        missing=tuple(missing),
    )


def read_registry(path: str | Path) -> list[RegistryEntry]:
    """Read the Modal run registry JSONL; a malformed line raises naming its line.

    A missing file raises, because the caller explicitly named it; an empty file is a
    campaign that has not recorded a run yet and reads as an empty list.
    """
    registry_path = Path(path)
    if not registry_path.is_file():
        raise ValueError(f"run registry not found: {registry_path}")
    entries: list[RegistryEntry] = []
    with registry_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            where = f"{registry_path}:{line_number}"
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where} is not valid JSON: {exc}") from exc
            data = _require_mapping(where, data)
            missing = [key for key in _REGISTRY_REQUIRED_KEYS if key not in data]
            if missing:
                raise ValueError(f"{where} is missing registry key(s) {missing}")
            gpu_count = data["gpu_count"]
            if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 0:
                raise ValueError(f"{where} has a non-negative-integer gpu_count")
            peak = data.get("peak_gpu_memory_mib")
            if peak is not None:
                peak = _require_number(f"{where} peak_gpu_memory_mib", peak, minimum=0.0)
            started_at = _parse_timestamp(f"{where} started_at", data["started_at"])
            finished_at = _parse_timestamp(f"{where} finished_at", data["finished_at"])
            if finished_at < started_at:
                raise ValueError(f"{where} finishes before it starts")
            entries.append(
                RegistryEntry(
                    stage=_require_text(f"{where} stage", data["stage"]),
                    experiment_id=_require_text(f"{where} experiment_id", data["experiment_id"]),
                    gpu_type=_require_text(f"{where} gpu_type", data["gpu_type"]),
                    gpu_count=gpu_count,
                    started_at=started_at,
                    finished_at=finished_at,
                    peak_gpu_memory_mib=peak,
                    estimated_cost_usd=_require_number(
                        f"{where} estimated_cost_usd", data["estimated_cost_usd"], minimum=0.0
                    ),
                    run_dir=Path(_require_text(f"{where} run_dir", data["run_dir"])),
                    source_line=line_number,
                )
            )
    return entries


def _resolve_path(base: Path, value: Any, where: str) -> Path:
    text = _require_text(where, value)
    candidate = Path(text)
    return candidate if candidate.is_absolute() else base / candidate


def _trainer_state_paths(base: Path, value: Any, where: str) -> tuple[Path, ...]:
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values:
        raise ValueError(f"{where} must be a path or a non-empty list of paths")
    return tuple(_resolve_path(base, item, f"{where} entry") for item in values)


def _checkpoint_spec(base: Path, entry: Any, where: str) -> CheckpointSpec:
    data = _require_mapping(where, entry)
    unknown = sorted(set(data) - _ENTRY_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}")
    name = _require_text(f"{where}.name", data.get("name"))
    single = data.get("eval_dir")
    multiple = data.get("eval_dirs")
    if (single is None) == (multiple is None):
        raise ValueError(f"{where} must have exactly one of eval_dir and eval_dirs")
    if single is not None:
        eval_dirs = (_resolve_path(base, single, f"{where}.eval_dir"),)
    else:
        if not isinstance(multiple, list) or not multiple:
            raise ValueError(f"{where}.eval_dirs must be a non-empty list of paths")
        eval_dirs = tuple(_resolve_path(base, item, f"{where}.eval_dirs entry") for item in multiple)
    experiment_id = data.get("experiment_id")
    if experiment_id is not None:
        experiment_id = _require_text(f"{where}.experiment_id", experiment_id)
    trainer_state = data.get("trainer_state")
    trainer_states = (
        () if trainer_state is None else _trainer_state_paths(base, trainer_state, f"{where}.trainer_state")
    )
    return CheckpointSpec(
        name=name,
        eval_dirs=eval_dirs,
        experiment_id=experiment_id,
        trainer_states=trainer_states,
    )


def load_checkpoints_manifest(path: str | Path) -> CheckpointsManifest:
    """Read the checkpoints manifest YAML/JSON; relative paths resolve against the manifest's directory."""
    manifest_path = Path(path)
    data = load_yaml(manifest_path)
    unknown = sorted(set(data) - _MANIFEST_KEYS)
    if unknown:
        raise ValueError(f"checkpoints manifest {manifest_path} has unknown key(s) {unknown}")
    version = data.get("schema_version")
    if version is not None and version != CHECKPOINTS_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoints manifest {manifest_path} names schema_version {version!r}, "
            f"expected {CHECKPOINTS_SCHEMA_VERSION!r}"
        )
    base_name = data.get("base")
    if base_name is not None:
        base_name = _require_text("checkpoints manifest base", base_name)
    raw_checkpoints = data.get("checkpoints")
    if not isinstance(raw_checkpoints, list) or not raw_checkpoints:
        raise ValueError(f"checkpoints manifest {manifest_path} must hold a non-empty checkpoints list")
    base = manifest_path.resolve().parent
    specs: list[CheckpointSpec] = []
    names: set[str] = set()
    eval_dirs: set[Path] = set()
    for index, entry in enumerate(raw_checkpoints):
        spec = _checkpoint_spec(base, entry, f"checkpoints[{index}]")
        if spec.name in names:
            raise ValueError(f"checkpoints manifest repeats checkpoint name {spec.name!r}")
        names.add(spec.name)
        for eval_dir in spec.eval_dirs:
            resolved = eval_dir.resolve()
            if resolved in eval_dirs:
                raise ValueError(f"checkpoints manifest evaluates {resolved} more than once")
            eval_dirs.add(resolved)
        specs.append(spec)
    return CheckpointsManifest(base=base_name, checkpoints=tuple(specs))


def _extra_specs(extra_eval_dirs: Sequence[str | Path], manifest: CheckpointsManifest) -> tuple[CheckpointSpec, ...]:
    """Turn bare `--eval-dir` arguments into checkpoint rows named after their directory."""
    names = {spec.name for spec in manifest.checkpoints}
    known_dirs = {eval_dir.resolve() for spec in manifest.checkpoints for eval_dir in spec.eval_dirs}
    specs: list[CheckpointSpec] = []
    for extra in extra_eval_dirs:
        directory = Path(extra)
        resolved = directory.resolve()
        if resolved in known_dirs:
            raise ValueError(f"eval directory {directory} is already named by the checkpoints manifest")
        name = directory.resolve().name or str(directory)
        if name in names:
            raise ValueError(f"eval directory {directory} derives the duplicate checkpoint name {name!r}")
        names.add(name)
        known_dirs.add(resolved)
        specs.append(CheckpointSpec(name=name, eval_dirs=(directory,), experiment_id=None, trainer_states=()))
    return tuple(specs)


def _aggregate_runs(runs: Sequence[EvalRun]) -> dict[str, Any]:
    """Average the overall metrics of one checkpoint's evaluation runs."""
    metrics = dict.fromkeys(DELTA_METRICS, None)
    for key in DELTA_METRICS:
        values = [
            value
            for value in (_metric(run.metrics, "overall", key) for run in runs if run.metrics is not None)
            if value is not None
        ]
        metrics[key] = _round(_mean(values)) if values else None
    joint_values = [
        value
        for value in (
            _metric(run.metrics, "overall", "joint_accuracy_and_compliance") for run in runs if run.metrics is not None
        )
        if value is not None
    ]
    metrics["joint_accuracy_and_compliance"] = _round(_mean(joint_values)) if joint_values else None
    num_rows = [
        value
        for value in (_metric(run.metrics, "overall", "num_rows") for run in runs if run.metrics is not None)
        if value is not None
    ]
    metrics["num_rows"] = _round(_mean(num_rows)) if num_rows else None
    return metrics


def _slice_values(runs: Sequence[EvalRun], slice_key: str) -> dict[str, float | None]:
    """Average each slice value's symbolic accuracy over the runs that recorded the slice."""
    collected: dict[str, list[float]] = {}
    for run in runs:
        if run.metrics is None:
            continue
        groups = run.metrics.get(f"by_{slice_key}")
        if not isinstance(groups, Mapping):
            continue
        for name, group in groups.items():
            if not isinstance(group, Mapping):
                continue
            value = _metric(group, "accuracy_strict")
            if value is not None:
                collected.setdefault(str(name), []).append(value)
    means: dict[str, float | None] = {}
    for name in sorted(collected):
        mean = _mean(collected[name])
        means[name] = _round(mean) if mean is not None else None
    return means


def _slices(runs: Sequence[EvalRun]) -> dict[str, dict[str, float | None]]:
    """The checkpoint's averaged accuracy per slice value, for every comparison slice."""
    return {slice_key: _slice_values(runs, slice_key) for slice_key in SLICE_KEYS}


def _aggregate_completion_chars(runs: Sequence[EvalRun]) -> dict[str, float] | None:
    per_run = [run.completion_chars for run in runs if run.completion_chars is not None]
    if not per_run:
        return None
    return {
        key: _round(_mean([entry[key] for entry in per_run]))
        for key in ("p50", "p90", "max")
        if all(key in entry for entry in per_run)
    }


def _model_and_seeds(runs: Sequence[EvalRun]) -> tuple[str | None, list[int]]:
    models: list[str] = []
    seeds: set[int] = set()
    for run in runs:
        record = run.run_record
        if record is None:
            continue
        model = record.get("model")
        if isinstance(model, Mapping):
            model_id = model.get("id")
            if isinstance(model_id, str) and model_id:
                models.append(model_id)
        seed = record.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool):
            seeds.add(seed)
    return (models[0] if models else None), sorted(seeds)


def _eval_data_versions(runs: Sequence[EvalRun]) -> list[str]:
    versions = set()
    for run in runs:
        if run.run_record is None:
            continue
        version = run.run_record.get("eval_data_version")
        if isinstance(version, str) and version:
            versions.add(version)
    return sorted(versions)


def _compute_stats(entries: Sequence[RegistryEntry]) -> dict[str, Any]:
    """Wall-clock GPU-hours, estimated USD and peak GPU memory of a set of registry stages."""
    ordered = sorted(entries, key=lambda entry: (entry.started_at, entry.stage, str(entry.run_dir)))
    stages: dict[str, list[RegistryEntry]] = {}
    for entry in ordered:
        stages.setdefault(entry.stage, []).append(entry)
    peaks = [entry.peak_gpu_memory_mib for entry in ordered if entry.peak_gpu_memory_mib is not None]
    return {
        "runs": len(ordered),
        "gpu_hours": _round(sum(entry.gpu_hours for entry in ordered)),
        "estimated_cost_usd": _round(sum(entry.estimated_cost_usd for entry in ordered)),
        "peak_gpu_memory_mib": _round(max(peaks)) if peaks else None,
        "gpu_types": sorted({entry.gpu_type for entry in ordered}),
        "stages": {
            stage: {
                "runs": len(stage_entries),
                "gpu_hours": _round(sum(entry.gpu_hours for entry in stage_entries)),
                "estimated_cost_usd": _round(sum(entry.estimated_cost_usd for entry in stage_entries)),
                "peak_gpu_memory_mib": _round(
                    max(
                        entry.peak_gpu_memory_mib
                        for entry in stage_entries
                        if entry.peak_gpu_memory_mib is not None
                    )
                )
                if any(entry.peak_gpu_memory_mib is not None for entry in stage_entries)
                else None,
            }
            for stage, stage_entries in sorted(stages.items())
        },
    }


def _efficiency(deltas: Mapping[str, float | None] | None, compute: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Accuracy gain per GPU-hour and per USD, for the strict and lenient accuracy columns."""
    if deltas is None or compute is None:
        return None
    gpu_hours = compute["gpu_hours"]
    cost = compute["estimated_cost_usd"]
    result: dict[str, Any] = {}
    for mode in ("strict", "lenient"):
        gain = deltas.get(f"accuracy_{mode}")
        result[f"accuracy_gain_{mode}_per_gpu_hour"] = (
            _round(gain / gpu_hours) if gain is not None and gpu_hours > 0.0 else None
        )
        result[f"accuracy_gain_{mode}_per_usd"] = _round(gain / cost) if gain is not None and cost > 0.0 else None
    return result


def _checkpoint_report(
    spec: CheckpointSpec,
    runs: Sequence[EvalRun],
    *,
    base_metrics: Mapping[str, Any] | None,
    base_slices: Mapping[str, Mapping[str, float | None]],
    compute: Mapping[str, Any] | None,
    is_base: bool,
) -> dict[str, Any]:
    """Build one checkpoint table row, with its deltas, slices, compute and efficiency."""
    metrics = _aggregate_runs(runs)
    missing = sorted({item for run in runs for item in run.missing})
    deltas = None
    if not is_base and base_metrics is not None:
        deltas = {key: _delta(metrics[key], base_metrics[key]) for key in DELTA_METRICS}
    slices = _slices(runs)
    slice_deltas: dict[str, dict[str, float | None]] | None = None
    if not is_base and base_slices:
        slice_deltas = {}
        for slice_key in SLICE_KEYS:
            base_values = base_slices.get(slice_key, {})
            values = sorted(set(base_values) | set(slices[slice_key]))
            slice_deltas[slice_key] = {
                str(value): _delta(slices[slice_key].get(value), base_values.get(value)) for value in values
            }
    model, seeds = _model_and_seeds(runs)
    return {
        "name": spec.name,
        "is_base": is_base,
        "experiment_id": spec.experiment_id,
        "eval_dirs": [str(eval_dir) for eval_dir in spec.eval_dirs],
        "num_runs": len(runs),
        "num_missing_artifacts": len(missing),
        "missing": missing,
        "model": model,
        "seeds": seeds,
        "metrics": metrics,
        "deltas": deltas,
        "slices": {
            slice_key: {
                "values": values,
                "deltas": None if slice_deltas is None else slice_deltas[slice_key],
            }
            for slice_key, values in slices.items()
        },
        "completion_chars": _aggregate_completion_chars(runs),
        "compute": compute,
        "efficiency": _efficiency(deltas, compute),
    }


def _checkpoint_step(name: str) -> int | None:
    prefix = "checkpoint-"
    if not name.startswith(prefix):
        return None
    suffix = name[len(prefix) :]
    return int(suffix) if suffix.isdigit() else None


def read_training_curve(state_path: str | Path) -> TrainingCurve:
    """Read one Halo `trainer_state.json` into its final values and per-step curve points.

    HF Trainer logs a step's loss and its evaluation as separate `log_history` entries, so
    entries sharing a step merge into one point; a later non-null value wins. The
    checkpoint is named by the directory holding the state (`checkpoint-500`).
    """
    path = Path(state_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read trainer state {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    state = _require_mapping(str(path), payload)
    history = state.get("log_history", [])
    if not isinstance(history, list):
        raise ValueError(f"{path}: log_history must be a list")
    points: dict[int, dict[str, float]] = {}
    for index, entry in enumerate(history):
        record = _require_mapping(f"{path}: log_history[{index}]", entry)
        step = record.get("step")
        if step is None:
            continue
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"{path}: log_history[{index}].step must be a non-negative integer")
        point = points.setdefault(step, {"step": float(step)})
        for key in ("loss", "eval_loss", "learning_rate"):
            value = record.get(key)
            if value is None:
                continue
            point[key] = _require_number(f"{path}: log_history[{index}].{key}", value)
    global_step = state.get("global_step")
    if global_step is not None and (isinstance(global_step, bool) or not isinstance(global_step, int)):
        raise ValueError(f"{path}: global_step must be an integer")
    checkpoint = path.resolve().parent.name
    ordered = tuple(points[step] for step in sorted(points))
    last = ordered[-1] if ordered else {}
    directory_step = _checkpoint_step(checkpoint)
    step = directory_step if directory_step is not None else (int(last["step"]) if "step" in last else None)
    return TrainingCurve(
        checkpoint=checkpoint,
        step=step,
        global_step=global_step,
        loss=last.get("loss"),
        eval_loss=last.get("eval_loss"),
        learning_rate=last.get("learning_rate"),
        points=tuple({key: _round(value) for key, value in point.items()} for point in ordered),
    )


def _trainer_state_files(path: Path) -> list[Path]:
    """The trainer-state files one explicit manifest path names: a state file or a checkpoint directory."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"trainer_state path {path} does not exist")
    if (path / "trainer_state.json").is_file():
        return [path / "trainer_state.json"]
    files = sorted(path.glob("checkpoint-*/trainer_state.json"))
    if not files:
        raise ValueError(f"trainer_state path {path} holds no checkpoint-*/trainer_state.json")
    return files


def _learning_curves(
    specs: Sequence[CheckpointSpec],
    entries_by_experiment: Mapping[str, Sequence[RegistryEntry]],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Recover one learning curve per experiment from the run directories' trainer state."""
    sources: dict[str, list[Path]] = {}
    warnings: list[str] = []
    for spec in specs:
        subject = spec.experiment_id or f"checkpoint:{spec.name}"
        for trainer_state in spec.trainer_states:
            sources.setdefault(subject, []).extend(_trainer_state_files(trainer_state))
    for experiment_id in sorted(entries_by_experiment):
        for entry in entries_by_experiment[experiment_id]:
            state_directory = entry.run_dir / _TRAINER_STATE_DIR
            if not state_directory.is_dir():
                continue
            files = sorted(state_directory.glob("checkpoint-*/trainer_state.json"))
            if files:
                sources.setdefault(experiment_id, []).extend(files)
    curves: dict[str, list[dict[str, Any]]] = {}
    for subject in sorted(sources):
        curves_by_checkpoint: dict[str, TrainingCurve] = {}
        for state_file in sorted(sources[subject], key=lambda path: str(path)):
            curve = read_training_curve(state_file)
            curves_by_checkpoint.setdefault(curve.checkpoint, curve)
        if not curves_by_checkpoint:
            warnings.append(f"no trainer_state.json was found for {subject!r}; its learning curve is missing")
            continue
        ordered = sorted(
            curves_by_checkpoint.values(),
            key=lambda curve: (curve.step is None, curve.step or 0, curve.checkpoint),
        )
        curves[subject] = [
            {
                "checkpoint": curve.checkpoint,
                "step": curve.step,
                "global_step": curve.global_step,
                "loss": curve.loss,
                "eval_loss": curve.eval_loss,
                "learning_rate": curve.learning_rate,
                "points": [dict(point) for point in curve.points],
            }
            for curve in ordered
        ]
    return curves, warnings


def _eval_versions_by_checkpoint(runs_by_name: Mapping[str, Sequence[EvalRun]]) -> list[str]:
    """Every distinct eval data version across all checkpoint runs, sorted."""
    return sorted(
        {version for runs in runs_by_name.values() for run in runs for version in _eval_data_versions([run])}
    )


def _checkpoint_reports(
    specs: Sequence[CheckpointSpec],
    runs_by_name: Mapping[str, list[EvalRun]],
    entries_by_experiment: Mapping[str, Sequence[RegistryEntry]],
    *,
    base_name: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build every checkpoint row, in manifest order, plus the completeness warnings."""
    warnings: list[str] = []
    for spec in specs:
        if spec.experiment_id is None:
            warnings.append(
                f"checkpoint {spec.name!r} names no experiment_id; its compute and learning curve are not attributed"
            )
        elif spec.experiment_id not in entries_by_experiment:
            warnings.append(
                f"checkpoint {spec.name!r} names experiment {spec.experiment_id!r}, "
                "which the run registry does not hold"
            )
        for run in runs_by_name.get(spec.name, ()):
            if run.missing:
                warnings.append(
                    f"checkpoint {spec.name!r} eval directory {run.eval_dir} is missing {', '.join(run.missing)}"
                )
    versions = _eval_versions_by_checkpoint(runs_by_name)
    if len(versions) > 1:
        warnings.append(
            "checkpoints were evaluated on different eval data versions; their accuracies are not directly "
            "comparable: " + ", ".join(versions)
        )
    base_runs = runs_by_name[base_name]
    base_metrics = _aggregate_runs(base_runs)
    base_slices = _slices(base_runs)
    compute_by_experiment = {
        experiment_id: _compute_stats(entries) for experiment_id, entries in entries_by_experiment.items()
    }
    reports = [
        _checkpoint_report(
            spec,
            runs_by_name[spec.name],
            base_metrics=base_metrics,
            base_slices=base_slices,
            compute=None if spec.experiment_id is None else compute_by_experiment.get(spec.experiment_id),
            is_base=spec.name == base_name,
        )
        for spec in specs
    ]
    return reports, warnings


def build_summary(
    manifest: CheckpointsManifest,
    *,
    registry_entries: Sequence[RegistryEntry] = (),
    extra_eval_dirs: Sequence[str | Path] = (),
    base_name: str | None = None,
) -> dict[str, Any]:
    """Compare every checkpoint of the manifest against its base and total the campaign's compute.

    Each checkpoint may hold one evaluation run or several (seeds of the same checkpoint);
    the reported metric is their mean. Missing `metrics.json`/`run_record.json` files are
    recorded in the row and the warnings instead of aborting the report, so a half-finished
    campaign still summarises; a malformed artifact raises. `base_name` overrides the
    manifest's `base`, which names the checkpoint every delta is measured from.
    """
    specs = (*manifest.checkpoints, *_extra_specs(extra_eval_dirs, manifest))
    resolved_base = base_name if base_name is not None else manifest.base
    if resolved_base is None:
        raise ValueError("neither the checkpoints manifest nor --base names the base checkpoint")
    names = {spec.name for spec in specs}
    if resolved_base not in names:
        raise ValueError(f"the base checkpoint {resolved_base!r} is not one of the named checkpoints {sorted(names)}")
    runs_by_name = {spec.name: [load_eval_run(eval_dir) for eval_dir in spec.eval_dirs] for spec in specs}
    entries_by_experiment: dict[str, list[RegistryEntry]] = {}
    for entry in registry_entries:
        entries_by_experiment.setdefault(entry.experiment_id, []).append(entry)
    reports, warnings = _checkpoint_reports(specs, runs_by_name, entries_by_experiment, base_name=resolved_base)
    attributed = {spec.experiment_id for spec in specs if spec.experiment_id is not None}
    attributed_entries = {
        experiment_id: entries
        for experiment_id, entries in entries_by_experiment.items()
        if experiment_id in attributed
    }
    curves, curve_warnings = _learning_curves(specs, attributed_entries)
    warnings.extend(curve_warnings)
    matched_entries = [
        entry
        for experiment_id, entries in entries_by_experiment.items()
        if experiment_id in attributed
        for entry in entries
    ]
    unmatched = sum(1 for entry in registry_entries if entry.experiment_id not in attributed)
    if unmatched:
        warnings.append(
            f"{unmatched} run registry entry(ies) belong to no named checkpoint experiment and are ignored"
        )
    if not matched_entries:
        warnings.append("no run registry entry matches a named checkpoint experiment; compute totals are empty")
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "base": resolved_base,
        "checkpoints": reports,
        "learning_curves": curves,
        "eval_data_versions": _eval_versions_by_checkpoint(runs_by_name),
        "compute": {
            "by_experiment": {
                experiment_id: _compute_stats(entries)
                for experiment_id, entries in sorted(entries_by_experiment.items())
                if experiment_id in attributed
            },
            "totals": _compute_stats(matched_entries),
            "unmatched_runs": unmatched,
        },
        "warnings": sorted(set(warnings)),
    }


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _format_number(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _format_cost(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _checkpoint_table(summary: Mapping[str, Any]) -> list[str]:
    lines = [
        "| checkpoint | model | seeds | accuracy strict | delta strict | accuracy lenient | delta lenient "
        "| compliance | Thai consistency | completion chars p50 | GPU peak MiB | GPU hours | cost USD |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for checkpoint in summary["checkpoints"]:
        metrics = checkpoint["metrics"]
        deltas = checkpoint["deltas"]
        compute = checkpoint["compute"] or {}
        completion = checkpoint["completion_chars"] or {}
        is_base = checkpoint["is_base"]
        lines.append(
            "| {name} | {model} | {seeds} | {strict} | {delta_strict} | {lenient} | {delta_lenient} "
            "| {compliance} | {thai} | {chars} | {peak} | {hours} | {cost} |".format(
                name=checkpoint["name"],
                model=checkpoint["model"] or "n/a",
                seeds=",".join(str(seed) for seed in checkpoint["seeds"]) or "n/a",
                strict=_format_rate(metrics["accuracy_strict"]),
                delta_strict="base"
                if is_base
                else _format_delta(None if deltas is None else deltas["accuracy_strict"]),
                lenient=_format_rate(metrics["accuracy_lenient"]),
                delta_lenient="base"
                if is_base
                else _format_delta(None if deltas is None else deltas["accuracy_lenient"]),
                compliance=_format_rate(metrics["compliance_rate"]),
                thai=_format_rate(metrics["thai_language_consistency_rate"]),
                chars=_format_number(completion.get("p50")),
                peak=_format_number(compute.get("peak_gpu_memory_mib"), 0),
                hours=_format_number(compute.get("gpu_hours"), 4),
                cost=_format_cost(compute.get("estimated_cost_usd")),
            )
        )
    return lines


def _slice_tables(summary: Mapping[str, Any]) -> list[str]:
    checkpoints = summary["checkpoints"]
    lines: list[str] = []
    for slice_key in SLICE_KEYS:
        lines.extend(["", f"### Accuracy delta vs base by {slice_key}", ""])
        targets = [checkpoint for checkpoint in checkpoints if not checkpoint["is_base"]]
        if not targets:
            lines.append("No non-base checkpoint to compare.")
            continue
        values = sorted(
            {value for checkpoint in checkpoints for value in checkpoint["slices"][slice_key]["values"]}
        )
        if not values:
            lines.append("No slice values were recorded.")
            continue
        lines.append("| " + " | ".join([slice_key, *(checkpoint["name"] for checkpoint in targets)]) + " |")
        lines.append("|" + "---|" * (len(targets) + 1))
        for value in values:
            cells = []
            for checkpoint in targets:
                deltas = checkpoint["slices"][slice_key]["deltas"] or {}
                cells.append(_format_delta(deltas.get(value)))
            lines.append("| " + " | ".join([value if value else "unknown", *cells]) + " |")
    return lines


def _learning_curve_tables(summary: Mapping[str, Any]) -> list[str]:
    curves = summary["learning_curves"]
    lines = ["", "## Learning curves", ""]
    if not curves:
        lines.append("No `trainer_state.json` was found under the run directories.")
        return lines
    for subject in sorted(curves):
        lines.extend(
            [
                f"### {subject}",
                "",
                "| checkpoint | step | loss | eval_loss | learning rate |",
                "|---|---|---|---|---|",
            ]
        )
        for curve in curves[subject]:
            lines.append(
                "| {checkpoint} | {step} | {loss} | {eval_loss} | {rate} |".format(
                    checkpoint=curve["checkpoint"],
                    step="n/a" if curve["step"] is None else curve["step"],
                    loss=_format_number(curve["loss"], 4),
                    eval_loss=_format_number(curve["eval_loss"], 4),
                    rate="n/a" if curve["learning_rate"] is None else f"{curve['learning_rate']:.3g}",
                )
            )
        lines.append("")
    return lines


def _compute_tables(summary: Mapping[str, Any]) -> list[str]:
    compute = summary["compute"]
    lines = ["", "## Compute", ""]
    if not compute["by_experiment"]:
        lines.append("No run registry entries matched the named checkpoint experiments.")
        return lines
    lines.extend(
        [
            "| experiment | runs | stages | GPU hours | cost USD | GPU peak MiB | GPU types |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for experiment_id, stats in compute["by_experiment"].items():
        lines.append(
            "| {experiment} | {runs} | {stages} | {hours} | {cost} | {peak} | {types} |".format(
                experiment=experiment_id,
                runs=stats["runs"],
                stages=", ".join(stats["stages"]),
                hours=_format_number(stats["gpu_hours"], 4),
                cost=_format_cost(stats["estimated_cost_usd"]),
                peak=_format_number(stats["peak_gpu_memory_mib"], 0),
                types=", ".join(stats["gpu_types"]),
            )
        )
    totals = compute["totals"]
    lines.append(
        "| **total** | {runs} | | {hours} | {cost} | {peak} | {types} |".format(
            runs=totals["runs"],
            hours=_format_number(totals["gpu_hours"], 4),
            cost=_format_cost(totals["estimated_cost_usd"]),
            peak=_format_number(totals["peak_gpu_memory_mib"], 0),
            types=", ".join(totals["gpu_types"]),
        )
    )
    lines.extend(
        [
            "",
            "### Accuracy gain per compute",
            "",
            "| checkpoint | delta strict | delta lenient | accuracy gain strict / GPU-hour "
            "| accuracy gain strict / USD | accuracy gain lenient / GPU-hour | accuracy gain lenient / USD |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for checkpoint in summary["checkpoints"]:
        efficiency = checkpoint["efficiency"]
        deltas = checkpoint["deltas"]
        if checkpoint["is_base"] or efficiency is None:
            continue
        lines.append(
            "| {name} | {delta_strict} | {delta_lenient} | {strict_hour} | {strict_usd} "
            "| {lenient_hour} | {lenient_usd} |".format(
                name=checkpoint["name"],
                delta_strict=_format_delta(None if deltas is None else deltas["accuracy_strict"]),
                delta_lenient=_format_delta(None if deltas is None else deltas["accuracy_lenient"]),
                strict_hour=_format_ratio(efficiency["accuracy_gain_strict_per_gpu_hour"]),
                strict_usd=_format_ratio(efficiency["accuracy_gain_strict_per_usd"]),
                lenient_hour=_format_ratio(efficiency["accuracy_gain_lenient_per_gpu_hour"]),
                lenient_usd=_format_ratio(efficiency["accuracy_gain_lenient_per_usd"]),
            )
        )
    return lines


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render the summary as the Markdown report: checkpoint, slice-delta, curve and compute tables."""
    lines = [
        "# Experiment comparison",
        "",
        f"Base checkpoint: `{summary['base']}`. Deltas are accuracy differences against that row.",
        "",
        "## Checkpoints",
        "",
        *_checkpoint_table(summary),
        *_slice_tables(summary),
        *_learning_curve_tables(summary),
        *_compute_tables(summary),
    ]
    if summary["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in summary["warnings"])
    return "\n".join(lines) + "\n"


def write_summary_files(summary: Mapping[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write `summary.json` and `experiments.md` into `output_dir`; return both paths."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path = directory / "experiments.md"
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return summary_path, markdown_path

