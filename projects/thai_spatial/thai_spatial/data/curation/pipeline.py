"""Deterministic curation of the Thai reasoning SFT mixture.

One run reads the selected sources at their pinned revisions, applies the quality
filters in a fixed order, removes duplicate and benchmark questions, trims traces
to the token budget, samples the accepted rows with the run seed, and writes the two
JSONL outputs plus the manifest that accounts for every source, filter and trim.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from thai_spatial.data.curation.answers import (
    ANSWER_STYLE_FINAL_LINE,
    find_delimiter_issue,
    find_final_answer,
    find_format_issue,
    render_assistant_content,
    split_final_line,
)
from thai_spatial.data.curation.dedup import BenchmarkMatcher, QuestionDedup, find_provenance_match
from thai_spatial.data.curation.filters import (
    FilterConfig,
    Rejection,
    find_reasoning_rejection,
    find_replay_rejection,
)
from thai_spatial.data.curation.sources import (
    COMPATIBLE_LICENSES,
    ROLE_REASONING,
    ROLE_REPLAY,
    SOURCES,
    SourceRecord,
    SourceSpec,
    build_source_record,
    is_upstream_allowed,
    iter_source_rows,
    license_verdict,
    resolve_source_files,
)
from thai_spatial.data.curation.trace_budget import TraceBudget, resolve_budgeted_trace
from thai_spatial.rewards.extraction import ExtractionConfig

REASONING_SPLIT = ROLE_REASONING
REPLAY_SPLIT = ROLE_REPLAY

REASONING_FILE = "thai_reasoning.jsonl"
REPLAY_FILE = "thai_replay.jsonl"
MANIFEST_FILE = "curation_manifest.json"

MANIFEST_SCHEMA = "thai_reasoning_sft_curation/1.0"

#: Rejection examples kept per source, role and reason for the manifest audit trail.
MAX_REJECTION_EXAMPLES = 3

_MESSAGE_ROLES = ("user", "assistant")


class CurationError(ValueError):
    """A run's inputs or a built SFT row break the curation contract."""


@dataclass(frozen=True)
class ReasoningCandidate:
    """One source row that may become a reasoning row: its question, trace and extracted answer."""

    source_id: str
    row_index: int
    question: str
    trace: str | None
    answer: str | None
    answer_method: str | None

    @property
    def row_id(self) -> str:
        """Stable traceable id: `<source-id>:<0-based row index across the source's files>`."""
        return f"{self.source_id}:{self.row_index}"


@dataclass(frozen=True)
class ReplayCandidate:
    """One source row that may become an instruction replay row: question and natural answer."""

    source_id: str
    row_index: int
    question: str
    assistant: str | None

    @property
    def row_id(self) -> str:
        """Stable traceable id: `<source-id>:<0-based row index across the source's files>`."""
        return f"{self.source_id}:{self.row_index}"


@dataclass
class RoleAccounting:
    """Counts for one role of one source, from scanned row to selected output row."""

    input_rows: int = 0
    accepted: int = 0
    deduplicated: int = 0
    trimmed: int = 0
    dropped_over_budget: int = 0
    selected: int = 0
    rejections: Counter[str] = field(default_factory=Counter)
    rejection_examples: dict[str, list[dict[str, str]]] = field(default_factory=lambda: defaultdict(list))

    def note_rejection(self, rejection: Rejection, row_id: str, detail: str) -> None:
        """Count one rejection and keep a bounded example per reason."""
        reason = rejection.value
        self.rejections[reason] += 1
        examples = self.rejection_examples[reason]
        if len(examples) < MAX_REJECTION_EXAMPLES:
            examples.append({"row_id": row_id, "detail": detail})

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe accounting for the manifest."""
        return {
            "input_rows": self.input_rows,
            "accepted": self.accepted,
            "deduplicated": self.deduplicated,
            "trimmed": self.trimmed,
            "dropped_over_budget": self.dropped_over_budget,
            "selected": self.selected,
            "rejections": dict(sorted(self.rejections.items())),
            "rejection_examples": {
                reason: list(examples) for reason, examples in sorted(self.rejection_examples.items())
            },
        }


@dataclass
class SourceAccounting:
    """One source's manifest entry: its pinned facts, scan coverage and per-role accounting."""

    spec: SourceSpec
    selected_by_run: bool
    included: bool
    exclusion_reasons: list[str]
    license_override: bool = False
    files: list[dict[str, Any]] = field(default_factory=list)
    scanned_rows: int = 0
    roles: dict[str, RoleAccounting] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe source entry for the manifest."""
        return {
            "source_id": self.spec.source_id,
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "license": self.spec.license,
            "license_evidence": self.spec.license_evidence,
            "license_compatible": license_verdict(self.spec).compatible,
            "license_override": self.license_override,
            "gated": self.spec.gated,
            "declared_rows": self.spec.declared_rows,
            "declared_rows_note": self.spec.declared_rows_note,
            "note": self.spec.note,
            "selected_by_run": self.selected_by_run,
            "included": self.included,
            "exclusion_reasons": list(self.exclusion_reasons),
            "scanned_rows": self.scanned_rows,
            "files": [dict(record) for record in self.files],
            "role_accounting": {role: accounting.to_dict() for role, accounting in sorted(self.roles.items())},
        }


@dataclass(frozen=True)
class CurationConfig:
    """Every run setting the curation reads; nothing above this dataclass hardcodes one."""

    source_root: Path
    output_dir: Path
    reasoning_sources: tuple[str, ...]
    replay_sources: tuple[str, ...]
    revisions: Mapping[str, str]
    max_reasoning_rows: int
    max_replay_rows: int
    seed: int
    extraction: ExtractionConfig
    filters: FilterConfig = field(default_factory=FilterConfig)
    budget: TraceBudget = field(default_factory=TraceBudget)
    benchmark_references: tuple[tuple[str, Path], ...] = ()
    source_files: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    allowed_sources: frozenset[str] = frozenset()
    answer_format_source: str = ""
    answer_format_sha256: str | None = None

    def __post_init__(self) -> None:
        selected = tuple(dict.fromkeys((*self.reasoning_sources, *self.replay_sources)))
        if not selected:
            raise CurationError("a run needs at least one reasoning source or one replay source")
        if len(set(self.reasoning_sources)) != len(self.reasoning_sources):
            raise CurationError("a reasoning source may appear only once")
        if len(set(self.replay_sources)) != len(self.replay_sources):
            raise CurationError("a replay source may appear only once")
        for source_id in selected:
            if source_id not in SOURCES:
                raise CurationError(f"unknown source {source_id!r}; known sources are {sorted(SOURCES)}")
            if source_id not in self.revisions:
                raise CurationError(f"source {source_id!r} has no pinned revision for this run")
            if self.revisions[source_id] != SOURCES[source_id].revision:
                raise CurationError(
                    f"source {source_id!r} was assessed at revision {SOURCES[source_id].revision}, "
                    f"not {self.revisions[source_id]}"
                )
        for source_id, patterns in self.source_files.items():
            if source_id not in SOURCES:
                raise CurationError(f"unknown source {source_id!r} in a file-pattern override")
            if not patterns:
                raise CurationError(f"source {source_id!r} has an empty file-pattern override")
        for source_id in self.allowed_sources:
            if source_id not in SOURCES:
                raise CurationError(f"unknown source {source_id!r} in a licence override")
        if self.max_reasoning_rows < 0 or self.max_replay_rows < 0:
            raise CurationError("row targets must not be negative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise CurationError("seed must be an integer")


@dataclass
class Curation:
    """A finished run before its files are written: rows in output order and the manifest body."""

    reasoning_rows: list[dict[str, Any]]
    replay_rows: list[dict[str, Any]]
    reasoning_row_ids: list[str]
    replay_row_ids: list[str]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class SourceScan:
    """One scanned source: its accounting and the accepted candidates of each role it was scanned for."""

    accounting: SourceAccounting
    candidates: Mapping[str, list[Any]]


def run_curation(config: CurationConfig) -> Curation:
    """Scan, filter, deduplicate, trim and sample the selected sources into the two row lists."""
    benchmark, reference_records = load_benchmark_references(config.benchmark_references)
    scan_order = _scan_order(config)
    scans: dict[str, SourceScan] = {}
    for source_id in scan_order:
        scan_roles = frozenset(
            role
            for role, sources in ((ROLE_REASONING, config.reasoning_sources), (ROLE_REPLAY, config.replay_sources))
            if source_id in sources
        )
        spec = SOURCES[source_id]
        verdict = license_verdict(spec)
        accounting = SourceAccounting(
            spec=spec,
            selected_by_run=True,
            included=verdict.compatible or source_id in config.allowed_sources,
            exclusion_reasons=list(verdict.reasons),
            license_override=not verdict.compatible and source_id in config.allowed_sources,
            roles={role: RoleAccounting() for role in sorted(scan_roles)},
        )
        if accounting.included:
            accounting.files, accounting.scanned_rows, candidates = _scan_source(
                spec, scan_roles, config, benchmark, accounting.roles
            )
            scans[source_id] = SourceScan(accounting=accounting, candidates=candidates)
        else:
            scans[source_id] = SourceScan(accounting=accounting, candidates={role: [] for role in scan_roles})

    reasoning_candidates = _collect_candidates(config.reasoning_sources, scans, ROLE_REASONING, ReasoningCandidate)
    replay_candidates = _collect_candidates(config.replay_sources, scans, ROLE_REPLAY, ReplayCandidate)

    reasoning_candidates = _deduplicate(reasoning_candidates, scans, ROLE_REASONING)
    replay_candidates = _deduplicate(replay_candidates, scans, ROLE_REPLAY)

    reasoning_candidates, tokens_before, tokens_after = _budget_traces(reasoning_candidates, config, scans)
    reasoning_selected = _seeded_sample(reasoning_candidates, config.max_reasoning_rows, config.seed, ROLE_REASONING)
    replay_selected = _seeded_sample(replay_candidates, config.max_replay_rows, config.seed, ROLE_REPLAY)

    reasoning_rows, reasoning_row_ids = _build_reasoning_rows(reasoning_selected, config, scans)
    replay_rows, replay_row_ids = _build_replay_rows(replay_selected, config, scans)

    manifest = _build_manifest(
        config=config,
        scans=scans,
        reference_records=reference_records,
        reasoning_candidates=reasoning_candidates,
        replay_candidates=replay_candidates,
        tokens_before=tokens_before,
        tokens_after_by_row_id=tokens_after,
        reasoning_selected=reasoning_selected,
        replay_selected=replay_selected,
        reasoning_rows=reasoning_rows,
        replay_rows=replay_rows,
        reasoning_row_ids=reasoning_row_ids,
        replay_row_ids=replay_row_ids,
    )
    return Curation(
        reasoning_rows=reasoning_rows,
        replay_rows=replay_rows,
        reasoning_row_ids=reasoning_row_ids,
        replay_row_ids=replay_row_ids,
        manifest=manifest,
    )


def load_benchmark_references(entries: Sequence[tuple[str, Path]]) -> tuple[BenchmarkMatcher, list[dict[str, Any]]]:
    """Load `name=path` benchmark question files into a matcher and the manifest's reference records."""
    references: dict[str, list[str]] = {}
    records: list[dict[str, Any]] = []
    for name, path in entries:
        if not name:
            raise CurationError("a benchmark reference needs a non-empty name")
        if name in references:
            raise CurationError(f"benchmark reference {name!r} is given twice")
        questions = _read_reference_questions(Path(path))
        references[name] = questions
        records.append({"name": name, "sha256": sha256_file(Path(path)), "questions": len(questions)})
    return BenchmarkMatcher(references), records


def write_curation(curation: Curation, output_dir: str | Path) -> dict[str, Any]:
    """Write both JSONL outputs and the manifest with each output's sha256; return the final manifest."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    reasoning_path = target / REASONING_FILE
    replay_path = target / REPLAY_FILE
    _write_jsonl(reasoning_path, curation.reasoning_rows)
    _write_jsonl(replay_path, curation.replay_rows)
    manifest = dict(curation.manifest)
    outputs = dict(manifest["outputs"])
    outputs[REASONING_SPLIT] = {
        **outputs[REASONING_SPLIT],
        **_output_record(reasoning_path, len(curation.reasoning_rows), curation.reasoning_row_ids),
    }
    outputs[REPLAY_SPLIT] = {
        **outputs[REPLAY_SPLIT],
        **_output_record(replay_path, len(curation.replay_rows), curation.replay_row_ids),
    }
    manifest["outputs"] = outputs
    _write_json(target / MANIFEST_FILE, manifest)
    return manifest


def validate_sft_row(row: Any) -> None:
    """Raise `CurationError` unless `row` is one Halo text-only SFT conversation."""

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise CurationError(message)

    require(isinstance(row, dict), f"an SFT row must be a mapping, got {type(row).__name__}")
    require(set(row) == {"messages"}, f"SFT row keys are wrong: {sorted(row)}")
    messages = row["messages"]
    require(isinstance(messages, list) and len(messages) == 2, "messages must hold one user and one assistant turn")
    for message, role in zip(messages, _MESSAGE_ROLES, strict=True):
        require(isinstance(message, dict), f"a message must be a mapping, got {type(message).__name__}")
        require(set(message) == {"role", "content"}, f"message keys are wrong: {sorted(message)}")
        require(message["role"] == role, f"expected a {role} turn, got {message['role']!r}")
        content = message["content"]
        require(isinstance(content, str) and content.strip(), f"the {role} turn needs non-empty string content")


def _scan_order(config: CurationConfig) -> tuple[str, ...]:
    ordered: list[str] = []
    for source_id in (*config.reasoning_sources, *config.replay_sources):
        if source_id not in ordered:
            ordered.append(source_id)
    return tuple(ordered)


def _scan_source(
    spec: SourceSpec,
    roles: frozenset[str],
    config: CurationConfig,
    benchmark: BenchmarkMatcher,
    accounting: dict[str, RoleAccounting],
) -> tuple[list[dict[str, Any]], int, dict[str, list[Any]]]:
    files = resolve_source_files(spec, config.source_root, config.source_files.get(spec.source_id))
    file_records: list[dict[str, Any]] = []
    scanned = 0
    role_candidates: dict[str, list[Any]] = {role: [] for role in sorted(roles)}
    for source_file in files:
        file_rows = 0
        for row_index, row in enumerate(iter_source_rows(source_file.path), start=scanned):
            file_rows += 1
            try:
                record = build_source_record(spec, row, row_index)
            except ValueError as exc:
                for role in sorted(roles):
                    accounting[role].note_rejection(
                        Rejection.SOURCE_MALFORMED, f"{spec.source_id}:{row_index}", str(exc)
                    )
                continue
            for role in sorted(roles):
                _consider_record(record, role, config, benchmark, accounting[role], role_candidates[role], spec)
        scanned += file_rows
        file_records.append(
            {"path": source_file.relative, "sha256": sha256_file(source_file.path), "rows": file_rows}
        )
    return file_records, scanned, role_candidates


def _consider_record(
    record: SourceRecord,
    role: str,
    config: CurationConfig,
    benchmark: BenchmarkMatcher,
    accounting: RoleAccounting,
    accepted: list[Any],
    spec: SourceSpec,
) -> None:
    accounting.input_rows += 1
    if not is_upstream_allowed(spec, record):
        accounting.note_rejection(
            Rejection.UPSTREAM_NOT_ALLOWED, record.row_id, f"upstream source {record.upstream_source!r}"
        )
        return
    if role == ROLE_REASONING:
        candidate = _reasoning_candidate(spec, record, config)
        rejection = find_reasoning_rejection(
            candidate.question,
            candidate.trace,
            candidate.answer,
            config.filters,
            config.extraction,
            grounded_answer=spec.answer_style == ANSWER_STYLE_FINAL_LINE,
        )
        detail = " | ".join(part for part in (candidate.question, candidate.trace, candidate.answer) if part)
    else:
        candidate = ReplayCandidate(
            source_id=spec.source_id, row_index=record.row_index, question=record.question, assistant=record.assistant
        )
        rejection = find_replay_rejection(candidate.question, candidate.assistant, config.filters, config.extraction)
        detail = " | ".join(part for part in (candidate.question, candidate.assistant) if part)
    if rejection is not None:
        accounting.note_rejection(rejection, candidate.row_id, _snippet(detail))
        return
    provenance = find_provenance_match(record.upstream_id, record.upstream_source, spec.benchmark_provenance)
    if provenance is not None:
        accounting.note_rejection(
            Rejection.BENCHMARK_PROVENANCE, candidate.row_id, f"upstream id names {provenance}"
        )
        return
    benchmark_match = benchmark.match(candidate.question)
    if benchmark_match is not None:
        rejection = {
            "exact": Rejection.BENCHMARK_EXACT,
            "normalized": Rejection.BENCHMARK_NORMALIZED,
            "near": Rejection.BENCHMARK_NEAR,
        }[benchmark_match.kind]
        accounting.note_rejection(rejection, candidate.row_id, f"{benchmark_match.reference} ({benchmark_match.kind})")
        return
    accounting.accepted += 1
    accepted.append(candidate)


def _reasoning_candidate(spec: SourceSpec, record: SourceRecord, config: CurationConfig) -> ReasoningCandidate:
    trace: str | None = record.trace
    answer = find_final_answer(record.solution or "", config.extraction.max_answer_chars)
    method = answer.method if answer is not None else None
    answer_text = answer.text if answer is not None else None
    if spec.answer_style == ANSWER_STYLE_FINAL_LINE and record.trace is None:
        split = split_final_line(record.assistant or "", config.extraction.max_answer_chars)
        if split is not None:
            trace, final = split
            answer_text, method = final.text, final.method
    return ReasoningCandidate(
        source_id=spec.source_id,
        row_index=record.row_index,
        question=record.question,
        trace=trace,
        answer=answer_text,
        answer_method=method,
    )


def _collect_candidates(
    source_ids: Sequence[str], scans: Mapping[str, SourceScan], role: str, candidate_type: type
) -> list[Any]:
    candidates: list[Any] = []
    for source_id in source_ids:
        scan = scans[source_id]
        if not scan.accounting.included:
            continue
        candidates.extend(scan.candidates.get(role, []))
    return candidates


def _deduplicate(candidates: list[Any], scans: Mapping[str, SourceScan], role: str) -> list[Any]:
    dedup = QuestionDedup()
    kept: list[Any] = []
    for candidate in candidates:
        rejection = dedup.find_duplicate(candidate.question)
        if rejection is not None:
            scans[candidate.source_id].accounting.roles[role].note_rejection(
                rejection, candidate.row_id, _snippet(candidate.question)
            )
            continue
        dedup.add(candidate.question)
        kept.append(candidate)
    for candidate in kept:
        scans[candidate.source_id].accounting.roles[role].deduplicated += 1
    return kept


def _budget_traces(
    candidates: list[ReasoningCandidate], config: CurationConfig, scans: Mapping[str, SourceScan]
) -> tuple[list[ReasoningCandidate], list[int], dict[str, int]]:
    kept: list[ReasoningCandidate] = []
    tokens_before: list[int] = []
    tokens_after: dict[str, int] = {}
    for candidate in candidates:
        assert candidate.trace is not None
        result = resolve_budgeted_trace(candidate.trace, config.budget)
        tokens_before.append(result.tokens_before)
        accounting = scans[candidate.source_id].accounting.roles[ROLE_REASONING]
        if result.text is None:
            accounting.note_rejection(Rejection.TRACE_OVER_BUDGET, candidate.row_id, f"{result.tokens_before} tokens")
            accounting.dropped_over_budget += 1
            continue
        if result.trimmed:
            accounting.trimmed += 1
        assert result.tokens_after is not None
        tokens_after[candidate.row_id] = result.tokens_after
        kept.append(
            ReasoningCandidate(
                source_id=candidate.source_id,
                row_index=candidate.row_index,
                question=candidate.question,
                trace=result.text,
                answer=candidate.answer,
                answer_method=candidate.answer_method,
            )
        )
    return kept, tokens_before, tokens_after


def _seeded_sample(candidates: Sequence[Any], limit: int, seed: int, split: str) -> list[Any]:
    if limit <= 0 or not candidates:
        return []
    ordered = sorted(
        candidates, key=lambda candidate: (_selection_key(seed, split, candidate.row_id), candidate.row_id)
    )
    return ordered[:limit]


def _selection_key(seed: int, split: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{split}:{row_id}".encode()).hexdigest()


def _build_reasoning_rows(
    selected: Sequence[ReasoningCandidate], config: CurationConfig, scans: Mapping[str, SourceScan]
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    row_ids: list[str] = []
    for candidate in _output_order(selected):
        assert candidate.trace is not None and candidate.answer is not None
        delimiter_issue = find_delimiter_issue(candidate.trace, candidate.answer, config.extraction)
        if delimiter_issue is not None:
            raise CurationError(f"{candidate.row_id}: {delimiter_issue} after filtering")
        content = render_assistant_content(candidate.trace, candidate.answer, config.extraction)
        format_issue = find_format_issue(content, config.extraction)
        if format_issue is not None:
            raise CurationError(f"{candidate.row_id}: rendered row fails the reward parser: {format_issue}")
        row = {
            "messages": [{"role": "user", "content": candidate.question}, {"role": "assistant", "content": content}]
        }
        validate_sft_row(row)
        rows.append(row)
        row_ids.append(candidate.row_id)
        scans[candidate.source_id].accounting.roles[ROLE_REASONING].selected += 1
    return rows, row_ids


def _build_replay_rows(
    selected: Sequence[ReplayCandidate], config: CurationConfig, scans: Mapping[str, SourceScan]
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    row_ids: list[str] = []
    for candidate in _output_order(selected):
        assert candidate.assistant is not None
        row = {
            "messages": [
                {"role": "user", "content": candidate.question},
                {"role": "assistant", "content": candidate.assistant.strip()},
            ]
        }
        validate_sft_row(row)
        rows.append(row)
        row_ids.append(candidate.row_id)
        scans[candidate.source_id].accounting.roles[ROLE_REPLAY].selected += 1
    return rows, row_ids


def _output_order(candidates: Sequence[Any]) -> list[Any]:
    return sorted(candidates, key=lambda candidate: (candidate.source_id, candidate.row_index))


def _build_manifest(
    *,
    config: CurationConfig,
    scans: Mapping[str, SourceScan],
    reference_records: Sequence[Mapping[str, Any]],
    reasoning_candidates: Sequence[ReasoningCandidate],
    replay_candidates: Sequence[ReplayCandidate],
    tokens_before: Sequence[int],
    tokens_after_by_row_id: Mapping[str, int],
    reasoning_selected: Sequence[ReasoningCandidate],
    replay_selected: Sequence[ReplayCandidate],
    reasoning_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    reasoning_row_ids: Sequence[str],
    replay_row_ids: Sequence[str],
) -> dict[str, Any]:
    entries = [_source_entry(source_id, scans) for source_id in SOURCES]
    tokens_after = [
        tokens_after_by_row_id[candidate.row_id] for candidate in _output_order(reasoning_selected)
    ]
    return {
        "schema": MANIFEST_SCHEMA,
        "seed": config.seed,
        "selection": {
            REASONING_SPLIT: _selection_record(
                config.seed, reasoning_candidates, reasoning_rows, config.max_reasoning_rows
            ),
            REPLAY_SPLIT: _selection_record(
                config.seed, replay_candidates, replay_rows, config.max_replay_rows
            ),
        },
        "answer_format": {
            "delimiters": list(config.extraction.delimiters),
            "require_single": config.extraction.require_single,
            "max_answer_chars": config.extraction.max_answer_chars,
            "allow_fallbacks": config.extraction.allow_fallbacks,
            "source_config": config.answer_format_source,
            "source_config_sha256": config.answer_format_sha256,
            "contract": (
                "assistant content = trimmed Thai reasoning trace, then exactly one <answer>...</answer> block"
            ),
        },
        "budget": {
            **config.budget.to_dict(),
            "unit": "tokens-equivalent",
            "estimator": "character-class token estimate fitted to the Qwen/Qwen3.5-4B tokenizer",
            "policy": "keep the trace tail; drop a trace above hard_max_tokens or when trimming leaves too little",
        },
        "filters": asdict(config.filters),
        "license_policy": {
            "compatible_licenses": sorted(COMPATIBLE_LICENSES),
            "allowed_overrides": sorted(config.allowed_sources),
        },
        "sources": entries,
        "dedup": {
            "question_key": (
                "exact=sha256(normalized surface); normalized=sha256(surface without punctuation/numbering)"
            ),
            "near_duplicate": "banded MinHash over character 8-grams, estimated Jaccard >= 0.85",
            "reasoning": _role_rejection_totals(scans, ROLE_REASONING, _DUPLICATE_REASONS),
            "replay": _role_rejection_totals(scans, ROLE_REPLAY, _DUPLICATE_REASONS),
        },
        "benchmark_contamination": {
            "references": [dict(record) for record in reference_records],
            "checked_rows": {
                "reasoning_input": _role_input_totals(scans, ROLE_REASONING),
                "replay_input": _role_input_totals(scans, ROLE_REPLAY),
            },
            "matches": {
                ROLE_REASONING: _role_rejection_totals(scans, ROLE_REASONING, _BENCHMARK_REASONS),
                ROLE_REPLAY: _role_rejection_totals(scans, ROLE_REPLAY, _BENCHMARK_REASONS),
            },
            "provenance_patterns": {
                source_id: list(SOURCES[source_id].benchmark_provenance)
                for source_id in SOURCES
                if SOURCES[source_id].benchmark_provenance
            },
            "limitation": (
                "content matching compares a candidate question with the reference questions through exact, "
                "normalized and character-shingle near identity; a Thai translation of an English benchmark "
                "question cannot match the English text, so rows whose upstream metadata names a benchmark "
                "corpus are dropped by the provenance patterns instead"
            ),
        },
        "trace_length": {
            "unit": "tokens-equivalent",
            "before_trimming": _length_stats(tokens_before),
            "after_trimming": _length_stats(tokens_after),
            "count_unit": "before over deduplicated candidates; after over selected output rows",
        },
        "row_id_scheme": "<source-id>:<0-based row index across the source's declared files, in file order>",
        "replay_decision": (
            "replay rows keep the source's natural Thai assistant content and carry no <answer> block; "
            "wrapping a conversational answer as a final answer would fabricate one"
        ),
        "limitations": _limitations(config, reasoning_rows, replay_rows, reasoning_candidates, replay_candidates),
        "outputs": {
            REASONING_SPLIT: {
                "path": REASONING_FILE,
                "rows": len(reasoning_rows),
                "target_rows": config.max_reasoning_rows,
                "row_ids": list(reasoning_row_ids),
            },
            REPLAY_SPLIT: {
                "path": REPLAY_FILE,
                "rows": len(replay_rows),
                "target_rows": config.max_replay_rows,
                "row_ids": list(replay_row_ids),
            },
        },
    }


_DUPLICATE_REASONS = (
    Rejection.DUPLICATE_EXACT,
    Rejection.DUPLICATE_NORMALIZED,
    Rejection.DUPLICATE_NEAR,
)
_BENCHMARK_REASONS = (
    Rejection.BENCHMARK_EXACT,
    Rejection.BENCHMARK_NORMALIZED,
    Rejection.BENCHMARK_NEAR,
    Rejection.BENCHMARK_PROVENANCE,
)


def _source_entry(source_id: str, scans: Mapping[str, SourceScan]) -> dict[str, Any]:
    if source_id in scans:
        return scans[source_id].accounting.to_dict()
    spec = SOURCES[source_id]
    accounting = SourceAccounting(
        spec=spec,
        selected_by_run=False,
        included=False,
        exclusion_reasons=["not selected by this run", *license_verdict(spec).reasons],
    )
    return accounting.to_dict()


def _role_rejection_totals(
    scans: Mapping[str, SourceScan], role: str, reasons: Sequence[Rejection]
) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for scan in scans.values():
        accounting = scan.accounting.roles.get(role)
        if accounting is None:
            continue
        for reason in reasons:
            totals[reason.value] += accounting.rejections.get(reason.value, 0)
    return dict(sorted(totals.items()))


def _role_input_totals(scans: Mapping[str, SourceScan], role: str) -> int:
    return sum(
        scans[source_id].accounting.roles[role].input_rows
        for source_id in scans
        if role in scans[source_id].accounting.roles
    )


def _length_stats(values: Iterable[int]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "median": None, "p90": None, "max": None}
    return {
        "count": len(ordered),
        "median": _round(_percentile(ordered, 50)),
        "p90": _round(_percentile(ordered, 90)),
        "max": ordered[-1],
    }


def _percentile(ordered: Sequence[int], percentile: int) -> float:
    if len(ordered) == 1:
        return float(ordered[0])
    position = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _round(value: float) -> float:
    rounded = round(float(value), 1)
    return 0.0 if rounded == 0.0 else rounded


def _selection_record(
    seed: int, candidates: Sequence[Any], rows: Sequence[Mapping[str, Any]], target: int
) -> dict[str, Any]:
    return {
        "method": "sort by sha256('<seed>:<split>:<row_id>') ascending, keep the first target rows",
        "seed": seed,
        "candidates": len(candidates),
        "target_rows": target,
        "selected_rows": len(rows),
    }


def _limitations(
    config: CurationConfig,
    reasoning_rows: Sequence[Mapping[str, Any]],
    replay_rows: Sequence[Mapping[str, Any]],
    reasoning_candidates: Sequence[ReasoningCandidate],
    replay_candidates: Sequence[ReplayCandidate],
) -> list[str]:
    limitations: list[str] = []
    if len(reasoning_rows) < config.max_reasoning_rows:
        limitations.append(
            f"reasoning rows {len(reasoning_rows)} short of target {config.max_reasoning_rows}: the "
            "license-compatible sources supplied fewer rows than the target; nothing was padded"
        )
    if len(replay_rows) < config.max_replay_rows:
        limitations.append(
            f"replay rows {len(replay_rows)} short of target {config.max_replay_rows}: the replay sources "
            "supplied fewer rows than the target; nothing was padded"
        )
    if not reasoning_candidates:
        limitations.append("no reasoning candidate survived filtering")
    if not replay_candidates:
        limitations.append("no replay candidate survived filtering")
    return limitations


def _read_reference_questions(path: Path) -> list[str]:
    if not path.is_file():
        raise CurationError(f"benchmark reference file {path} is missing")
    questions: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CurationError(f"{path}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
                raise CurationError(f"{path}:{line_number}: expected a row with a non-empty 'question' string")
            questions.append(row["question"])
    if not questions:
        raise CurationError(f"benchmark reference file {path} holds no questions")
    return questions



def _snippet(text: str) -> str:
    return " ".join(text.split())[:160]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _output_record(path: Path, rows: int, row_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "path": path.name,
        "rows": rows,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "row_ids": list(row_ids),
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
