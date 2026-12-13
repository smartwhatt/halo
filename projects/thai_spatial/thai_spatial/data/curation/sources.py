"""Licence-checked HuggingFace sources for the Thai reasoning SFT mixture.

Each source pins the immutable revision its rows were assessed at, the licence its
card declares, and the reader that turns a downloaded file into `SourceRecord`s.
`license_verdict` refuses a source the competition cannot publish; a run may
override that refusal, and the manifest keeps the verdict either way.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError
from thai_spatial.data.curation.answers import ANSWER_STYLE_FINAL_LINE, ANSWER_STYLE_MARKERS, find_boxed_answer

#: Roles a source's rows can fill in the mixture.
ROLE_REASONING = "reasoning"
ROLE_REPLAY = "replay"

#: Licence ids a derived competition dataset and model may be published under.
COMPATIBLE_LICENSES = frozenset({"apache-2.0", "mit", "cc-by-4.0", "cc-by-3.0", "cc0-1.0", "odc-by", "public-domain"})

READER_THIRAPUT = "thiraput_parquet"
READER_IAPP = "iapp_jsonl"
READER_CHAT = "typhoon_chat_parquet"
READER_SCI_FM = "sci_fm_parquet"

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_STATEMENT_RE = re.compile(r"(?:คำตอบสุดท้าย|คำตอบคือ|คำตอบ|ผลลัพธ์)")

#: Files this run reads per selected source; every pattern resolves under `<source-root>/<source-id>/`.
_DEFAULT_TYPHOON_FILES = (
    "data/sft-00000-of-00005.parquet",
    "data/distill-00000-of-00002.parquet",
    "data/distill-00001-of-00002.parquet",
)


@dataclass(frozen=True)
class SourceSpec:
    """One pinned dataset revision and how its rows become curation records."""

    source_id: str
    repo_id: str
    revision: str
    license: str
    license_evidence: str
    gated: str
    roles: frozenset[str]
    files: tuple[str, ...]
    reader: str
    answer_style: str
    declared_rows: int | None = None
    declared_rows_note: str = ""
    upstream_sources: frozenset[str] | None = None
    benchmark_provenance: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class LicenseVerdict:
    """Whether the competition may publish rows derived from a source, and why not when it may not."""

    compatible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SourceRecord:
    """One source row in the shape the curation filters read."""

    source_id: str
    row_index: int
    question: str
    trace: str | None
    solution: str | None
    assistant: str | None
    upstream_id: str | None = None
    upstream_source: str | None = None

    @property
    def row_id(self) -> str:
        """The stable traceable id of this row: `<source-id>:<0-based row index across its files>`."""
        return f"{self.source_id}:{self.row_index}"


@dataclass(frozen=True)
class SourceFile:
    """One downloaded file of a source: its path and the path relative to the source directory."""

    path: Path
    relative: str


class SourceReadError(ValueError):
    """A downloaded source row or file is not the shape its reader declares."""


#: The candidate sources of this task, assessed at the pinned revisions recorded in the manifest.
SOURCES: dict[str, SourceSpec] = {
    "thiraput": SourceSpec(
        source_id="thiraput",
        repo_id="Thiraput01/Math-reasoning-Opus4.6-typhoon-translated",
        revision="ad268efc7f55e616519984b9a7e3a1b561a692b3",
        license="apache-2.0",
        license_evidence=(
            "card metadata license: apache-2.0; README names the upstream Crownelius/Opus-4.6-Reasoning-3300x "
            "dataset (card license: apache-2.0) and the typhoon-translate1.5-4b translation model"
        ),
        gated="false",
        roles=frozenset({ROLE_REASONING}),
        files=("data/train-*.parquet",),
        reader=READER_THIRAPUT,
        answer_style=ANSWER_STYLE_MARKERS,
        declared_rows=2154,
        declared_rows_note="card dataset_info train split: 2,154 rows",
        benchmark_provenance=("gsm8k", "gsm_", "metamath"),
        note="row ids name the upstream corpus; ids naming GSM8K or MetaMathQA are dropped as contamination",
    ),
    "typhoon_s": SourceSpec(
        source_id="typhoon_s",
        repo_id="typhoon-ai/typhoon-s-instruct-post-training",
        revision="74d908cb2cf211edfc2cc5859b80c4ee1d220a79",
        license="odc-by",
        license_evidence=(
            "card metadata license: odc-by; README states the mixture's upstream licences may differ, so this "
            "run keeps only rows whose source field is 'autoif' (Typhoon's own Thai alignment data)"
        ),
        gated="false",
        roles=frozenset({ROLE_REASONING, ROLE_REPLAY}),
        files=_DEFAULT_TYPHOON_FILES,
        reader=READER_CHAT,
        answer_style=ANSWER_STYLE_FINAL_LINE,
        declared_rows=515813,
        declared_rows_note="card splits: sft 357,072 rows + distill 158,741 rows; this run reads 3 of 7 files",
        upstream_sources=frozenset({"autoif"}),
        note="sft shard 0 plus both distill shards; only Thai rows whose source is autoif are used",
    ),
    "scifm": SourceSpec(
        source_id="scifm",
        repo_id="typhoon-ai/typhoon-t1-3b-sci-fm-iclr-2025-exp-dataset",
        revision="f4898fbdf86a4396bba969d7b7a438fcfe64d685",
        license="cc-by-nc-4.0",
        license_evidence="card metadata license: cc-by-nc-4.0; README not readable because the repository is gated",
        gated="auto",
        roles=frozenset({ROLE_REASONING}),
        files=("data/train_structured_thai-*.parquet",),
        reader=READER_SCI_FM,
        answer_style=ANSWER_STYLE_MARKERS,
        declared_rows=1565,
        declared_rows_note="card dataset_info train_structured_thai split: 1,565 rows",
        note="excluded: gated access needs manual approval and the licence is noncommercial",
    ),
    "iapp": SourceSpec(
        source_id="iapp",
        repo_id="iapp/Thai-R1-Distill-SFT",
        revision="b7ecbc740abb7f825325a060e95a0ec6475f1003",
        license="none",
        license_evidence=(
            "card metadata has no license field and its README states only 'Translated by iApp Technology'; the "
            "repository tree and its whole commit history carry no LICENSE file"
        ),
        gated="false",
        roles=frozenset({ROLE_REASONING}),
        files=("train.jsonl",),
        reader=READER_IAPP,
        answer_style=ANSWER_STYLE_MARKERS,
        declared_rows=None,
        declared_rows_note="card publishes only the size range 1K<n<10K; 10,000 rows were observed in train.jsonl",
        note="excluded: no licence declared, so the competition cannot republish derived rows; kept as an override",
    ),
}


def license_verdict(spec: SourceSpec) -> LicenseVerdict:
    """Whether a source's rows may enter the published mixture, and the reasons when they may not."""
    reasons: list[str] = []
    if spec.license not in COMPATIBLE_LICENSES:
        if spec.license in {"none", "unknown"}:
            reasons.append("no license declared, so a derived dataset cannot be republished")
        else:
            reasons.append(f"license {spec.license} is not on the compatible allowlist")
    if spec.gated != "false":
        reasons.append(f"gated access (card gated={spec.gated}) needs manual approval")
    return LicenseVerdict(compatible=not reasons, reasons=tuple(reasons))


def resolve_source_files(
    spec: SourceSpec, source_root: str | Path, patterns: Sequence[str] | None = None
) -> tuple[SourceFile, ...]:
    """The downloaded files of one source matching its patterns, sorted and outside the source root refused.

    A pattern that matches nothing raises, so a partially downloaded source can never
    pass silently for a complete one. ``patterns`` overrides the registry's file list.
    """
    root = Path(source_root) / spec.source_id
    if not root.is_dir():
        raise ConfigError(
            f"source {spec.source_id!r}: directory {root} is missing; download {spec.repo_id} at "
            f"{spec.revision} into it first"
        )
    resolved_root = root.resolve()
    files: list[SourceFile] = []
    seen: set[str] = set()
    for pattern in patterns or spec.files:
        matched = sorted(path for path in root.glob(pattern) if path.is_file())
        if not matched:
            raise ConfigError(f"source {spec.source_id!r}: no file matches {pattern!r} under {root}")
        for path in matched:
            resolved = path.resolve()
            if not resolved.is_relative_to(resolved_root):
                raise ConfigError(f"source {spec.source_id!r}: file {path} resolves outside {root}")
            relative = resolved.relative_to(resolved_root).as_posix()
            if relative in seen:
                raise ConfigError(f"source {spec.source_id!r}: file pattern {pattern!r} repeats {relative}")
            seen.add(relative)
            files.append(SourceFile(path=resolved, relative=relative))
    return tuple(files)


def iter_source_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one downloaded file's rows as mappings; a `.jsonl` or `.parquet` file is read natively."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".jsonl":
        with target.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SourceReadError(f"{target}:{line_number}: not valid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise SourceReadError(f"{target}:{line_number}: expected a JSON object")
                yield row
        return
    if suffix == ".parquet":
        import pyarrow.parquet as parquet  # pyarrow is the optional `data` extra

        reader = parquet.ParquetFile(target)
        for batch in reader.iter_batches(batch_size=2048):
            yield from batch.to_pylist()
        return
    raise SourceReadError(f"{target}: unsupported source file type {target.suffix!r}")


def build_source_record(spec: SourceSpec, row: Mapping[str, Any], row_index: int) -> SourceRecord:
    """Turn one raw row of `spec` into a `SourceRecord`; a row outside the declared schema raises."""
    builder = _RECORD_BUILDERS.get(spec.reader)
    if builder is None:
        raise ConfigError(f"source {spec.source_id!r}: unknown reader {spec.reader!r}")
    return builder(spec, row, row_index)


def is_upstream_allowed(spec: SourceSpec, record: SourceRecord) -> bool:
    """Whether the row's upstream corpus is inside the source's declared licence scope."""
    if spec.upstream_sources is None:
        return True
    return record.upstream_source is not None and record.upstream_source in spec.upstream_sources


def _thiraput_record(spec: SourceSpec, row: Mapping[str, Any], row_index: int) -> SourceRecord:
    return SourceRecord(
        source_id=spec.source_id,
        row_index=row_index,
        question=_text(row.get("thai_problem")),
        trace=_text(row.get("thai_thinking")),
        solution=_text(row.get("thai_solution")),
        assistant=None,
        upstream_id=_text(row.get("id")),
    )


def _iapp_record(spec: SourceSpec, row: Mapping[str, Any], row_index: int) -> SourceRecord:
    content = _text(row.get("reannotated_assistant_content"))
    return SourceRecord(
        source_id=spec.source_id,
        row_index=row_index,
        question=_text(row.get("problem")),
        trace=_iapp_trace(content),
        solution=content,
        assistant=content,
        upstream_id=_text(row.get("id")),
        upstream_source=_text(row.get("source")),
    )


def _iapp_trace(content: str) -> str:
    """The source's think block plus its solution body with the final-answer line removed."""
    match = _THINK_BLOCK_RE.search(content)
    if match is None:
        think, body = "", content
    else:
        think, body = match.group(1).strip(), content[match.end() :]
    lines = body.strip().splitlines()
    while lines and _is_final_answer_line(lines[-1]):
        lines.pop()
    body_without_answer = "\n".join(lines).strip()
    return "\n\n".join(part for part in (think, body_without_answer) if part)


def _is_final_answer_line(line: str) -> bool:
    return find_boxed_answer(line) is not None or bool(_ANSWER_STATEMENT_RE.search(line))


def _chat_record(spec: SourceSpec, row: Mapping[str, Any], row_index: int) -> SourceRecord:
    raw = row.get("messages")
    if not isinstance(raw, str):
        raise SourceReadError(f"{spec.source_id}:{row_index}: messages is not a serialized string")
    try:
        messages = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SourceReadError(f"{spec.source_id}:{row_index}: messages is not valid JSON: {exc}") from exc
    if not isinstance(messages, list) or len(messages) != 2:
        raise SourceReadError(f"{spec.source_id}:{row_index}: expected exactly one user and one assistant turn")
    question = _content_text(messages[0])
    assistant = _content_text(messages[1])
    if messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        raise SourceReadError(f"{spec.source_id}:{row_index}: expected a user turn followed by an assistant turn")
    return SourceRecord(
        source_id=spec.source_id,
        row_index=row_index,
        question=question,
        trace=None,
        solution=None,
        assistant=assistant,
        upstream_id=_text(row.get("id")) or _text(row.get("uuid")),
        upstream_source=_text(row.get("source")),
    )


def _sci_fm_record(spec: SourceSpec, row: Mapping[str, Any], row_index: int) -> SourceRecord:
    question = _text(row.get("instruction"))
    extra_input = _text(row.get("input"))
    if extra_input:
        question = f"{question}\n\n{extra_input}"
    output = _text(row.get("output"))
    return SourceRecord(
        source_id=spec.source_id,
        row_index=row_index,
        question=question,
        trace=None,
        solution=output,
        assistant=output,
    )


def _content_text(message: Any) -> str:
    if not isinstance(message, Mapping):
        raise SourceReadError("a message is not a mapping")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise SourceReadError("a message carries no non-empty string content")
    return content


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


_RECORD_BUILDERS = {
    READER_THIRAPUT: _thiraput_record,
    READER_IAPP: _iapp_record,
    READER_CHAT: _chat_record,
    READER_SCI_FM: _sci_fm_record,
}
