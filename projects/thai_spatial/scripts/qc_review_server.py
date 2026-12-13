"""Interactive quality-review server for a QC bundle built by `scripts.build_qc_kit`.

Serves a one-page app (no external assets, no build step) over a `records.json`
bundle: photo, Thai question/answer/reasoning, every raw QA and image field, a 1-5
rating, accept/unsure/reject verdict, flags and a comment. An item that carries
`variants` is an old/new comparison pair instead: the page renders the shared photo
beside both question variants, with a 1-5 rating per variant and an old/new/equal
preference. A variant from the revised VLM pipeline also carries a `status` and a
`metadata` object; the page renders that candidate evidence under the variant, and the
header filters comparison items by config, generator model, domain, difficulty band,
spatial skill and status. Ratings are persisted append-only to `ratings.jsonl` in the
bundle directory (resumable) and exportable as CSV, so the reviewer can stop and come
back at any time; the comparison export accepts the same filters as query parameters.

    python -m scripts.qc_review_server --bundle data_store/qc --port 8765

Open the printed URL in a browser. Keyboard: left/right navigate, 1-5 rate (the old
variant of a comparison pair), a/s/r verdicts, c focuses the comment box.
"""

# The embedded one-page HTML keeps its CSS/JS lines unwrapped on purpose.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import io
import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

#: Quality flags a reviewer can attach to one record.
FLAGS: tuple[str, ...] = (
    "thai_wording",
    "wrong_answer",
    "wrong_reasoning",
    "ambiguous",
    "image_issue",
    "other",
)
#: Review verdicts; independent of the 1-5 quality rating (single-variant items).
VERDICTS: tuple[str, ...] = ("accept", "unsure", "reject")
#: Which side of a comparison pair a reviewer prefers.
PREFERENCES: tuple[str, ...] = ("old", "new", "equal")
#: Comparison header filters; `comparison_filter_values` defines the bundle values each matches.
COMPARISON_FILTERS: tuple[str, ...] = ("config", "model", "domain", "difficulty", "skill", "status")
MAX_COMMENT_CHARS = 4000


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _validated_rating(value: object, field: str) -> int | None:
    """Return a valid 1-5 rating, or raise ValueError naming the field."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value not in range(1, 6):
        raise ValueError(f"{field} must be 1-5 or null")
    return value


def _validated_flags(flags: Sequence[str]) -> list[str]:
    unknown = set(flags) - set(FLAGS)
    if unknown:
        raise ValueError(f"unknown flag(s): {sorted(unknown)}")
    return sorted(set(flags))


def _validated_comment(comment: str) -> str:
    return comment.strip()[:MAX_COMMENT_CHARS]


def _is_comparison_item(item: dict[str, Any]) -> bool:
    return isinstance(item.get("variants"), list)


def _single_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if not _is_comparison_item(item)]


def _comparison_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if _is_comparison_item(item)]


def _variant_record(variants: Sequence[Any], variant: str, fallback: int) -> dict[str, Any]:
    """Return the full payload of one comparison variant, falling back to its position."""
    for candidate in variants:
        if isinstance(candidate, dict) and candidate.get("variant") == variant:
            return candidate
    if 0 <= fallback < len(variants):
        candidate = variants[fallback]
        if isinstance(candidate, dict):
            return candidate
    return {}


def _variant_qa(variants: Sequence[Any], variant: str, fallback: int) -> dict[str, Any]:
    """Return one comparison variant's QA record, falling back to its position."""
    qa = _variant_record(variants, variant, fallback).get("qa")
    return qa if isinstance(qa, dict) else {}


def _variant_metadata(variant: dict[str, Any]) -> dict[str, Any]:
    """The candidate metadata of one comparison variant (empty for an old-format variant)."""
    metadata = variant.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _text(value: object) -> str:
    """A scalar field as text; an empty string for a missing or structured value."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    return ""


def _string_list(value: object) -> list[str]:
    """The string entries of a JSON array (empty for a missing/malformed field)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _object_list(value: object) -> list[dict[str, Any]]:
    """The object entries of a JSON array (empty for a missing/malformed field)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _integer_list(value: object) -> list[int]:
    """The integer entries of a JSON array (empty for a missing/malformed field)."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, int) and not isinstance(item, bool)]


def _json_cell(value: object) -> str:
    """A structured metadata value as compact JSON in one CSV cell ("" when absent)."""
    if value is None:
        return ""
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if value else ""
    return _text(value)


def _qa_difficulty_band(qa: dict[str, Any]) -> str:
    difficulty = qa.get("difficulty")
    band = difficulty.get("band") if isinstance(difficulty, dict) else None
    return band if isinstance(band, str) else ""


def _metadata_value(new_metadata: dict[str, Any], old_metadata: dict[str, Any], key: str) -> Any:
    """Prefer the new candidate's metadata value, then the old variant's."""
    value = new_metadata.get(key)
    if value is None or value == "" or value == [] or value == {}:
        return old_metadata.get(key)
    return value


def _operation_steps_cell(value: object) -> str:
    """Numbered reasoning steps as one CSV cell, each naming its dependencies."""
    parts: list[str] = []
    for position, step in enumerate(_object_list(value), start=1):
        number = step.get("step")
        number = number if isinstance(number, int) and not isinstance(number, bool) else position
        label = f"{number} {_text(step.get('primitive'))} {_text(step.get('target'))}".strip()
        dependencies = _integer_list(step.get("depends_on"))
        if dependencies:
            label += " <- " + ",".join(str(dependency) for dependency in dependencies)
        detail = _text(step.get("detail"))
        if detail:
            label += ": " + detail
        parts.append(label)
    return " | ".join(parts)


def comparison_filter_values(item: dict[str, Any]) -> dict[str, set[str]]:
    """Every header-filter value one comparison item matches, metadata first then its QA records."""
    values: dict[str, set[str]] = {name: set() for name in COMPARISON_FILTERS}
    variants = item.get("variants")
    if not isinstance(variants, list):
        return values

    def add(name: str, value: object) -> None:
        if isinstance(value, str) and value:
            values[name].add(value)

    for variant in variants:
        if not isinstance(variant, dict):
            continue
        add("status", variant.get("status"))
        metadata = _variant_metadata(variant)
        add("config", metadata.get("config"))
        add("model", metadata.get("generator_model"))
        add("domain", metadata.get("domain"))
        add("difficulty", metadata.get("difficulty_band"))
        add("skill", metadata.get("task_type"))
        for primitive in _string_list(metadata.get("reasoning_primitives")):
            add("skill", primitive)
        for step in _object_list(metadata.get("operation_steps")):
            add("skill", step.get("primitive"))
        qa = variant.get("qa")
        if isinstance(qa, dict):
            add("domain", qa.get("domain"))
            add("skill", qa.get("task_type"))
            add("difficulty", _qa_difficulty_band(qa))
    return values


def _comparison_filters(query: str) -> dict[str, str]:
    """The header filters carried by an export URL (`?config=...`); `all` selects none."""
    selected: dict[str, str] = {}
    parsed = parse_qs(query)
    for name in COMPARISON_FILTERS:
        value = (parsed.get(name) or [""])[0].strip()
        if value and value != "all":
            selected[name] = value
    return selected


def filter_comparison_items(items: Sequence[dict[str, Any]], filters: dict[str, str]) -> list[dict[str, Any]]:
    """Keep comparison items that match every selected header filter."""
    if not filters:
        return list(items)
    kept: list[dict[str, Any]] = []
    for item in items:
        values = comparison_filter_values(item)
        if all(value in values[name] for name, value in filters.items()):
            kept.append(item)
    return kept


class RatingStore:
    """Append-only rating log: last write for a qa_id or pair_id wins; readable while running."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = self._key_for(entry)
                if key is not None:
                    self._entries[key] = entry

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._entries)

    def upsert(
        self,
        qa_id: str,
        *,
        rating: int | None,
        verdict: str | None,
        flags: Sequence[str],
        comment: str,
    ) -> dict[str, Any]:
        """Validate one review, append it to the log and return the stored entry."""
        rating = _validated_rating(rating, "rating")
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS} or null")
        entry: dict[str, Any] = {
            "qa_id": qa_id,
            "rating": rating,
            "verdict": verdict,
            "flags": _validated_flags(flags),
            "comment": _validated_comment(comment),
            "updated_at": _now(),
        }
        return self._append(qa_id, entry)

    def upsert_comparison(
        self,
        pair_id: str,
        *,
        rating_old: int | None,
        rating_new: int | None,
        preference: str | None,
        flags: Sequence[str],
        comment: str,
    ) -> dict[str, Any]:
        """Validate one old/new review, append it to the log and return the stored entry."""
        if preference is not None and preference not in PREFERENCES:
            raise ValueError(f"preference must be one of {PREFERENCES} or null")
        entry: dict[str, Any] = {
            "pair_id": pair_id,
            "kind": "comparison",
            "rating_old": _validated_rating(rating_old, "rating_old"),
            "rating_new": _validated_rating(rating_new, "rating_new"),
            "preference": preference,
            "flags": _validated_flags(flags),
            "comment": _validated_comment(comment),
            "updated_at": _now(),
        }
        return self._append(pair_id, entry)

    def export_csv(self, items: Sequence[dict[str, Any]]) -> str:
        """Render every bundle item with its latest rating as CSV (Excel-friendly)."""
        ratings = self.snapshot()
        buffer = io.StringIO()
        fields = [
            "qa_id",
            "image_id",
            "domain",
            "task_type",
            "difficulty_band",
            "split",
            "question_th",
            "answer_th",
            "reasoning_th",
            "rating",
            "verdict",
            "flags",
            "comment",
            "updated_at",
            "license",
            "attribution",
            "source_url",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for item in items:
            qa = item.get("qa") or {}
            image = item.get("image") or {}
            entry = ratings.get(item.get("qa_id", ""), {})
            writer.writerow(
                {
                    "qa_id": item.get("qa_id", ""),
                    "image_id": qa.get("image_id", ""),
                    "domain": qa.get("domain", ""),
                    "task_type": qa.get("task_type", ""),
                    "difficulty_band": (qa.get("difficulty") or {}).get("band", ""),
                    "split": qa.get("split", ""),
                    "question_th": qa.get("question_th", ""),
                    "answer_th": qa.get("answer_th", ""),
                    "reasoning_th": qa.get("reasoning_th", ""),
                    "rating": entry.get("rating", ""),
                    "verdict": entry.get("verdict", ""),
                    "flags": ";".join(entry.get("flags") or []),
                    "comment": entry.get("comment", ""),
                    "updated_at": entry.get("updated_at", ""),
                    "license": (image.get("license") or {}).get("id", ""),
                    "attribution": (image.get("attribution") or {}).get("author", ""),
                    "source_url": image.get("source_url", ""),
                }
            )
        return buffer.getvalue()

    def export_comparison_csv(self, items: Sequence[dict[str, Any]]) -> str:
        """Render comparison items with their latest old/new review as CSV (Excel-friendly).

        The candidate columns describe the `new` variant; metadata falls back to the old
        variant and then to the plain QA record, so old comparison bundles still export.
        """
        ratings = self.snapshot()
        buffer = io.StringIO()
        fields = [
            "pair_id",
            "image_id",
            "config",
            "domain",
            "task_type",
            "difficulty_band",
            "skill",
            "old_question",
            "new_question",
            "new_answer_th",
            "new_answer_symbolic",
            "reasoning_primitives",
            "operation_steps",
            "generator_reasoning",
            "solver_answer",
            "old_rating",
            "new_rating",
            "preference",
            "status",
            "flags",
            "comment",
            "updated_at",
            "license",
            "attribution",
            "generator_model",
            "solver_model",
            "critic_model",
            "image_path",
            "source_url",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for item in items:
            variants = item.get("variants")
            if not isinstance(variants, list):
                continue
            old_variant = _variant_record(variants, "old", 0)
            new_variant = _variant_record(variants, "new", 1)
            old_qa = _variant_qa(variants, "old", 0)
            new_qa = _variant_qa(variants, "new", 1)
            old_metadata = _variant_metadata(old_variant)
            new_metadata = _variant_metadata(new_variant)
            image = item.get("image") or {}
            entry = ratings.get(item.get("pair_id", ""), {})
            writer.writerow(
                {
                    "pair_id": item.get("pair_id", ""),
                    "image_id": item.get("image_id", ""),
                    "config": _text(_metadata_value(new_metadata, old_metadata, "config")),
                    "domain": _text(_metadata_value(new_metadata, old_metadata, "domain"))
                    or _text(new_qa.get("domain"))
                    or _text(old_qa.get("domain")),
                    "task_type": _text(_metadata_value(new_metadata, old_metadata, "task_type"))
                    or _text(new_qa.get("task_type"))
                    or _text(old_qa.get("task_type")),
                    "difficulty_band": _text(_metadata_value(new_metadata, old_metadata, "difficulty_band"))
                    or _qa_difficulty_band(new_qa)
                    or _qa_difficulty_band(old_qa),
                    "skill": _text(_metadata_value(new_metadata, old_metadata, "task_type"))
                    or _text(new_qa.get("task_type"))
                    or _text(old_qa.get("task_type")),
                    "old_question": old_qa.get("question_th", ""),
                    "new_question": new_qa.get("question_th", ""),
                    "new_answer_th": new_qa.get("answer_th", ""),
                    "new_answer_symbolic": _json_cell(
                        _metadata_value(new_metadata, old_metadata, "answer_symbolic") or new_qa.get("answer_symbolic")
                    ),
                    "reasoning_primitives": ";".join(
                        _string_list(_metadata_value(new_metadata, old_metadata, "reasoning_primitives"))
                    ),
                    "operation_steps": _operation_steps_cell(
                        _metadata_value(new_metadata, old_metadata, "operation_steps")
                    ),
                    "generator_reasoning": _text(_metadata_value(new_metadata, old_metadata, "generator_reasoning")),
                    "solver_answer": _json_cell(_metadata_value(new_metadata, old_metadata, "solver_answer")),
                    "old_rating": entry.get("rating_old", ""),
                    "new_rating": entry.get("rating_new", ""),
                    "preference": entry.get("preference", ""),
                    "status": _text(new_variant.get("status")) or _text(old_variant.get("status")),
                    "flags": ";".join(entry.get("flags") or []),
                    "comment": entry.get("comment", ""),
                    "updated_at": entry.get("updated_at", ""),
                    "license": (image.get("license") or {}).get("id", ""),
                    "attribution": (image.get("attribution") or {}).get("author", ""),
                    "generator_model": _text(_metadata_value(new_metadata, old_metadata, "generator_model")),
                    "solver_model": _text(_metadata_value(new_metadata, old_metadata, "solver_model")),
                    "critic_model": _text(_metadata_value(new_metadata, old_metadata, "critic_model")),
                    "image_path": _text(_metadata_value(new_metadata, old_metadata, "image_path")),
                    "source_url": _text(_metadata_value(new_metadata, old_metadata, "source_url"))
                    or _text(image.get("source_url")),
                }
            )
        return buffer.getvalue()

    def _append(self, key: str, entry: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
            self._entries[key] = entry
        return entry

    @staticmethod
    def _key_for(entry: dict[str, Any]) -> str | None:
        for field in ("qa_id", "pair_id"):
            value = entry.get(field)
            if isinstance(value, str):
                return value
        return None


def _load_bundle(bundle_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = bundle_dir / "records.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run scripts.build_qc_kit first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} carries no items")
    return items, {key: value for key, value in payload.items() if key != "items"}


_PAGE = """<!doctype html>
<html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thai spatial QA — review</title>
<style>
:root{--bg:#f7f5f1;--card:#fff;--line:#e4ded3;--ink:#241f1a;--muted:#7a7168;--accent:#3f6f4f;--warn:#a76f21;--bad:#a33b32}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Noto Sans Thai",sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 18px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0;font-weight:650}
.progress{font-size:13px;color:var(--muted)}
.bar{width:150px;height:7px;background:#eee7dc;border-radius:99px;overflow:hidden}
.bar>span{display:block;height:100%;background:var(--accent);width:0}
select,button,textarea,input{font:inherit}
select{padding:4px 8px;border:1px solid var(--line);border-radius:8px;background:#fff}
main{display:grid;grid-template-columns:minmax(320px,46%) 1fr;gap:18px;padding:18px;max-width:1500px;margin:0 auto}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
#photo{width:100%;border-radius:10px;display:block;cursor:zoom-in;background:#eee}
.meta{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-size:12px;color:var(--muted);margin-top:10px;word-break:break-word}
.meta b{color:var(--ink);font-weight:600}
.q{font-size:21px;font-weight:650;line-height:1.5;margin:2px 0 10px}
.a{font-size:16px;margin:0 0 12px}
.a b{background:#eaf3ec;padding:2px 8px;border-radius:8px}
.r{white-space:pre-wrap;background:#faf8f4;border:1px dashed var(--line);border-radius:10px;padding:10px;font-size:14px;line-height:1.55}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:14px 0}
button.verdict{padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:#fff;cursor:pointer}
button.verdict.on[data-v=accept]{background:#eaf3ec;border-color:#4d8a5f;color:#24512f}
button.verdict.on[data-v=unsure]{background:#fbf1e0;border-color:#bd8a37;color:#6a4a12}
button.verdict.on[data-v=reject]{background:#fae9e7;border-color:#b4534a;color:#7a2620}
.stars{display:flex;gap:4px}
.stars button{font-size:20px;line-height:1;border:0;background:none;cursor:pointer;color:#cbc2b5;padding:0}
.stars button.on{color:#c9922f}
.flags{display:flex;gap:10px;flex-wrap:wrap;font-size:13px}
.flags label{display:flex;gap:5px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:8px;padding:3px 8px;cursor:pointer}
.flags input{accent-color:var(--accent)}
#preference label{display:flex;gap:5px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:8px;padding:4px 10px;cursor:pointer}
#preference input{accent-color:var(--accent)}
textarea{width:100%;min-height:74px;border:1px solid var(--line);border-radius:10px;padding:8px;resize:vertical}
.nav{display:flex;gap:8px;align-items:center;margin-top:14px}
.nav button{padding:6px 14px;border-radius:9px;border:1px solid var(--line);background:#fff;cursor:pointer}
.nav button:disabled{opacity:.4;cursor:default}
.status{margin-left:auto;font-size:12px;color:var(--muted)}
details{border-top:1px solid var(--line);margin-top:12px;padding-top:8px}
summary{cursor:pointer;font-size:13px;color:var(--muted);font-weight:600}
pre{background:#faf8f4;border:1px solid var(--line);border-radius:8px;padding:10px;overflow:auto;max-height:340px;font-size:11.5px;line-height:1.5}
a{color:#3d6b8f}
.tag{display:inline-block;background:#f1ede5;border-radius:999px;padding:1px 8px;font-size:11px;margin-right:4px}
.err{color:var(--bad);font-size:13px}
[hidden]{display:none!important}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:760px){.compare{grid-template-columns:1fr}}
.variant{border:1px solid var(--line);border-radius:12px;padding:12px;background:#fff;min-width:0}
.variant.old{border-top:3px solid #8a6f4d}
.variant.new{border-top:3px solid var(--accent)}
.variant h2{font-size:12px;letter-spacing:.5px;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
.variant .q{font-size:18px;margin:6px 0 8px}
.variant .a{font-size:15px;margin:0 0 10px}
.variant .r{font-size:13px;max-height:240px;overflow:auto}
.hint{font-size:11px;color:var(--muted);margin:2px 0 0}
.compare-filters{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.compare-filters label{display:flex;gap:4px;align-items:center;font-size:11px;color:var(--muted)}
.badge{display:inline-block;border-radius:999px;padding:1px 8px;font-size:11px;font-weight:600;margin-right:4px}
.badge.status-selected{background:#eaf3ec;color:#24512f}
.badge.status-rejected{background:#fae9e7;color:#7a2620}
.badge.status-image_rejected{background:#fbf1e0;color:#6a4a12}
.evidence{border-top:1px dashed var(--line);margin-top:10px;padding-top:2px;font-size:12px;line-height:1.5;color:var(--ink)}
.evidence h3{font-size:10px;text-transform:uppercase;letter-spacing:.4px;color:var(--muted);margin:8px 0 2px}
.evidence ol{margin:2px 0;padding-left:18px}
.evidence .muted,.evidence .deps{color:var(--muted)}
.evidence .pass{color:#24512f}
.evidence .fail{color:#7a2620}
</style></head><body>
<header>
  <h1>Thai spatial QA — review</h1>
  <div class="bar"><span id="bar"></span></div>
  <div class="progress" id="progress"></div>
  <select id="filter">
    <option value="all">ทั้งหมด (all)</option>
    <option value="unrated">ยังไม่ให้คะแนน (unrated)</option>
    <option value="rated">ให้คะแนนแล้ว (rated)</option>
    <option value="flagged">ติ๊กธง (flagged)</option>
    <option value="reject">ปฏิเสธ (reject)</option>
    <option value="accept">ยอมรับ (accept)</option>
    <option value="prefer_old">ชอบ old (prefer old)</option>
    <option value="prefer_new">ชอบ new (prefer new)</option>
  </select>
  <div class="compare-filters" id="compare-filters" hidden>
    <label>config<select id="filter-config"></select></label>
    <label>model<select id="filter-model"></select></label>
    <label>domain<select id="filter-domain"></select></label>
    <label>difficulty<select id="filter-difficulty"></select></label>
    <label>skill<select id="filter-skill"></select></label>
    <label>status<select id="filter-status"></select></label>
  </div>
  <a id="csv-single" href="/api/export.csv" download="qc_ratings.csv">ดาวน์โหลด CSV</a>
  <a id="csv-pair" href="/api/export_comparison.csv" download="qc_comparison_ratings.csv" hidden>ดาวน์โหลด CSV คู่เทียบ</a>
</header>
<main>
  <section class="card">
    <a id="photo-link" target="_blank"><img id="photo" alt=""></a>
    <div class="meta" id="meta"></div>
    <details><summary>ภาพเต็ม / raw image record</summary><pre id="image-json"></pre></details>
  </section>
  <section class="card">
    <div id="tags"></div>
    <div class="q" id="empty" hidden>ไม่มีรายการในตัวกรองนี้</div>
    <div id="single-view">
      <p class="q" id="question"></p>
      <p class="a">ตอบ: <b id="answer"></b></p>
      <p class="r" id="reasoning"></p>
      <div class="row"><span style="font-size:13px;color:var(--muted)">ตัดสิน (verdict)</span>
        <button class="verdict" data-v="accept">✓ ถูก</button>
        <button class="verdict" data-v="unsure">? ไม่แน่ใจ</button>
        <button class="verdict" data-v="reject">✗ ผิด</button>
      </div>
      <div class="row"><span style="font-size:13px;color:var(--muted)">คุณภาพ 1-5</span>
        <div class="stars" id="stars"></div>
      </div>
    </div>
    <div id="compare-view" hidden>
      <div class="compare">
        <div class="variant old">
          <h2><span id="variant-old-label">old</span></h2>
          <div id="variant-old-tags"></div>
          <p class="q" id="variant-old-question"></p>
          <p class="a">ตอบ: <b id="variant-old-answer"></b></p>
          <p class="r" id="variant-old-reasoning"></p>
          <div class="row"><span style="font-size:13px;color:var(--muted)">คุณภาพ 1-5</span>
            <div class="stars" id="variant-old-stars"></div>
          </div>
          <div class="evidence" id="variant-old-evidence" hidden></div>
        </div>
        <div class="variant new">
          <h2><span id="variant-new-label">new</span></h2>
          <div id="variant-new-tags"></div>
          <p class="q" id="variant-new-question"></p>
          <p class="a">ตอบ: <b id="variant-new-answer"></b></p>
          <p class="r" id="variant-new-reasoning"></p>
          <div class="row"><span style="font-size:13px;color:var(--muted)">คุณภาพ 1-5</span>
            <div class="stars" id="variant-new-stars"></div>
          </div>
          <div class="evidence" id="variant-new-evidence" hidden></div>
        </div>
      </div>
      <div class="row" id="preference"></div>
      <p class="hint">ปุ่ม 1-5 ให้คะแนน old · ปุ่ม ←/→ เลื่อนรายการ</p>
    </div>
    <div class="row flags" id="flags"></div>
    <label style="font-size:13px;color:var(--muted)">คอมเมนต์<br><textarea id="comment" placeholder="อธิบายปัญหาหรือสิ่งที่ควรแก้…"></textarea></label>
    <div class="nav">
      <button id="prev">← ก่อนหน้า</button>
      <button id="next">ถัดไป →</button>
      <span class="status" id="status"></span>
      <span class="err" id="err"></span>
    </div>
    <details><summary id="qa-summary">program / verification / difficulty / raw QA</summary><pre id="qa-json"></pre></details>
  </section>
</main>
<script>
const FLAGS = __FLAGS__;
const VERDICTS = __VERDICTS__;
const PREFERENCES = __PREFERENCES__;
const COMPARE_FILTERS = ["config", "model", "domain", "difficulty", "skill", "status"];
let bundle = null, state = {items: [], ratings: {}, index: 0, filter: "all", compare: {}};
const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const keyOf = (item) => item && item.variants ? item.pair_id : item && item.qa_id;
const objectOf = (value) => value && typeof value === "object" && !Array.isArray(value) ? value : {};
const textOf = (value) => typeof value === "string" ? value : typeof value === "number" ? String(value) : "";
const listOf = (value) => Array.isArray(value) ? value : [];
const stringsOf = (value) => listOf(value).filter((entry) => typeof entry === "string" && entry);
const safeUrl = (value) => /^https?:\/\//i.test(textOf(value)) ? textOf(value) : "";

function filterValues(item) {
  const values = {config: [], model: [], domain: [], difficulty: [], skill: [], status: []};
  const add = (name, value) => {
    const text = textOf(value);
    if (text && !values[name].includes(text)) values[name].push(text);
  };
  listOf(item.variants).forEach((variant) => {
    if (!variant || typeof variant !== "object") return;
    add("status", variant.status);
    const metadata = objectOf(variant.metadata);
    add("config", metadata.config);
    add("model", metadata.generator_model);
    add("domain", metadata.domain);
    add("difficulty", metadata.difficulty_band);
    add("skill", metadata.task_type);
    stringsOf(metadata.reasoning_primitives).forEach((primitive) => add("skill", primitive));
    listOf(metadata.operation_steps).forEach((step) => add("skill", objectOf(step).primitive));
    const qa = objectOf(variant.qa);
    add("domain", qa.domain);
    add("skill", qa.task_type);
    add("difficulty", objectOf(qa.difficulty).band);
  });
  return values;
}

function matchesCompareFilters(item) {
  const names = Object.keys(state.compare);
  if (!item || !item.variants) return names.length === 0;
  const values = filterValues(item);
  return names.every((name) => values[name].includes(state.compare[name]));
}

function populateCompareFilters() {
  const pairs = state.items.filter((item) => item && item.variants);
  $("compare-filters").hidden = pairs.length === 0;
  const unions = {};
  COMPARE_FILTERS.forEach((name) => { unions[name] = new Set(); });
  pairs.forEach((item) => {
    const values = filterValues(item);
    COMPARE_FILTERS.forEach((name) => values[name].forEach((value) => unions[name].add(value)));
  });
  COMPARE_FILTERS.forEach((name) => {
    const select = $("filter-" + name);
    select.innerHTML = "";
    const all = document.createElement("option");
    all.value = "all";
    all.textContent = "ทั้งหมด (all)";
    select.appendChild(all);
    Array.from(unions[name]).sort().forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    });
    select.onchange = () => {
      if (select.value === "all") delete state.compare[name];
      else state.compare[name] = select.value;
      state.index = 0;
      render();
    };
  });
}

function visibleItems() {
  return state.items.filter((item) => {
    if (!matchesCompareFilters(item)) return false;
    const entry = state.ratings[keyOf(item)] || {};
    if (state.filter === "unrated") return !entry.updated_at;
    if (state.filter === "rated") return !!entry.updated_at;
    if (state.filter === "flagged") return (entry.flags || []).length > 0;
    if (state.filter === "reject") return entry.verdict === "reject";
    if (state.filter === "accept") return entry.verdict === "accept";
    if (state.filter === "prefer_old") return entry.preference === "old";
    if (state.filter === "prefer_new") return entry.preference === "new";
    return true;
  });
}
function current() { const list = visibleItems(); return list[Math.min(state.index, list.length - 1)]; }
function variantOf(item, which, fallbackIndex) {
  const variants = item.variants || [];
  return variants.find((candidate) => candidate.variant === which) || variants[fallbackIndex] || {};
}
function tagsHtml(values) {
  return values.filter((value) => value !== undefined && value !== null && value !== "")
    .map((value) => `<span class="tag">${esc(value)}</span>`).join("");
}

function statusBadge(status) {
  const text = textOf(status);
  if (!text) return "";
  const slug = text.replace(/[^A-Za-z0-9_-]+/g, "_") || "other";
  return `<span class="badge status-${esc(slug)}">${esc(text)}</span>`;
}

function symbolicText(value) {
  if (value === undefined || value === null) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return textOf(value);
}

function stepsHtml(steps) {
  const rows = listOf(steps).filter((step) => step && typeof step === "object").map((step, index) => {
    const number = Number.isInteger(step.step) ? step.step : index + 1;
    const dependencies = listOf(step.depends_on).filter((dependency) => Number.isInteger(dependency));
    const depends = dependencies.length ? ` <span class="deps">← ${esc(dependencies.join(", "))}</span>` : "";
    const detail = textOf(step.detail);
    const label = `${esc(textOf(step.primitive))} ${esc(textOf(step.target))}`.trim();
    return `<li value="${number}">${label}${depends}${detail ? `<div class="muted">${esc(detail)}</div>` : ""}</li>`;
  });
  return rows.length ? `<ol>${rows.join("")}</ol>` : "";
}

function solverHtml(metadata) {
  const solver = objectOf(metadata.solver_answer);
  if (!Object.keys(solver).length) return "";
  const answer = textOf(solver.answer_th);
  const symbolic = symbolicText(solver.answer_symbolic);
  const confidence = textOf(solver.confidence);
  const reasoning = textOf(solver.reasoning_th);
  const parts = [];
  if (answer) parts.push(`<b>${esc(answer)}</b>`);
  if (symbolic) parts.push(`symbolic <code>${esc(symbolic)}</code>`);
  if (confidence) parts.push(`confidence ${esc(confidence)}`);
  if (reasoning) parts.push(`<div class="muted">${esc(reasoning)}</div>`);
  return parts.join(" · ");
}

function criticHtml(metadata) {
  const critic = objectOf(metadata.critic);
  if (!Object.keys(critic).length) return "";
  const sections = [];
  if (typeof critic.overall_pass === "boolean") {
    sections.push(`<div class="${critic.overall_pass ? "pass" : "fail"}">overall ${critic.overall_pass ? "pass" : "fail"}</div>`);
  }
  const dimensions = objectOf(critic.dimensions);
  Object.keys(dimensions).forEach((name) => {
    const dimension = objectOf(dimensions[name]);
    const passed = dimension.passed === true;
    const score = dimension.score !== undefined && dimension.score !== null ? " " + dimension.score : "";
    const reason = textOf(dimension.reason);
    sections.push(`<div class="${passed ? "pass" : "fail"}">${esc(name)} ${passed ? "✓" : "✗"}${esc(score)}${reason ? " — " + esc(reason) : ""}</div>`);
  });
  const codes = stringsOf(critic.rejection_codes);
  if (codes.length) sections.push(`<div class="fail">rejection: ${esc(codes.join(", "))}</div>`);
  return sections.join("");
}

function evidenceMarkup(variant) {
  const metadata = objectOf(variant.metadata);
  const status = textOf(variant.status);
  if (!status && !Object.keys(metadata).length) return "";
  const sections = [];
  const chips = [];
  if (status) chips.push(statusBadge(status));
  const config = textOf(metadata.config);
  if (config) chips.push(`<span class="tag">${esc(config)}</span>`);
  if (chips.length) sections.push(`<div>${chips.join("")}</div>`);
  const classification = [textOf(metadata.domain), textOf(metadata.task_type), textOf(metadata.difficulty_band)].filter(Boolean);
  if (classification.length) sections.push(`<div class="muted">${esc(classification.join(" · "))}</div>`);
  const primitives = stringsOf(metadata.reasoning_primitives);
  if (primitives.length) sections.push(`<div><b>primitives</b> ${esc(primitives.join(" · "))}</div>`);
  const steps = stepsHtml(metadata.operation_steps);
  if (steps) sections.push(`<div><b>steps</b>${steps}</div>`);
  const symbolic = symbolicText(metadata.answer_symbolic);
  if (symbolic) sections.push(`<div><b>symbolic</b> <code>${esc(symbolic)}</code></div>`);
  const generatorReasoning = textOf(metadata.generator_reasoning);
  if (generatorReasoning) sections.push(`<div><b>generator reasoning</b><div class="muted">${esc(generatorReasoning)}</div></div>`);
  const solver = solverHtml(metadata);
  if (solver) sections.push(`<div><b>solver</b> ${solver}</div>`);
  const critic = criticHtml(metadata);
  if (critic) sections.push(`<div><b>critic</b>${critic}</div>`);
  const models = [["generator", metadata.generator_model], ["solver", metadata.solver_model], ["critic", metadata.critic_model]]
    .map(([label, value]) => [label, textOf(value)]).filter(([, value]) => value)
    .map(([label, value]) => label + " " + esc(value));
  if (models.length) sections.push(`<div class="muted">${models.join(" · ")}</div>`);
  const cost = textOf(metadata.cost_usd);
  if (cost) sections.push(`<div class="muted">cost $${esc(cost)}</div>`);
  const imagePath = textOf(metadata.image_path);
  const sourceUrl = safeUrl(metadata.source_url);
  if (imagePath || sourceUrl) {
    const link = sourceUrl ? `<a href="${esc(sourceUrl)}" target="_blank" rel="noopener">${esc(sourceUrl)}</a>` : "";
    sections.push(`<div class="muted">${imagePath ? esc(imagePath) : ""}${imagePath && sourceUrl ? " · " : ""}${link}</div>`);
  }
  return sections.join("");
}

function updateCsvLinks() {
  const query = Object.keys(state.compare)
    .map((name) => encodeURIComponent(name) + "=" + encodeURIComponent(state.compare[name])).join("&");
  $("csv-pair").href = "/api/export_comparison.csv" + (query ? "?" + query : "");
}

function renderMeta(item, qa) {
  qa = qa || {};
  const image = item.image || {};
  const license = image.license || {}, attribution = image.attribution || {};
  const rows = [
    ["domain", qa.domain], ["task", qa.task_type],
    ["difficulty", (qa.difficulty || {}).band], ["split", qa.split],
    [item.variants ? "pair_id" : "qa_id", item.variants ? item.pair_id : item.qa_id],
    ["image_id", item.image_id || qa.image_id],
    ["source", image.source], ["license", license.id],
    ["author", attribution.author],
    ["license_url", license.url],
    ["source_page", image.source_url],
    ["dimensions", image.content ? `${image.content.width}×${image.content.height}` : ""],
    ["bytes", image.content ? image.content.bytes : ""],
    ["sha256", image.content ? image.content.sha256 : ""],
  ];
  $("meta").innerHTML = rows.filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `<div><b>${esc(k)}</b></div><div>${k.endsWith("_url") || k === "source_page" ? `<a href="${esc(v)}" target="_blank">${esc(v)}</a>` : esc(v)}</div>`).join("");
}

function renderSingle(item, entry) {
  const qa = item.qa || {};
  $("tags").innerHTML = tagsHtml([qa.domain, qa.task_type, (qa.difficulty || {}).band, qa.split, item.qa_id]);
  $("question").textContent = qa.question_th || "";
  $("answer").textContent = qa.answer_th || "";
  $("reasoning").textContent = qa.reasoning_th || "";
  $("qa-summary").textContent = "program / verification / difficulty / raw QA";
  document.querySelectorAll(".verdict").forEach((button) => {
    button.classList.toggle("on", entry.verdict === button.dataset.v);
  });
  $("stars").innerHTML = [1,2,3,4,5].map((n) => `<button data-n="${n}" class="${entry.rating === n ? "on" : ""}">★</button>`).join("");
  $("stars").querySelectorAll("button").forEach((button) => {
    button.onclick = () => save({rating: Number(button.dataset.n)});
  });
}

function renderVariant(name, variant, rating) {
  const qa = variant.qa || {};
  const metadata = objectOf(variant.metadata);
  $("variant-" + name + "-label").textContent = variant.label || name;
  $("variant-" + name + "-tags").innerHTML = tagsHtml([qa.domain, qa.task_type, (qa.difficulty || {}).band, qa.split,
    (qa.verification || {}).status, (qa.generation || {}).method, metadata.config]);
  $("variant-" + name + "-question").textContent = qa.question_th || "";
  $("variant-" + name + "-answer").textContent = qa.answer_th || "";
  $("variant-" + name + "-reasoning").textContent = qa.reasoning_th || "";
  const stars = $("variant-" + name + "-stars");
  stars.innerHTML = [1,2,3,4,5].map((n) => `<button data-n="${n}" class="${rating === n ? "on" : ""}">★</button>`).join("");
  stars.querySelectorAll("button").forEach((button) => {
    button.onclick = () => save({["rating_" + name]: Number(button.dataset.n)});
  });
  const evidence = evidenceMarkup(variant);
  const block = $("variant-" + name + "-evidence");
  block.innerHTML = evidence;
  block.hidden = !evidence;
}

function renderPair(item, entry) {
  const oldVariant = variantOf(item, "old", 0), newVariant = variantOf(item, "new", 1);
  $("tags").innerHTML = tagsHtml([item.pair_id, item.image_id, (item.variants || []).length + " variants"]);
  $("qa-summary").textContent = "old/new QA variants / raw records";
  renderVariant("old", oldVariant, entry.rating_old);
  renderVariant("new", newVariant, entry.rating_new);
  $("preference").innerHTML = `<span style="font-size:13px;color:var(--muted)">แบบไหนดีกว่า (preference)</span>`
    + PREFERENCES.map((value) => `<label><input type="radio" name="preference" value="${esc(value)}" ${entry.preference === value ? "checked" : ""}> ${esc(value)}</label>`).join("");
  $("preference").querySelectorAll("input").forEach((radio) => {
    radio.onchange = () => save({preference: radio.value});
  });
}

function render() {
  const list = visibleItems();
  const item = current();
  const rated = state.items.filter((row) => (state.ratings[keyOf(row)] || {}).updated_at).length;
  const pct = state.items.length ? Math.round(100 * rated / state.items.length) : 0;
  $("bar").style.width = pct + "%";
  $("progress").textContent = `${rated}/${state.items.length} rated · ${list.length} in filter`;
  const singleCount = state.items.filter((row) => !row.variants).length;
  $("csv-single").hidden = singleCount === 0;
  $("csv-pair").hidden = singleCount === state.items.length;
  $("prev").disabled = state.index <= 0;
  $("next").disabled = state.index >= list.length - 1;
  $("err").textContent = "";
  updateCsvLinks();
  if (!item) {
    $("empty").hidden = false;
    $("single-view").hidden = true;
    $("compare-view").hidden = true;
    $("tags").innerHTML = "";
    return;
  }
  $("empty").hidden = true;
  const isPair = !!item.variants;
  $("single-view").hidden = isPair;
  $("compare-view").hidden = !isPair;
  const entry = state.ratings[keyOf(item)] || {};
  $("photo").src = item.thumb || "";
  if (item.full) {
    $("photo").onclick = () => { $("photo").src = $("photo").src.endsWith(item.thumb) ? item.full : item.thumb; };
    $("photo-link").href = item.full;
  } else {
    $("photo").onclick = null;
    $("photo-link").removeAttribute("href");
  }
  if (isPair) renderPair(item, entry); else renderSingle(item, entry);
  const qa = isPair ? variantOf(item, "old", 0).qa || {} : item.qa || {};
  renderMeta(item, qa);
  $("image-json").textContent = JSON.stringify(item.image || {}, null, 2);
  $("qa-json").textContent = JSON.stringify(isPair ? item.variants : qa, null, 2);
  $("flags").innerHTML = FLAGS.map((flag) => `<label><input type="checkbox" value="${esc(flag)}" ${(entry.flags || []).includes(flag) ? "checked" : ""}> ${esc(flag)}</label>`).join("");
  $("flags").querySelectorAll("input").forEach((box) => {
    box.onchange = () => save({flags: [...$("flags").querySelectorAll("input:checked")].map((el) => el.value)});
  });
  $("comment").value = entry.comment || "";
  $("status").textContent = entry.updated_at ? "saved " + entry.updated_at.replace("T", " ").replace("Z", "") : "ยังไม่บันทึก";
}

function persist(patch) {
  const item = current();
  if (!item) return Promise.resolve();
  const key = keyOf(item);
  const entry = state.ratings[key] || {};
  let payload;
  if (item.variants) {
    payload = {pair_id: item.pair_id, rating_old: entry.rating_old ?? null, rating_new: entry.rating_new ?? null,
      preference: entry.preference ?? null, flags: entry.flags || [], comment: entry.comment || "", ...patch};
  } else {
    payload = {qa_id: item.qa_id, rating: entry.rating ?? null, verdict: entry.verdict ?? null,
      flags: entry.flags || [], comment: entry.comment || "", ...patch};
  }
  return fetch("/api/rate", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)})
    .then((response) => response.ok ? response.json() : Promise.reject(new Error("HTTP " + response.status)))
    .then((body) => { state.ratings[key] = body.entry; $("status").textContent = "saved " + (body.entry.updated_at || "").replace("T"," ").replace("Z",""); render(); })
    .catch((error) => { $("err").textContent = "บันทึกไม่สำเร็จ: " + error.message; });
}

let commentTimer = null;
function save(patch) {
  if (patch && patch.comment !== undefined) { clearTimeout(commentTimer); }
  persist(patch);
}

function bind() {
  document.querySelectorAll(".verdict").forEach((button) => {
    button.onclick = () => save({verdict: button.dataset.v});
  });
  $("comment").oninput = () => {
    clearTimeout(commentTimer);
    commentTimer = setTimeout(() => persist({comment: $("comment").value}), 600);
  };
  $("prev").onclick = () => { if (state.index > 0) { state.index -= 1; render(); } };
  $("next").onclick = () => { if (state.index < visibleItems().length - 1) { state.index += 1; render(); } };
  $("filter").onchange = () => { state.filter = $("filter").value; state.index = 0; render(); };
  document.addEventListener("keydown", (event) => {
    if (event.target.matches("textarea, input")) return;
    const item = current();
    const isPair = !!(item && item.variants);
    if (event.key === "ArrowLeft") { $("prev").click(); }
    if (event.key === "ArrowRight") { $("next").click(); }
    if (event.key >= "1" && event.key <= "5") { save(isPair ? {rating_old: Number(event.key)} : {rating: Number(event.key)}); }
    if (!isPair && event.key.toLowerCase() === "a") save({verdict: "accept"});
    if (!isPair && event.key.toLowerCase() === "s") save({verdict: "unsure"});
    if (!isPair && event.key.toLowerCase() === "r") save({verdict: "reject"});
    if (event.key.toLowerCase() === "c") $("comment").focus();
  });
}

fetch("/api/bundle").then((r) => r.json()).then((body) => {
  bundle = body;
  state.items = body.items;
  state.ratings = body.ratings || {};
  populateCompareFilters();
  bind();
  render();
}).catch((error) => {
  $("question").textContent = "โหลดข้อมูลไม่สำเร็จ: " + error.message;
});
</script></body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "thai-spatial-qc/0.1"
    bundle_dir: Path
    items: list[dict[str, Any]]
    store: RatingStore

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, status: HTTPStatus, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_csv(self, csv_text: str, filename: str) -> None:
        self._send(
            HTTPStatus.OK,
            csv_text.encode("utf-8-sig"),
            "text/csv; charset=utf-8",
            {"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    def _serve_file(self, relative: str) -> None:
        target = (self.bundle_dir / unquote(relative)).resolve()
        bundle_resolved = self.bundle_dir.resolve()
        if not target.is_relative_to(bundle_resolved) or not target.is_file():
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        content_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".html": "text/html; charset=utf-8",
        }.get(target.suffix.lower(), "application/octet-stream")
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        filters = _comparison_filters(parsed.query)
        if path in ("/", "/index.html"):
            page = (
                _PAGE.replace("__FLAGS__", json.dumps(FLAGS))
                .replace("__VERDICTS__", json.dumps(VERDICTS))
                .replace("__PREFERENCES__", json.dumps(PREFERENCES))
            )
            self._send(HTTPStatus.OK, page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/bundle":
            body = json.dumps({"items": self.items, "ratings": self.store.snapshot()}, ensure_ascii=False)
            self._send(HTTPStatus.OK, body.encode("utf-8"), "application/json; charset=utf-8")
            return
        singles = _single_items(self.items)
        pairs = _comparison_items(self.items)
        if path == "/api/export.csv":
            if singles:
                self._send_csv(self.store.export_csv(singles), "qc_ratings.csv")
            else:
                filtered = filter_comparison_items(pairs, filters)
                self._send_csv(self.store.export_comparison_csv(filtered), "qc_comparison_ratings.csv")
            return
        if path == "/api/export_comparison.csv":
            filtered = filter_comparison_items(pairs, filters)
            self._send_csv(self.store.export_comparison_csv(filtered), "qc_comparison_ratings.csv")
            return
        if path == "/api/ratings":
            self._send(HTTPStatus.OK, json.dumps(self.store.snapshot()).encode("utf-8"), "application/json")
            return
        self._serve_file(path.lstrip("/"))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/rate":
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(HTTPStatus.BAD_REQUEST, b"invalid JSON", "text/plain")
            return
        if not isinstance(payload, dict):
            self._send(HTTPStatus.BAD_REQUEST, b"invalid JSON payload", "text/plain")
            return
        flags = payload.get("flags") or []
        comment = payload.get("comment") or ""
        if not isinstance(flags, list) or not isinstance(comment, str):
            self._send(HTTPStatus.BAD_REQUEST, b"flags must be a list and comment a string", "text/plain")
            return
        if "pair_id" in payload:
            pair_id = payload.get("pair_id")
            if not isinstance(pair_id, str) or not any(item.get("pair_id") == pair_id for item in self.items):
                self._send(HTTPStatus.BAD_REQUEST, b"unknown pair_id", "text/plain")
                return
            try:
                entry = self.store.upsert_comparison(
                    pair_id,
                    rating_old=payload.get("rating_old"),
                    rating_new=payload.get("rating_new"),
                    preference=payload.get("preference"),
                    flags=flags,
                    comment=comment,
                )
            except ValueError as error:
                self._send(HTTPStatus.BAD_REQUEST, str(error).encode("utf-8"), "text/plain")
                return
        else:
            qa_id = payload.get("qa_id")
            if not isinstance(qa_id, str) or not any(item.get("qa_id") == qa_id for item in self.items):
                self._send(HTTPStatus.BAD_REQUEST, b"unknown qa_id", "text/plain")
                return
            rating = payload.get("rating")
            verdict = payload.get("verdict")
            try:
                entry = self.store.upsert(qa_id, rating=rating, verdict=verdict, flags=flags, comment=comment)
            except ValueError as error:
                self._send(HTTPStatus.BAD_REQUEST, str(error).encode("utf-8"), "text/plain")
                return
        body = json.dumps({"entry": entry}, ensure_ascii=False)
        self._send(HTTPStatus.OK, body.encode("utf-8"), "application/json; charset=utf-8")


def serve(bundle_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the review server until interrupted."""
    items, _metadata = _load_bundle(bundle_dir)
    handler = type("ReviewHandler", (_Handler,), {})
    handler.bundle_dir = bundle_dir
    handler.items = items
    handler.store = RatingStore(bundle_dir / "ratings.jsonl")
    server = ThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    comparison_count = len(_comparison_items(items))
    detail = f"{len(items)} items"
    if comparison_count:
        detail += f", {comparison_count} comparison pairs"
    print(f"QC review server: http://{host}:{actual_port}/  ({detail}, ratings: {bundle_dir / 'ratings.jsonl'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True, help="directory built by scripts.build_qc_kit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    serve(args.bundle.resolve(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
