"""Build a Human review kit (HTML, records bundle, thumbnails) from a collected QA dataset.

The kit is the input of the interactive review server (`scripts/qc_review_server.py`)
and also stands alone as a static HTML gallery. The default sample is stratified by
(domain, task_type) so every template family shows up; each item carries the full QA
record, the full image record (license, attribution, source URL) and two sizes of the
image.

`--comparison` builds an old/new kit instead: each pair holds two QA records for the
same image, rendered side by side in the static gallery and reviewed as a comparison
by the server. A variant from the revised VLM pipeline also carries a `status` and a
`metadata` object (models, reasoning steps, solver/critic evidence); both are passed
through to `records.json` and rendered under the variant. Comparison records need no
`--data-root`; their `thumb`/`full` paths resolve against the comparison file's
directory, then `--data-root` when given.

    python -m scripts.build_qc_kit --data-root data \\
        --qa data/all_qa.jsonl --out data/qc --samples 200
    python -m scripts.build_qc_kit --comparison data/pairs.jsonl --out data/qc_pairs
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import shutil
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

_CSS = """
body{font-family:system-ui,-apple-system,"Noto Sans Thai",sans-serif;margin:24px;background:#faf9f7;color:#24201c}
h1{font-size:22px} .lead{max-width:980px;line-height:1.55}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}
.stat{background:#fff;border:1px solid #e6e1d8;border-radius:10px;padding:8px 12px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px;margin-top:18px}
.card{background:#fff;border:1px solid #e6e1d8;border-radius:12px;padding:12px}
.card img{width:100%;border-radius:8px;display:block;margin-bottom:8px}
.tag{display:inline-block;background:#f1ede5;border-radius:999px;padding:1px 8px;font-size:11px;margin-right:4px}
.q{font-weight:600;margin:8px 0 4px} .a{margin:2px 0 6px}
.r{font-size:13px;color:#555;margin:0 0 6px}
.small{font-size:10px;color:#999;word-break:break-all;margin:0}
code{background:#f1ede5;padding:1px 4px;border-radius:4px}
"""

_COMPARISON_CSS = """
h2.section{font-size:16px;margin:26px 0 0}
.grid.pairs{grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}
.versus{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.variant{background:#faf8f4;border:1px solid #e6e1d8;border-radius:10px;padding:10px;min-width:0}
.variant h3{font-size:12px;text-transform:uppercase;letter-spacing:.4px;color:#7a7168;margin:0 0 6px}
.variant .q{font-size:14px;margin:6px 0 4px}
.variant .a{font-size:13px;margin:0 0 6px}
.variant .r{font-size:12px;color:#555;margin:0 0 4px}
.badge{display:inline-block;border-radius:999px;padding:1px 8px;font-size:11px;font-weight:600;margin-left:6px}
.variant h3 .badge{text-transform:none;letter-spacing:0}
.badge.status-selected{background:#eaf3ec;color:#24512f}
.badge.status-rejected{background:#fae9e7;color:#7a2620}
.badge.status-image_rejected{background:#fbf1e0;color:#6a4a12}
.evidence{border-top:1px dashed #d8d1c6;margin-top:8px;padding-top:2px;font-size:12px;line-height:1.5}
.evidence h4{font-size:10px;text-transform:uppercase;letter-spacing:.4px;color:#7a7168;margin:8px 0 2px}
.evidence ol{margin:2px 0;padding-left:18px}
.evidence p{margin:2px 0 4px}
.evidence .deps{color:#7a7168}
.evidence .pass{color:#24512f}
.evidence .fail{color:#7a2620}
"""

_LEAD = (
    "Generated deterministically from scene graphs - <b>no LLM or API key is used</b>. "
    "Each image gets a scene graph (Open Images boxes for general photos; Grounding DINO + "
    "Depth Anything V2 for Thai photos), a typed spatial program is sampled from the graph, "
    "Thai question/answer/reasoning templates render it, and a 15-check deterministic verifier "
    "rejects anything ambiguous, unlicensed or not answerable. The reasoning is templated to "
    "match the answer."
)

_COMPARISON_LEAD = (
    "Old/new comparison sample: both QA records were asked about the same image, so the gallery "
    "renders them side by side. The review server rates each variant 1-5 and records which one is "
    "better (old/new/equal), plus flags and a comment. Read the Thai wording, the answer against "
    "the photo and whether the reasoning justifies the answer. Variants from the VLM pipeline also "
    "carry their candidate status and evidence: models, reasoning steps, solver answer and critic "
    "verdicts."
)

#: Longest side of the full preview written next to the thumbnail.
FULL_PREVIEW_PIXELS = 1400
#: Characters kept when a pair id becomes a preview filename inside the bundle.
_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
#: Characters kept when a candidate status becomes a CSS class suffix.
_UNSAFE_CLASS_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


def _escape(value: object) -> str:
    """HTML-escape an optional field (missing metadata renders as an empty cell)."""
    return html.escape("" if value is None else str(value))


def _mapping(value: object) -> dict[str, Any]:
    """Return a JSON object as a dict, or an empty one for a missing/malformed field."""
    return value if isinstance(value, dict) else {}


def _difficulty_band(qa: dict[str, Any]) -> object:
    return _mapping(qa.get("difficulty")).get("band")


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


def _symbolic_text(value: object) -> str:
    """Render a symbolic answer; structured answers keep compact JSON syntax."""
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if value else ""
    return _text(value)


def _status_badge(status: object) -> str:
    """A status pill whose class suffix cannot break out of the stylesheet's class names."""
    text = _text(status)
    if not text:
        return ""
    slug = _UNSAFE_CLASS_CHARS.sub("_", text).strip("_") or "other"
    return f'<span class="badge status-{_escape(slug)}">{_escape(text)}</span>'


def _operation_steps_html(metadata: dict[str, Any]) -> str:
    """Numbered reasoning steps, each naming the earlier steps it depends on."""
    rows: list[str] = []
    for position, step in enumerate(_object_list(metadata.get("operation_steps")), start=1):
        number = step.get("step")
        number = number if isinstance(number, int) and not isinstance(number, bool) else position
        dependencies = _integer_list(step.get("depends_on"))
        depends = (
            f' <span class="deps">← {_escape(", ".join(str(dep) for dep in dependencies))}</span>'
            if dependencies
            else ""
        )
        detail = _text(step.get("detail"))
        detail_html = f" — {_escape(detail)}" if detail else ""
        rows.append(
            f'<li value="{number}"><code>{_escape(_text(step.get("primitive")))}</code> '
            f"{_escape(_text(step.get('target')))}{depends}{detail_html}</li>"
        )
    return "<ol>" + "".join(rows) + "</ol>" if rows else ""


def _solver_summary(metadata: dict[str, Any]) -> str:
    """Compact blind-solver answer: Thai answer, symbolic answer and confidence."""
    solver = _mapping(metadata.get("solver_answer"))
    if not solver:
        return ""
    parts = [_escape(_text(solver.get("answer_th")))]
    symbolic = _symbolic_text(solver.get("answer_symbolic"))
    if symbolic:
        parts.append(f"symbolic <code>{_escape(symbolic)}</code>")
    confidence = _text(solver.get("confidence"))
    if confidence:
        parts.append(f"confidence {_escape(confidence)}")
    return " · ".join(part for part in parts if part)


def _critic_summary(metadata: dict[str, Any]) -> str:
    """Compact critic verdict: overall pass/fail, failed dimensions and rejection codes."""
    critic = _mapping(metadata.get("critic"))
    if not critic:
        return ""
    parts: list[str] = []
    overall = critic.get("overall_pass")
    if isinstance(overall, bool):
        parts.append(f'<span class="{"pass" if overall else "fail"}">critic {"pass" if overall else "fail"}</span>')
    failed = [
        name
        for name, dimension in _mapping(critic.get("dimensions")).items()
        if _mapping(dimension).get("passed") is False
    ]
    if failed:
        parts.append("failed " + _escape(", ".join(failed)))
    codes = _string_list(critic.get("rejection_codes"))
    if codes:
        parts.append("codes " + _escape(", ".join(codes)))
    return " · ".join(parts)


def _models_line(metadata: dict[str, Any]) -> str:
    """The model identifiers the candidate ran through, when the pipeline recorded them."""
    parts = [
        f"{label} {_escape(value)}"
        for label, key in (("generator", "generator_model"), ("solver", "solver_model"), ("critic", "critic_model"))
        if (value := _text(metadata.get(key)))
    ]
    return " · ".join(parts)


def _source_line(metadata: dict[str, Any]) -> str:
    """The candidate's source image path and an escaped http(s) source link."""
    parts: list[str] = []
    image_path = _text(metadata.get("image_path"))
    if image_path:
        parts.append(_escape(image_path))
    source_url = _text(metadata.get("source_url"))
    if source_url.startswith(("http://", "https://")):
        parts.append(f'<a href="{_escape(source_url)}" target="_blank" rel="noopener">{_escape(source_url)}</a>')
    elif source_url:
        parts.append(_escape(source_url))
    return " · ".join(parts)


def _comparison_evidence(variant: dict[str, Any]) -> str:
    """The candidate evidence the revised VLM pipeline records under one variant."""
    metadata = _mapping(variant.get("metadata"))
    if not metadata:
        return ""
    sections: list[str] = []
    steps = _operation_steps_html(metadata)
    if steps:
        sections.append(f"<h4>reasoning steps</h4>{steps}")
    else:
        primitives = _string_list(metadata.get("reasoning_primitives"))
        if primitives:
            sections.append(f"<h4>reasoning primitives</h4><p>{_escape(' · '.join(primitives))}</p>")
    symbolic = _symbolic_text(metadata.get("answer_symbolic"))
    if symbolic:
        sections.append(f"<h4>symbolic answer</h4><p><code>{_escape(symbolic)}</code></p>")
    solver = _solver_summary(metadata)
    if solver:
        sections.append(f"<h4>solver answer</h4><p>{solver}</p>")
    critic = _critic_summary(metadata)
    if critic:
        sections.append(f"<h4>critic</h4><p>{critic}</p>")
    models = _models_line(metadata)
    if models:
        sections.append(f'<p class="small">models: {models}</p>')
    source = _source_line(metadata)
    if source:
        sections.append(f'<p class="small">{source}</p>')
    return f'<div class="evidence">{"".join(sections)}</div>' if sections else ""


def _preview(source: Path, target: Path, longest_side: int, quality: int) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as picture:
        picture = ImageOps.exif_transpose(picture).convert("RGB")
        picture.thumbnail((longest_side, longest_side))
        picture.save(target, "JPEG", quality=quality)
    return target.name


def _safe_stem(value: str) -> str:
    """Turn a pair id into a filename stem that cannot escape the bundle directory."""
    stem = _UNSAFE_STEM_CHARS.sub("_", value).strip("._")
    return stem or "pair"


def _preview_suffix(source: Path) -> str:
    return source.suffix.lower() or ".jpg"


def _pair_preview_source(
    record: dict[str, Any], field: str, source_path: Path, data_root: Path | None, where: str
) -> Path:
    """Resolve a comparison record's `thumb`/`full` path to an existing file."""
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{source_path}: comparison record needs a non-empty {field} path")
    relative = Path(value)
    options = [relative] if relative.is_absolute() else [source_path.parent / relative]
    if data_root is not None and not relative.is_absolute():
        options.append(data_root / relative)
    for option in options:
        if option.is_file():
            return option
    tried = ", ".join(str(option) for option in options)
    raise FileNotFoundError(f"{where}: {field} {value!r} not found (tried {tried})")


def _copy_pair_preview(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    return target.name


def _read_pair_records(path: Path) -> list[Any]:
    """Read one comparison file: a JSON array/object or one JSON record per line."""
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if payload is not None:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("pairs", "items"):
                nested = payload.get(key)
                if isinstance(nested, list):
                    return nested
            return [payload]
        raise ValueError(f"{path}: comparison input must be a JSON array/object or JSON lines")
    records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
    return records


def _comparison_variant(record: dict[str, Any], key: str, variant: str, where: str) -> dict[str, Any]:
    """Validate one `variant_a`/`variant_b` payload and normalise it to the bundle shape.

    `status` and `metadata` are optional candidate evidence from the revised VLM
    pipeline: passed through untouched, omitted from the bundle when absent so old
    comparison files keep their exact record shape.
    """
    payload = record.get(key)
    if not isinstance(payload, dict):
        raise ValueError(f"{where}: {key} must be an object holding a QA record")
    qa = payload.get("qa")
    if qa is None and "question_th" in payload:
        qa = payload
    if not isinstance(qa, dict) or not qa:
        raise ValueError(f"{where}: {key}.qa must be a non-empty QA record object")
    label = payload.get("label") or variant
    if not isinstance(label, str):
        raise ValueError(f"{where}: {key}.label must be a string")
    entry: dict[str, Any] = {"variant": variant, "label": label, "qa": qa}
    status = payload.get("status")
    if status is not None:
        if not isinstance(status, str):
            raise ValueError(f"{where}: {key}.status must be a string")
        if status.strip():
            entry["status"] = status.strip()
    metadata = payload.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError(f"{where}: {key}.metadata must be an object")
        if metadata:
            entry["metadata"] = metadata
    return entry


def _comparison_variant_card(variant: dict[str, Any]) -> str:
    qa = _mapping(variant.get("qa"))
    metadata = _mapping(variant.get("metadata"))
    tag_values = (
        qa.get("domain"),
        qa.get("task_type"),
        _difficulty_band(qa),
        qa.get("split"),
        _mapping(qa.get("verification")).get("status"),
        _mapping(qa.get("generation")).get("method"),
        metadata.get("config"),
    )
    tags = "".join(
        f'<span class="tag">{_escape(value)}</span>' for value in tag_values if value is not None and value != ""
    )
    return f"""
    <div class="variant">
      <h3>{_escape(variant.get("label"))}{_status_badge(variant.get("status"))}</h3>
      <div>{tags}</div>
      <p class="q">{_escape(qa.get("question_th"))}</p>
      <p class="a">ตอบ: <b>{_escape(qa.get("answer_th"))}</b></p>
      <p class="r">{_escape(qa.get("reasoning_th"))}</p>{_comparison_evidence(variant)}
    </div>"""


def _comparison_card(item: dict[str, Any]) -> str:
    image = _mapping(item.get("image"))
    license_info = _mapping(image.get("license"))
    attribution = _mapping(image.get("attribution"))
    variants = "".join(_comparison_variant_card(_mapping(variant)) for variant in item["variants"])
    return f"""
<article class="card pair">
  <img src="{_escape(item["thumb"])}" alt="">
  <div class="versus">{variants}
  </div>
  <p class="small">{_escape(item["pair_id"])} · {_escape(item["image_id"])}<br>
  {_escape(attribution.get("author"))} · {_escape(license_info.get("id"))}</p>
</article>"""


def _comparison_item(
    record: Any,
    *,
    source_path: Path,
    data_root: Path | None,
    out_dir: Path,
    full_previews: bool,
) -> tuple[dict[str, Any], str]:
    """Turn one comparison input record into a bundle item plus its static card."""
    where = f"{source_path} pair"
    if not isinstance(record, dict):
        raise ValueError(f"{where}: a comparison record must be a JSON object")
    pair_id = record.get("pair_id")
    if not isinstance(pair_id, str) or not pair_id:
        raise ValueError(f"{where}: pair_id must be a non-empty string")
    image = record.get("image")
    if not isinstance(image, dict) or not image:
        raise ValueError(f"{where} {pair_id!r}: image must be the full image record object")
    image_id = record.get("image_id") or image.get("image_id")
    if not isinstance(image_id, str) or not image_id:
        raise ValueError(f"{where} {pair_id!r}: image_id must be a non-empty string")
    variants = [
        _comparison_variant(record, "variant_a", "old", where),
        _comparison_variant(record, "variant_b", "new", where),
    ]
    stem = _safe_stem(pair_id)
    thumb_source = _pair_preview_source(record, "thumb", source_path, data_root, where)
    thumb_target = out_dir / "images" / "pairs" / f"{stem}{_preview_suffix(thumb_source)}"
    thumb_name = _copy_pair_preview(thumb_source, thumb_target)
    item: dict[str, Any] = {
        "pair_id": pair_id,
        "image_id": image_id,
        "image": image,
        "thumb": f"images/pairs/{thumb_name}",
    }
    if full_previews:
        full_source = _pair_preview_source(record, "full", source_path, data_root, where)
        full_target = out_dir / "full" / "pairs" / f"{stem}{_preview_suffix(full_source)}"
        full_name = _copy_pair_preview(full_source, full_target)
        item["full"] = f"full/pairs/{full_name}"
    item["variants"] = variants
    return item, _comparison_card(item)


def _stratified_sample(qa: Sequence[QARecord], *, per_cell: int, samples: int, seed: int) -> list[QARecord]:
    by_cell: dict[tuple[str, str], list[QARecord]] = defaultdict(list)
    for record in qa:
        by_cell[(record.domain.value, record.task_type.value)].append(record)
    rng = random.Random(seed)
    chosen: list[QARecord] = []
    for cell in sorted(by_cell):
        rows = list(by_cell[cell])
        rng.shuffle(rows)
        chosen.extend(rows[:per_cell])
    rng.shuffle(chosen)
    return chosen[:samples]


def build_kit(
    data_root: Path | None,
    qa_paths: Sequence[Path],
    out_dir: Path,
    *,
    comparison_paths: Sequence[Path] = (),
    samples: int = 160,
    per_cell: int = 8,
    seed: int = 20261209,
    full_previews: bool = True,
) -> dict[str, Any]:
    """Write the bundle (`records.json`, images) and the static HTML gallery."""
    images: dict[str, ImageRecord] = {}
    if qa_paths:
        if data_root is None:
            raise ValueError("data_root is required to render the single-variant thumbnails")
        images = {record.image_id: record for record in read_jsonl(data_root / "images.jsonl", ImageRecord)}
    qa: list[QARecord] = []
    for path in qa_paths:
        qa.extend(read_jsonl(path, QARecord))
    sample = _stratified_sample(qa, per_cell=per_cell, samples=samples, seed=seed) if qa else []

    out_dir.mkdir(parents=True, exist_ok=True)
    cards: list[str] = []
    items: list[dict[str, Any]] = []
    for record in sample:
        image = images[record.image_id]
        thumb_path = out_dir / "images" / f"{record.qa_id}.jpg"
        thumb_name = _preview(data_root / image.content.storage_path, thumb_path, 420, 82)
        item: dict[str, Any] = {
            "qa_id": record.qa_id,
            "qa": record.to_dict(),
            "image": image.to_dict(),
            "thumb": f"images/{thumb_name}",
        }
        if full_previews:
            full_path = out_dir / "full" / f"{record.qa_id}.jpg"
            full_name = _preview(data_root / image.content.storage_path, full_path, FULL_PREVIEW_PIXELS, 86)
            item["full"] = f"full/{full_name}"
        items.append(item)
        attribution = image.attribution
        license_info = image.license
        cards.append(
            f"""
<article class="card">
  <img src="{item["thumb"]}" alt="">
  <div><span class="tag">{_escape(record.domain.value)}</span>
    <span class="tag">{_escape(record.task_type.value)}</span>
    <span class="tag">{_escape(record.difficulty.band.value)}</span>
    <span class="tag">{_escape(record.split)}</span></div>
  <p class="q">{_escape(record.question_th)}</p>
  <p class="a">ตอบ: <b>{_escape(record.answer_th)}</b></p>
  <p class="r">{_escape(record.reasoning_th)}</p>
  <p class="small">{_escape(record.qa_id)} · {_escape(record.image_id)}<br>
  {_escape(attribution.author)} · {_escape(license_info.id)}</p>
</article>"""
        )

    pair_items: list[dict[str, Any]] = []
    pair_cards: list[str] = []
    seen_pair_ids: set[str] = set()
    for path in comparison_paths:
        for position, record in enumerate(_read_pair_records(path), start=1):
            pair_id = record.get("pair_id") if isinstance(record, dict) else None
            if isinstance(pair_id, str) and pair_id in seen_pair_ids:
                raise ValueError(f"{path} pair {position}: duplicate pair_id {pair_id!r}")
            item, card = _comparison_item(
                record, source_path=path, data_root=data_root, out_dir=out_dir, full_previews=full_previews
            )
            seen_pair_ids.add(item["pair_id"])
            pair_items.append(item)
            pair_cards.append(card)
    items.extend(pair_items)

    splits: dict[str, int] = defaultdict(int)
    for record in qa:
        splits[record.split] += 1
    page = _index_page(
        sample=sample,
        qa=qa,
        cards=cards,
        pair_items=pair_items,
        pair_cards=pair_cards,
        splits=splits,
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    if sample:
        (out_dir / "sample.jsonl").write_text(
            "".join(json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in sample), encoding="utf-8"
        )
    if pair_items:
        readme = _comparison_readme(len(pair_items), len(sample))
    else:
        readme = _readme(len(sample), len(qa), len(images))
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    bundle: dict[str, Any] = {"generated_at": datetime.now(UTC).isoformat()}
    if qa_paths:
        bundle["source_qa_files"] = [str(path) for path in qa_paths]
    if comparison_paths:
        bundle["source_comparison_files"] = [str(path) for path in comparison_paths]
    bundle["items"] = items
    (out_dir / "records.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    stats: dict[str, Any] = {"full_previews": full_previews, "out_dir": str(out_dir)}
    if qa_paths:
        stats.update({"cards": len(sample), "qa_records": len(qa), "images": len(images)})
    if comparison_paths:
        stats["pairs"] = len(pair_items)
    return stats


def _readme(cards: int, qa_total: int, image_total: int) -> str:
    return f"""# QC bundle - Thai spatial QA sample

`records.json` holds {cards} stratified samples from {qa_total} verified QA records over
{image_total} images: each item has the full QA record, the full image record (license,
attribution, source URL) and two image sizes (`images/` thumbnail, `full/` preview).

`index.html` is the same sample as a static gallery. For rating and comments, run the
interactive server and open the printed URL:

    python -m scripts.qc_review_server --bundle <this directory>

Ratings are appended to `ratings.jsonl` in this directory and exportable as CSV.

How the QA was made: deterministic program-first generation. Scene graph -> typed
spatial program -> Thai templates -> 15-check deterministic verifier. No LLM, no API
key, no human translations; Thai answer normalisation is deterministic. Records that
fail a check are dropped, which is why some images carry no question.

What to review: naturalness of Thai, answer correctness against the photo, whether the
reasoning justifies the answer, and ambiguity in counting / direction / depth
questions. Report bad records by `qa_id`.
"""


def _comparison_readme(pairs: int, cards: int) -> str:
    addendum = (
        f"\nThe same bundle also holds {cards} single-variant items; the server rates them with the\n"
        "single-variant form and exports them through the single CSV link.\n"
        if cards
        else ""
    )
    return f"""# QC bundle - Thai spatial old/new comparison

`records.json` holds {pairs} old/new QA pairs. Each item shares one image record
(`thumb` thumbnail, `full` preview) and carries both QA variants under `variants`
(`variant` is `old` or `new`). Variants built by the VLM pipeline also carry a
`status` (`selected`/`rejected`/`image_rejected`) and a `metadata` object with the
candidate's models, reasoning steps, solver and critic evidence; the gallery renders
them under the variant. `index.html` renders both variants side by side.

Start the interactive review server and open the printed URL:

    python -m scripts.qc_review_server --bundle <this directory>

For every pair the page shows the shared photo and both questions/answers/reasonings,
asks for a 1-5 rating per variant and a preference (old/new/equal), plus quality flags
and a comment. The header filters comparison bundles by config, generator model, domain,
difficulty band, spatial skill and candidate status. Reviews append to `ratings.jsonl`;
the header links the CSV export (`/api/export_comparison.csv`, one row per pair).
{addendum}"""


def _index_page(
    *,
    sample: Sequence[QARecord],
    qa: Sequence[QARecord],
    cards: Sequence[str],
    pair_items: Sequence[dict[str, Any]],
    pair_cards: Sequence[str],
    splits: dict[str, int],
) -> str:
    css = _CSS + (_COMPARISON_CSS if pair_items else "")
    if pair_items and not sample:
        heading = f"<h1>Thai spatial QA - old/new comparison sample ({len(pair_items)} pairs)</h1>"
    elif pair_items:
        heading = f"<h1>Thai spatial QA - review sample ({len(sample)} records, {len(pair_items)} pairs)</h1>"
    else:
        heading = f"<h1>Thai spatial QA - review sample ({len(sample)} of {len(qa)} records)</h1>"
    stats_lines: list[str] = []
    leads: list[str] = []
    if sample:
        stats_lines += [
            f'<div class="stat">QA-covered images: {len({record.image_id for record in qa})}</div>',
            f'<div class="stat">verified QA: {len(qa)}</div>',
            f'<div class="stat">splits: train {splits["train"]} / val {splits["val"]} / test {splits["test"]}</div>',
        ]
        leads.append(f'<p class="lead">{_LEAD}</p>')
    if pair_items:
        stats_lines += [
            f'<div class="stat">old/new pairs: {len(pair_items)}</div>',
            f'<div class="stat">comparison images: {len({item["image_id"] for item in pair_items})}</div>',
        ]
        leads.append(f'<p class="lead">{_COMPARISON_LEAD}</p>')
    instructions = (
        '<p class="lead">For interactive rating and comments run\n'
        "<code>python -m scripts.qc_review_server --bundle data/qc</code> and open the printed URL."
    )
    if pair_items:
        instructions += " Comparison pairs open in the old/new side-by-side mode."
    instructions += "</p>"
    body: list[str] = []
    if cards:
        if pair_items:
            body.append(f'<h2 class="section">Single-variant items</h2>\n<div class="grid">{"".join(cards)}</div>')
        else:
            body.append(f'<div class="grid">{"".join(cards)}</div>')
    if pair_cards:
        if sample:
            body.append('<h2 class="section">Old / new comparison pairs</h2>')
        body.append(f'<div class="grid pairs">{"".join(pair_cards)}</div>')
    chunks = [
        '<!doctype html><html lang="th"><head><meta charset="utf-8">',
        f"<title>Thai Spatial QA - quality review sample</title><style>{css}</style></head><body>",
        heading,
        *leads,
        '<div class="stats">',
        *stats_lines,
        "</div>",
        instructions,
        *body,
    ]
    return "\n".join(chunks) + "</body></html>"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, help="dataset root holding images.jsonl and the stored images")
    parser.add_argument("--qa", type=Path, action="append", help="verified QA JSONL; repeatable (single-variant kit)")
    parser.add_argument(
        "--comparison",
        type=Path,
        action="append",
        help="old/new comparison JSONL/JSON; repeatable (comparison kit, no --data-root needed)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200, help="single-variant sample size")
    parser.add_argument("--per-cell", type=int, default=12, help="single-variant samples per (domain, task_type) cell")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--no-full-previews", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.qa and not args.comparison:
        parser.error("provide --qa (single-variant kit) and/or --comparison (old/new pairs)")
    if args.qa and args.data_root is None:
        parser.error("--data-root is required with --qa")
    stats = build_kit(
        args.data_root.resolve() if args.data_root else None,
        [path.resolve() for path in args.qa or []],
        args.out.resolve(),
        comparison_paths=[path.resolve() for path in args.comparison or []],
        samples=args.samples,
        per_cell=args.per_cell,
        seed=args.seed,
        full_previews=not args.no_full_previews,
    )
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
