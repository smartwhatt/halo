"""Contact sheets and rejection reports for a collection run.

Accepted records become one static, escaped HTML gallery with Pillow thumbnails,
attribution, license decisions, Thai/geo evidence and near-duplicate groups;
rejected candidates get a separate code/stage summary table.
"""

from __future__ import annotations

import html
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps

from ...paths import THUMBNAILS_DIR
from ...schemas import CollectionRejection, ImageRecord
from .base import SOURCE_DISPLAY_NAMES

_STYLE = """
:root { color-scheme: light dark; --muted: #666; --border: #d0d0d0; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0 auto; max-width: 1400px;
       padding: 1.5rem; line-height: 1.4; }
h1 { margin: 0 0 0.25rem; font-size: 1.5rem; }
h2 { font-size: 1.1rem; margin: 1.5rem 0 0.5rem; }
p.generated { color: var(--muted); margin: 0 0 1rem; }
table.summary, table.rejections { border-collapse: collapse; margin: 0 0 1rem; font-size: 0.9rem; }
table.summary th, table.summary td, table.rejections th, table.rejections td { border: 1px solid var(--border);
       padding: 0.3rem 0.6rem; text-align: left; vertical-align: top; }
table.summary th { text-transform: uppercase; font-size: 0.72rem; letter-spacing: 0.04em; color: var(--muted); }
span.count { display: inline-block; min-width: 1.6rem; font-weight: 600; margin-right: 0.25rem; }
main.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 1rem; }
figure.card { margin: 0; border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
       display: flex; flex-direction: column; }
figure.card img { width: 100%; height: 200px; object-fit: cover; display: block; background: #eee; }
figure.card figcaption { padding: 0.5rem 0.7rem 0.7rem; font-size: 0.82rem; }
div.id { font-family: ui-monospace, monospace; font-weight: 600; margin-bottom: 0.25rem; }
span.badge { font-family: system-ui, sans-serif; font-weight: 400; font-size: 0.7rem; border: 1px solid var(--border);
       border-radius: 999px; padding: 0 0.4rem; margin-left: 0.3rem; }
div.attr { margin-top: 0.3rem; }
div.meta { color: var(--muted); margin-top: 0.2rem; }
code { font-family: ui-monospace, monospace; font-size: 0.85em; }
nav.pages { margin: 1.5rem 0 0; display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
nav.pages a, nav.pages span.current { padding: 0.2rem 0.55rem; border: 1px solid var(--border); border-radius: 6px;
       text-decoration: none; }
nav.pages span.current { font-weight: 700; }
"""


def _human_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.1f} KiB"
    return f"{size / 1024**2:.1f} MiB"


def _relative_href(target: Path, start: Path) -> str:
    """Return a URL-safe path from `start` to `target`, preferring a relative one."""
    resolved_target = target.resolve()
    try:
        relative = resolved_target.relative_to(start.resolve())
    except ValueError:
        relative = Path(os.path.relpath(resolved_target, start.resolve()))
    return quote(relative.as_posix())


def _thumbnail(record: ImageRecord, data_root: Path, max_thumb_width: int) -> Path:
    """Render (or reuse) the JPEG thumbnail for one record; the stored image must exist."""
    source = data_root / record.content.storage_path
    if not source.is_file():
        raise FileNotFoundError(f"stored image for {record.image_id} is missing: {source}")
    target = data_root / THUMBNAILS_DIR / f"{record.image_id}.jpg"
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        oriented = ImageOps.exif_transpose(image)
        converted = oriented.convert("RGB")
    converted.thumbnail((max_thumb_width, max_thumb_width), Image.Resampling.LANCZOS)
    converted.save(target, format="JPEG", quality=82)
    return target


def _summary_html(records: list[ImageRecord]) -> str:
    groups: tuple[tuple[str, Counter[str]], ...] = (
        ("domain", Counter(record.domain.value for record in records)),
        ("source", Counter(SOURCE_DISPLAY_NAMES.get(record.source, record.source.value) for record in records)),
        (
            "license",
            Counter(
                f"{record.license.name} ({record.license.id}) — {record.license.decision.value}" for record in records
            ),
        ),
        ("status", Counter(record.status.value for record in records)),
    )
    rows = []
    for name, counter in groups:
        if not counter:
            rows.append(f"<tr><th>{name}</th><td>—</td></tr>")
            continue
        cells = "".join(
            f'<td><span class="count">{count}</span>{html.escape(value)}</td>'
            for value, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        )
        rows.append(f"<tr><th>{name}</th>{cells}</tr>")
    return (
        f'<table class="summary"><tbody>{"".join(rows)}</tbody></table>'
        f'<p class="generated">{len(records)} accepted image(s)</p>'
    )


def _thai_evidence(record: ImageRecord) -> str:
    relevance = record.thai_relevance
    if relevance is None:
        return "—"
    label = relevance.label
    if relevance.evidence:
        return f"{label} ({'; '.join(relevance.evidence)})"
    return label


def _place(record: ImageRecord) -> str:
    geo = record.geo
    if geo is None:
        return "—"
    return geo.place_name or geo.country or geo.region or geo.country_code or "—"


def _card_html(record: ImageRecord, data_root: Path, page_path: Path, max_thumb_width: int) -> str:
    thumbnail = _thumbnail(record, data_root, max_thumb_width)
    thumbnail_href = _relative_href(thumbnail, page_path.parent)
    source_name = SOURCE_DISPLAY_NAMES.get(record.source, record.source.value)
    attribution = record.attribution
    author = attribution.author or attribution.credit or "unknown author"
    caption = record.caption or record.image_id
    return (
        '<figure class="card">'
        f'<img src="{html.escape(thumbnail_href, quote=True)}" alt="{html.escape(caption, quote=True)}" '
        'loading="lazy">'
        "<figcaption>"
        f'<div class="id">{html.escape(record.image_id)}'
        f'<span class="badge">{html.escape(record.status.value)}</span></div>'
        f'<div><a href="{html.escape(record.source_url, quote=True)}">{html.escape(source_name)}</a> · '
        f"<code>{html.escape(record.source_key)}</code></div>"
        f'<div class="attr">{html.escape(attribution.attribution_text)}</div>'
        f'<div class="attr">author: {html.escape(author)}</div>'
        f'<div class="meta">license <strong>{html.escape(record.license.name)}</strong> '
        f"({html.escape(record.license.id)}) — {html.escape(record.license.decision.value)}</div>"
        f'<div class="meta">{record.content.width}×{record.content.height} px · '
        f"{_human_bytes(record.content.bytes)}</div>"
        f'<div class="meta">Thai evidence: {html.escape(_thai_evidence(record))}</div>'
        f'<div class="meta">geo: {html.escape(_place(record))}</div>'
        f'<div class="meta">near-duplicate group: '
        f"<code>{html.escape(record.near_duplicate_group or '—')}</code></div>"
        "</figcaption></figure>"
    )


def _page_path(output_html: Path, page_number: int) -> Path:
    if page_number == 1:
        return output_html
    return output_html.with_name(f"{output_html.stem}_p{page_number:03d}{output_html.suffix}")


def _page_nav_html(page_paths: list[Path], current: int) -> str:
    if len(page_paths) <= 1:
        return ""
    links = []
    for index, path in enumerate(page_paths, start=1):
        if index == current:
            links.append(f'<span class="current">{index}</span>')
        else:
            links.append(f'<a href="{html.escape(quote(path.name), quote=True)}">{index}</a>')
    return f'<nav class="pages">pages: {"".join(links)}</nav>'


def _write_document(path: Path, title: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n",
        encoding="utf-8",
    )


def write_contact_sheet(
    records: list[ImageRecord],
    data_root: Path,
    output_html: Path,
    *,
    max_thumb_width: int = 320,
    page_size: int = 200,
) -> Path:
    """Write the thumbnail gallery for `records`; returns the first page's path.

    A run with more than `page_size` records is split into numbered pages linked
    from a nav bar; thumbnails are cached under `<data_root>/thumbnails/`.
    """
    if max_thumb_width < 1:
        raise ValueError("max_thumb_width must be at least 1")
    if page_size < 1:
        raise ValueError("page_size must be at least 1")
    root = Path(data_root)
    output = Path(output_html)
    chunks = [records[index : index + page_size] for index in range(0, len(records), page_size)] or [[]]
    page_paths = [_page_path(output, number) for number in range(1, len(chunks) + 1)]
    for number, chunk in enumerate(chunks, start=1):
        page_path = page_paths[number - 1]
        cards = "".join(_card_html(record, root, page_path, max_thumb_width) for record in chunk)
        body = (
            "<header>"
            f"<h1>Contact sheet — {html.escape(output.stem)}</h1>"
            f'<p class="generated">page {number} of {len(chunks)}</p>'
            "</header>"
            f"{_summary_html(records)}"
            f'<main class="grid">{cards or "<p>No accepted images in this run.</p>"}</main>'
            f"{_page_nav_html(page_paths, number)}"
        )
        _write_document(page_path, f"Contact sheet — {output.stem}", body)
    return output


def write_rejection_summary(
    rejections: list[CollectionRejection],
    manifest_paths: list[Path | str],
    output_html: Path,
) -> Path:
    """Write a code/stage rejection table with example candidate ids; returns its path."""
    grouped: dict[tuple[str, str], list[CollectionRejection]] = {}
    for rejection in rejections:
        grouped.setdefault((rejection.code, rejection.stage), []).append(rejection)
    rows = []
    for (code, stage), items in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        examples = ", ".join(f"<code>{html.escape(item.candidate_id)}</code>" for item in items[:5])
        rows.append(
            f"<tr><td><code>{html.escape(code)}</code></td><td>{html.escape(stage)}</td>"
            f'<td><span class="count">{len(items)}</span></td><td>{examples}</td></tr>'
        )
    manifests = "".join(f"<li><code>{html.escape(str(path))}</code></li>" for path in manifest_paths)
    body = (
        "<header>"
        f"<h1>Rejection summary — {html.escape(Path(output_html).stem)}</h1>"
        f'<p class="generated">{len(rejections)} rejection(s) across {len(grouped)} code/stage group(s)</p>'
        "</header>"
        f"<h2>Manifests</h2><ul>{manifests or '<li>—</li>'}</ul>"
        "<h2>Reasons</h2>"
        '<table class="rejections"><thead><tr><th>code</th><th>stage</th><th>count</th><th>examples</th></tr>'
        f"</thead><tbody>{''.join(rows) or '<tr><td colspan="4">No rejections.</td></tr>'}</tbody></table>"
    )
    output = Path(output_html)
    _write_document(output, f"Rejection summary — {output.stem}", body)
    return output
