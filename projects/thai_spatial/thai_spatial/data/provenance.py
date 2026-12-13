"""Audit stored-metadata provenance of real images, apart from cultural relevance.

An image record's `domain` asserts a Thai or general origin; this module checks
that assertion against evidence the record still carries — in-Thailand GPS,
Thai-script text, Thai place names — without trusting the collector's
`thai_relevance` label or metadata fields it did not store. Assessment is pure
and deterministic, so an audit can be rerun on the same records.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..schemas import Domain, ImageRecord, ImageSource
from .collectors.wikimedia import THAI_PLACE_MARKERS, THAI_SCRIPT_RE, in_thailand, names_thai_place

#: One run of Thai script; built from the collector's detector so both recognise
#: exactly the same character range.
_THAI_PHRASE_RE = re.compile(rf"(?:{THAI_SCRIPT_RE.pattern})+")

#: Markers for the country as a whole; on their own they say only that someone
#: labelled the image Thai, so a record whose whole evidence is one of these is a
#: weak claim.
_COUNTRY_MARKERS = frozenset({"thai", "thailand", "siam"})

#: Markers that name a locality inside Thailand instead of the country as a whole.
_LOCALITY_MARKERS = tuple(marker for marker in THAI_PLACE_MARKERS if marker not in _COUNTRY_MARKERS)

#: Report terms and samples are for a human reading the audit, not a metadata dump.
_MAX_TERM_CHARS = 60
_MAX_TERMS = 5
_MAX_SAMPLES = 20


class EvidenceTier(StrEnum):
    """The strongest provenance evidence an image record's stored metadata carries.

    `QUERY_ONLY` is reserved: discovery query text is collection provenance, not
    image evidence, so `assess_image` never assigns it.
    """

    GEO_INSIDE = "geo_inside"
    THAI_SCRIPT = "thai_script"
    THAI_PLACE_NAME = "thai_place_name"
    SOURCE_CATEGORY_ONLY = "source_category_only"
    QUERY_ONLY = "query_only"
    NONE = "none"


#: Tiers that support a `thai_real` domain claim on their own.
_STRONG_TIERS = frozenset({EvidenceTier.GEO_INSIDE, EvidenceTier.THAI_SCRIPT, EvidenceTier.THAI_PLACE_NAME})


@dataclass(frozen=True, kw_only=True)
class ProvenanceAssessment:
    """One record's provenance evidence: strongest tier, audit flags and report terms."""

    image_id: str
    domain: Domain
    source: ImageSource
    tier: EvidenceTier
    cultural_terms: list[str]
    place_terms: list[str]
    provenance_ok: bool
    provenance_flags: list[str]
    cultural_signal: bool


def _summarise(text: str) -> str:
    """Collapse whitespace and truncate one report term."""
    return " ".join(text.split())[:_MAX_TERM_CHARS]


def _thai_script_terms(record: ImageRecord) -> list[str]:
    """Return distinct Thai-script phrases from the record's title, description, categories and tags."""
    texts = [record.source_key, record.caption, record.description, *record.categories, *record.tags]
    terms: list[str] = []
    for text in texts:
        if not text:
            continue
        for match in _THAI_PHRASE_RE.finditer(text):
            term = _summarise(match.group(0))
            if term and term not in terms:
                terms.append(term)
                if len(terms) == _MAX_TERMS:
                    return terms
    return terms


def _place_fields(record: ImageRecord) -> list[tuple[str, str]]:
    """Stored metadata fields that can name a place, with the label the report shows."""
    fields = [("title", record.source_key), ("title", record.caption)]
    fields.extend(("category", category) for category in record.categories)
    fields.extend(("tag", tag) for tag in record.tags)
    return [(name, text) for name, text in fields if text]


def _names_thai_locality(text: str) -> bool:
    """Whether text names a locality inside Thailand rather than the country as a whole."""
    lowered = text.lower()
    return any(marker in lowered for marker in _LOCALITY_MARKERS)


def _thai_place_evidence(record: ImageRecord) -> tuple[list[str], bool]:
    """Return the record's Thai place-name terms and whether any names a locality."""
    terms: list[str] = []
    names_locality = False
    for field_name, text in _place_fields(record):
        if not names_thai_place(text):
            continue
        names_locality = names_locality or _names_thai_locality(text)
        term = f"{field_name}: {_summarise(text)}"
        if len(terms) < _MAX_TERMS and term not in terms:
            terms.append(term)
    return terms, names_locality


def assess_image(record: ImageRecord) -> ProvenanceAssessment:
    """Assess one record's stored-metadata provenance evidence; pure and deterministic.

    The tier is the strongest evidence present, in strength order: in-Thailand
    GPS, Thai script, a named Thai locality, then a broad country claim.
    `provenance_ok` says the declared domain is supported: `thai_real` needs a
    strong tier with no GPS contradicting it, `general_real` needs no Thai
    evidence, and `rendered` has no provenance claim to check. `cultural_signal`
    marks Thai cultural vocabulary in the metadata; it cannot establish visual
    cultural relevance.
    """
    cultural_terms = _thai_script_terms(record)
    place_terms, names_locality = _thai_place_evidence(record)
    geo = record.geo
    has_coordinates = geo is not None and geo.latitude is not None and geo.longitude is not None
    geo_inside = has_coordinates and in_thailand(geo.latitude, geo.longitude)
    geo_outside = has_coordinates and not geo_inside

    if geo_inside:
        tier = EvidenceTier.GEO_INSIDE
    elif cultural_terms:
        tier = EvidenceTier.THAI_SCRIPT
    elif names_locality:
        tier = EvidenceTier.THAI_PLACE_NAME
    elif place_terms:
        tier = EvidenceTier.SOURCE_CATEGORY_ONLY
    else:
        tier = EvidenceTier.NONE

    provenance_flags: list[str] = []
    if record.domain is Domain.THAI_REAL:
        if tier is EvidenceTier.NONE:
            provenance_flags.append("no_thai_evidence")
        elif tier is EvidenceTier.SOURCE_CATEGORY_ONLY:
            provenance_flags.append("weak_category_only")
        if geo_outside:
            provenance_flags.append("non_thai_geo")
        if tier is EvidenceTier.THAI_SCRIPT and not geo_inside:
            provenance_flags.append("script_without_geo")
        provenance_ok = tier in _STRONG_TIERS and not geo_outside
    elif record.domain is Domain.GENERAL_REAL:
        if tier is not EvidenceTier.NONE:
            provenance_flags.append("thai_evidence_on_general")
        provenance_ok = tier is EvidenceTier.NONE
    else:
        provenance_ok = True

    return ProvenanceAssessment(
        image_id=record.image_id,
        domain=record.domain,
        source=record.source,
        tier=tier,
        cultural_terms=cultural_terms,
        place_terms=place_terms,
        provenance_ok=provenance_ok,
        provenance_flags=provenance_flags,
        cultural_signal=bool(cultural_terms or names_locality),
    )


def _sorted_counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _rate(part: int, total: int) -> float | None:
    return round(part / total, 4) if total else None


def _group_summary(assessments: Sequence[ProvenanceAssessment]) -> dict[str, Any]:
    """Count the provenance outcomes of an already-filtered group and their ok rate."""
    provenance_ok = sum(1 for assessment in assessments if assessment.provenance_ok)
    return {
        "total": len(assessments),
        "by_tier": _sorted_counts(assessment.tier.value for assessment in assessments),
        "provenance_ok": provenance_ok,
        "provenance_ok_rate": _rate(provenance_ok, len(assessments)),
        "flagged": sum(1 for assessment in assessments if assessment.provenance_flags),
        "cultural_signal": sum(1 for assessment in assessments if assessment.cultural_signal),
    }


def _source_summary(assessments: Sequence[ProvenanceAssessment], source: ImageSource) -> dict[str, Any]:
    """Count one source's provenance outcomes and its domain mix."""
    selected = [assessment for assessment in assessments if assessment.source is source]
    return {**_group_summary(selected), "by_domain": _sorted_counts(a.domain.value for a in selected)}


def audit_images(records: Sequence[ImageRecord]) -> dict[str, Any]:
    """Summarise provenance evidence and audit flags across a set of image records.

    Counts domains, sources, evidence tiers and flags; rates `thai_real`
    provenance and the metadata cultural signal; samples flagged image ids and
    the `general_real` records carrying Thai evidence (a mislabel the other way).
    """
    assessments = [assess_image(record) for record in records]
    total = len(assessments)
    flagged = [assessment for assessment in assessments if assessment.provenance_flags]
    cultural_signal = sum(1 for assessment in assessments if assessment.cultural_signal)
    general_thai = [
        assessment
        for assessment in assessments
        if assessment.domain is Domain.GENERAL_REAL and assessment.tier is not EvidenceTier.NONE
    ]
    domains = sorted({assessment.domain for assessment in assessments}, key=lambda domain: domain.value)
    sources = sorted({assessment.source for assessment in assessments}, key=lambda source: source.value)
    return {
        "images": {
            "total": total,
            "by_domain": _sorted_counts(assessment.domain.value for assessment in assessments),
            "by_source": _sorted_counts(assessment.source.value for assessment in assessments),
            "cultural_signal": cultural_signal,
            "cultural_signal_rate": _rate(cultural_signal, total),
        },
        "provenance": {
            "by_tier": _sorted_counts(assessment.tier.value for assessment in assessments),
            "by_domain": {
                domain.value: _group_summary([assessment for assessment in assessments if assessment.domain is domain])
                for domain in domains
            },
            "thai_real": _group_summary(
                [assessment for assessment in assessments if assessment.domain is Domain.THAI_REAL]
            ),
            "by_source": {source.value: _source_summary(assessments, source) for source in sources},
            "flag_counts": _sorted_counts(flag for assessment in assessments for flag in assessment.provenance_flags),
            "flagged_total": len(flagged),
            "flagged_samples": [
                {
                    "image_id": assessment.image_id,
                    "domain": assessment.domain.value,
                    "source": assessment.source.value,
                    "tier": assessment.tier.value,
                    "provenance_flags": list(assessment.provenance_flags),
                }
                for assessment in flagged[:_MAX_SAMPLES]
            ],
        },
        "general_real_with_thai_evidence": {
            "count": len(general_thai),
            "by_source": _sorted_counts(assessment.source.value for assessment in general_thai),
            "by_tier": _sorted_counts(assessment.tier.value for assessment in general_thai),
            "image_ids": [assessment.image_id for assessment in general_thai],
        },
    }


def _format_rate(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a Markdown audit report for a README or review note."""
    images = report["images"]
    provenance = report["provenance"]
    thai_real = provenance["thai_real"]
    general_real = report["general_real_with_thai_evidence"]
    lines = [
        "# Thai provenance audit",
        "",
        f"- images: **{images['total']}** by domain {images['by_domain']}",
        f"- provenance ok (thai_real): **{thai_real['provenance_ok']}/{thai_real['total']}** "
        f"({_format_rate(thai_real['provenance_ok_rate'])})",
        f"- flagged images: **{provenance['flagged_total']}**",
        f"- cultural signal: **{images['cultural_signal']}** ({_format_rate(images['cultural_signal_rate'])})",
        f"- general_real images with Thai evidence: **{general_real['count']}**",
        "",
        "## Evidence tiers",
        "",
        "| tier | images |",
        "|---|---|",
    ]
    lines += [f"| {tier} | {count} |" for tier, count in provenance["by_tier"].items()]
    lines += ["", "## Flags", "", "| flag | images |", "|---|---|"]
    lines += [f"| {flag} | {count} |" for flag, count in provenance["flag_counts"].items()]
    lines += [
        "",
        "## Provenance ok by domain",
        "",
        "| domain | total | provenance ok | ok rate | flagged |",
        "|---|---|---|---|---|",
    ]
    for domain, row in provenance["by_domain"].items():
        lines.append(
            f"| {domain} | {row['total']} | {row['provenance_ok']} | "
            f"{_format_rate(row['provenance_ok_rate'])} | {row['flagged']} |"
        )
    lines += ["", "## Sources", "", "| source | total | provenance ok | flagged |", "|---|---|---|---|"]
    for source, row in provenance["by_source"].items():
        lines.append(f"| {source} | {row['total']} | {row['provenance_ok']} | {row['flagged']} |")
    lines += ["", "## Flagged samples", ""]
    if provenance["flagged_samples"]:
        for sample in provenance["flagged_samples"]:
            flags = ", ".join(sample["provenance_flags"])
            lines.append(
                f"- `{sample['image_id']}` ({sample['domain']}, {sample['source']}): {sample['tier']}, {flags}"
            )
    else:
        lines.append("- none")
    lines += [
        "",
        "## General real images with Thai evidence",
        "",
        f"{general_real['count']} records; first ids: {', '.join(general_real['image_ids'][:_MAX_SAMPLES]) or 'none'}",
        "",
    ]
    return "\n".join(lines)
