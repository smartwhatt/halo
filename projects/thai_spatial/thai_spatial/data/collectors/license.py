"""License parsing and the allowlist policy.

The default policy admits CC0, verified public domain and CC BY, makes CC BY-SA
opt-in, and refuses NC, ND, unknown and contradictory claims. A claim coming from
an aggregator (Openverse) rather than the source's own API is not trusted by
default, so it reaches the data only when the policy explicitly allows it. Every
decision carries a reason string that lands in the collection manifest.

The parser normalizes the license spellings real sources return — Wikimedia short
names, Flickr license names, Openverse slugs, SPDX ids and license URLs — and
returns None for anything it cannot parse additively, so the caller refuses the
image instead of guessing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from ...config import load_yaml
from ...paths import CONFIG_DIR
from ...schemas import Attribution, ImageSource, LicenseDecision, LicenseInfo, VerificationMethod

CC0 = "cc0-1.0"
PUBLIC_DOMAIN = "public-domain"
#: The committed allowlist every collector and merge driver reads by default.
LICENSE_POLICY_PATH = CONFIG_DIR / "data" / "license_policy.yaml"

#: Canonical ids per license family, newest first. The policy decides by family.
LICENSE_IDS: dict[str, tuple[str, ...]] = {
    "cc0": (CC0,),
    "public-domain": (PUBLIC_DOMAIN,),
    "cc-by": ("cc-by-4.0", "cc-by-3.0", "cc-by-2.5", "cc-by-2.0"),
    "cc-by-sa": ("cc-by-sa-4.0", "cc-by-sa-3.0", "cc-by-sa-2.5", "cc-by-sa-2.0"),
    "cc-by-nc": ("cc-by-nc-4.0", "cc-by-nc-3.0", "cc-by-nc-2.5", "cc-by-nc-2.0"),
    "cc-by-nd": ("cc-by-nd-4.0", "cc-by-nd-3.0", "cc-by-nd-2.5", "cc-by-nd-2.0"),
    "cc-by-nc-sa": ("cc-by-nc-sa-4.0", "cc-by-nc-sa-3.0", "cc-by-nc-sa-2.5", "cc-by-nc-sa-2.0"),
    "cc-by-nc-nd": ("cc-by-nc-nd-4.0", "cc-by-nc-nd-3.0", "cc-by-nc-nd-2.5", "cc-by-nc-nd-2.0"),
}

_FAMILY_LABELS: dict[str, str] = {
    "cc0": "CC0",
    "public-domain": "Public domain",
    "cc-by": "Creative Commons Attribution",
    "cc-by-sa": "Creative Commons Attribution-ShareAlike",
    "cc-by-nc": "Creative Commons Attribution-NonCommercial",
    "cc-by-nd": "Creative Commons Attribution-NoDerivatives",
    "cc-by-nc-sa": "Creative Commons Attribution-NonCommercial-ShareAlike",
    "cc-by-nc-nd": "Creative Commons Attribution-NonCommercial-NoDerivatives",
}

_VERSION_RE = re.compile(r"(\d+\.\d+)")
_CC_URL_RE = re.compile(
    r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/?(?:(\d+\.\d+))?",
    re.IGNORECASE,
)
_CC0_RE = re.compile(r"\bcc[\s_-]*0(?:[\s_-]*1\.0)?\b|\bcreativecommons[\s_-]*zero\b")
_PD_RE = re.compile(r"\bpublic[\s_-]*domain\b|\bpd(?:[\s_-]*(?:us|self|art|old))?\b")
_MARKERS = {
    "nc": re.compile(r"\bnc\b"),
    "nd": re.compile(r"\bnd\b"),
    "sa": re.compile(r"\bsa\b"),
}
# Ordered from most to least restrictive so the strictest matching family wins.
_FAMILY_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cc-by-nc-nd", re.compile(r"\b(?:cc[\s_/-]*)?by[\s_/-]*nc[\s_/-]*nd\b")),
    ("cc-by-nc-sa", re.compile(r"\b(?:cc[\s_/-]*)?by[\s_/-]*nc[\s_/-]*sa\b")),
    ("cc-by-nc", re.compile(r"\b(?:cc[\s_/-]*)?by[\s_/-]*nc\b")),
    ("cc-by-nd", re.compile(r"\b(?:cc[\s_/-]*)?by[\s_/-]*nd\b")),
    ("cc-by-sa", re.compile(r"\b(?:cc[\s_/-]*)?by[\s_/-]*sa\b")),
    ("cc-by", re.compile(r"\bcc[\s_/-]*by\b")),
)


@dataclass(frozen=True)
class LicenseClaim:
    """A parsed license with its capabilities and canonical identity."""

    id: str
    family: str
    name: str
    url: str
    share_alike: bool
    commercial_ok: bool
    derivatives_ok: bool


def _license_name(family: str, license_id: str) -> str:
    if family in ("cc0", "public-domain"):
        return _FAMILY_LABELS[family]
    return f"{_FAMILY_LABELS[family]} {license_id.rsplit('-', 1)[-1]}"


def _license_url(family: str, license_id: str) -> str:
    if family == "cc0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    if family == "public-domain":
        return "https://creativecommons.org/publicdomain/mark/1.0/"
    return f"https://creativecommons.org/licenses/{family.removeprefix('cc-')}/{license_id.rsplit('-', 1)[-1]}/"


LICENSE_NAMES: dict[str, str] = {
    license_id: _license_name(family, license_id)
    for family, license_ids in LICENSE_IDS.items()
    for license_id in license_ids
}
LICENSE_URLS: dict[str, str] = {
    license_id: _license_url(family, license_id)
    for family, license_ids in LICENSE_IDS.items()
    for license_id in license_ids
}


def _claim_for(license_id: str) -> LicenseClaim:
    family = next(family for family, ids in LICENSE_IDS.items() if license_id in ids)
    return LicenseClaim(
        id=license_id,
        family=family,
        name=LICENSE_NAMES[license_id],
        url=LICENSE_URLS[license_id],
        share_alike="sa" in family.split("-"),
        commercial_ok="nc" not in family.split("-"),
        derivatives_ok="nd" not in family.split("-"),
    )


def _pick_version_id(family: str, version: str | None) -> str:
    candidates = LICENSE_IDS[family]
    if version is not None:
        for candidate in candidates:
            if candidate.endswith(version):
                return candidate
    return candidates[0]


def _restrictions(family: str) -> frozenset[str]:
    """Return the restriction tokens a family carries (`nc`, `nd`, `sa`)."""
    tokens = set(family.split("-"))
    return frozenset(token for token in ("nc", "nd", "sa") if token in tokens)


def _normalise(text: str) -> str:
    """Rewrite long license names to their short tokens before pattern matching."""
    lowered = text.lower()
    lowered = lowered.replace("creativecommons", "cc").replace("creative commons", "cc")
    lowered = re.sub(r"\battribution\b", "by", lowered)
    lowered = re.sub(r"\bnon[\s_-]*commercial\b", "nc", lowered)
    lowered = re.sub(r"\bshare[\s_-]*alike\b", "sa", lowered)
    lowered = re.sub(r"\bno[\s_-]*derivatives?\b", "nd", lowered)
    lowered = re.sub(r"\blicen[cs]es?\b", " ", lowered)
    return lowered


def _claim_from_url(text: str) -> LicenseClaim | None:
    match = _CC_URL_RE.search(text)
    if match is None:
        return None
    kind, code, version = match.groups()
    if kind.lower() == "publicdomain":
        family = "cc0" if code.lower() == "zero" else "public-domain"
    else:
        family = f"cc-{code.lower()}"
        if family not in LICENSE_IDS:
            return None
    return _claim_for(_pick_version_id(family, version))


def parse_license_text(raw: str | None) -> LicenseClaim | None:
    """Parse one license claim; None means unknown, contradictory or unparseable.

    Handles Wikimedia short names ("CC BY-SA 4.0"), Flickr-style names
    ("Creative Commons Attribution"), Openverse/SPDX slugs ("by-sa", "cc-by-4.0")
    and license URLs. Two licenses whose restrictions are incompatible (for
    example ShareAlike with NonCommercial) are contradictory and return None.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    from_url = _claim_from_url(text)
    if from_url is not None:
        return from_url
    normalised = _normalise(text)
    has_marker = {marker for marker, pattern in _MARKERS.items() if pattern.search(normalised)}
    if _CC0_RE.search(normalised):
        return _claim_for(CC0) if not has_marker else None
    if _PD_RE.search(normalised):
        return _claim_for(PUBLIC_DOMAIN) if not has_marker else None
    hits = [family for family, pattern in _FAMILY_RE if pattern.search(normalised)]
    if not hits:
        return None
    restrictions = {family: _restrictions(family) for family in hits}
    maximal = [family for family in hits if not any(restrictions[other] > restrictions[family] for other in hits)]
    if len(maximal) > 1:
        return None
    family = maximal[0]
    if has_marker - set(family.split("-")):
        return None
    version_match = _VERSION_RE.search(text)
    version = version_match.group(1) if version_match else None
    return _claim_for(_pick_version_id(family, version))


@dataclass(frozen=True)
class LicensePolicy:
    """An allowlist with a verified-source requirement and an aggregator stance."""

    allow_families: tuple[str, ...] = ("cc0", "public-domain", "cc-by")
    opt_in_families: tuple[str, ...] = ("cc-by-sa",)
    accept_opt_in: bool = False
    #: What a claim whose only evidence is aggregator metadata becomes:
    #: "reject" | "opt_in" | "allow_public_domain".
    aggregator_claims: str = "reject"
    #: Sources whose own API/site is authoritative for the license it returns.
    trusted_license_sources: tuple[str, ...] = ("wikimedia_commons", "flickr", "dollar_street", "inaturalist")

    _VALID_STANCES: ClassVar[frozenset[str]] = frozenset({"reject", "opt_in", "allow_public_domain"})
    _KNOWN_FAMILIES: ClassVar[frozenset[str]] = frozenset(LICENSE_IDS)

    def classify(
        self,
        claim: LicenseClaim | None,
        *,
        source: ImageSource,
        verification_method: VerificationMethod,
    ) -> tuple[LicenseDecision, str]:
        """Return the policy decision and a human-readable reason for it."""
        if claim is None:
            return LicenseDecision.DENY, "unknown, unparseable or contradictory license"
        if not claim.commercial_ok or not claim.derivatives_ok:
            return LicenseDecision.DENY, f"{claim.id} is non-commercial or no-derivatives, which the policy refuses"
        trusted = (
            source.value in self.trusted_license_sources and verification_method is not VerificationMethod.AGGREGATOR
        )
        if not trusted:
            if self.aggregator_claims == "reject":
                return LicenseDecision.DENY, f"{claim.id} only from aggregator metadata, not the source's own API"
            if self.aggregator_claims == "opt_in":
                return LicenseDecision.OPT_IN, f"{claim.id} only from aggregator metadata; opt in to trust it"
            if claim.family not in ("cc0", "public-domain"):
                return LicenseDecision.OPT_IN, f"{claim.id} only from aggregator metadata; opt in to trust it"
        if claim.family in self.allow_families:
            return LicenseDecision.ALLOW, f"{claim.id} is on the allowlist"
        if claim.family in self.opt_in_families:
            if self.accept_opt_in:
                return LicenseDecision.ALLOW, f"{claim.id} is allowed because the share-alike opt-in is on"
            return LicenseDecision.OPT_IN, f"{claim.id} is share-alike and needs the opt-in"
        return LicenseDecision.DENY, f"{claim.id} is not on the allowlist"

    def admits(self, decision: LicenseDecision) -> bool:
        """Whether the policy lets a decision into the dataset."""
        return decision is LicenseDecision.ALLOW or (decision is LicenseDecision.OPT_IN and self.accept_opt_in)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> LicensePolicy:
        """Build a policy from the `licenses` config section, refusing unknown keys."""
        allowed_names = {
            "allow_families",
            "opt_in_families",
            "accept_opt_in",
            "aggregator_claims",
            "trusted_license_sources",
        }
        unknown = sorted(set(mapping) - allowed_names)
        if unknown:
            raise ValueError(f"unknown license policy key(s): {unknown}")
        kwargs: dict[str, Any] = dict(mapping)
        for name in ("allow_families", "opt_in_families", "trusted_license_sources"):
            if name in kwargs:
                kwargs[name] = tuple(kwargs[name])
        policy = cls(**kwargs)
        if policy.aggregator_claims not in cls._VALID_STANCES:
            raise ValueError(
                f"aggregator_claims must be one of {sorted(cls._VALID_STANCES)}, got {policy.aggregator_claims!r}"
            )
        unknown_families = (set(policy.allow_families) | set(policy.opt_in_families)) - cls._KNOWN_FAMILIES
        if unknown_families:
            raise ValueError(f"unknown license famil(ies) in policy: {sorted(unknown_families)}")
        return policy


def load_license_policy(path: Path = LICENSE_POLICY_PATH) -> LicensePolicy:
    """Load and validate the committed license allowlist from YAML."""
    section = load_yaml(path).get("licenses")
    if not isinstance(section, Mapping):
        raise ValueError(f"{path} must hold a top-level licenses mapping")
    return LicensePolicy.from_mapping(section)


def utc_now() -> str:
    """Return the current UTC time in the schemas' timestamp format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_license_info(
    raw: str | None,
    *,
    policy: LicensePolicy,
    source: ImageSource,
    verification_method: VerificationMethod,
    verified_at: str | None = None,
) -> LicenseInfo:
    """Parse a raw license claim, apply the policy, and return a complete record.

    A denied claim is still represented so the manifest can count it; the record
    stays unverified, which `LicenseInfo.validate` requires for denied claims.
    """
    claim = parse_license_text(raw)
    decision, reason = policy.classify(claim, source=source, verification_method=verification_method)
    verified = decision is not LicenseDecision.DENY
    return LicenseInfo(
        id=claim.id if claim is not None else "unknown",
        name=claim.name if claim is not None else "Unknown",
        decision=decision,
        decision_reason=reason,
        verified=verified,
        verification_method=verification_method,
        verified_at=verified_at or utc_now(),
        url=claim.url if claim is not None else None,
        raw=raw,
        share_alike=claim.share_alike if claim is not None else False,
        attribution_required=True,
        commercial_ok=claim.commercial_ok if claim is not None else False,
        derivatives_ok=claim.derivatives_ok if claim is not None else False,
    )


def compose_attribution(
    *,
    author: str | None,
    credit: str | None,
    license_info: LicenseInfo,
    source_url: str,
    source_name: str,
) -> Attribution:
    """Build the attribution line an exported dataset must display.

    Format: "<author or credit>, <license name> (<license id>), via <source>, <page URL>".
    A missing author is shown as "unknown author" so the dataset card exposes the
    gap instead of hiding it.
    """
    name = author or credit or "unknown author"
    attribution = f"{name}, {license_info.name} ({license_info.id}), via {source_name}, {source_url}"
    return Attribution(
        author=author,
        credit=credit,
        attribution_text=attribution,
        license_url=license_info.url,
        source_page_url=source_url,
    )
