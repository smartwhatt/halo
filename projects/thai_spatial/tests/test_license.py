"""License parsing and allowlist-policy tests.

The policy is the only gate between a source's metadata and stored image data, so
these tests pin the admitted families, the refusals (NC/ND/unknown/contradictory)
and the aggregator stance rather than only the happy path.
"""

from __future__ import annotations

import json

import pytest

from thai_spatial.data.collectors.license import (
    LicensePolicy,
    build_license_info,
    compose_attribution,
    load_license_policy,
    parse_license_text,
)
from thai_spatial.paths import SCHEMA_DIR
from thai_spatial.schemas import ImageSource, LicenseDecision, VerificationMethod


@pytest.mark.parametrize(
    ("raw", "license_id", "family", "share_alike"),
    [
        ("CC0", "cc0-1.0", "cc0", False),
        ("CC0 1.0 Universal", "cc0-1.0", "cc0", False),
        ("Public domain", "public-domain", "public-domain", False),
        ("PD-US", "public-domain", "public-domain", False),
        ("CC BY 4.0", "cc-by-4.0", "cc-by", False),
        ("CC BY 3.0", "cc-by-3.0", "cc-by", False),
        ("by-sa/4.0", "cc-by-sa-4.0", "cc-by-sa", True),
        ("CC BY-SA 4.0", "cc-by-sa-4.0", "cc-by-sa", True),
        ("Creative Commons Attribution-ShareAlike 3.0", "cc-by-sa-3.0", "cc-by-sa", True),
        ("cc-by-nc-4.0", "cc-by-nc-4.0", "cc-by-nc", False),
        ("CC BY-NC-SA 4.0", "cc-by-nc-sa-4.0", "cc-by-nc-sa", True),
        ("CC BY-ND 3.0", "cc-by-nd-3.0", "cc-by-nd", False),
        ("https://creativecommons.org/licenses/by/4.0/", "cc-by-4.0", "cc-by", False),
    ],
)
def test_parse_known_license_text(raw: str, license_id: str, family: str, share_alike: bool) -> None:
    claim = parse_license_text(raw)
    assert claim is not None
    assert claim.id == license_id
    assert claim.family == family
    assert claim.share_alike is share_alike
    assert claim.url.startswith("https://creativecommons.org/")


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "All rights reserved",
        "unknown",
        "fair use",
        "CC BY 4.0, non-commercial use only",
        "CC BY-SA 4.0 and CC BY-NC 4.0",
        "Photo by John",
    ],
)
def test_parse_unknown_conflicting_or_restricted_returns_none(raw: str | None) -> None:
    assert parse_license_text(raw) is None


def test_license_policy_admits_and_refuses_the_right_families() -> None:
    policy = LicensePolicy()
    cases = {
        "CC0": LicenseDecision.ALLOW,
        "Public domain": LicenseDecision.ALLOW,
        "CC BY 4.0": LicenseDecision.ALLOW,
        "CC BY-SA 4.0": LicenseDecision.OPT_IN,
        "CC BY-NC 4.0": LicenseDecision.DENY,
        "CC BY-ND 4.0": LicenseDecision.DENY,
        "All rights reserved": LicenseDecision.DENY,
    }
    for raw, expected in cases.items():
        info = build_license_info(
            raw, policy=policy, source=ImageSource.WIKIMEDIA_COMMONS, verification_method="source_api"
        )
        assert info.decision is expected, raw
        assert info.decision_reason
    assert policy.admits(LicenseDecision.ALLOW)
    assert not policy.admits(LicenseDecision.OPT_IN)
    assert not policy.admits(LicenseDecision.DENY)


def test_share_alike_opt_in_reaches_allow() -> None:
    policy = LicensePolicy(accept_opt_in=True)
    info = build_license_info(
        "CC BY-SA 4.0", policy=policy, source=ImageSource.WIKIMEDIA_COMMONS, verification_method="source_api"
    )
    assert info.decision is LicenseDecision.ALLOW
    assert policy.admits(info.decision)


def test_aggregator_claims_are_not_trusted_by_default() -> None:
    policy = LicensePolicy()
    info = build_license_info(
        "CC BY 4.0", policy=policy, source=ImageSource.OPENVERSE, verification_method="aggregator"
    )
    assert info.decision is LicenseDecision.DENY
    assert "aggregator" in info.decision_reason


def test_aggregator_stances() -> None:
    opt_in = LicensePolicy(aggregator_claims="opt_in")
    info = build_license_info(
        "CC BY 4.0", policy=opt_in, source=ImageSource.OPENVERSE, verification_method="aggregator"
    )
    assert info.decision is LicenseDecision.OPT_IN

    public_domain_ok = LicensePolicy(aggregator_claims="allow_public_domain")
    info = build_license_info(
        "CC0", policy=public_domain_ok, source=ImageSource.OPENVERSE, verification_method="aggregator"
    )
    assert info.decision is LicenseDecision.ALLOW
    still_untrusted = build_license_info(
        "CC BY 4.0", policy=public_domain_ok, source=ImageSource.OPENVERSE, verification_method="aggregator"
    )
    assert still_untrusted.decision is LicenseDecision.OPT_IN


def test_source_api_trust_beats_aggregator_flag() -> None:
    policy = LicensePolicy()
    info = build_license_info(
        "CC BY 4.0", policy=policy, source=ImageSource.FLICKR, verification_method=VerificationMethod.SOURCE_API
    )
    assert info.decision is LicenseDecision.ALLOW


def test_policy_rejects_unknown_config_keys_and_families() -> None:
    with pytest.raises(ValueError, match="unknown license policy key"):
        LicensePolicy.from_mapping({"nope": True})
    with pytest.raises(ValueError, match="unknown license famil"):
        LicensePolicy.from_mapping({"allow_families": ["cc-by-sa", "cc-by-fake"]})
    with pytest.raises(ValueError, match="aggregator_claims"):
        LicensePolicy.from_mapping({"aggregator_claims": "trust_me"})


def test_policy_from_mapping_keeps_sequence_types() -> None:
    policy = LicensePolicy.from_mapping({"allow_families": ["cc0"], "opt_in_families": ["cc-by-sa"]})
    assert policy.allow_families == ("cc0",)
    assert policy.opt_in_families == ("cc-by-sa",)


def test_denied_license_is_unverified_and_cannot_be_invalid() -> None:
    info = build_license_info(
        "CC BY-NC 4.0", policy=LicensePolicy(), source=ImageSource.WIKIMEDIA_COMMONS, verification_method="source_api"
    )
    assert info.decision is LicenseDecision.DENY
    assert info.verified is False
    info.validate()


def test_compose_attribution_keeps_author_credit_and_source() -> None:
    info = build_license_info(
        "CC BY 4.0", policy=LicensePolicy(), source=ImageSource.WIKIMEDIA_COMMONS, verification_method="source_api"
    )
    attribution = compose_attribution(
        author="Example Author",
        credit=None,
        license_info=info,
        source_url="https://commons.wikimedia.org/wiki/File:X.jpg",
        source_name="Wikimedia Commons",
    )
    assert "Example Author" in attribution.attribution_text
    assert "cc-by-4.0" in attribution.attribution_text
    assert "https://commons.wikimedia.org/wiki/File:X.jpg" in attribution.attribution_text
    assert attribution.license_url == info.url

    unknown = compose_attribution(
        author=None,
        credit=None,
        license_info=info,
        source_url="https://example.org/x",
        source_name="Example",
    )
    assert "unknown author" in unknown.attribution_text


def test_dollar_street_is_a_trusted_license_source() -> None:
    """The Dollar Street mapping is what turns its CC BY 4.0 statement into `allow`.

    These assertions fail if `ImageSource.DOLLAR_STREET` or the policy's trusted
    source list loses the mapping: the claim then falls back to the aggregator
    stance, which refuses it.
    """
    from thai_spatial.data.collectors.base import SOURCE_DISPLAY_NAMES

    assert ImageSource.DOLLAR_STREET.value == "dollar_street"
    assert SOURCE_DISPLAY_NAMES[ImageSource.DOLLAR_STREET] == "Gapminder Dollar Street"
    assert "dollar_street" in LicensePolicy().trusted_license_sources
    info = build_license_info(
        "CC BY 4.0",
        policy=LicensePolicy(),
        source=ImageSource.DOLLAR_STREET,
        verification_method=VerificationMethod.MANUAL,
    )
    assert info.id == "cc-by-4.0"
    assert info.decision is LicenseDecision.ALLOW
    assert info.verified is True
    assert info.attribution_required is True
    assert LicensePolicy().admits(info.decision)


def test_every_image_source_has_a_display_name() -> None:
    """Every source the schema admits needs an attribution display name."""
    from thai_spatial.data.collectors.base import SOURCE_DISPLAY_NAMES

    assert set(SOURCE_DISPLAY_NAMES) == set(ImageSource)


def test_dollar_street_policy_config_keeps_the_source_trusted() -> None:
    """The committed policy file must list the source, not only the dataclass default."""
    policy = load_license_policy()
    assert "dollar_street" in policy.trusted_license_sources
    claim = build_license_info(
        "CC BY 4.0",
        policy=policy,
        source=ImageSource.DOLLAR_STREET,
        verification_method=VerificationMethod.MANUAL,
    )
    assert claim.decision is LicenseDecision.ALLOW


def test_dollar_street_aggregator_claim_stays_untrusted() -> None:
    """Trusting `dollar_street` must not leak into unverified third-party claims."""
    info = build_license_info(
        "CC BY 4.0",
        policy=LicensePolicy(),
        source=ImageSource.DOLLAR_STREET,
        verification_method=VerificationMethod.AGGREGATOR,
    )
    assert info.decision is LicenseDecision.DENY


def test_dollar_street_share_alike_and_noncommercial_stay_refused() -> None:
    policy = LicensePolicy()
    for raw, expected in (("CC BY-SA 4.0", LicenseDecision.OPT_IN), ("CC BY-NC 4.0", LicenseDecision.DENY)):
        info = build_license_info(
            raw,
            policy=policy,
            source=ImageSource.DOLLAR_STREET,
            verification_method=VerificationMethod.MANUAL,
        )
        assert info.decision is expected, raw


def test_inaturalist_is_a_trusted_license_source() -> None:
    """The iNaturalist mapping is what turns its per-photo claim into `allow`.

    These assertions fail if `ImageSource.INATURALIST`, the display-name map or the
    policy's trusted-source list loses the mapping: an untrusted manual claim then
    falls back to the aggregator stance, which refuses it.
    """
    from thai_spatial.data.collectors.base import SOURCE_DISPLAY_NAMES

    assert ImageSource.INATURALIST.value == "inaturalist"
    assert SOURCE_DISPLAY_NAMES[ImageSource.INATURALIST] == "iNaturalist"
    assert "inaturalist" in LicensePolicy().trusted_license_sources
    for raw, license_id in (("CC-BY", "cc-by-4.0"), ("CC0", "cc0-1.0")):
        info = build_license_info(
            raw,
            policy=LicensePolicy(),
            source=ImageSource.INATURALIST,
            verification_method=VerificationMethod.SOURCE_API,
            verified_at="2026-12-10T00:00:00Z",
        )
        assert info.id == license_id, raw
        assert info.raw == raw
        assert info.decision is LicenseDecision.ALLOW
        assert info.verified is True
        assert info.attribution_required is True
        assert LicensePolicy().admits(info.decision)
    manual = build_license_info(
        "CC-BY",
        policy=LicensePolicy(),
        source=ImageSource.INATURALIST,
        verification_method=VerificationMethod.MANUAL,
    )
    assert manual.decision is LicenseDecision.ALLOW


def test_inaturalist_policy_config_keeps_the_source_trusted() -> None:
    """The committed policy file must list the source, not only the dataclass default."""
    policy = load_license_policy()
    assert "inaturalist" in policy.trusted_license_sources
    claim = build_license_info(
        "CC-BY",
        policy=policy,
        source=ImageSource.INATURALIST,
        verification_method=VerificationMethod.SOURCE_API,
    )
    assert claim.decision is LicenseDecision.ALLOW


def test_inaturalist_aggregator_claim_stays_untrusted() -> None:
    """Trusting `inaturalist` must not leak into unverified third-party claims."""
    info = build_license_info(
        "CC-BY",
        policy=LicensePolicy(),
        source=ImageSource.INATURALIST,
        verification_method=VerificationMethod.AGGREGATOR,
    )
    assert info.decision is LicenseDecision.DENY


def test_inaturalist_share_alike_and_noncommercial_stay_refused() -> None:
    policy = LicensePolicy()
    for raw, expected in (("CC-BY-SA", LicenseDecision.OPT_IN), ("CC-BY-NC", LicenseDecision.DENY)):
        info = build_license_info(
            raw,
            policy=policy,
            source=ImageSource.INATURALIST,
            verification_method=VerificationMethod.SOURCE_API,
        )
        assert info.decision is expected, raw


def test_generated_image_schema_lists_every_image_source() -> None:
    """The committed schema must carry the enum the records are validated against."""
    schema = json.loads((SCHEMA_DIR / "v1" / "image.schema.json").read_text(encoding="utf-8"))
    enum = schema["$defs"]["ImageRecord"]["properties"]["source"]["enum"]
    assert enum == [source.value for source in ImageSource]
    assert "inaturalist" in enum
