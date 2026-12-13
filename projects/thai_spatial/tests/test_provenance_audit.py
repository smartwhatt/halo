"""Thai provenance audit tests: evidence tiers, flags, report totals and CLI outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from scripts.audit_thai_provenance import main
from tests import support
from thai_spatial.data.provenance import (
    EvidenceTier,
    ProvenanceAssessment,
    assess_image,
    audit_images,
    render_markdown,
)
from thai_spatial.schemas import Domain, GeoInfo, ImageRecord, ImageSource, write_jsonl

THAI = "ตลาดน้ำ"
BANGKOK = GeoInfo(latitude=13.7563, longitude=100.5018)
PARIS = GeoInfo(latitude=48.8584, longitude=2.2945)


def _record(index: int = 0, **overrides: object) -> ImageRecord:
    """A valid base image record with a unique image id and the overrides applied."""
    return replace(support.make_image_record(image_id="img_" + f"{index:016x}"), **overrides)


def _fixture_records() -> list[ImageRecord]:
    """One record per provenance outcome the audit must separate."""
    return [
        _record(0, geo=BANGKOK, description=THAI),
        _record(1, categories=["Thailand"]),
        _record(2),
        _record(3, domain=Domain.GENERAL_REAL, source=ImageSource.FLICKR, source_key="flickr:123", tags=[THAI]),
        _record(4, domain=Domain.GENERAL_REAL, source=ImageSource.OPEN_IMAGES, source_key="openimages:0001"),
        _record(5, domain=Domain.RENDERED, source=ImageSource.RENDERED, source_key="rendered:0001"),
    ]


def test_geo_inside_and_thai_script_is_strong_evidence() -> None:
    assessment = assess_image(_record(geo=BANGKOK, description=THAI))
    assert isinstance(assessment, ProvenanceAssessment)
    assert assessment.tier is EvidenceTier.GEO_INSIDE
    assert assessment.provenance_ok
    assert assessment.provenance_flags == []
    assert assessment.cultural_terms == [THAI]
    assert assessment.cultural_signal
    assert asdict(assessment) == asdict(assess_image(_record(geo=BANGKOK, description=THAI)))


def test_script_without_geo_is_ok_but_flagged() -> None:
    assessment = assess_image(_record(description="วัดพระแก้ว"))
    assert assessment.tier is EvidenceTier.THAI_SCRIPT
    assert assessment.provenance_ok
    assert assessment.provenance_flags == ["script_without_geo"]
    assert assessment.cultural_signal


@pytest.mark.parametrize("category", ["Thailand", "Thai cuisine"])
def test_broad_country_category_only_is_weak(category: str) -> None:
    assessment = assess_image(_record(categories=[category]))
    assert assessment.tier is EvidenceTier.SOURCE_CATEGORY_ONLY
    assert not assessment.provenance_ok
    assert assessment.provenance_flags == ["weak_category_only"]
    assert not assessment.cultural_signal
    assert assessment.place_terms == [f"category: {category}"]


def test_locality_category_is_place_name_evidence() -> None:
    assessment = assess_image(_record(categories=["Markets in Bangkok"]))
    assert assessment.tier is EvidenceTier.THAI_PLACE_NAME
    assert assessment.provenance_ok
    assert assessment.provenance_flags == []
    assert assessment.place_terms == ["category: Markets in Bangkok"]
    assert assessment.cultural_signal


def test_strong_evidence_outranks_a_broad_category() -> None:
    assessment = assess_image(_record(geo=BANGKOK, categories=["Thailand"], description=THAI))
    assert assessment.tier is EvidenceTier.GEO_INSIDE
    assert assessment.provenance_ok
    assert assessment.provenance_flags == []
    assert assessment.place_terms == ["category: Thailand"]


def test_thai_place_in_title_is_place_name_evidence() -> None:
    assessment = assess_image(_record(source_key="File:Wat Arun, Bangkok.jpg"))
    assert assessment.tier is EvidenceTier.THAI_PLACE_NAME
    assert assessment.place_terms == ["title: File:Wat Arun, Bangkok.jpg"]


def test_thai_locality_tag_is_place_name_evidence() -> None:
    assessment = assess_image(
        _record(domain=Domain.GENERAL_REAL, source=ImageSource.FLICKR, source_key="flickr:1", tags=["bangkok"])
    )
    assert assessment.tier is EvidenceTier.THAI_PLACE_NAME
    assert assessment.provenance_flags == ["thai_evidence_on_general"]


def test_record_without_stored_evidence_ignores_collection_query() -> None:
    """The collector's discovery query is collection metadata, not image evidence."""
    assessment = assess_image(support.make_image_record())
    assert assessment.tier is EvidenceTier.NONE
    assert not assessment.provenance_ok
    assert assessment.provenance_flags == ["no_thai_evidence"]
    assert assessment.cultural_terms == []
    assert assessment.place_terms == []


def test_foreign_gps_on_thai_real_is_flagged() -> None:
    assessment = assess_image(_record(geo=PARIS, description=THAI))
    assert assessment.tier is EvidenceTier.THAI_SCRIPT
    assert not assessment.provenance_ok
    assert assessment.provenance_flags == ["non_thai_geo", "script_without_geo"]


def test_foreign_gps_without_evidence_flags_both_problems() -> None:
    assessment = assess_image(_record(geo=PARIS))
    assert assessment.tier is EvidenceTier.NONE
    assert not assessment.provenance_ok
    assert assessment.provenance_flags == ["no_thai_evidence", "non_thai_geo"]


def test_general_real_with_thai_evidence_is_flagged_as_mislabel() -> None:
    assessment = assess_image(
        _record(domain=Domain.GENERAL_REAL, source=ImageSource.FLICKR, source_key="flickr:123", tags=[THAI])
    )
    assert assessment.tier is EvidenceTier.THAI_SCRIPT
    assert not assessment.provenance_ok
    assert assessment.provenance_flags == ["thai_evidence_on_general"]
    assert assessment.cultural_signal


def test_general_real_without_thai_evidence_is_ok() -> None:
    assessment = assess_image(
        _record(domain=Domain.GENERAL_REAL, source=ImageSource.OPEN_IMAGES, source_key="openimages:0001")
    )
    assert assessment.tier is EvidenceTier.NONE
    assert assessment.provenance_ok
    assert assessment.provenance_flags == []


def test_rendered_record_has_no_provenance_claim() -> None:
    assessment = assess_image(_record(domain=Domain.RENDERED, source=ImageSource.RENDERED, description=THAI))
    assert assessment.tier is EvidenceTier.THAI_SCRIPT
    assert assessment.provenance_ok
    assert assessment.provenance_flags == []


def test_cultural_terms_are_capped_and_truncated() -> None:
    capped = assess_image(_record(description=" ".join(chr(0x0E01 + index) for index in range(8))))
    assert len(capped.cultural_terms) == 5
    truncated = assess_image(_record(description="ก" * 120))
    assert len(truncated.cultural_terms) == 1
    assert len(truncated.cultural_terms[0]) == 60


def test_audit_totals_tiers_flags_and_mislabel_list() -> None:
    records = _fixture_records()
    report = audit_images(records)
    images = report["images"]
    assert images["total"] == 6
    assert images["by_domain"] == {"general_real": 2, "rendered": 1, "thai_real": 3}
    assert images["by_source"] == {
        "flickr": 1,
        "open_images": 1,
        "rendered": 1,
        "wikimedia_commons": 3,
    }
    assert images["cultural_signal"] == 2
    assert images["cultural_signal_rate"] == 0.3333

    provenance = report["provenance"]
    assert provenance["by_tier"] == {"geo_inside": 1, "none": 3, "source_category_only": 1, "thai_script": 1}
    assert provenance["flag_counts"] == {"no_thai_evidence": 1, "thai_evidence_on_general": 1, "weak_category_only": 1}
    assert provenance["flagged_total"] == 3
    thai_real = provenance["thai_real"]
    assert thai_real["total"] == 3
    assert thai_real["provenance_ok"] == 1
    assert thai_real["provenance_ok_rate"] == 0.3333
    assert thai_real["flagged"] == 2
    assert thai_real["by_tier"] == {"geo_inside": 1, "none": 1, "source_category_only": 1}
    source_row = provenance["by_source"]["wikimedia_commons"]
    assert source_row["by_domain"] == {"thai_real": 3}
    assert source_row["provenance_ok"] == 1
    assert provenance["by_source"]["rendered"]["by_domain"] == {"rendered": 1}
    assert [sample["image_id"] for sample in provenance["flagged_samples"]] == [
        records[1].image_id,
        records[2].image_id,
        records[3].image_id,
    ]
    assert provenance["flagged_samples"][0]["provenance_flags"] == ["weak_category_only"]

    general_real = report["general_real_with_thai_evidence"]
    assert general_real["count"] == 1
    assert general_real["by_source"] == {"flickr": 1}
    assert general_real["image_ids"] == [records[3].image_id]
    assert "query_only" not in provenance["by_tier"]


def test_flagged_and_general_samples_are_capped() -> None:
    thai_records = [_record(index) for index in range(25)]
    report = audit_images(thai_records)
    assert report["provenance"]["flagged_total"] == 25
    assert len(report["provenance"]["flagged_samples"]) == 20

    general_records = [
        _record(
            index,
            domain=Domain.GENERAL_REAL,
            source=ImageSource.FLICKR,
            source_key=f"flickr:{index}",
            tags=[THAI],
        )
        for index in range(25)
    ]
    general_report = audit_images(general_records)
    assert general_report["general_real_with_thai_evidence"]["count"] == 25
    assert len(general_report["general_real_with_thai_evidence"]["image_ids"]) == 25


def test_audit_leaves_records_unchanged() -> None:
    records = _fixture_records()
    before = [record.to_dict() for record in records]
    audit_images(records)
    assert [record.to_dict() for record in records] == before


def test_markdown_report_renders_headline_and_flags() -> None:
    markdown = render_markdown(audit_images(_fixture_records()))
    assert markdown.startswith("# Thai provenance audit")
    assert "provenance ok (thai_real): **1/3** (33.3%)" in markdown
    assert "| weak_category_only | 1 |" in markdown
    assert "thai_evidence_on_general" in markdown
    assert "general_real images with Thai evidence: **1**" in markdown


def test_cli_writes_json_markdown_and_annotated_copy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = _fixture_records()[:4]
    images_path = tmp_path / "data" / "images.jsonl"
    write_jsonl(images_path, records)
    source_before = images_path.read_bytes()
    report_path = tmp_path / "reports" / "provenance.json"
    markdown_path = tmp_path / "reports" / "provenance.md"
    annotated_path = tmp_path / "annotated" / "images.jsonl"

    exit_code = main(
        [
            "--images",
            str(images_path),
            "--output",
            str(report_path),
            "--markdown",
            str(markdown_path),
            "--annotated-jsonl",
            str(annotated_path),
        ]
    )
    assert exit_code == 0
    assert images_path.read_bytes() == source_before

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["images"]["total"] == 4
    assert report["provenance"]["thai_real"]["provenance_ok"] == 1
    assert report["images_path"] == str(images_path.resolve())
    assert "T" in report["generated_at"]
    assert markdown_path.read_text(encoding="utf-8").startswith("# Thai provenance audit")

    rows = [json.loads(line) for line in annotated_path.read_text(encoding="utf-8").splitlines()]
    assert [row["image_id"] for row in rows] == [record.image_id for record in records]
    original_keys = set(records[0].to_dict())
    assert set(rows[0]) == original_keys | {"provenance_audit"}
    assert rows[0]["source_key"] == records[0].source_key
    assert rows[0]["provenance_audit"]["tier"] == "geo_inside"
    assert rows[0]["provenance_audit"]["provenance_ok"] is True
    assert rows[2]["provenance_audit"]["provenance_flags"] == ["no_thai_evidence"]

    summary = capsys.readouterr().out
    assert "4 images" in summary
    assert "thai_real provenance ok 1/3" in summary


def test_cli_accepts_data_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_root = tmp_path / "data"
    write_jsonl(data_root / "images.jsonl", _fixture_records()[:2])
    output = tmp_path / "audit.json"
    assert main(["--data-root", str(data_root), "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["images"]["total"] == 2
    capsys.readouterr()


def test_cli_refuses_to_overwrite_source_images(tmp_path: Path) -> None:
    images_path = tmp_path / "images.jsonl"
    write_jsonl(images_path, _fixture_records()[:1])
    before = images_path.read_bytes()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(
            [
                "--images",
                str(images_path),
                "--output",
                str(tmp_path / "audit.json"),
                "--annotated-jsonl",
                str(images_path),
            ]
        )
    assert images_path.read_bytes() == before


def test_cli_requires_one_image_source(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    with pytest.raises(SystemExit):
        main(["--images", "a.jsonl", "--data-root", "data", "--output", str(output)])
