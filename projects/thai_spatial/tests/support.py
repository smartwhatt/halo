"""Shared test fixtures: minimal valid records and synthetic scene graphs.

These builders keep tests focused on the behaviour under test instead of on
filling every required field, and they encode the conventions the pipeline uses
(objects numbered from o1, normalized boxes, UTC timestamps ending in Z).
"""

from __future__ import annotations

from thai_spatial.schemas import (
    AnnotationProvenance,
    Attribution,
    BackendRun,
    ContentInfo,
    DetectionRef,
    Difficulty,
    DifficultyBand,
    Domain,
    GenerationInfo,
    GeometryInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    QARecord,
    ReferenceFrame,
    SceneGraph,
    SceneObject,
    SymbolicAnswer,
    TaskType,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
)

TIMESTAMP = "2026-12-09T00:00:00Z"


def make_license() -> LicenseInfo:
    return LicenseInfo(
        id="cc-by-4.0",
        name="Creative Commons Attribution 4.0",
        decision=LicenseDecision.ALLOW,
        decision_reason="cc-by-4.0 is on the allowlist",
        verified=True,
        verification_method="source_api",
        verified_at=TIMESTAMP,
        url="https://creativecommons.org/licenses/by/4.0/",
        raw="CC BY 4.0",
    )


def make_attribution(*, source_url: str = "https://example.org/page") -> Attribution:
    return Attribution(
        attribution_text="Example Author, CC BY 4.0, via Example, https://example.org/page",
        source_page_url=source_url,
        author="Example Author",
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )


def make_content(*, storage_path: str = "images/example.jpg") -> ContentInfo:
    return ContentInfo(
        sha256="a" * 64,
        width=1024,
        height=768,
        format="JPEG",
        bytes=123456,
        storage_path=storage_path,
        dhash="0123456789abcdef",
    )


def make_provenance() -> Provenance:
    return Provenance(
        retrieved_at=TIMESTAMP,
        pipeline_version="0.1.0",
        config_hash="deadbeefdeadbeef",
        source_query="category:Thailand",
    )


def make_image_record(*, image_id: str = "img_" + "a" * 16) -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        domain=Domain.THAI_REAL,
        source=ImageSource.WIKIMEDIA_COMMONS,
        source_key="commons:File:Example.jpg",
        source_url="https://commons.wikimedia.org/wiki/File:Example.jpg",
        file_url="https://upload.wikimedia.org/example.jpg",
        license=make_license(),
        attribution=make_attribution(),
        content=make_content(),
        provenance=make_provenance(),
    )


def make_object(
    object_id: str = "o1",
    label: str = "cup",
    bbox: list[float] | None = None,
    *,
    confidence: float = 0.9,
    depth: float | None = None,
    layer: int = 0,
    attributes: list | None = None,
) -> SceneObject:
    from thai_spatial.schemas import DepthInfo

    return SceneObject(
        object_id=object_id,
        label=label,
        label_th=label,
        bbox=bbox or [0.1, 0.1, 0.2, 0.2],
        detection=DetectionRef(backend="synthetic", score=confidence),
        confidence=confidence,
        depth=None if depth is None else DepthInfo(relative_depth=depth, layer=layer, confidence=confidence),
        attributes=attributes or [],
        aliases=[],
    )


def make_person(object_id: str = "o1", bbox: list[float] | None = None, facing: str = "toward_camera") -> SceneObject:
    from thai_spatial.schemas import Attribute

    return make_object(
        object_id,
        "person",
        bbox or [0.4, 0.2, 0.6, 0.8],
        attributes=[Attribute(name="facing", value=facing, confidence=0.9)],
    )


def make_scene_graph(objects: list[SceneObject], *, image_id: str = "img_" + "a" * 16) -> SceneGraph:
    return SceneGraph(
        image_id=image_id,
        image_size=[1024, 768],
        objects=objects,
        relations=[],
        depth_layers=[],
        geometry=GeometryInfo(source="estimated_relative"),
        annotation=AnnotationProvenance(
            created_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="deadbeefdeadbeef",
            backends=[BackendRun(task="sidecar", model="synthetic", revision="1")],
        ),
        confidence=0.9,
    )


def make_qa_record(*, image_id: str = "img_" + "a" * 16) -> QARecord:
    return QARecord(
        qa_id="qa_" + "b" * 16,
        image_id=image_id,
        domain=Domain.THAI_REAL,
        split="train",
        question_th="ถ้วยอยู่ทางซ้ายของจานหรือไม่",
        answer_th="ใช่",
        answer_symbolic=SymbolicAnswer(type="boolean", value=True),
        program="(relation left_of (ref o1) (ref o2))",
        task_type=TaskType.RELATIVE_POSITION,
        difficulty=Difficulty(
            band=DifficultyBand.EASY,
            overall=0.3,
            compositional=0.2,
            perceptual=0.2,
            linguistic=0.5,
            features={"hops": 1.0},
        ),
        reference_frame=ReferenceFrame.IMAGE,
        verification=VerificationInfo(
            status=VerificationStatus.VERIFIED,
            verifier=VerifierKind.DETERMINISTIC,
            checks=[VerificationCheck(name="program_executes", passed=True)],
            verified_at=TIMESTAMP,
        ),
        generation=GenerationInfo(
            method="program_first",
            generator_version="0.1.0",
            created_at=TIMESTAMP,
            config_hash="deadbeefdeadbeef",
        ),
        reasoning_th="ถ้วยอยู่ทางซ้ายของจานในภาพ",
    )


def write_test_image(path) -> None:
    """Write a small valid JPEG/PNG for VLM pipeline tests."""
    from PIL import Image

    Image.new("RGB", (64, 48), (120, 90, 60)).save(path)
