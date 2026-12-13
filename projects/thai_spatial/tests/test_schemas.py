"""Schema contract tests: round-trips, strict decoding, invariants, generated JSON Schema.

These fail when a record silently accepts an unknown field, loses a value through
the JSON round-trip, or when the committed JSON Schema drifts from the dataclasses.
"""

from __future__ import annotations

import json

import pytest
from jsonschema import Draft202012Validator

from scripts.export_schemas import RECORD_SCHEMAS, render_schemas
from tests import support
from thai_spatial.schemas import (
    QARecord,
    SceneGraph,
    SchemaError,
    decode_record,
    record_json_schema,
)
from thai_spatial.schemas.codec import Record


def _all_record_classes() -> list[type[Record]]:
    from thai_spatial.schemas import CollectionManifest, DatasetManifest, ImageRecord

    return [ImageRecord, SceneGraph, QARecord, CollectionManifest, DatasetManifest]


def test_record_round_trip_preserves_every_field() -> None:
    for record in (
        support.make_image_record(),
        support.make_scene_graph([support.make_object(), support.make_person("o2")]),
        support.make_qa_record(),
    ):
        decoded = type(record).from_dict(json.loads(json.dumps(record.to_dict(), ensure_ascii=False)))
        assert decoded.to_dict() == record.to_dict()


def test_unknown_key_is_refused() -> None:
    payload = support.make_image_record().to_dict()
    payload["unexpected"] = 1
    with pytest.raises(SchemaError, match="unknown key"):
        decode_record(type(support.make_image_record()), payload)


def test_missing_required_key_is_refused() -> None:
    payload = support.make_image_record().to_dict()
    del payload["license"]
    with pytest.raises(SchemaError, match="missing required key"):
        decode_record(type(support.make_image_record()), payload)


def test_wrong_type_is_refused() -> None:
    payload = support.make_qa_record().to_dict()
    payload["question_th"] = 7
    with pytest.raises(SchemaError, match="expected a string"):
        QARecord.from_dict(payload)


def test_major_schema_version_mismatch_is_refused() -> None:
    payload = support.make_qa_record().to_dict()
    payload["schema_version"] = "qa/2.0"
    with pytest.raises(SchemaError, match="expected major"):
        QARecord.from_dict(payload)


def test_image_record_rejects_unnormalized_bbox_and_bad_ids() -> None:
    from thai_spatial.schemas import (
        DetectionRef,
        ReferenceFrame,
        SceneGraph,
        SceneObject,
        SpatialRelation,
    )

    with pytest.raises(SchemaError, match="image_id"):
        support.make_image_record(image_id="img_xyz").validate()
    scene_object = support.make_object(bbox=[0.5, 0.5, 0.4, 0.6])
    with pytest.raises(SchemaError, match="bbox"):
        scene_object.validate()
    graph = support.make_scene_graph([support.make_object()])
    with pytest.raises(SchemaError, match="unknown object"):
        SceneGraph.from_dict(
            {
                **graph.to_dict(),
                "relations": [
                    SpatialRelation(
                        relation_id="r1",
                        subject_id="o1",
                        predicate="left_of",
                        object_id="o9",
                        frame=ReferenceFrame.IMAGE,
                        confidence=0.9,
                    ).to_dict()
                ],
            }
        )
    unit = SceneObject(
        object_id="o1",
        label="cup",
        label_th="ถ้วย",
        bbox=[0, 0, 1, 1],
        detection=DetectionRef(backend="x", score=0.5),
        confidence=0.5,
    )
    assert unit.area == 1.0


def test_qa_validation_requires_object_frame_reference() -> None:
    from thai_spatial.schemas import ReferenceFrame

    payload = support.make_qa_record().to_dict()
    payload["reference_frame"] = ReferenceFrame.OBJECT.value
    with pytest.raises(SchemaError, match="reference_object_id"):
        QARecord.from_dict(payload)


def test_symbolic_answer_invariants() -> None:
    from thai_spatial.schemas import AnswerType, SymbolicAnswer

    with pytest.raises(SchemaError, match="boolean"):
        SymbolicAnswer(type=AnswerType.BOOLEAN, value="yes").validate()
    with pytest.raises(SchemaError, match="direction"):
        SymbolicAnswer(type=AnswerType.DIRECTION, value="up").validate()
    with pytest.raises(SchemaError, match="Thai surface form"):
        SymbolicAnswer(type=AnswerType.LABEL, value="cup").validate()
    with pytest.raises(SchemaError, match="repeat"):
        SymbolicAnswer(type=AnswerType.SET, value=["a", "a"], label_th="x").validate()
    with pytest.raises(SchemaError, match="non-negative"):
        SymbolicAnswer(type=AnswerType.COUNT, value=-1).validate()


def test_committed_json_schemas_match_generated_output() -> None:
    from thai_spatial.paths import SCHEMA_DIR

    rendered = render_schemas()
    assert set(rendered) == {f"{name}.schema.json" for name in RECORD_SCHEMAS}
    for file_name, text in rendered.items():
        committed = (SCHEMA_DIR / "v1" / file_name).read_text(encoding="utf-8")
        assert committed == text, f"{file_name} is stale; run python -m scripts.export_schemas"


@pytest.mark.parametrize("record_class", _all_record_classes(), ids=lambda item: item.__name__)
def test_json_schema_is_valid_and_covers_every_dataclass_field(record_class: type[Record]) -> None:
    import dataclasses

    schema = record_json_schema(record_class)
    Draft202012Validator.check_schema(schema)
    root = schema["$defs"][record_class.__name__]
    declared = {field.name for field in dataclasses.fields(record_class)}
    assert set(root["properties"]) == declared
    assert root["additionalProperties"] is False


def test_json_schema_validates_a_real_record() -> None:
    record = support.make_qa_record()
    schema = record_json_schema(QARecord)
    Draft202012Validator(schema).validate(record.to_dict())


def test_jsonl_round_trip(tmp_path) -> None:
    from thai_spatial.schemas import read_jsonl, write_jsonl

    path = tmp_path / "qa.jsonl"
    records = [support.make_qa_record(), support.make_qa_record()]
    records[1].qa_id = "qa_" + "c" * 16
    assert write_jsonl(path, records) == 2
    decoded = list(read_jsonl(path, QARecord))
    assert [record.to_dict() for record in decoded] == [record.to_dict() for record in records]
