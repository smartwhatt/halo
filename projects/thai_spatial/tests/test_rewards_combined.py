"""Combined reward contract: real behaviour is unchanged, rendered golds and verdicts dispatch.

Real rows are compared against `composite.score_completion` field for field, so the shared
bookkeeping cannot drift. Rendered rows are compared against hand-written QARecord fixtures whose
unified gold is rebuilt by `rendered_gold`, so a gold mapping that silently moves fails here.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tests.support import make_qa_record
from thai_spatial.rewards.combined import (
    is_rendered,
    rendered_gold,
    score_combined_completion,
    score_combined_correctness,
)
from thai_spatial.rewards.components import RewardConfig, score_correctness
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.schemas import AnswerType, Direction, Domain, QARecord, ReferenceFrame, SymbolicAnswer, TaskType

THAI_REASONING = "จากภาพนี้จะเห็นว่าวัตถุทั้งสองวางอยู่ใกล้กันอย่างชัดเจน"
CAKE = "เค้ก"
DONUT = "โดนัท"
BALL = "ทรงกลมสีฟ้า"
BREAD = "ขนมปัง"

#: The Thai relation phrase the rendered partition writes into its golden answer bracket.
RELATION_PHRASE: dict[Direction, str] = {
    Direction.LEFT: "อยู่ทางซ้ายของ",
    Direction.RIGHT: "อยู่ทางขวาของ",
    Direction.FRONT: "อยู่ด้านหน้าของ",
    Direction.BEHIND: "อยู่ด้านหลังของ",
}

#: Rendered ordering item labels, keyed by the symbolic item ids the rendered partition uses.
ORDER_LABELS: dict[str, str] = {"obj:0": BALL, "obj:1": DONUT, "obj:2": CAKE}

#: Rendered two-part set item labels, keyed by the frame-qualified direction symbols.
SET_ITEMS: dict[str, str] = {"image_plane:left": "ซ้าย", "scene_depth:front": "หน้า"}

CORRECTNESS_ONLY = RewardConfig(
    language_weight=0.0, compliance_weight=0.0, gated_language_weight=0.0, final_answer_language_weight=0.0
)


def wrapped(answer: str) -> str:
    return f"<answer>{answer}</answer>"


def golden_relation(subject: str, reference: str, direction: Direction) -> str:
    return f"{subject} -> {reference} ({subject} {RELATION_PHRASE[direction]} {reference})"


def golden_chain(labels: list[str]) -> str:
    return " -> ".join(labels)


def rendered_qa(**overrides: object) -> QARecord:
    return replace(make_qa_record(), domain=Domain.RENDERED, **overrides)


def rendered_direction_qa(
    value: Direction,
    *,
    frame: ReferenceFrame = ReferenceFrame.IMAGE,
    question_type: str = "pair_lr",
    task_type: TaskType = TaskType.RELATIVE_POSITION,
    subject: str | None = None,
    reference: str | None = None,
    program: str | None = None,
) -> QARecord:
    axis_text = "image x" if frame is ReferenceFrame.IMAGE else "depth"
    required = [subject, reference] if subject is not None and reference is not None else []
    answer_th = golden_relation(subject, reference, value) if required else "ทางไหนสักทาง"
    return rendered_qa(
        question_th="เมื่อเทียบกับวัตถุอ้างอิงแล้ว วัตถุนี้อยู่ทางไหน",
        answer_th=answer_th,
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=value),
        task_type=task_type,
        reference_frame=frame,
        program=program or f"{question_type} chain=[0, 1]: {axis_text} 20 > 10 -> {value.value}",
        template_id=question_type,
        required_objects=required,
    )


def rendered_ordered_qa(
    *,
    frame: ReferenceFrame = ReferenceFrame.IMAGE,
    order: tuple[str, ...] = ("obj:0", "obj:1", "obj:2"),
    program: str | None = None,
    template_id: str = "order_all",
) -> QARecord:
    axis_text = "image x" if frame is ReferenceFrame.IMAGE else "depth"
    direction = "left_to_right" if frame is ReferenceFrame.IMAGE else "near_to_far"
    return rendered_qa(
        question_th="จงเรียงลำดับวัตถุจากซ้ายไปขวา",
        answer_th=" -> ".join(ORDER_LABELS[symbolic] for symbolic in order),
        answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=list(order)),
        symbolic_surfaces={symbolic: [ORDER_LABELS[symbolic]] for symbolic in order},
        task_type=TaskType.ORDERING,
        reference_frame=frame,
        program=program or f"{template_id} chain=[0, 1, 2]: {axis_text} ascending -> {direction}",
        template_id=template_id,
    )


def rendered_set_qa(
    *,
    items: dict[str, str] | None = None,
    symbolic_surfaces: dict[str, list[str]] | None = None,
    values: list[str] | None = None,
    subject: str | None = None,
    reference: str | None = None,
) -> QARecord:
    labels = SET_ITEMS if items is None else items
    if symbolic_surfaces is None:
        surfaces = {symbolic: [label] for symbolic, label in labels.items()}
    else:
        surfaces = symbolic_surfaces
    required = [subject, reference] if subject is not None and reference is not None else []
    return rendered_qa(
        question_th="จงระบุตำแหน่งของวัตถุตามแกนที่กำหนด",
        answer_th="ซ้าย -> หน้า",
        answer_symbolic=SymbolicAnswer(type=AnswerType.SET, value=list(labels) if values is None else values),
        symbolic_surfaces=surfaces,
        task_type=TaskType.LOGICAL_COMPOSITION,
        reference_frame=ReferenceFrame.IMAGE,
        program="both_axes pair=[0, 1]: image x and depth comparison",
        template_id="both_axes",
        required_objects=required,
    )


def real_boolean_qa(value: bool) -> QARecord:
    return replace(
        make_qa_record(),
        answer_th="ใช่" if value else "ไม่ใช่",
        answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=value),
    )


def real_count_qa(value: int) -> QARecord:
    return replace(
        make_qa_record(),
        answer_th=str(value),
        answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=value),
    )


def real_direction_qa(value: Direction) -> QARecord:
    return replace(
        make_qa_record(),
        question_th="ถ้วยอยู่ทางไหนของจาน",
        answer_th=THAI_REASONING,
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=value),
    )


def real_label_qa() -> QARecord:
    return replace(
        make_qa_record(),
        answer_th="ถ้วย",
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value="cup", label_th="ถ้วย"),
        answer_aliases_th=["แก้ว"],
    )


def real_set_qa() -> QARecord:
    return replace(
        make_qa_record(),
        answer_th="ถ้วย, จาน",
        answer_symbolic=SymbolicAnswer(type=AnswerType.SET, value=["ถ้วย", "จาน"]),
    )


def real_ordered_qa() -> QARecord:
    return replace(
        make_qa_record(),
        answer_th="ถ้วย, จาน, แก้ว",
        answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=["ถ้วย", "จาน", "แก้ว"]),
    )


#: Answer surfaces covering every real-image answer shape, plus malformed and empty completions.
REAL_COMPLETIONS = [
    THAI_REASONING + " <answer>ใช่</answer>",
    THAI_REASONING + " <answer>ไม่ใช่</answer>",
    THAI_REASONING + " <answer>3</answer>",
    THAI_REASONING + " <answer>4</answer>",
    THAI_REASONING + " <answer>ทางซ้าย</answer>",
    THAI_REASONING + " <answer>ทางขวา</answer>",
    THAI_REASONING + " <answer>ถ้วย</answer>",
    THAI_REASONING + " <answer>cup</answer>",
    THAI_REASONING + " <answer>แก้ว</answer>",
    THAI_REASONING + " <answer>ถ้วย, จาน</answer>",
    THAI_REASONING + " <answer>จาน, ถ้วย</answer>",
    THAI_REASONING + " <answer>ถ้วย, จาน, แก้ว</answer>",
    THAI_REASONING + " <answer>จาน, ถ้วย, แก้ว</answer>",
    "",
    "   ",
    THAI_REASONING,
    THAI_REASONING + " คำตอบ: ใช่",
    "\\boxed{3}",
    "<answer>ใช่</answer><answer>ไม่ใช่</answer>",
    "<answer>ใช่",
    "<|im_start|>assistant<|im_end|>",
]


@pytest.mark.parametrize(
    "config",
    [
        RewardConfig(final_answer_language_weight=0.0),
        RewardConfig(
            correctness_weight=1.0,
            language_weight=1.0,
            compliance_weight=1.0,
            gated_language_weight=1.0,
            final_answer_language_weight=0.0,
        ),
        CORRECTNESS_ONLY,
    ],
)
def test_real_rows_match_the_real_image_reward_exactly(config: RewardConfig) -> None:
    qa_records = [
        real_boolean_qa(True),
        real_boolean_qa(False),
        real_count_qa(3),
        real_direction_qa(Direction.LEFT),
        real_label_qa(),
        real_set_qa(),
        real_ordered_qa(),
    ]
    for qa in qa_records:
        for completion in REAL_COMPLETIONS:
            combined = score_combined_completion(completion, qa, config)
            real = score_completion(completion, qa, config)
            assert combined == real, completion


def test_real_rows_delegate_the_alias_lookup_and_process_reward() -> None:
    qa = real_label_qa()
    config = RewardConfig(
        correctness_weight=1.0,
        language_weight=0.0,
        compliance_weight=0.0,
        gated_language_weight=0.0,
        final_answer_language_weight=0.0,
        process_reward_weight=1.0,
    )
    completion = THAI_REASONING + " <answer>cup</answer>"
    combined = score_combined_completion(completion, qa, config, process_reward=lambda record, text: 0.5)
    real = score_completion(completion, qa, config, process_reward=lambda record, text: 0.5)
    assert combined == real
    assert combined.total == 0.75


def test_combined_correctness_matches_the_real_rule_on_real_rows() -> None:
    qa = real_direction_qa(Direction.LEFT)
    for completion in ("<answer>ทางซ้าย</answer>", "<answer>ทางขวา</answer>", THAI_REASONING, "\\boxed{ทางซ้าย}"):
        extraction = extract_final_answer(completion, ExtractionConfig())
        assert score_combined_correctness(qa, extraction) == score_correctness(qa, extraction)


def test_is_rendered_dispatches_on_the_record_domain() -> None:
    assert is_rendered(make_qa_record()) is False
    assert is_rendered(rendered_qa()) is True


@pytest.mark.parametrize(
    ("question_type", "frame", "direction", "wrong"),
    [
        ("pair_lr", ReferenceFrame.IMAGE, Direction.RIGHT, Direction.LEFT),
        ("pair_fb", ReferenceFrame.SCENE, Direction.FRONT, Direction.BEHIND),
    ],
)
def test_rendered_pair_direction_gold_scores_correct_and_rejects_the_rest(
    question_type: str, frame: ReferenceFrame, direction: Direction, wrong: Direction
) -> None:
    qa = rendered_direction_qa(direction, frame=frame, question_type=question_type, subject=CAKE, reference=DONUT)
    correct = score_combined_completion(wrapped(golden_relation(CAKE, DONUT, direction)), qa, CORRECTNESS_ONLY)
    assert correct.correct is True
    assert correct.total == 1.0
    wrong_answer = score_combined_completion(wrapped(golden_relation(CAKE, DONUT, wrong)), qa, CORRECTNESS_ONLY)
    assert wrong_answer.correct is False
    assert wrong_answer.total == 0.0
    ambiguous = score_combined_completion(wrapped("ซ้ายหรือขวา"), qa, CORRECTNESS_ONLY)
    assert ambiguous.correct is False
    assert ambiguous.total == 0.0


def test_rendered_direction_accepts_a_bare_answer_when_the_task_type_allows_it() -> None:
    qa = rendered_direction_qa(Direction.RIGHT, subject=CAKE, reference=DONUT)
    bare = score_combined_completion(wrapped("ทางขวา"), qa, CORRECTNESS_ONLY)
    assert bare.correct is True
    assert bare.components["correctness"] == 1.0


def test_rendered_direction_enforces_the_gold_frame() -> None:
    qa = rendered_direction_qa(Direction.LEFT, frame=ReferenceFrame.IMAGE)
    cross_frame = score_combined_completion(wrapped("ด้านหน้า"), qa, CORRECTNESS_ONLY)
    assert cross_frame.correct is False


def test_rendered_direction_rejects_the_wrong_subject_entity() -> None:
    qa = rendered_direction_qa(Direction.RIGHT, subject=CAKE, reference=DONUT)
    wrong_subject = score_combined_completion(
        wrapped(golden_relation(BREAD, DONUT, Direction.RIGHT)), qa, CORRECTNESS_ONLY
    )
    assert wrong_subject.correct is False


def test_two_hop_requires_the_named_subject_entity() -> None:
    qa = rendered_direction_qa(
        Direction.FRONT,
        frame=ReferenceFrame.SCENE,
        question_type="two_hop",
        task_type=TaskType.MULTI_HOP,
        subject=CAKE,
        reference=DONUT,
    )
    named = score_combined_completion(wrapped(golden_relation(CAKE, DONUT, Direction.FRONT)), qa, CORRECTNESS_ONLY)
    assert named.correct is True
    direction_only = score_combined_completion(wrapped("ด้านหน้า"), qa, CORRECTNESS_ONLY)
    assert direction_only.correct is False
    assert direction_only.components["correctness"] == 0.0


def test_two_hop_without_required_objects_cannot_resolve_the_subject() -> None:
    """The native QARecord carries the entity pair only through `required_objects`; without it a two-hop
    answer naming the direction alone is never accepted, so the record must supply the pair to be scoreable."""
    qa = rendered_direction_qa(
        Direction.FRONT,
        frame=ReferenceFrame.SCENE,
        question_type="two_hop",
        task_type=TaskType.MULTI_HOP,
    )
    gold, entities = rendered_gold(qa)
    assert entities is None
    assert "subject" not in gold
    assert score_combined_completion(wrapped("ด้านหน้า"), qa, CORRECTNESS_ONLY).correct is False


def test_rendered_ordered_chain_gold_scores_correct_and_permuted_wrong() -> None:
    qa = rendered_ordered_qa()
    labels = [ORDER_LABELS[symbolic] for symbolic in ("obj:0", "obj:1", "obj:2")]
    correct = score_combined_completion(wrapped(f"{golden_chain(labels)} (เรียงจากซ้ายไปขวา)"), qa, CORRECTNESS_ONLY)
    assert correct.correct is True
    assert correct.total == 1.0
    permuted = score_combined_completion(
        wrapped(f"{golden_chain([labels[0], labels[2], labels[1]])} (เรียงจากซ้ายไปขวา)"), qa, CORRECTNESS_ONLY
    )
    assert permuted.correct is False
    assert permuted.total == 0.0


def test_rendered_depth_ordered_chain_gold_scores_correct() -> None:
    labels = [ORDER_LABELS[symbolic] for symbolic in ("obj:0", "obj:1", "obj:2")]
    qa = rendered_ordered_qa(frame=ReferenceFrame.SCENE)
    correct = score_combined_completion(wrapped(f"{golden_chain(labels)} (เรียงจากใกล้ไปไกล)"), qa, CORRECTNESS_ONLY)
    assert correct.correct is True
    permuted = score_combined_completion(
        wrapped(f"{golden_chain([labels[2], labels[1], labels[0]])} (เรียงจากใกล้ไปไกล)"), qa, CORRECTNESS_ONLY
    )
    assert permuted.correct is False


def test_rendered_set_gold_requires_both_parts_and_checks_named_entities() -> None:
    qa = rendered_set_qa(subject=CAKE, reference=DONUT)
    both = score_combined_completion(wrapped("หน้า; ซ้าย"), qa, CORRECTNESS_ONLY)
    assert both.correct is True
    one_part = score_combined_completion(wrapped("ซ้าย"), qa, CORRECTNESS_ONLY)
    assert one_part.correct is False
    wrong_pair = score_combined_completion(wrapped("ขวา; หน้า"), qa, CORRECTNESS_ONLY)
    assert wrong_pair.correct is False
    named = score_combined_completion(
        wrapped(f"{CAKE} อยู่ทางซ้ายของ {DONUT}; {CAKE} อยู่ด้านหน้าของ {DONUT}"), qa, CORRECTNESS_ONLY
    )
    assert named.correct is True


def test_answers_only_in_the_reasoning_trace_never_earn_rendered_correctness() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    prose = THAI_REASONING + f" {CAKE} อยู่ทางซ้ายของ {DONUT}"
    fallback_forms = (
        prose,
        f"คิดแล้ว \\boxed{{{RELATION_PHRASE[Direction.LEFT]}}}",
        "วิเคราะห์แล้ว\nคำตอบ: ทางซ้าย",
    )
    for completion in fallback_forms:
        breakdown = score_combined_completion(completion, qa, RewardConfig(final_answer_language_weight=0.0))
        assert breakdown.correct is False
        assert breakdown.components["correctness"] == 0.0
        assert breakdown.compliant is False


def test_rendered_correctness_requires_a_compliant_extraction() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    compliant = extract_final_answer(wrapped("ทางซ้าย"), ExtractionConfig())
    assert compliant.compliant is True
    assert score_combined_correctness(qa, compliant) == 1.0
    bare = extract_final_answer("ทางซ้าย", ExtractionConfig())
    assert bare.compliant is False
    assert score_combined_correctness(qa, bare) == 0.0


def test_compliant_wrong_rendered_answer_floors_at_the_language_and_format_share() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    breakdown = score_combined_completion(
        THAI_REASONING + " <answer>ทางขวา</answer>", qa, RewardConfig(final_answer_language_weight=0.0)
    )
    assert breakdown.correct is False
    assert breakdown.compliant is True
    assert breakdown.language_score == 1.0
    weights = RewardConfig(final_answer_language_weight=0.0).normalized_weights()
    assert breakdown.total == pytest.approx(weights["answer_compliance"] + weights["reasoning_language"])


def test_empty_rendered_completion_is_never_rewarded() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    for completion in ("", "   ", "\n\t "):
        breakdown = score_combined_completion(completion, qa, RewardConfig(final_answer_language_weight=0.0))
        assert breakdown.total == 0.0
        assert breakdown.correct is False
        assert breakdown.compliant is False
        assert breakdown.extracted is None
        assert breakdown.issues == ["empty_completion"]


def test_rendered_process_reward_runs_through_the_shared_hook() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    config = RewardConfig(
        correctness_weight=0.0,
        language_weight=0.0,
        compliance_weight=0.0,
        gated_language_weight=0.0,
        final_answer_language_weight=0.0,
        process_reward_weight=1.0,
    )
    breakdown = score_combined_completion(wrapped("ทางซ้าย"), qa, config, process_reward=lambda record, text: 0.5)
    assert breakdown.components == {"process_reward": 0.5}
    assert breakdown.total == 0.5


def test_rendered_gold_round_trips_a_pair_direction() -> None:
    qa = rendered_direction_qa(Direction.RIGHT, subject=CAKE, reference=DONUT)
    gold, entities = rendered_gold(qa)
    subject = {"symbolic": CAKE, "label_th": CAKE}
    reference = {"symbolic": DONUT, "label_th": DONUT}
    assert gold == {
        "kind": "direction",
        "value": "right",
        "frame": "image_plane",
        "axis": "x",
        "subject": subject,
        "reference": reference,
    }
    assert entities == {"subject": subject, "reference": reference}


def test_rendered_gold_uses_the_template_axis_and_omits_an_unknown_axis() -> None:
    front = rendered_direction_qa(Direction.FRONT, frame=ReferenceFrame.SCENE, question_type="pair_fb")
    gold, entities = rendered_gold(front)
    assert gold["axis"] == "depth"
    assert gold["frame"] == "scene_depth"
    assert entities is None
    axis_less = replace(front, template_id=None, program="left_of(a, b)")
    assert "axis" not in rendered_gold(axis_less)[0]


def test_rendered_gold_two_hop_takes_the_axis_from_the_program() -> None:
    qa = rendered_direction_qa(
        Direction.FRONT,
        frame=ReferenceFrame.SCENE,
        question_type="two_hop",
        task_type=TaskType.MULTI_HOP,
        subject=CAKE,
        reference=DONUT,
    )
    gold, entities = rendered_gold(qa)
    assert gold["axis"] == "depth"
    assert entities is not None
    assert gold["subject"] == entities["subject"]


def test_rendered_gold_keeps_the_symbolic_ids_from_symbolic_surfaces() -> None:
    keyed = replace(
        rendered_direction_qa(Direction.RIGHT, subject=CAKE, reference=DONUT),
        required_objects=["obj:0", "obj:1"],
        symbolic_surfaces={"obj:0": [CAKE], "obj:1": [DONUT]},
    )
    _, entities = rendered_gold(keyed)
    assert entities == {
        "subject": {"symbolic": "obj:0", "label_th": CAKE},
        "reference": {"symbolic": "obj:1", "label_th": DONUT},
    }
    by_label = replace(
        rendered_direction_qa(Direction.RIGHT, subject=CAKE, reference=DONUT),
        symbolic_surfaces={"obj:0": [BALL, CAKE], "obj:1": [DONUT]},
    )
    assert rendered_gold(by_label)[1] == {
        "subject": {"symbolic": "obj:0", "label_th": CAKE},
        "reference": {"symbolic": "obj:1", "label_th": DONUT},
    }


def test_rendered_gold_round_trips_an_ordered_chain() -> None:
    qa = rendered_ordered_qa()
    gold, entities = rendered_gold(qa)
    items = [{"symbolic": symbolic, "label_th": ORDER_LABELS[symbolic]} for symbolic in ("obj:0", "obj:1", "obj:2")]
    assert gold == {
        "kind": "ordered",
        "frame": "image_plane",
        "axis": "x",
        "direction": "left_to_right",
        "items": items,
    }
    assert entities == {"items": items}


def test_rendered_gold_ordered_reads_a_json_program_and_defaults_the_direction_to_none() -> None:
    json_program = json.dumps(
        {"kind": "order_all", "axis": "depth", "relation": "near_to_far", "chain": [2, 0, 1]},
        ensure_ascii=False,
    )
    qa = rendered_ordered_qa(frame=ReferenceFrame.SCENE, program=json_program)
    gold, entities = rendered_gold(qa)
    assert gold["axis"] == "depth"
    assert gold["direction"] == "near_to_far"
    assert entities is not None
    plain = rendered_ordered_qa(frame=ReferenceFrame.SCENE, program="order_all chain=[0, 1, 2]")
    gold, _ = rendered_gold(plain)
    assert gold["direction"] is None
    assert gold["axis"] == "depth"


def test_rendered_gold_round_trips_a_two_part_set() -> None:
    qa = rendered_set_qa(subject=CAKE, reference=DONUT)
    gold, entities = rendered_gold(qa)
    items = [{"symbolic": symbolic, "label_th": label} for symbolic, label in SET_ITEMS.items()]
    assert gold == {"kind": "set", "frame": "mixed", "items": items}
    assert entities == {
        "subject": {"symbolic": CAKE, "label_th": CAKE},
        "reference": {"symbolic": DONUT, "label_th": DONUT},
    }
    no_entities = rendered_set_qa()
    assert rendered_gold(no_entities)[1] is None


@pytest.mark.parametrize(
    "qa",
    [
        replace(make_qa_record(), domain=Domain.RENDERED),
        rendered_qa(answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=3)),
        rendered_ordered_qa(order=("obj:0",)),
        replace(rendered_ordered_qa(), symbolic_surfaces={"obj:0": [BALL]}),
        rendered_set_qa(values=["image_plane:left"]),
        rendered_set_qa(symbolic_surfaces={}),
        replace(
            rendered_direction_qa(Direction.LEFT),
            answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value="sideways"),
        ),
    ],
)
def test_unrepresentable_rendered_records_raise_value_error(qa: QARecord) -> None:
    with pytest.raises(ValueError):
        rendered_gold(qa)
    extraction = extract_final_answer(wrapped("ใช่"), ExtractionConfig())
    with pytest.raises(ValueError):
        score_combined_correctness(qa, extraction)


def test_rendered_gold_rejects_a_real_record() -> None:
    with pytest.raises(ValueError, match="not a rendered record"):
        rendered_gold(make_qa_record())


def test_gated_auxiliary_reward_pays_nothing_for_a_wrong_rendered_answer() -> None:
    qa = rendered_direction_qa(Direction.LEFT, subject=CAKE, reference=DONUT)
    gated = RewardConfig.from_mapping(
        {
            "correctness_weight": 1.0,
            "compliance_weight": 0.05,
            "language_weight": 0.05,
            "final_answer_language_weight": 0.05,
            "gated_language_weight": 0.0,
            "process_reward_weight": 0.0,
            "gate_auxiliary_on_correct": True,
            "answer_matching": "strict",
        }
    )
    wrong = score_combined_completion(THAI_REASONING + " <answer>ทางขวา</answer>", qa, gated)
    right = score_combined_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, gated)
    assert wrong.correct is False
    assert wrong.total == 0.0
    assert all(value == 0.0 for value in wrong.components.values())
    assert right.correct is True
    assert right.total > 0.8
    # The config file the corrected combined RL run uses must load through the same reader.
    from pathlib import Path as _Path

    import yaml

    repository = _Path(__file__).resolve().parents[1]
    document = yaml.safe_load(
        (repository / "configs" / "rl" / "rewards_gated_auxiliary.yaml").read_text(encoding="utf-8")
    )
    file_config = RewardConfig.from_mapping(document)
    assert file_config.gate_auxiliary_on_correct is True
    assert file_config.correctness_weight == 1.0
