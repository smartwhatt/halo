"""Independent deterministic verification of a generated Thai question.

Every check re-derives its fact from the record, the scene graph and the frozen
schemas: the program is re-parsed and re-executed, the symbolic answer is
recomputed, the Thai answer surface is parsed back with a local minimal matcher,
object references are resolved again, and the difficulty features and band are
re-scored. A failure never repairs the record: it reports a stable rejection code
so the orchestrator can drop the question instead of shipping it.

`CHECK_NAMES` is both the ordered check roster and the stable rejection-code list.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ...schemas import (
    AnswerType,
    Direction,
    QARecord,
    ReferenceFrame,
    RelationType,
    SceneGraph,
    SymbolicAnswer,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
)
from ...spatial.difficulty import DifficultyConfig, DifficultyFeatures, score_difficulty
from ...spatial.programs import (
    DIRECTION_AXES,
    Program,
    ProgramError,
    ProgramResult,
    answer_type,
    direction_for_relation,
    execute_program,
    parse_program,
    program_children,
    required_object_ids,
    serialize_program,
    symbolic_answer,
)
from ...spatial.relations import RELATION_FRAMES, RelationThresholds
from ...thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    CLASSIFIER_TH,
    DEFAULT_CLASSIFIER_TH,
    DIRECTION_ALIASES_TH,
    DIRECTION_CANONICAL_TH,
    THAI_DIGITS,
    THAI_NUMBER_WORDS,
    boolean_aliases,
    direction_aliases,
    render_count_th,
)
from .render import RenderLimits, has_explicit_frame

#: Ordered roster of checks; each name is a stable rejection reason code.
CHECK_NAMES: tuple[str, ...] = (
    "program_parses",
    "program_canonical",
    "program_reexecutes",
    "answer_type_matches",
    "required_objects_present",
    "references_unique",
    "answer_parses",
    "question_grounded",
    "no_linguistic_shortcut",
    "no_metric_overclaim",
    "frame_explicit",
    "thai_naturalness",
    "reasoning_grounded",
    "difficulty_features_match",
    "difficulty_band_matches",
)

#: Stable rejection codes the generator counts in its stats.
REJECTION_CODES: tuple[str, ...] = CHECK_NAMES

#: Metric units a question may not claim unless the graph carries calibrated geometry.
_METRIC_TOKENS: tuple[str, ...] = (
    "เมตร",
    "เซนติเมตร",
    "มิลลิเมตร",
    "กิโลเมตร",
    "ซม.",
    "ม.",
    "กม.",
    "centimet",
    "millimet",
    "kilomet",
    "meter",
    "metre",
)

_POLITE_SUFFIXES: tuple[str, ...] = ("ครับ", "ค่ะ", "คะ", "นะ", "จ้ะ", "จ้า")

#: Interrogative endings that are part of asking, not of asserting the answer.
_QUESTION_TAILS: tuple[str, ...] = ("ใช่หรือไม่?", "หรือไม่?", "ใช่ไหม?", "หรือเปล่า?")

_ALLOWED_PUNCTUATION = frozenset(" ?!.,:;()\"'-–")

_THAI_RANGE = ("\u0e00", "\u0e7f")

_FEATURE_NAMES: tuple[str, ...] = tuple(field.name for field in dataclasses.fields(DifficultyFeatures))

_AMBIGUITY_ALIAS_SATURATION = 5.0


@dataclass(frozen=True)
class VerifierConfig:
    """Thresholds and length bounds the verifier enforces."""

    limits: RenderLimits
    feature_tolerance: float
    score_tolerance: float
    min_allowed_char_ratio: float

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any], *, limits: RenderLimits) -> VerifierConfig:
        """Build the verification config from YAML, refusing unknown keys."""
        known = {"feature_tolerance", "score_tolerance", "min_allowed_char_ratio"}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown verification config key(s): {unknown}")
        config = cls(
            limits=limits,
            feature_tolerance=float(mapping.get("feature_tolerance", 1e-6)),
            score_tolerance=float(mapping.get("score_tolerance", 1e-6)),
            min_allowed_char_ratio=float(mapping.get("min_allowed_char_ratio", 0.98)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Refuse tolerances and ratios outside their domain."""
        if self.feature_tolerance < 0.0 or self.score_tolerance < 0.0:
            raise ValueError("verification tolerances must be non-negative")
        if not 0.0 <= self.min_allowed_char_ratio <= 1.0:
            raise ValueError("verification.min_allowed_char_ratio is outside [0, 1]")


def verify_record(
    record: QARecord,
    scene: SceneGraph,
    *,
    config: VerifierConfig,
    difficulty_config: DifficultyConfig | None = None,
    thresholds: RelationThresholds | None = None,
    checked_at: str = "",
) -> VerificationInfo:
    """Run every check and return the verifier's verdict for one record."""
    checks: list[VerificationCheck] = []

    program: Program | None = None
    try:
        program = parse_program(record.program)
        checks.append(VerificationCheck(name="program_parses", passed=True))
    except ProgramError as exc:
        checks.append(VerificationCheck(name="program_parses", passed=False, detail=str(exc)))

    checks.append(_canonical_check(program, record.program))

    result: ProgramResult | None = None
    expected: SymbolicAnswer | None = None
    if program is not None:
        try:
            result = execute_program(program, scene, thresholds=thresholds)
            expected = symbolic_answer(program, result)
            mismatch = expected.to_dict() != record.answer_symbolic.to_dict()
            detail = (
                f"re-executed answer {expected.to_dict()} != stored {record.answer_symbolic.to_dict()}"
                if mismatch
                else ""
            )
            checks.append(VerificationCheck(name="program_reexecutes", passed=not mismatch, detail=detail))
        except ProgramError as exc:
            checks.append(VerificationCheck(name="program_reexecutes", passed=False, detail=f"{exc.code}: {exc}"))
    else:
        checks.append(VerificationCheck(name="program_reexecutes", passed=False, detail="program did not parse"))

    checks.append(_answer_type_check(program, record))
    checks.append(_required_objects_check(record, scene, result))
    checks.append(_references_check(program, scene))
    checks.append(_answer_parses_check(record, scene, expected))
    checks.append(_grounded_check(record, scene, result))
    checks.append(_shortcut_check(record, scene, program))
    checks.append(_metric_check(record, scene))
    checks.append(_frame_check(record, scene, program))
    checks.append(_naturalness_check(record, scene, config))
    checks.append(_reasoning_check(record, scene, result))

    features = _recompute_features(program, scene, record)
    checks.append(_features_check(record, features, config))
    checks.append(_band_check(record, features, difficulty_config, config))

    failed = [check for check in checks if not check.passed]
    status = VerificationStatus.REJECTED if failed else VerificationStatus.VERIFIED
    notes = [f"{check.name}: {check.detail}" for check in failed]
    return VerificationInfo(
        status=status,
        verifier=VerifierKind.DETERMINISTIC,
        checks=checks,
        verified_at=checked_at,
        notes=notes,
    )


def _canonical_check(program: Program | None, stored: str) -> VerificationCheck:
    if program is None:
        return VerificationCheck(name="program_canonical", passed=False, detail="program did not parse")
    canonical = serialize_program(program)
    passed = canonical == stored
    detail = "" if passed else f"stored program is not canonical; expected {canonical!r}"
    return VerificationCheck(name="program_canonical", passed=passed, detail=detail)


def _answer_type_check(program: Program | None, record: QARecord) -> VerificationCheck:
    if program is None:
        return VerificationCheck(name="answer_type_matches", passed=False, detail="program did not parse")
    actual = answer_type(program)
    passed = actual is record.answer_symbolic.type
    detail = "" if passed else f"program yields {actual.value}, record claims {record.answer_symbolic.type.value}"
    return VerificationCheck(name="answer_type_matches", passed=passed, detail=detail)


def _required_objects_check(record: QARecord, scene: SceneGraph, result: ProgramResult | None) -> VerificationCheck:
    if result is None:
        return VerificationCheck(name="required_objects_present", passed=False, detail="program did not re-execute")
    expected = required_object_ids(result)
    known = {scene_object.object_id for scene_object in scene.objects}
    missing = [object_id for object_id in expected if object_id not in known]
    stored = sorted(record.required_objects)
    problems: list[str] = []
    if missing:
        problems.append(f"program names unknown objects {missing}")
    if not expected:
        problems.append("program touches no object")
    if stored != expected:
        problems.append(f"record required_objects {stored} != program objects {expected}")
    return VerificationCheck(name="required_objects_present", passed=not problems, detail="; ".join(problems))


def _references_check(program: Program | None, scene: SceneGraph) -> VerificationCheck:
    if program is None:
        return VerificationCheck(name="references_unique", passed=False, detail="program did not parse")
    problems: list[str] = []
    for node in _walk_nodes(program):
        selectors: list[Program] = []
        if node["op"] == "relation" or node["op"] == "closer" or node["op"] == "compare_area":
            selectors = [node["subject"], node["object"]]
        elif node["op"] == "depth_order":
            selectors = list(node["sources"])
        for selector in selectors:
            identifiers = _resolve_selector(selector, scene)
            if len(identifiers) != 1:
                problems.append(f"a {node['op']} reference matched {len(identifiers)} objects")
                continue
            scene_object = scene.object_by_id(identifiers[0])
            same_label = [other for other in scene.objects if other.label_th == scene_object.label_th]
            if len(same_label) != 1:
                problems.append(f"Thai label {scene_object.label_th!r} names {len(same_label)} objects")
    return VerificationCheck(name="references_unique", passed=not problems, detail="; ".join(problems))


def _answer_parses_check(record: QARecord, scene: SceneGraph, expected: SymbolicAnswer | None) -> VerificationCheck:
    del expected
    problems = _canonical_answer_problems(record, scene)
    return VerificationCheck(name="answer_parses", passed=not problems, detail="; ".join(problems))


def _canonical_answer_problems(record: QARecord, scene: SceneGraph) -> list[str]:
    answer = record.answer_symbolic
    text = _strip_polite(record.answer_th.strip())
    if not text:
        return ["answer_th is empty"]
    match answer.type:
        case AnswerType.BOOLEAN:
            parsed = boolean_aliases().get(text)
            if parsed is None:
                return [f"answer_th {record.answer_th!r} is not a Thai boolean"]
            if parsed != answer.value:
                return [f"answer_th {record.answer_th!r} parses to {parsed}, record claims {answer.value}"]
            return []
        case AnswerType.DIRECTION:
            parsed_direction = direction_aliases().get(text)
            if parsed_direction is None:
                return [f"answer_th {record.answer_th!r} is not a Thai direction"]
            if parsed_direction != Direction(answer.value):
                return [
                    f"answer_th {record.answer_th!r} parses to {parsed_direction.value}, record claims {answer.value}"
                ]
            return []
        case AnswerType.COUNT:
            parsed_count = _parse_count(text)
            if parsed_count is None:
                return [f"answer_th {record.answer_th!r} is not a Thai count"]
            if parsed_count != answer.value:
                return [f"answer_th {record.answer_th!r} parses to {parsed_count}, record claims {answer.value}"]
            return []
        case AnswerType.LABEL:
            if text != (answer.label_th or ""):
                return [f"answer_th {record.answer_th!r} does not match label_th {answer.label_th!r}"]
            matching = [
                scene_object
                for scene_object in scene.objects
                if scene_object.label == answer.value and scene_object.label_th == answer.label_th
            ]
            if len(matching) != 1:
                return [f"label {answer.value!r}/{answer.label_th!r} maps to {len(matching)} objects"]
            return []
        case AnswerType.SET | AnswerType.ORDERED:
            return _list_answer_problems(record, scene, text)
    return [f"unsupported answer type {answer.type.value!r}"]


def _list_answer_problems(record: QARecord, scene: SceneGraph, text: str) -> list[str]:
    """Check a SET/ORDERED answer surface against the record's per-item surfaces."""
    answer = record.answer_symbolic
    items = _split_answer_list(text)
    if not isinstance(answer.value, list):
        return ["a list answer needs a list value"]
    surfaces = record.symbolic_surfaces
    if sorted(surfaces) != sorted(answer.value):
        return [f"symbolic_surfaces keys {sorted(surfaces)} != answer items {sorted(answer.value)}"]
    inverse: dict[str, str] = {}
    problems: list[str] = []
    for item in answer.value:
        scene_object = next((candidate for candidate in scene.objects if candidate.object_id == item), None)
        if scene_object is None:
            problems.append(f"answer item {item!r} is not an object of the scene")
            continue
        forms = surfaces[item]
        if scene_object.label_th not in forms:
            problems.append(f"surface for {item!r} lacks its Thai label {scene_object.label_th!r}")
        for form in forms:
            if form in inverse and inverse[form] != item:
                problems.append(f"surface {form!r} names both {inverse[form]!r} and {item!r}")
            inverse[form] = item
    resolved: list[str] = []
    for item in items:
        identifier = inverse.get(item)
        if identifier is None:
            problems.append(f"answer item {item!r} has no symbolic surface mapping")
            continue
        resolved.append(identifier)
    if problems:
        return problems
    if answer.type is AnswerType.SET:
        if sorted(resolved) != sorted(answer.value):
            return [f"answer items {resolved} != set answer {answer.value}"]
    elif resolved != list(answer.value):
        return [f"answer order {resolved} != ordered answer {answer.value}"]
    return []


def _labels_for_symbolic_items(items: list[str], scene: SceneGraph) -> list[str]:
    labels: list[str] = []
    for item in items:
        scene_object = next((candidate for candidate in scene.objects if candidate.object_id == item), None)
        if scene_object is None:
            return []
        labels.append(scene_object.label_th)
    return labels


def _grounded_check(record: QARecord, scene: SceneGraph, result: ProgramResult | None) -> VerificationCheck:
    if result is None:
        return VerificationCheck(name="question_grounded", passed=False, detail="program did not re-execute")
    problems: list[str] = []
    required_labels: set[str] = set()
    for object_id in required_object_ids(result):
        scene_object = scene.object_by_id(object_id)
        if not scene_object.label_th:
            problems.append(f"object {object_id} has no Thai label")
            continue
        required_labels.add(scene_object.label_th)
        if scene_object.label_th not in record.question_th:
            problems.append(f"question never names {scene_object.label_th!r} ({object_id})")
    for scene_object in scene.objects:
        if not scene_object.label_th or scene_object.label_th not in record.question_th:
            continue
        if scene_object.label_th not in required_labels:
            problems.append(f"question names {scene_object.label_th!r}, which the program does not use")
    return VerificationCheck(name="question_grounded", passed=not problems, detail="; ".join(problems))


def _shortcut_check(record: QARecord, scene: SceneGraph, program: Program | None) -> VerificationCheck:
    answer = record.answer_symbolic
    question = record.question_th
    problems: list[str] = []
    match answer.type:
        case AnswerType.BOOLEAN:
            surface = BOOLEAN_ALIASES_TH[bool(answer.value)][0]
            if surface in _strip_question_tails(question):
                problems.append(f"question contains its own boolean answer {surface!r}")
        case AnswerType.DIRECTION:
            direction = Direction(answer.value)
            canonical = DIRECTION_CANONICAL_TH[direction]
            if canonical in question:
                partner = _partner_direction(program)
                if partner is None or DIRECTION_CANONICAL_TH[partner] not in question:
                    problems.append(f"question contains answer direction {canonical!r} without its alternative")
        case AnswerType.COUNT:
            stripped = question
            for object_id in record.required_objects:
                scene_object = scene.object_by_id(object_id)
                stripped = stripped.replace(scene_object.label_th, "")
            if any(character.isdigit() or character in THAI_DIGITS for character in stripped):
                problems.append("question contains a numeral")
            word = render_count_th(int(answer.value))  # type: ignore[arg-type]
            if word in stripped:
                problems.append("question contains the answer count word")
        case AnswerType.LABEL:
            label_th = answer.label_th or ""
            if label_th and label_th not in question:
                problems.append(f"question never offers the label answer {label_th!r}")
            partner_labels = _comparison_labels(program, scene)
            if partner_labels and len(partner_labels) < 2:
                problems.append("a label answer must offer at least two choices")
        case AnswerType.ORDERED:
            ordered_labels = _labels_for_symbolic_items(answer.value, scene)  # type: ignore[arg-type]
            mentioned = sorted((question.find(label), label) for label in ordered_labels if label in question)
            if len(mentioned) == len(ordered_labels):
                by_position = [label for _, label in mentioned]
                if by_position == ordered_labels:
                    problems.append("question lists the objects already in answer order")
        case AnswerType.SET:
            return VerificationCheck(name="no_linguistic_shortcut", passed=True)
    return VerificationCheck(name="no_linguistic_shortcut", passed=not problems, detail="; ".join(problems))


def _comparison_labels(program: Program | None, scene: SceneGraph) -> list[str]:
    if program is None or program["op"] != "compare_area":
        return []
    labels: list[str] = []
    for selector in (program["subject"], program["object"]):
        identifiers = _resolve_selector(selector, scene)
        if len(identifiers) == 1:
            labels.append(scene.object_by_id(identifiers[0]).label_th)
    return labels


def _partner_direction(program: Program | None) -> Direction | None:
    if program is None or program["op"] != "relation":
        return None
    predicate = RelationType(program["predicate"])
    for first, second in DIRECTION_AXES:
        if predicate in (first, second):
            return direction_for_relation(second if predicate == first else first)
    return None


def _metric_check(record: QARecord, scene: SceneGraph) -> VerificationCheck:
    if scene.geometry.source == "exact_3d" and scene.geometry.metric_geometry_available:
        return VerificationCheck(name="no_metric_overclaim", passed=True)
    haystack = record.question_th + " " + (record.reasoning_th or "")
    found = [token for token in _METRIC_TOKENS if token in haystack]
    detail = f"metric unit(s) {found} without calibrated geometry" if found else ""
    return VerificationCheck(name="no_metric_overclaim", passed=not found, detail=detail)


def _frame_check(record: QARecord, scene: SceneGraph, program: Program | None) -> VerificationCheck:
    if program is None:
        return VerificationCheck(name="frame_explicit", passed=False, detail="program did not parse")
    frames = {
        RELATION_FRAMES[RelationType(node["predicate"])] for node in _walk_nodes(program) if node["op"] == "relation"
    }
    problems: list[str] = []
    if "object" in frames:
        person_ids = _person_operand_ids(program, scene)
        if len(person_ids) != 1:
            problems.append("an object-frame program must name exactly one person as its frame")
        elif record.reference_object_id != person_ids[0]:
            problems.append(f"record reference_object_id {record.reference_object_id!r} != person {person_ids[0]!r}")
        if record.reference_frame is not ReferenceFrame.OBJECT:
            problems.append("an object-frame question must record the object reference frame")
        if not has_explicit_frame(record.question_th):
            problems.append("a perspective question must state its reference frame in the question")
    else:
        expected = ReferenceFrame.SCENE if "scene" in frames else ReferenceFrame.IMAGE
        if record.reference_frame is not expected:
            problems.append(f"record frame {record.reference_frame.value!r} != derived {expected.value!r}")
    return VerificationCheck(name="frame_explicit", passed=not problems, detail="; ".join(problems))


def _person_operand_ids(program: Program, scene: SceneGraph) -> list[str]:
    identifiers: set[str] = set()
    for node in _walk_nodes(program):
        if node["op"] != "relation":
            continue
        if RELATION_FRAMES[RelationType(node["predicate"])] != "object":
            continue
        identifiers.update(_resolve_selector(node["object"], scene))
    return sorted(identifiers)


def _naturalness_check(record: QARecord, scene: SceneGraph, config: VerifierConfig) -> VerificationCheck:
    limits = config.limits
    problems: list[str] = []
    question = record.question_th
    reasoning = record.reasoning_th or ""
    if not question.endswith("?"):
        problems.append("question does not end with a question mark")
    if question != question.strip():
        problems.append("question has leading or trailing whitespace")
    if "  " in question or "  " in reasoning:
        problems.append("Thai text contains doubled spaces")
    if any(character in question + reasoning for character in "\n\t"):
        problems.append("Thai text contains a line break or tab")
    if not limits.min_question_chars <= len(question) <= limits.max_question_chars:
        problems.append(f"question length {len(question)} is outside the configured bounds")
    if len(reasoning) > limits.max_reasoning_chars:
        problems.append(f"reasoning length {len(reasoning)} exceeds the configured bound")
    if len(record.answer_th) > limits.max_answer_chars:
        problems.append(f"answer length {len(record.answer_th)} exceeds the configured bound")
    if "?" in reasoning:
        problems.append("reasoning contains a question mark")
    problems.extend(_character_problems(question, "question", scene, config.min_allowed_char_ratio))
    problems.extend(_character_problems(reasoning, "reasoning", scene, config.min_allowed_char_ratio))
    return VerificationCheck(name="thai_naturalness", passed=not problems, detail="; ".join(problems))


def _character_problems(text: str, role: str, scene: SceneGraph, min_ratio: float) -> list[str]:
    problems: list[str] = []
    allowed = 0
    for character in text:
        if _is_allowed_character(character):
            allowed += 1
        elif not _is_latin_character(character):
            problems.append(f"{role} contains unsupported character {character!r}")
    if text and allowed / len(text) < min_ratio:
        problems.append(f"{role} allowed-character ratio is below {min_ratio}")
    proper_nouns = {scene_object.label for scene_object in scene.objects}
    proper_nouns.update(scene_object.label_th for scene_object in scene.objects)
    for scene_object in scene.objects:
        proper_nouns.update(scene_object.aliases)
    for run in _latin_runs(text):
        if run not in proper_nouns:
            problems.append(f"{role} contains the foreign word {run!r}")
    return problems


def _is_allowed_character(character: str) -> bool:
    if _THAI_RANGE[0] <= character <= _THAI_RANGE[1]:
        return True
    if character.isspace() or character in _ALLOWED_PUNCTUATION:
        return True
    return character.isdigit()


def _is_latin_character(character: str) -> bool:
    return bool(character) and ("a" <= character.lower() <= "z")


def _latin_runs(text: str) -> list[str]:
    runs: list[str] = []
    current: list[str] = []
    for character in text:
        if _is_latin_character(character):
            current.append(character)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


def _reasoning_check(record: QARecord, scene: SceneGraph, result: ProgramResult | None) -> VerificationCheck:
    reasoning = record.reasoning_th
    if reasoning is None or not reasoning.strip():
        return VerificationCheck(name="reasoning_grounded", passed=False, detail="reasoning_th is missing")
    problems: list[str] = []
    if not reasoning.endswith(record.answer_th):
        problems.append("reasoning does not end with the answer statement")
    if "คำตอบคือ" not in reasoning:
        problems.append("reasoning never states the answer")
    if result is not None:
        for object_id in required_object_ids(result):
            scene_object = scene.object_by_id(object_id)
            if scene_object.label_th and scene_object.label_th not in reasoning:
                problems.append(f"reasoning never names {scene_object.label_th!r} ({object_id})")
    return VerificationCheck(name="reasoning_grounded", passed=not problems, detail="; ".join(problems))


def _recompute_features(program: Program | None, scene: SceneGraph, record: QARecord) -> DifficultyFeatures | None:
    if program is None:
        return None
    object_ids = _static_object_ids(program, scene)
    objects = [scene.object_by_id(object_id) for object_id in object_ids]
    relation_predicates = [
        RelationType(node["predicate"]) for node in _walk_nodes(program) if node["op"] == "relation"
    ]
    frames = {RELATION_FRAMES[predicate] for predicate in relation_predicates}
    layers = {scene_object.depth.layer for scene_object in objects if scene_object.depth is not None}
    ambiguity = 0.0
    if record.answer_symbolic.type is AnswerType.DIRECTION:
        direction = Direction(record.answer_symbolic.value)
        ambiguity = min(1.0, max(0.0, (len(DIRECTION_ALIASES_TH[direction]) - 1) / _AMBIGUITY_ALIAS_SATURATION))
    return DifficultyFeatures(
        program_hops=max(1, _hop_count(program)),
        logical_ops=sum(1 for node in _walk_nodes(program) if node["op"] in ("and", "or", "not")),
        relation_families=max(1, len(frames)),
        distinct_objects=len(object_ids),
        detection_confidence_mean=(
            sum(scene_object.confidence for scene_object in objects) / len(objects) if objects else 0.0
        ),
        min_object_area=min((scene_object.area for scene_object in objects), default=0.0),
        occlusion=any(
            predicate in (RelationType.OCCLUDES, RelationType.OCCLUDED_BY) for predicate in relation_predicates
        ),
        depth_layers=max(1, len(layers)),
        template_characters=len(record.question_th),
        frame_is_explicit=(
            record.reference_frame is not ReferenceFrame.OBJECT or has_explicit_frame(record.question_th)
        ),
        direction_alias_ambiguity=ambiguity,
    )


def _features_check(
    record: QARecord, features: DifficultyFeatures | None, config: VerifierConfig
) -> VerificationCheck:
    if features is None:
        return VerificationCheck(name="difficulty_features_match", passed=False, detail="program did not parse")
    expected = dataclasses.asdict(features)
    stored = record.difficulty.features
    problems: list[str] = []
    if set(stored) != set(_FEATURE_NAMES):
        problems.append(f"stored features {sorted(stored)} != expected {sorted(_FEATURE_NAMES)}")
    for name, value in expected.items():
        if name not in stored:
            continue
        if abs(float(stored[name]) - float(value)) > config.feature_tolerance:
            problems.append(f"feature {name} stored {stored[name]} != recomputed {value}")
    return VerificationCheck(name="difficulty_features_match", passed=not problems, detail="; ".join(problems))


def _band_check(
    record: QARecord,
    features: DifficultyFeatures | None,
    difficulty_config: DifficultyConfig | None,
    config: VerifierConfig,
) -> VerificationCheck:
    if features is None:
        return VerificationCheck(name="difficulty_band_matches", passed=False, detail="program did not parse")
    scored = score_difficulty(features, difficulty_config or DifficultyConfig())
    stored = record.difficulty
    problems: list[str] = []
    if scored.band is not stored.band:
        problems.append(f"band {stored.band.value!r} != rescored {scored.band.value!r}")
    for axis in ("overall", "compositional", "perceptual", "linguistic"):
        if abs(getattr(scored, axis) - getattr(stored, axis)) > config.score_tolerance:
            problems.append(f"{axis} {getattr(stored, axis)} != rescored {getattr(scored, axis)}")
    return VerificationCheck(name="difficulty_band_matches", passed=not problems, detail="; ".join(problems))


def _walk_nodes(program: Program) -> Iterator[Program]:
    for child in program_children(program):
        yield from _walk_nodes(child)
    yield program


def _resolve_selector(selector: Program, scene: SceneGraph) -> list[str]:
    match selector["op"]:
        case "ref":
            return (
                [selector["object_id"]]
                if any(scene_object.object_id == selector["object_id"] for scene_object in scene.objects)
                else []
            )
        case "select_label":
            return [scene_object.object_id for scene_object in scene.objects_by_label(selector["label"])]
        case "select_attr":
            return [
                scene_object.object_id
                for scene_object in scene.objects_by_label(selector["label"])
                if any(
                    attribute.name == selector["attribute"] and attribute.value == selector["value"]
                    for attribute in scene_object.attributes
                )
            ]
    raise AssertionError(f"selector op {selector['op']!r} is not a selector")


def _static_object_ids(program: Program, scene: SceneGraph) -> tuple[str, ...]:
    identifiers: set[str] = set()
    for node in _walk_nodes(program):
        if node["op"] in ("ref", "select_label", "select_attr"):
            identifiers.update(_resolve_selector(node, scene))
    return tuple(sorted(identifiers))


def _hop_count(program: Program) -> int:
    match program["op"]:
        case "ref" | "select_label" | "select_attr":
            return 0
        case "relation" | "count" | "exists" | "closer" | "compare_area":
            return 1
        case "depth_order":
            return len(program["sources"]) - 1
        case "and" | "or":
            return sum(_hop_count(child) for child in program["operands"])
        case "not":
            return _hop_count(program["operand"])
    raise AssertionError(f"unknown program op {program['op']!r}")


def _strip_question_tails(question: str) -> str:
    stripped = question
    for tail in _QUESTION_TAILS:
        if stripped.endswith(tail):
            stripped = stripped[: -len(tail)]
            break
    return stripped


def _strip_polite(text: str) -> str:
    stripped = text.strip()
    changed = True
    while changed:
        changed = False
        for suffix in _POLITE_SUFFIXES:
            if stripped.endswith(suffix) and len(stripped) > len(suffix):
                stripped = stripped[: -len(suffix)].strip()
                changed = True
    return stripped


def _parse_count(text: str) -> int | None:
    inverse = {word: value for value, word in THAI_NUMBER_WORDS.items()}
    if text in inverse:
        return inverse[text]
    if text.isdigit():
        return int(text)
    classifiers = set(CLASSIFIER_TH.values()) | {DEFAULT_CLASSIFIER_TH}
    for word, value in sorted(inverse.items(), key=lambda item: len(item[0]), reverse=True):
        if not text.startswith(word):
            continue
        remainder = text[len(word) :].strip()
        if not remainder or remainder in classifiers:
            return value
    return None


def _split_answer_list(text: str) -> list[str]:
    items: list[str] = []
    for chunk in text.split(","):
        prepared = chunk.replace(" และ", "*").replace("และ", "*")
        items.extend(part.strip() for part in prepared.split("*") if part.strip())
    return items
