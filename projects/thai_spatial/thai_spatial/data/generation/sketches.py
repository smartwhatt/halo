"""Deterministic enumeration of question sketches from one scene graph.

A sketch is the pre-linguistic half of a question: a task type, a functional
program, the objects it names, the reference frame it speaks in and the difficulty
features that follow from them. Enumeration is a pure function of the scene and
the config, ordered by object id and predicate, so the same graph always yields
the same sketches; a per-task-type cap and a per-scene cap bound the volume.

Sketching never invents evidence. A relation enters a sketch only when
``evaluate_relation`` returns evidence at or above the configured confidence
floor, a direction question only when exactly one predicate of its axis holds,
and a depth order only when every pair differs by more than the depth tolerance.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from ...schemas import AnswerType, Direction, ReferenceFrame, RelationType, SceneGraph, SceneObject, TaskType
from ...spatial.difficulty import DifficultyFeatures
from ...spatial.programs import (
    DIRECTION_AXES,
    Program,
    answer_type,
    count,
    depth_order,
    direction_for_relation,
    exists,
    logical_and,
    logical_or,
    negate,
    program_children,
    program_hash,
    ref,
    relation,
    select_label,
    validate_program,
)
from ...spatial.relations import (
    RELATION_FRAMES,
    RelationEvidence,
    RelationThresholds,
    containment_ratio,
    evaluate_relation,
)
from ...thai_lexicon import DIRECTION_ALIASES_TH

#: Thai text with no Latin letters or digits, so a rendered question stays natural.
_THAI_TEXT_RE = re.compile(r"^[\u0e00-\u0e7f ]+$")

#: Directional predicates that ask "a is to the <direction> of b".
RELATIVE_POSITION_PREDICATES: tuple[RelationType, ...] = (
    RelationType.LEFT_OF,
    RelationType.RIGHT_OF,
    RelationType.ABOVE,
    RelationType.BELOW,
    RelationType.IN_FRONT_OF,
    RelationType.BEHIND,
)

#: Predicates a perspective question may ask about relative to a facing person.
PERSPECTIVE_PREDICATES: tuple[RelationType, ...] = (
    RelationType.ON_PERSONS_LEFT,
    RelationType.ON_PERSONS_RIGHT,
    RelationType.IN_FRONT_OF_PERSON,
    RelationType.BEHIND_PERSON,
)

#: Predicates used to chain a multi-hop question; object-frame predicates are
#: excluded because a chain must stay in one reference frame.
CHAIN_PREDICATES: tuple[RelationType, ...] = (
    RelationType.LEFT_OF,
    RelationType.RIGHT_OF,
    RelationType.ABOVE,
    RelationType.BELOW,
    RelationType.IN_FRONT_OF,
    RelationType.BEHIND,
    RelationType.INSIDE,
)

_OCCLUSION_PREDICATES: frozenset[RelationType] = frozenset({RelationType.OCCLUDES, RelationType.OCCLUDED_BY})

#: Alias form count that counts as maximum lexical ambiguity for the difficulty axis.
_AMBIGUITY_ALIAS_SATURATION = 5.0


@dataclass(frozen=True)
class SketchConfig:
    """Caps and evidence floors that decide which sketches a scene may yield."""

    enabled_task_types: tuple[TaskType, ...]
    max_per_scene: int
    max_per_task_type: int
    task_type_caps: Mapping[TaskType, int]
    object_confidence_floor: float
    relation_confidence_floor: float
    min_object_area: float
    max_count: int
    max_depth_order_objects: int
    containment_labels: tuple[str, ...]
    containment_outside_ratio: float
    max_multi_hop_predicates: int
    relation_thresholds: RelationThresholds = field(default_factory=RelationThresholds)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SketchConfig:
        """Build the sketch config from YAML, refusing unknown keys and bad caps."""
        known = {
            "enabled_task_types",
            "max_per_scene",
            "max_per_task_type",
            "task_type_caps",
            "object_confidence_floor",
            "relation_confidence_floor",
            "min_object_area",
            "max_count",
            "max_depth_order_objects",
            "containment_labels",
            "containment_outside_ratio",
            "max_multi_hop_predicates",
            "relation_thresholds",
        }
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown sketches config key(s): {unknown}")
        enabled_raw = mapping.get("enabled_task_types")
        if not isinstance(enabled_raw, list) or not enabled_raw:
            raise ValueError("sketches.enabled_task_types must be a non-empty list")
        enabled = tuple(TaskType(item) for item in enabled_raw)
        caps_raw = mapping.get("task_type_caps", {})
        if not isinstance(caps_raw, Mapping):
            raise ValueError("sketches.task_type_caps must be a mapping")
        caps = {TaskType(name): int(value) for name, value in caps_raw.items()}
        thresholds_raw = mapping.get("relation_thresholds", {})
        if not isinstance(thresholds_raw, Mapping):
            raise ValueError("sketches.relation_thresholds must be a mapping")
        config = cls(
            enabled_task_types=enabled,
            max_per_scene=int(mapping.get("max_per_scene", 48)),
            max_per_task_type=int(mapping.get("max_per_task_type", 8)),
            task_type_caps=caps,
            object_confidence_floor=float(mapping.get("object_confidence_floor", 0.55)),
            relation_confidence_floor=float(mapping.get("relation_confidence_floor", 0.60)),
            min_object_area=float(mapping.get("min_object_area", 0.0005)),
            max_count=int(mapping.get("max_count", 20)),
            max_depth_order_objects=int(mapping.get("max_depth_order_objects", 3)),
            containment_labels=tuple(str(label) for label in mapping.get("containment_labels", ())),
            containment_outside_ratio=float(mapping.get("containment_outside_ratio", 0.2)),
            max_multi_hop_predicates=int(mapping.get("max_multi_hop_predicates", 3)),
            relation_thresholds=RelationThresholds.from_mapping(thresholds_raw),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Refuse caps and floors the enumerator cannot honour."""
        if self.max_per_scene < 1:
            raise ValueError("sketches.max_per_scene must be positive")
        if self.max_per_task_type < 1:
            raise ValueError("sketches.max_per_task_type must be positive")
        if self.max_count < 1:
            raise ValueError("sketches.max_count must be positive")
        if self.max_depth_order_objects < 2:
            raise ValueError("sketches.max_depth_order_objects must be at least 2")
        if self.max_multi_hop_predicates < 2:
            raise ValueError("sketches.max_multi_hop_predicates must be at least 2")
        if not 0.0 <= self.object_confidence_floor <= 1.0:
            raise ValueError("sketches.object_confidence_floor is outside [0, 1]")
        if not 0.0 <= self.relation_confidence_floor <= 1.0:
            raise ValueError("sketches.relation_confidence_floor is outside [0, 1]")
        if not 0.0 <= self.containment_outside_ratio < 1.0:
            raise ValueError("sketches.containment_outside_ratio is outside [0, 1)")
        if any(cap < 1 for cap in self.task_type_caps.values()):
            raise ValueError("sketches.task_type_caps values must be positive")

    def cap_for(self, task_type: TaskType) -> int:
        """Return the number of sketches allowed for one task type."""
        return self.task_type_caps.get(task_type, self.max_per_task_type)


@dataclass(frozen=True)
class QuestionSketch:
    """One pre-linguistic question candidate derived from a scene graph."""

    task_type: TaskType
    template_id: str
    program: Program
    features: DifficultyFeatures
    required_objects: tuple[str, ...]
    reference_frame: ReferenceFrame
    reference_object_id: str | None = None

    @property
    def program_hash(self) -> str:
        """Stable identity of the sketch's program."""
        return program_hash(self.program)


def enumerate_sketches(scene: SceneGraph, config: SketchConfig) -> list[QuestionSketch]:
    """Enumerate the scene's question sketches, deduplicated and capped deterministically."""
    return _Enumerator(scene, config).run()


def build_difficulty_features(
    program: Program,
    scene: SceneGraph,
    *,
    template_characters: int,
    frame_is_explicit: bool = True,
) -> DifficultyFeatures:
    """Derive the difficulty features of a program from the graph alone.

    The verifier recomputes the same features independently; the generator stores
    them on the record so a later calibration can re-score without the graph.
    """
    node = validate_program(program)
    object_ids = _static_object_ids(node, scene)
    objects = [scene.object_by_id(object_id) for object_id in object_ids]
    relation_predicates = [RelationType(child["predicate"]) for child in _walk(node) if child["op"] == "relation"]
    families = {RELATION_FRAMES[predicate] for predicate in relation_predicates}
    direction = _direction_of(node)
    ambiguity = 0.0
    if direction is not None:
        alias_count = len(DIRECTION_ALIASES_TH[direction])
        ambiguity = min(1.0, max(0.0, (alias_count - 1) / _AMBIGUITY_ALIAS_SATURATION))
    layers = {scene_object.depth.layer for scene_object in objects if scene_object.depth is not None}
    detection_confidence_mean = (
        sum(scene_object.confidence for scene_object in objects) / len(objects) if objects else 0.0
    )
    min_area = min((scene_object.area for scene_object in objects), default=0.0)
    return DifficultyFeatures(
        program_hops=max(1, _hop_count(node)),
        logical_ops=sum(1 for child in _walk(node) if child["op"] in ("and", "or", "not")),
        relation_families=max(1, len(families)),
        distinct_objects=len(object_ids),
        detection_confidence_mean=detection_confidence_mean,
        min_object_area=min_area,
        occlusion=any(predicate in _OCCLUSION_PREDICATES for predicate in relation_predicates),
        depth_layers=max(1, len(layers)),
        template_characters=template_characters,
        frame_is_explicit=frame_is_explicit,
        direction_alias_ambiguity=ambiguity,
    )


def _walk(node: Program) -> Iterator[Program]:
    for child in program_children(node):
        yield from _walk(child)
    yield node


def _static_object_ids(program: Program, scene: SceneGraph) -> tuple[str, ...]:
    """Resolve every selector the program contains against the graph."""
    identifiers: set[str] = set()
    for node in _walk(program):
        match node["op"]:
            case "ref":
                identifiers.add(node["object_id"])
            case "select_label":
                identifiers.update(scene_object.object_id for scene_object in scene.objects_by_label(node["label"]))
            case "select_attr":
                identifiers.update(
                    scene_object.object_id
                    for scene_object in scene.objects_by_label(node["label"])
                    if any(
                        attribute.name == node["attribute"] and attribute.value == node["value"]
                        for attribute in scene_object.attributes
                    )
                )
    return tuple(sorted(identifiers))


def _hop_count(node: Program) -> int:
    """Number of composed spatial queries: one per relation, a chain step per extra object."""
    match node["op"]:
        case "ref" | "select_label" | "select_attr":
            return 0
        case "relation" | "count" | "exists" | "closer" | "compare_area":
            return 1
        case "depth_order":
            return len(node["sources"]) - 1
        case "and" | "or":
            return sum(_hop_count(child) for child in node["operands"])
        case "not":
            return _hop_count(node["operand"])
    raise ValueError(f"unknown program op {node['op']!r}")


def _direction_of(node: Program) -> Direction | None:
    if answer_type(node) is not AnswerType.DIRECTION:
        return None
    return direction_for_relation(node["predicate"])


def _frame_of(program: Program) -> ReferenceFrame:
    """Derive the reference frame from the relation predicates the program uses."""
    frames = {
        RELATION_FRAMES[RelationType(child["predicate"])] for child in _walk(program) if child["op"] == "relation"
    }
    if "object" in frames:
        return ReferenceFrame.OBJECT
    if "scene" in frames:
        return ReferenceFrame.SCENE
    return ReferenceFrame.IMAGE


class _Enumerator:
    """One deterministic pass over a scene graph."""

    _BUILDERS: Mapping[TaskType, str] = {
        TaskType.RELATIVE_POSITION: "_relative_position",
        TaskType.DEPTH_ORDER: "_depth_order",
        TaskType.CONTAINMENT: "_containment",
        TaskType.SPATIAL_COUNTING: "_spatial_counting",
        TaskType.COMPARISON: "_comparison",
        TaskType.MULTI_HOP: "_multi_hop",
        TaskType.LOGICAL_COMPOSITION: "_logical_composition",
        TaskType.PERSPECTIVE: "_perspective",
        TaskType.EXISTENCE: "_existence",
    }

    def __init__(self, scene: SceneGraph, config: SketchConfig) -> None:
        self._scene = scene
        self._config = config
        self._thresholds = config.relation_thresholds
        self._objects = sorted(scene.objects, key=lambda scene_object: int(scene_object.object_id[1:]))
        self._eligible = [
            scene_object
            for scene_object in self._objects
            if scene_object.confidence >= config.object_confidence_floor
            and scene_object.area >= config.min_object_area
            and bool(scene_object.label_th)
        ]
        self._referable = [scene_object for scene_object in self._eligible if self._is_referable(scene_object)]

    def run(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        seen: set[str] = set()
        for task_type in self._config.enabled_task_types:
            builder = getattr(self, self._BUILDERS[task_type])
            category = builder()
            cap = self._config.cap_for(task_type)
            kept: list[QuestionSketch] = []
            for sketch in category:
                fingerprint = sketch.program_hash
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                kept.append(sketch)
                if len(kept) >= cap:
                    break
            sketches.extend(kept)
        return self._round_robin(sketches)

    def _round_robin(self, sketches: list[QuestionSketch]) -> list[QuestionSketch]:
        """Interleave task types so the per-scene cap keeps the type mix."""
        by_type: dict[TaskType, list[QuestionSketch]] = {}
        for sketch in sketches:
            by_type.setdefault(sketch.task_type, []).append(sketch)
        cursors = {task_type: 0 for task_type in by_type}
        selected: list[QuestionSketch] = []
        while len(selected) < self._config.max_per_scene:
            progressed = False
            for task_type in self._config.enabled_task_types:
                entries = by_type.get(task_type)
                if entries is None:
                    continue
                cursor = cursors[task_type]
                if cursor >= len(entries):
                    continue
                selected.append(entries[cursor])
                cursors[task_type] = cursor + 1
                progressed = True
                if len(selected) >= self._config.max_per_scene:
                    break
            if not progressed:
                break
        return selected

    def _is_referable(self, scene_object: SceneObject) -> bool:
        """A noun phrase names one object only when its Thai label is unique in the graph."""
        if not _THAI_TEXT_RE.fullmatch(scene_object.label_th):
            return False
        same_label = [other for other in self._scene.objects if other.label_th == scene_object.label_th]
        return len(same_label) == 1

    def _limit(self, task_type: TaskType) -> int:
        return self._config.cap_for(task_type) * 2

    def _evidence(self, predicate: RelationType, subject: SceneObject, other: SceneObject) -> RelationEvidence | None:
        return evaluate_relation(predicate, subject, other, self._thresholds)

    def _confident(self, predicate: RelationType, subject: SceneObject, other: SceneObject, holds: bool) -> bool:
        evidence = self._evidence(predicate, subject, other)
        return (
            evidence is not None
            and evidence.holds == holds
            and evidence.confidence >= self._config.relation_confidence_floor
        )

    def _make(
        self,
        task_type: TaskType,
        template_id: str,
        program: Program,
        *,
        reference_object_id: str | None = None,
    ) -> QuestionSketch:
        required = _static_object_ids(validate_program(program), self._scene)
        return QuestionSketch(
            task_type=task_type,
            template_id=template_id,
            program=program,
            features=build_difficulty_features(program, self._scene, template_characters=0),
            required_objects=required,
            reference_frame=_frame_of(program),
            reference_object_id=reference_object_id,
        )

    def _relative_position(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.RELATIVE_POSITION)
        floor = self._config.relation_confidence_floor
        for subject in self._referable:
            for other in self._referable:
                if subject.object_id == other.object_id:
                    continue
                for predicate in RELATIVE_POSITION_PREDICATES:
                    evidence = self._evidence(predicate, subject, other)
                    if evidence is None or evidence.confidence < floor or not evidence.holds:
                        continue
                    program = relation(predicate, ref(subject.object_id), ref(other.object_id))
                    sketches.append(self._make(TaskType.RELATIVE_POSITION, "relative_position.boolean.v1", program))
                    reversed_evidence = self._evidence(predicate, other, subject)
                    if (
                        reversed_evidence is not None
                        and not reversed_evidence.holds
                        and reversed_evidence.confidence >= floor
                    ):
                        reversed_program = relation(predicate, ref(other.object_id), ref(subject.object_id))
                        sketches.append(
                            self._make(TaskType.RELATIVE_POSITION, "relative_position.boolean.v1", reversed_program)
                        )
                    if len(sketches) >= limit:
                        return sketches
                for first, second in DIRECTION_AXES:
                    if RELATION_FRAMES[first] == "object":
                        continue
                    first_evidence = self._evidence(first, subject, other)
                    second_evidence = self._evidence(second, subject, other)
                    if first_evidence is None or second_evidence is None:
                        continue
                    if min(first_evidence.confidence, second_evidence.confidence) < floor:
                        continue
                    if first_evidence.holds == second_evidence.holds:
                        continue
                    winner = first if first_evidence.holds else second
                    program = relation(winner, ref(subject.object_id), ref(other.object_id), answer="direction")
                    sketches.append(self._make(TaskType.RELATIVE_POSITION, "relative_position.direction.v1", program))
                    if len(sketches) >= limit:
                        return sketches
        return sketches

    def _perspective(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.PERSPECTIVE)
        floor = self._config.relation_confidence_floor
        persons = [
            scene_object
            for scene_object in self._referable
            if any(attribute.name == "facing" for attribute in scene_object.attributes)
        ]
        for person in persons:
            for subject in self._referable:
                if subject.object_id == person.object_id:
                    continue
                for predicate in PERSPECTIVE_PREDICATES:
                    if not self._confident(predicate, subject, person, holds=True):
                        continue
                    program = relation(predicate, ref(subject.object_id), ref(person.object_id))
                    sketches.append(
                        self._make(
                            TaskType.PERSPECTIVE,
                            "perspective.boolean.v1",
                            program,
                            reference_object_id=person.object_id,
                        )
                    )
                    if len(sketches) >= limit:
                        return sketches
                for first, second in DIRECTION_AXES:
                    if RELATION_FRAMES[first] != "object":
                        continue
                    first_evidence = self._evidence(first, subject, person)
                    second_evidence = self._evidence(second, subject, person)
                    if first_evidence is None or second_evidence is None:
                        continue
                    if min(first_evidence.confidence, second_evidence.confidence) < floor:
                        continue
                    if first_evidence.holds == second_evidence.holds:
                        continue
                    winner = first if first_evidence.holds else second
                    program = relation(winner, ref(subject.object_id), ref(person.object_id), answer="direction")
                    sketches.append(
                        self._make(
                            TaskType.PERSPECTIVE,
                            "perspective.direction.v1",
                            program,
                            reference_object_id=person.object_id,
                        )
                    )
                    if len(sketches) >= limit:
                        return sketches
        return sketches

    def _containment(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.CONTAINMENT)
        floor = self._config.relation_confidence_floor
        containers = [
            scene_object for scene_object in self._referable if scene_object.label in self._config.containment_labels
        ]
        threshold = self._thresholds.containment_min_ratio
        for inner in self._referable:
            for outer in containers:
                if inner.object_id == outer.object_id or outer.area <= inner.area:
                    continue
                evidence = self._evidence(RelationType.INSIDE, inner, outer)
                if evidence is None or evidence.confidence < floor:
                    continue
                ratio = containment_ratio(inner.bbox, outer.bbox)
                inside = evidence.holds and ratio >= threshold
                outside = not evidence.holds and ratio <= self._config.containment_outside_ratio
                if not (inside or outside):
                    continue
                program = relation(RelationType.INSIDE, ref(inner.object_id), ref(outer.object_id))
                sketches.append(self._make(TaskType.CONTAINMENT, "containment.boolean.v1", program))
                if len(sketches) >= limit:
                    return sketches
        return sketches

    def _counting_groups(self) -> Iterator[tuple[str, list[SceneObject]]]:
        """Yield (canonical label, matched objects) where one Thai noun names the whole group."""
        eligible_ids = {scene_object.object_id for scene_object in self._eligible}
        labels = sorted({scene_object.label for scene_object in self._scene.objects})
        for label in labels:
            matched = self._scene.objects_by_label(label)
            if any(scene_object.object_id not in eligible_ids for scene_object in matched):
                continue
            label_ths = {scene_object.label_th for scene_object in matched}
            if len(label_ths) != 1:
                continue
            label_th = next(iter(label_ths))
            if not _THAI_TEXT_RE.fullmatch(label_th):
                continue
            matched_ids = {scene_object.object_id for scene_object in matched}
            same_th = {
                scene_object.object_id for scene_object in self._scene.objects if scene_object.label_th == label_th
            }
            if same_th != matched_ids:
                continue
            yield label, matched

    def _spatial_counting(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.SPATIAL_COUNTING)
        for label, matched in self._counting_groups():
            if len(matched) > self._config.max_count:
                continue
            program = count(select_label(label))
            sketches.append(self._make(TaskType.SPATIAL_COUNTING, "spatial_counting.count.v1", program))
            if len(sketches) >= limit:
                return sketches
        return sketches

    def _existence(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.EXISTENCE)
        for label, _matched in self._counting_groups():
            program = exists(select_label(label))
            sketches.append(self._make(TaskType.EXISTENCE, "existence.boolean.v1", program))
            if len(sketches) >= limit:
                return sketches
        return sketches

    def _comparison(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.COMPARISON)
        threshold = self._thresholds.size_min_area_ratio
        for index, subject in enumerate(self._referable):
            for other in self._referable[index + 1 :]:
                if subject.label_th == other.label_th:
                    continue
                larger, smaller = (subject, other) if subject.area >= other.area else (other, subject)
                if smaller.area <= 0.0 or larger.area / smaller.area < threshold:
                    continue
                program = {
                    "op": "compare_area",
                    "subject": ref(subject.object_id),
                    "object": ref(other.object_id),
                }
                sketches.append(self._make(TaskType.COMPARISON, "comparison.label.v1", program))
                if len(sketches) >= limit:
                    return sketches
        return sketches

    def _chain_relations(self, subject: SceneObject, other: SceneObject, holds: bool) -> list[RelationType]:
        return [predicate for predicate in CHAIN_PREDICATES if self._confident(predicate, subject, other, holds=holds)]

    def _multi_hop(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.MULTI_HOP)
        predicate_limit = self._config.max_multi_hop_predicates
        for first in self._referable:
            for middle in self._referable:
                if first.object_id == middle.object_id:
                    continue
                first_relations = self._chain_relations(first, middle, holds=True)[:predicate_limit]
                if not first_relations:
                    continue
                for last in self._referable:
                    if last.object_id in (first.object_id, middle.object_id):
                        continue
                    second_relations = self._chain_relations(middle, last, holds=True)[:predicate_limit]
                    if not second_relations:
                        continue
                    for first_predicate in first_relations:
                        for second_predicate in second_relations:
                            if RELATION_FRAMES[first_predicate] != RELATION_FRAMES[second_predicate]:
                                continue
                            program = logical_and(
                                [
                                    relation(first_predicate, ref(first.object_id), ref(middle.object_id)),
                                    relation(second_predicate, ref(middle.object_id), ref(last.object_id)),
                                ]
                            )
                            sketches.append(self._make(TaskType.MULTI_HOP, "multi_hop.boolean.v1", program))
                            if len(sketches) >= limit:
                                return sketches
                            disjunction = logical_or(
                                [
                                    relation(first_predicate, ref(first.object_id), ref(middle.object_id)),
                                    relation(second_predicate, ref(middle.object_id), ref(last.object_id)),
                                ]
                            )
                            sketches.append(self._make(TaskType.MULTI_HOP, "multi_hop.boolean.v1", disjunction))
                            if len(sketches) >= limit:
                                return sketches
                    false_relations = self._chain_relations(middle, last, holds=False)[:predicate_limit]
                    for first_predicate in first_relations[:1]:
                        for second_predicate in false_relations[:1]:
                            if RELATION_FRAMES[first_predicate] != RELATION_FRAMES[second_predicate]:
                                continue
                            program = logical_and(
                                [
                                    relation(first_predicate, ref(first.object_id), ref(middle.object_id)),
                                    relation(second_predicate, ref(middle.object_id), ref(last.object_id)),
                                ]
                            )
                            sketches.append(self._make(TaskType.MULTI_HOP, "multi_hop.boolean.v1", program))
                            if len(sketches) >= limit:
                                return sketches
        return sketches

    def _logical_composition(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.LOGICAL_COMPOSITION)
        for subject in self._referable:
            for other in self._referable:
                if subject.object_id == other.object_id:
                    continue
                true_relations = self._chain_relations(subject, other, holds=True)
                false_relations = self._chain_relations(subject, other, holds=False)
                if len(true_relations) >= 2:
                    program = logical_and(
                        [
                            relation(true_relations[0], ref(subject.object_id), ref(other.object_id)),
                            relation(true_relations[1], ref(subject.object_id), ref(other.object_id)),
                        ]
                    )
                    sketches.append(self._make(TaskType.LOGICAL_COMPOSITION, "logical_composition.and.v1", program))
                if true_relations and false_relations:
                    program = logical_or(
                        [
                            relation(true_relations[0], ref(subject.object_id), ref(other.object_id)),
                            relation(false_relations[0], ref(subject.object_id), ref(other.object_id)),
                        ]
                    )
                    sketches.append(self._make(TaskType.LOGICAL_COMPOSITION, "logical_composition.or.v1", program))
                if len(false_relations) >= 2:
                    program = logical_or(
                        [
                            relation(false_relations[0], ref(subject.object_id), ref(other.object_id)),
                            relation(false_relations[1], ref(subject.object_id), ref(other.object_id)),
                        ]
                    )
                    sketches.append(self._make(TaskType.LOGICAL_COMPOSITION, "logical_composition.or.v1", program))
                if false_relations:
                    program = negate(relation(false_relations[0], ref(subject.object_id), ref(other.object_id)))
                    sketches.append(self._make(TaskType.LOGICAL_COMPOSITION, "logical_composition.not.v1", program))
                if true_relations:
                    program = negate(relation(true_relations[0], ref(subject.object_id), ref(other.object_id)))
                    sketches.append(self._make(TaskType.LOGICAL_COMPOSITION, "logical_composition.not.v1", program))
                if len(sketches) >= limit:
                    return sketches
        return sketches

    def _depth_order(self) -> list[QuestionSketch]:
        sketches: list[QuestionSketch] = []
        limit = self._limit(TaskType.DEPTH_ORDER)
        candidates = [scene_object for scene_object in self._referable if scene_object.depth is not None]
        for size in range(2, self._config.max_depth_order_objects + 1):
            for combination in itertools.combinations(candidates, size):
                depths = [
                    scene_object.depth.relative_depth for scene_object in combination if scene_object.depth is not None
                ]
                if any(
                    abs(depths[first] - depths[second]) < self._thresholds.depth_min_gap
                    for first in range(len(depths))
                    for second in range(first + 1, len(depths))
                ):
                    continue
                program = depth_order([ref(scene_object.object_id) for scene_object in combination])
                sketches.append(self._make(TaskType.DEPTH_ORDER, "depth_order.ordered.v1", program))
                if len(sketches) >= limit:
                    return sketches
        return sketches
