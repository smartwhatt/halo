"""Program-first QA orchestration: scene graph in, verified Thai QA records out.

One scene graph is enumerated into deterministic sketches, every sketch is
executed to a symbolic answer, rendered in Thai, re-scored for difficulty and then
submitted to the independent verifier. A candidate that raises, renders badly or
fails any verification check is dropped with a stable rejection code; the scene
keeps only verified records, selecting at most a few that cover the difficulty
bands. No answer is ever guessed: if evidence is missing the question is rejected.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ...config import ConfigError, ResolvedConfig
from ...schemas import (
    DifficultyBand,
    Domain,
    GenerationInfo,
    QARecord,
    ReferenceFrame,
    SceneGraph,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
)
from ...spatial.difficulty import DifficultyConfig, score_difficulty
from ...spatial.programs import (
    ProgramError,
    execute_program,
    required_object_ids,
    serialize_program,
    symbolic_answer,
)
from .render import RenderConfig, RenderError, has_explicit_frame, render_sketch, render_symbolic_surfaces
from .sketches import QuestionSketch, SketchConfig, build_difficulty_features, enumerate_sketches
from .verifier import VerifierConfig, verify_record

#: Generator version recorded on every produced record.
GENERATION_VERSION = "0.1.0"

_METHOD: Literal["program_first"] = "program_first"


@dataclass(frozen=True)
class GenerationSettings:
    """A resolved generation config: caps, render/verify limits and difficulty weights."""

    config_hash: str
    seed: int
    split: Literal["train", "val", "test"]
    default_domain: Domain
    per_scene_max_questions: int
    band_order: tuple[DifficultyBand, ...]
    sketch: SketchConfig
    render: RenderConfig
    verifier: VerifierConfig
    difficulty: DifficultyConfig

    @classmethod
    def from_resolved(cls, resolved: ResolvedConfig) -> GenerationSettings:
        """Build settings from a resolved config, refusing unknown or missing sections."""
        generator_raw = resolved.section("generator")
        known = {"split", "domain_default", "per_scene_max_questions", "band_order", "seed"}
        unknown = sorted(set(generator_raw) - known)
        if unknown:
            raise ConfigError(f"unknown generator config key(s): {unknown}")
        sketch_raw = resolved.section("sketches")
        render_raw = resolved.section("render")
        verification_raw = resolved.section("verification")
        difficulty_raw = resolved.section("difficulty")
        render_config = RenderConfig.from_mapping(render_raw)
        settings = cls(
            config_hash=resolved.sha256,
            seed=int(generator_raw.get("seed", 0)),
            split=_split_value(generator_raw.get("split", "train")),
            default_domain=_domain_value(generator_raw.get("domain_default", Domain.RENDERED.value)),
            per_scene_max_questions=int(generator_raw.get("per_scene_max_questions", 3)),
            band_order=_band_order(generator_raw.get("band_order", [band.value for band in DifficultyBand])),
            sketch=SketchConfig.from_mapping(sketch_raw),
            render=render_config,
            verifier=VerifierConfig.from_mapping(verification_raw, limits=render_config.limits),
            difficulty=DifficultyConfig.from_mapping(difficulty_raw),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Refuse settings the generator cannot honour."""
        if self.per_scene_max_questions < 1:
            raise ValueError("generator.per_scene_max_questions must be positive")
        if not self.band_order:
            raise ValueError("generator.band_order must name at least one difficulty band")
        if len(set(self.band_order)) != len(self.band_order):
            raise ValueError("generator.band_order repeats a difficulty band")
        if self.seed < 0:
            raise ValueError("generator.seed must be non-negative")


@dataclass(frozen=True)
class Rejection:
    """A candidate that was dropped, with its stable reason code."""

    code: str
    detail: str = ""


@dataclass
class SceneGeneration:
    """The verified records one scene produced plus why its other candidates fell away."""

    records: list[QARecord] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    sketches: int = 0


def build_qa_id(image_id: str, question_th: str, canonical_answer: str) -> str:
    """Return the content-addressed QA id for one question/answer pair."""
    digest = hashlib.sha256(f"{image_id}|{question_th}|{canonical_answer}".encode()).hexdigest()
    return "qa_" + digest[:16]


def generate_scene(
    scene: SceneGraph,
    *,
    settings: GenerationSettings,
    created_at: str,
    domain: Domain | None = None,
    split: Literal["train", "val", "test"] | None = None,
    seed: int | None = None,
) -> SceneGeneration:
    """Generate and verify the scene's QA records, dropping every rejected candidate."""
    resolved_domain = domain or settings.default_domain
    resolved_split = split or settings.split
    resolved_seed = settings.seed if seed is None else seed
    outcome = SceneGeneration()
    sketches = enumerate_sketches(scene, settings.sketch)
    outcome.sketches = len(sketches)
    candidates: list[QARecord] = []
    seen_ids: set[str] = set()
    for sketch in sketches:
        record = _candidate_record(
            sketch,
            scene,
            settings=settings,
            created_at=created_at,
            domain=resolved_domain,
            split=resolved_split,
            seed=resolved_seed,
            rejections=outcome.rejections,
        )
        if record is None:
            continue
        if record.qa_id in seen_ids:
            outcome.rejections.append(Rejection(code="duplicate_question", detail=record.question_th))
            continue
        seen_ids.add(record.qa_id)
        info = verify_record(
            record,
            scene,
            config=settings.verifier,
            difficulty_config=settings.difficulty,
            thresholds=settings.sketch.relation_thresholds,
            checked_at=created_at,
        )
        if info.status is not VerificationStatus.VERIFIED:
            failure = next((check for check in info.checks if not check.passed), None)
            code = failure.name if failure is not None else "unverified"
            detail = f"{serialize_program(sketch.program)}: {failure.detail if failure else ''}"
            outcome.rejections.append(Rejection(code=code, detail=detail))
            continue
        verified = replace(record, verification=info)
        verified.validate()
        candidates.append(verified)
    outcome.records = _select_records(
        candidates,
        max_questions=settings.per_scene_max_questions,
        band_order=settings.band_order,
        seed=resolved_seed,
        image_id=scene.image_id,
    )
    return outcome


def build_stats(
    results: Sequence[SceneGeneration],
    *,
    settings: GenerationSettings,
    scenes_total: int,
    seed: int,
    split: Literal["train", "val", "test"],
) -> dict[str, Any]:
    """Aggregate generation counters for the stats JSON beside the QA output."""
    records = [record for result in results for record in result.records]
    task_counts = Counter(record.task_type.value for record in records)
    band_counts = Counter(record.difficulty.band.value for record in records)
    rejection_counts = Counter(rejection.code for result in results for rejection in result.rejections)
    return {
        "generator_version": GENERATION_VERSION,
        "config_hash": settings.config_hash,
        "seed": seed,
        "split": split,
        "scenes_total": scenes_total,
        "scenes_processed": len(results),
        "sketches": sum(result.sketches for result in results),
        "records": len(records),
        "by_task_type": dict(sorted(task_counts.items())),
        "by_difficulty_band": dict(sorted(band_counts.items())),
        "rejections": dict(sorted(rejection_counts.items())),
    }


def _candidate_record(
    sketch: QuestionSketch,
    scene: SceneGraph,
    *,
    settings: GenerationSettings,
    created_at: str,
    domain: Domain,
    split: Literal["train", "val", "test"],
    seed: int,
    rejections: list[Rejection],
) -> QARecord | None:
    try:
        result = execute_program(sketch.program, scene, thresholds=settings.sketch.relation_thresholds)
    except ProgramError as exc:
        rejections.append(Rejection(code=exc.code, detail=f"{serialize_program(sketch.program)}: {exc}"))
        return None
    try:
        rendered = render_sketch(sketch, result, scene, settings.render)
        answer = symbolic_answer(sketch.program, result)
    except ProgramError as exc:
        rejections.append(Rejection(code=exc.code, detail=f"{serialize_program(sketch.program)}: {exc}"))
        return None
    except RenderError as exc:
        rejections.append(Rejection(code=exc.code, detail=f"{serialize_program(sketch.program)}: {exc}"))
        return None
    frame_is_explicit = sketch.reference_frame is not ReferenceFrame.OBJECT or has_explicit_frame(rendered.question_th)
    features = build_difficulty_features(
        sketch.program,
        scene,
        template_characters=len(rendered.question_th),
        frame_is_explicit=frame_is_explicit,
    )
    difficulty = score_difficulty(features, settings.difficulty)
    return QARecord(
        qa_id=build_qa_id(scene.image_id, rendered.question_th, rendered.answer_th),
        image_id=scene.image_id,
        domain=domain,
        split=split,
        question_th=rendered.question_th,
        answer_th=rendered.answer_th,
        answer_symbolic=answer,
        program=serialize_program(sketch.program),
        task_type=sketch.task_type,
        difficulty=difficulty,
        reference_frame=sketch.reference_frame,
        verification=VerificationInfo(
            status=VerificationStatus.PENDING, verifier=VerifierKind.DETERMINISTIC, checks=[]
        ),
        generation=GenerationInfo(
            method=_METHOD,
            generator_version=GENERATION_VERSION,
            created_at=created_at,
            config_hash=settings.config_hash,
            prompt_version=settings.render.template_version,
            seed=seed,
        ),
        reasoning_th=rendered.reasoning_th,
        answer_aliases_th=list(rendered.answer_aliases_th),
        symbolic_surfaces=render_symbolic_surfaces(answer, result),
        required_objects=list(required_object_ids(result)),
        reference_object_id=sketch.reference_object_id,
        template_id=sketch.template_id,
    )


def _select_records(
    candidates: list[QARecord],
    *,
    max_questions: int,
    band_order: tuple[DifficultyBand, ...],
    seed: int,
    image_id: str,
) -> list[QARecord]:
    """Pick at most ``max_questions`` verified records, one per band first, seeded order."""
    if not candidates:
        return []
    rng = random.Random(f"{seed}:{image_id}")
    buckets: dict[DifficultyBand, list[QARecord]] = {band: [] for band in band_order}
    for candidate in candidates:
        buckets[candidate.difficulty.band].append(candidate)
    for entries in buckets.values():
        rng.shuffle(entries)
    selected: list[QARecord] = []
    for band in band_order:
        if buckets[band] and len(selected) < max_questions:
            selected.append(buckets[band].pop(0))
    if len(selected) < max_questions:
        rendered_order = {record.qa_id: index for index, record in enumerate(candidates)}
        remaining = sorted(
            (record for entries in buckets.values() for record in entries),
            key=lambda record: rendered_order[record.qa_id],
        )
        for record in remaining:
            if len(selected) >= max_questions:
                break
            selected.append(record)
    return selected


def _split_value(value: Any) -> Literal["train", "val", "test"]:
    if value not in ("train", "val", "test"):
        raise ConfigError(f"generator.split {value!r} is not train, val or test")
    return value


def _domain_value(value: Any) -> Domain:
    try:
        return Domain(value)
    except ValueError as exc:
        raise ConfigError(f"generator.domain_default {value!r} is not a domain") from exc


def _band_order(value: Any) -> tuple[DifficultyBand, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError("generator.band_order must be a non-empty list")
    try:
        return tuple(DifficultyBand(item) for item in value)
    except ValueError as exc:
        raise ConfigError(f"generator.band_order contains an unknown band: {exc}") from exc
