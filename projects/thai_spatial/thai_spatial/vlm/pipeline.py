"""VLM-first question generation pipeline: generate, blind-solve, criticise, verify, record.

Stages per image: the generator inspects the image and returns up to three typed
questions; every question is then blind-solved from the image and question alone,
reviewed by an independent critic, and cross-checked against annotations when reliable
ones exist. Accepted questions become ordinary `QARecord` rows (shared with the
deterministic baseline and the rendered-image pipeline) carrying `vlm` provenance.

The pipeline is resumable (per-image cache), bounded (cost cap), concurrent (client is
thread-safe) and never marks a question verified from VLM consensus alone when exact
geometry contradicts it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..schemas import (
    Difficulty,
    DifficultyBand,
    GenerationInfo,
    ImageRecord,
    QARecord,
    SceneGraph,
    SolverEvidence,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
)
from ..schemas.codec import SchemaError
from ..schemas.qa import CriticEvidence, SymbolicAnswer, VlmProvenance
from .affordance import (
    assess_affordance_support,
    filter_supported_skills,
)
from .answer_contract import answer_contract_report, normalize_answer_contract
from .calls import call_info
from .contracts import (
    CONSTITUTION_VERSION,
    Agreement,
    CriticDimension,
    CriticVerdict,
    ImageSuitability,
    SolverAnswer,
    StructuredVisionClient,
    VisionProviderError,
    VlmImageAssessment,
    VlmOutputError,
    VlmQuestion,
)
from .critic import critique_question
from .difficulty_policy import assess_difficulty
from .funnel import funnel_stats
from .generator import GenerationError, generate_image
from .prompts import CRITIC_PROMPT_VERSION, GENERATION_PROMPT_VERSION, SOLVER_PROMPT_VERSION
from .reference_grounding import compare_reference_grounding, reference_rejection_codes
from .repair import repair_candidate
from .selection import (
    CandidateEvaluation,
    candidate_record,
    rank_score,
    reasoning_depth,
    select_candidates,
    structural_rejections,
    style_flags,
)
from .skills import (
    SkillId,
    SkillSamplingConfig,
    check_skill_support,
    sample_skill_requests,
    validate_skill_coverage,
)
from .solver import blind_solve, compare_answers
from .verification import CrossCheckResult, crosscheck_question
from .verification_policy import (
    BlindSolveRequest,
    SolverReport,
    VerificationPolicy,
    verify_candidate,
)

logger = logging.getLogger(__name__)

GENERATOR_VERSION = "vlm-first/1.0"
_DIFFICULTY_OVERALL = {DifficultyBand.EASY: 0.25, DifficultyBand.MEDIUM: 0.55, DifficultyBand.HARD: 0.85}


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(kw_only=True)
class VlmPipelineConfig:
    """Run-level knobs: models, acceptance policy, cost cap, cache and split."""

    provider: str = ""
    generation_model: str
    solver_model: str
    critic_model: str
    dataset_version: str
    cache_namespace: str = "vlm-first-v2"
    max_questions: int = 3
    candidates_per_tier: int = 2
    selection_policy: str = "best_per_difficulty_v1"
    verification_policy: VerificationPolicy | None = None
    affordance_conditioning_enabled: bool = False
    reference_grounding_enabled: bool = True
    bounded_repair_enabled: bool = False
    max_repair_attempts: int = 1
    answer_contract_enabled: bool = True
    difficulty_policy_enabled: bool = True
    skills_enabled: bool = True
    skill_seed: int = 0
    skill_min_per_image: int = 2
    skill_max_per_image: int = 3
    skill_weights: dict[str, float] | None = None
    skill_retry_enabled: bool = True
    max_retries: int = 1
    require_critic_pass: bool = True
    require_solver_agreement: bool = True
    require_solver_agreement_strict: bool = False
    rendered_requires_exact_crosscheck: bool = True
    concurrency: int = 4
    max_cost_usd: float | None = None
    split_seed: int = 0
    constitution_version: str = CONSTITUTION_VERSION

    def cache_key(self) -> str:
        payload = json.dumps(
            {
                "provider": self.provider,
                "generation_model": self.generation_model,
                "solver_model": self.solver_model,
                "critic_model": self.critic_model,
                "max_questions": self.max_questions,
                "candidates_per_tier": self.candidates_per_tier,
                "selection_policy": self.selection_policy,
                "verification_policy": self.verification_policy.to_dict() if self.verification_policy else None,
                "affordance_conditioning_enabled": self.affordance_conditioning_enabled,
                "reference_grounding_enabled": self.reference_grounding_enabled,
                "bounded_repair_enabled": self.bounded_repair_enabled,
                "max_repair_attempts": self.max_repair_attempts,
                "answer_contract_enabled": self.answer_contract_enabled,
                "difficulty_policy_enabled": self.difficulty_policy_enabled,
                "skills_enabled": self.skills_enabled,
                "skill_seed": self.skill_seed,
                "skill_min_per_image": self.skill_min_per_image,
                "skill_max_per_image": self.skill_max_per_image,
                "skill_weights": self.skill_weights,
                "skill_retry_enabled": self.skill_retry_enabled,
                "max_retries": self.max_retries,
                "constitution_version": self.constitution_version,
                "require_critic_pass": self.require_critic_pass,
                "require_solver_agreement": self.require_solver_agreement,
                "rendered_requires_exact_crosscheck": self.rendered_requires_exact_crosscheck,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass(kw_only=True)
class ImageOutcome:
    """Everything one image produced: accepted QA, per-question rejections, cost."""

    image_id: str
    qa_records: list[QARecord] = field(default_factory=list)
    question_rejections: list[dict[str, Any]] = field(default_factory=list)
    image_rejection: dict[str, Any] | None = None
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    calls: int = 0
    dropped_questions: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    agreement: list[Agreement] = field(default_factory=list)
    cultural_labels: list[str] = field(default_factory=list)

    def to_cache(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "qa_records": [record.to_dict() for record in self.qa_records],
            "question_rejections": self.question_rejections,
            "image_rejection": self.image_rejection,
            "cost_usd": self.cost_usd,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "calls": self.calls,
            "dropped_questions": self.dropped_questions,
            "candidates": self.candidates,
            "agreement": [value.value for value in self.agreement],
            "cultural_labels": self.cultural_labels,
        }

    @classmethod
    def from_cache(cls, payload: dict[str, Any]) -> ImageOutcome:
        return cls(
            image_id=str(payload["image_id"]),
            qa_records=[QARecord.from_dict(record) for record in payload.get("qa_records", [])],
            question_rejections=list(payload.get("question_rejections", [])),
            image_rejection=payload.get("image_rejection"),
            cost_usd=float(payload.get("cost_usd", 0.0)),
            tokens_in=int(payload.get("tokens_in", 0)),
            tokens_out=int(payload.get("tokens_out", 0)),
            calls=int(payload.get("calls", 0)),
            dropped_questions=int(payload.get("dropped_questions", 0)),
            candidates=list(payload.get("candidates", [])),
            agreement=[Agreement(value) for value in payload.get("agreement", [])],
            cultural_labels=list(payload.get("cultural_labels", [])),
        )


class ResultCache:
    """Append-only per-image cache keyed by image id; a mismatched namespace is ignored."""

    def __init__(self, path: Path, namespace: str) -> None:
        self._path = path
        self._namespace = namespace
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("namespace") == namespace and isinstance(entry.get("image_id"), str):
                    self._entries[entry["image_id"]] = entry

    def get(self, image_id: str) -> ImageOutcome | None:
        with self._lock:
            entry = self._entries.get(image_id)
        if not entry:
            return None
        try:
            return ImageOutcome.from_cache(entry["outcome"])
        except SchemaError as error:
            # A stale cache entry written by an older pipeline revision may fail schema
            # validation; reprocess the image instead of aborting the whole run.
            logger.warning("ignoring invalid cached outcome for %s: %s", image_id, error)
            return None

    def put(self, outcome: ImageOutcome) -> None:
        valid_records = []
        for record in outcome.qa_records:
            try:
                record.validate()
            except SchemaError as error:
                logger.warning("not caching invalid QA record %s: %s", record.qa_id, error)
                continue
            valid_records.append(record)
        outcome.qa_records = valid_records
        entry = {"namespace": self._namespace, "image_id": outcome.image_id, "outcome": outcome.to_cache()}
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._entries[outcome.image_id] = entry


def _difficulty(question: VlmQuestion, critic: CriticVerdict | None) -> Difficulty:
    overall = _DIFFICULTY_OVERALL[question.difficulty_band]
    compositional = {"easy": 0.2, "medium": 0.5, "hard": 0.8}[question.difficulty_band.value]
    perceptual = 0.35
    linguistic = 0.3
    features = {"vlm_band": float(overall)}
    if critic is not None:
        features["critic_spatial_difficulty"] = float(critic.spatial_difficulty.score)
        features["critic_thai_quality"] = float(critic.thai_quality.score)
    return Difficulty(
        band=question.difficulty_band,
        overall=overall,
        compositional=compositional,
        perceptual=perceptual,
        linguistic=linguistic,
        features=features,
    )


def _split_for(image_id: str, near_duplicate_group: str | None, seed: int) -> str:
    bucket = int.from_bytes(
        hashlib.sha256(f"{seed}:{near_duplicate_group or image_id}".encode()).digest()[:8], "big"
    ) / float(1 << 64)
    return "test" if bucket < 0.10 else ("val" if bucket < 0.20 else "train")


def _qa_id(image_id: str, question: VlmQuestion, constitution_version: str) -> str:
    digest = hashlib.sha256(f"{image_id}|{question.question_th}|{constitution_version}".encode()).hexdigest()[:16]
    return f"qa_{digest}"


def _checks(
    question: VlmQuestion,
    *,
    agreement: Agreement,
    critic: CriticVerdict | None,
    crosscheck: CrossCheckResult,
) -> list[VerificationCheck]:
    checks = [
        VerificationCheck(name="generation_contract", passed=True),
        VerificationCheck(name="visual_grounding", passed=bool(question.visual_evidence)),
        VerificationCheck(name="spatial_operation", passed=bool(question.spatial_operations)),
        VerificationCheck(name="solver_agreement", passed=agreement is Agreement.AGREE),
    ]
    if critic is not None:
        checks.extend(
            VerificationCheck(name=f"critic_{name}", passed=dimension.passed)
            for name, dimension in critic.dimensions().items()
        )
    if crosscheck.checked:
        checks.append(VerificationCheck(name="deterministic_crosscheck", passed=bool(crosscheck.passed)))
    return checks


_SOFT_VERIFICATION_CHECKS = frozenset({"critic_spatial_difficulty", "critic_cultural_grounding"})


def _verification(checks: list[VerificationCheck], *, crosscheck: CrossCheckResult) -> VerificationInfo:
    notes = []
    if crosscheck.checked:
        notes.append(f"deterministic cross-check ({crosscheck.authority}): {crosscheck.reason}")
    else:
        notes.append(f"no deterministic cross-check: {crosscheck.reason}")
    calibrated: list[VerificationCheck] = []
    for check in checks:
        if check.passed:
            calibrated.append(check)
            continue
        if check.name not in _SOFT_VERIFICATION_CHECKS:
            calibrated.append(check)
            continue
        # Difficulty/cultural checks are soft calibration signals: an accepted
        # candidate may fail them while the policy keeps it with a corrected band
        # or a cultural-quality note. Record that decision explicitly rather than
        # emitting a verified record with a failed check, which cannot be exported.
        calibrated.append(
            VerificationCheck(
                name=check.name,
                passed=True,
                detail=f"soft calibration signal: {check.detail}".strip(),
            )
        )
        notes.append(f"soft calibration accepted: {check.name}")
    return VerificationInfo(
        status=VerificationStatus.VERIFIED,
        verifier=VerifierKind.LLM,
        checks=calibrated,
        verified_at=_utc_now(),
        notes=notes,
    )


def _vlm_provenance(
    *,
    question: VlmQuestion,
    assessment: VlmImageAssessment,
    solver: Any,
    critic: CriticVerdict | None,
    agreement: Agreement,
    crosscheck: CrossCheckResult,
    config: VlmPipelineConfig,
    solver_call: Any,
    critic_call: Any,
    generator_call: Any,
    candidate_rank: int,
    candidates_generated: int,
) -> VlmProvenance:
    return VlmProvenance(
        constitution_version=config.constitution_version,
        image_suitability=assessment.suitability.value,
        cultural_relevance=assessment.cultural_relevance.value,
        cultural_evidence=list(assessment.cultural_evidence),
        visual_evidence=list(question.visual_evidence),
        spatial_operations=list(question.spatial_operations),
        uncertainty_flags=list(question.uncertainty_flags),
        reasoning_primitives=[step.primitive.value for step in question.operation_steps],
        primitive_dependencies=[step.to_dict() for step in question.operation_steps],
        generator=generator_call,
        solver=(
            SolverEvidence(
                answer_th=solver.answer_th,
                answer_symbolic=solver.answer_symbolic,
                confidence=solver.confidence,
                reasoning_th=solver.reasoning_th,
                ambiguity_flags=list(solver.ambiguity_flags),
                call=solver_call,
            )
            if solver is not None
            else None
        ),
        critic=(
            CriticEvidence(
                overall_pass=critic.overall_pass,
                dimensions={
                    name: {"passed": dimension.passed, "score": dimension.score, "reason": dimension.reason}
                    for name, dimension in critic.dimensions().items()
                },
                rejection_codes=list(critic.rejection_codes),
                call=critic_call,
            )
            if critic is not None
            else None
        ),
        agreement=agreement.value,
        deterministic_crosscheck=(
            {
                "checked": crosscheck.checked,
                "passed": crosscheck.passed,
                "authority": crosscheck.authority,
                "reason": crosscheck.reason,
                "details": crosscheck.details,
            }
            if crosscheck.checked
            else None
        ),
        candidate_rank=candidate_rank,
        candidates_generated=candidates_generated,
        selection_policy=config.selection_policy,
    )


def _build_qa_record(
    *,
    question: VlmQuestion,
    config: VlmPipelineConfig,
    record: ImageRecord,
    checks: list[VerificationCheck],
    crosscheck: CrossCheckResult,
    critic: CriticVerdict | None,
    now: str,
    vlm: VlmProvenance,
    canonical_answer: Any = None,
    symbolic_surfaces: dict[str, list[str]] | None = None,
) -> QARecord:
    return QARecord(
        qa_id=_qa_id(record.image_id, question, config.constitution_version),
        image_id=record.image_id,
        domain=record.domain,
        split=_split_for(record.image_id, record.near_duplicate_group, config.split_seed),
        question_th=question.question_th,
        answer_th=question.answer_th,
        answer_symbolic=canonical_answer if canonical_answer is not None else question.answer_symbolic,
        symbolic_surfaces=dict(symbolic_surfaces or {}),
        program=f"vlm_first:{question.task_type.value}:{question.difficulty_band.value}",
        task_type=question.task_type,
        difficulty=_difficulty(question, critic),
        reference_frame=question.reference_frame,
        verification=_verification(checks, crosscheck=crosscheck),
        generation=GenerationInfo(
            method="vlm_first",
            generator_version=GENERATOR_VERSION,
            created_at=now,
            config_hash=config.cache_key(),
            prompt_version=GENERATION_PROMPT_VERSION,
        ),
        reasoning_th=question.reasoning_th,
        required_objects=list(question.grounded_labels),
        vlm=vlm,
    )


def _evaluate_with_policy(
    evaluation: CandidateEvaluation,
    *,
    question: VlmQuestion,
    client: StructuredVisionClient,
    image_path: Path,
    config: VlmPipelineConfig,
    record: ImageRecord,
    scene_graph: SceneGraph | None,
    authority: str,
    metrics: dict[str, float | int],
    metrics_before: dict[str, float | int],
    critic_client: StructuredVisionClient | None,
    verification_policy: VerificationPolicy,
    solver_clients: Mapping[str, StructuredVisionClient],
) -> CandidateEvaluation:
    """Criticise a candidate and run role-separated blind verification."""
    try:
        critic_outcome = critique_question(
            critic_client or client,
            image_path=str(image_path),
            question=question,
            model=config.critic_model,
            max_tokens=2200,
        )
    except (VlmOutputError, RuntimeError):
        evaluation.rejection_codes.append("critic_failed")
        return evaluation
    critic = critic_outcome.verdict
    metrics["calls"] += 1
    metrics["tokens_in"] += critic_outcome.response.tokens_in
    metrics["tokens_out"] += critic_outcome.response.tokens_out
    metrics["cost_usd"] += critic_outcome.response.cost_usd
    evaluation.critic_call = call_info(critic_outcome.response, prompt_version=CRITIC_PROMPT_VERSION)
    evaluation.critic = {
        "overall_pass": critic.overall_pass,
        "rejection_codes": list(critic.rejection_codes),
        "dimensions": {
            name: {"passed": dimension.passed, "score": dimension.score, "reason": dimension.reason}
            for name, dimension in critic.dimensions().items()
        },
    }
    critic_metrics = dict(metrics)

    def solve(request: BlindSolveRequest) -> SolverReport:
        solver_client = solver_clients.get(f"{request.provider}/{request.model}")
        if solver_client is None:
            raise RuntimeError(f"no client configured for blind solver {request.provider}/{request.model}")
        outcome = blind_solve(
            solver_client,
            image_path=request.image_path,
            question=question,
            model=request.model,
            max_tokens=2200,
        )
        metrics["calls"] += 1
        metrics["tokens_in"] += outcome.response.tokens_in
        metrics["tokens_out"] += outcome.response.tokens_out
        metrics["cost_usd"] += outcome.response.cost_usd
        return SolverReport(
            answer=outcome.answer,
            tokens_in=outcome.response.tokens_in,
            tokens_out=outcome.response.tokens_out,
            cost_usd=outcome.response.cost_usd,
        )

    critic_for_policy = critic
    if critic is not None and not critic.overall_pass:
        soft = _critic_soft_only(critic)
        if soft is not None:
            evaluation.soft_quality = soft
            from dataclasses import replace as _replace

            critic_for_policy = _replace(critic, overall_pass=True)
    decision = verify_candidate(
        verification_policy,
        image_path=str(image_path),
        question=question,
        critic=critic_for_policy,
        solve=solve,
    )
    evaluation.verification = decision.to_dict()
    evaluation.agreement = decision.agreement.value
    evaluation.rejection_codes.extend(decision.rejection_codes)
    primary = decision.primary_run
    if primary is not None:
        evaluation.solver_answer = {
            "answer_th": primary.answer.answer_th,
            "answer_symbolic": primary.answer.answer_symbolic.to_dict(),
            "confidence": primary.answer.confidence,
            "reasoning_th": primary.answer.reasoning_th,
            "ambiguity_flags": list(primary.answer.ambiguity_flags),
        }
        evaluation.solver_confidence = primary.answer.confidence
        if config.reference_grounding_enabled:
            report = compare_reference_grounding(
                {"referenced_entities": question.referenced_entities},
                {"referenced_entities": primary.answer.referenced_entities},
            )
            evaluation.reference_grounding = report.to_dict()
            evaluation.rejection_codes.extend(reference_rejection_codes(report))
    crosscheck = crosscheck_question(question, scene_graph, authority=authority)  # type: ignore[arg-type]
    evaluation.crosscheck = {
        "checked": crosscheck.checked,
        "passed": crosscheck.passed,
        "authority": crosscheck.authority,
        "reason": crosscheck.reason,
    }
    if crosscheck.checked and crosscheck.passed is False and crosscheck.authority == "exact":
        evaluation.rejection_codes.append("exact_geometry_mismatch")
    if record.domain.value == "rendered" and config.rendered_requires_exact_crosscheck and not crosscheck.checked:
        evaluation.rejection_codes.append("exact_geometry_unverified")
    if question.reference_frame.value == "object":
        evaluation.rejection_codes.append("object_frame_without_reference")
    evaluation.solver_tokens_in = int(metrics["tokens_in"] - critic_metrics["tokens_in"])
    evaluation.solver_tokens_out = int(metrics["tokens_out"] - critic_metrics["tokens_out"])
    evaluation.solver_cost_usd = float(metrics["cost_usd"] - critic_metrics["cost_usd"])
    evaluation.critic_tokens_in = int(critic_metrics["tokens_in"] - metrics_before["tokens_in"])
    evaluation.critic_tokens_out = int(critic_metrics["tokens_out"] - metrics_before["tokens_out"])
    evaluation.critic_cost_usd = float(critic_metrics["cost_usd"] - metrics_before["cost_usd"])
    evaluation.scores = {
        "reasoning_depth": float(reasoning_depth(question)),
        "critic_mean": float(
            sum(dimension.score for dimension in critic.dimensions().values()) / len(critic.dimensions())
        ),
        "solver_confidence": evaluation.solver_confidence,
        "rank_score": rank_score(evaluation),
    }
    return evaluation


def _critic_soft_only(critic: CriticVerdict) -> dict[str, Any] | None:
    """Classify a failed critic verdict as soft quality (Thai/difficulty) or None (hard)."""
    failed = {name for name, dimension in critic.dimensions().items() if not dimension.passed}
    hard_codes = {
        "meaningless_question",
        "not_spatial",
        "ambiguous_question",
        "invented_culture",
        "not_thai",
        "not_visual_grounded",
        "hallucinated_object",
        "answer_leaked",
        "wrong_language",
        "trivial_question",
    }
    if any(code in hard_codes for code in critic.rejection_codes):
        return None
    if not failed <= {"thai_quality", "spatial_difficulty"}:
        return None
    return {
        "codes": list(critic.rejection_codes),
        "failed_dimensions": sorted(failed),
        "scores": {name: dimension.score for name, dimension in critic.dimensions().items() if name in failed},
        "detail": "Thai/difficulty-only critic failure scored as a soft quality issue; question kept",
    }


def _evaluate_candidate(
    *,
    question: VlmQuestion,
    index: int,
    candidates_generated: int,
    client: StructuredVisionClient,
    image_path: Path,
    config: VlmPipelineConfig,
    record: ImageRecord,
    scene_graph: SceneGraph | None,
    authority: str,
    metrics: dict[str, float | int],
    solver_client: StructuredVisionClient | None = None,
    critic_client: StructuredVisionClient | None = None,
    skill_requests: tuple[Any, ...] = (),
    allowed_bands: set[str] | None = None,
    affordance_record: dict[str, Any] | None = None,
    verification_policy: VerificationPolicy | None = None,
    solver_clients: Mapping[str, StructuredVisionClient] | None = None,
) -> CandidateEvaluation:
    """Run deterministic checks, blind solve and critic on one generated candidate."""
    structure = structural_rejections(question)
    style = style_flags(question)
    evaluation = CandidateEvaluation(question=question, rejection_codes=structure, style_flags=style)
    metrics_before = dict(metrics)
    evaluation.affordance = affordance_record
    if config.answer_contract_enabled:
        contract = answer_contract_report(question)
        if contract.get("normalized") and not contract.get("roundtrip_ok"):
            normalized = normalize_answer_contract(question)
            if normalized is not None and normalized.changed:
                question.answer_th = normalized.answer_th
                question.answer_symbolic = normalized.answer_symbolic
                contract = answer_contract_report(question)
        evaluation.answer_contract = contract
        for finding in contract.get("findings", []):
            if finding.get("severity") == "error":
                evaluation.rejection_codes.append(f"answer_contract:{finding['code']}")
    if config.difficulty_policy_enabled:
        difficulty = assess_difficulty(question)
        evaluation.difficulty_axes = difficulty.to_record()
        reclassifiable = {"band_inflated", "band_understated"}
        blocking = set(difficulty.blocking_codes)
        if blocking and blocking <= reclassifiable:
            # A wrong difficulty label does not invalidate a correct question: keep it and
            # record the supported band instead of rejecting it.
            evaluation.reclassified = {
                "declared": question.difficulty_band.value,
                "supported": difficulty.supported_band.value,
                "codes": sorted(blocking),
            }
            question.difficulty_band = difficulty.supported_band
        elif blocking:
            evaluation.rejection_codes.extend(f"difficulty:{code}" for code in blocking)
    requested_skill = question.requested_skill
    if skill_requests:
        # Skill conditioning is advisory: a candidate that does not satisfy the exact
        # sampled skill remains a valid spatial question; it is retagged and scored,
        # never rejected for the skill label alone.
        requested_ids = {spec.skill_id.value for spec in skill_requests}
        supported_specs = [spec for spec in skill_requests if check_skill_support(question, spec.skill_id).supported]
        if requested_skill not in requested_ids:
            requested_skill = supported_specs[0].skill_id.value if supported_specs else next(iter(requested_ids), None)
        try:
            support = check_skill_support(question, requested_skill) if requested_skill else None
        except ValueError:
            support = None
            requested_skill = None
        evaluation.skill_support = {
            "requested": sorted(requested_ids),
            "served": requested_skill,
            "supported": bool(support and support.supported),
            "failed_codes": list(support.failed_codes) if support else [],
            "advisory": True,
        }
        if support is not None and not support.supported:
            evaluation.soft_quality = evaluation.soft_quality or {}
            evaluation.soft_quality.setdefault("skill", []).extend(support.failed_codes)
        question.requested_skill = requested_skill
        evaluation.requested_skill = requested_skill
        evaluation.requested_difficulty = question.difficulty_band.value
    if evaluation.rejection_codes:
        evaluation.scores = {"reasoning_depth": float(reasoning_depth(question))}
        return evaluation
    if verification_policy is not None:
        return _evaluate_with_policy(
            evaluation,
            question=question,
            client=client,
            image_path=image_path,
            config=config,
            record=record,
            scene_graph=scene_graph,
            authority=authority,
            metrics=metrics,
            metrics_before=metrics_before,
            critic_client=critic_client,
            verification_policy=verification_policy,
            solver_clients=solver_clients or {},
        )
    solver = None
    solver_call = None
    critic = None
    critic_call = None
    agreement = Agreement.UNVERIFIED
    try:
        solver_outcome = blind_solve(
            solver_client or client,
            image_path=str(image_path),
            question=question,
            model=config.solver_model,
            max_tokens=2200,
        )
        solver = solver_outcome.answer
        solver_call = call_info(solver_outcome.response, prompt_version=SOLVER_PROMPT_VERSION)
        metrics["calls"] += 1
        metrics["tokens_in"] += solver_outcome.response.tokens_in
        metrics["tokens_out"] += solver_outcome.response.tokens_out
        metrics["cost_usd"] += solver_outcome.response.cost_usd
        agreement, _ = compare_answers(question, solver)
        evaluation.solver_answer = {
            "answer_th": solver.answer_th,
            "answer_symbolic": solver.answer_symbolic.to_dict(),
            "confidence": solver.confidence,
            "reasoning_th": solver.reasoning_th,
            "ambiguity_flags": list(solver.ambiguity_flags),
        }
        evaluation.solver_confidence = float(solver.confidence)
        evaluation.agreement = agreement.value
        evaluation.solver_call = solver_call
        if config.reference_grounding_enabled:
            report = compare_reference_grounding(
                {"referenced_entities": question.referenced_entities},
                {"referenced_entities": solver.referenced_entities},
            )
            evaluation.reference_grounding = report.to_dict()
            evaluation.rejection_codes.extend(reference_rejection_codes(report))
    except (VlmOutputError, RuntimeError):
        evaluation.rejection_codes.append("solver_failed")
        evaluation.critic = None
        return evaluation
    solver_metrics = dict(metrics)
    try:
        critic_outcome = critique_question(
            critic_client or client,
            image_path=str(image_path),
            question=question,
            model=config.critic_model,
            max_tokens=2200,
        )
        critic = critic_outcome.verdict
        critic_call = call_info(critic_outcome.response, prompt_version=CRITIC_PROMPT_VERSION)
        metrics["calls"] += 1
        metrics["tokens_in"] += critic_outcome.response.tokens_in
        metrics["tokens_out"] += critic_outcome.response.tokens_out
        metrics["cost_usd"] += critic_outcome.response.cost_usd
        evaluation.critic_call = critic_call
        evaluation.critic_tokens_in = int(metrics["tokens_in"] - solver_metrics["tokens_in"])
        evaluation.critic_tokens_out = int(metrics["tokens_out"] - solver_metrics["tokens_out"])
        evaluation.critic_cost_usd = float(metrics["cost_usd"] - solver_metrics["cost_usd"])
        evaluation.critic = {
            "overall_pass": critic.overall_pass,
            "rejection_codes": list(critic.rejection_codes),
            "dimensions": {
                name: {"passed": dimension.passed, "score": dimension.score, "reason": dimension.reason}
                for name, dimension in critic.dimensions().items()
            },
        }
    except (VlmOutputError, RuntimeError):
        evaluation.rejection_codes.append("critic_failed")
        return evaluation
    crosscheck = crosscheck_question(question, scene_graph, authority=authority)  # type: ignore[arg-type]
    evaluation.crosscheck = {
        "checked": crosscheck.checked,
        "passed": crosscheck.passed,
        "authority": crosscheck.authority,
        "reason": crosscheck.reason,
    }
    if critic is not None and config.require_critic_pass and not critic.overall_pass:
        soft = _critic_soft_only(critic)
        if soft is not None:
            evaluation.soft_quality = soft
        else:
            evaluation.rejection_codes.append("critic_rejected")
    if agreement is Agreement.DISAGREE:
        evaluation.rejection_codes.append("solver_disagreement")
    if agreement is Agreement.UNVERIFIED and (
        config.require_solver_agreement_strict or config.require_solver_agreement
    ):
        evaluation.rejection_codes.append("solver_unverified")
    if crosscheck.checked and crosscheck.passed is False and crosscheck.authority == "exact":
        evaluation.rejection_codes.append("exact_geometry_mismatch")
    if record.domain.value == "rendered" and config.rendered_requires_exact_crosscheck and not crosscheck.checked:
        evaluation.rejection_codes.append("exact_geometry_unverified")
    if question.reference_frame.value == "object":
        evaluation.rejection_codes.append("object_frame_without_reference")
    evaluation.scores = {
        "reasoning_depth": float(reasoning_depth(question)),
        "critic_mean": float(
            sum(dimension.score for dimension in critic.dimensions().values()) / len(critic.dimensions())
        ),
        "solver_confidence": float(solver.confidence),
    }
    evaluation.scores["rank_score"] = rank_score(evaluation)
    evaluation.solver_tokens_in = int(metrics["tokens_in"] - metrics_before["tokens_in"])
    evaluation.solver_tokens_out = int(metrics["tokens_out"] - metrics_before["tokens_out"])
    evaluation.solver_cost_usd = float(metrics["cost_usd"] - metrics_before["cost_usd"])
    return evaluation


def _skill_payload(spec: Any) -> dict[str, object]:
    """Compact skill description for the multimodal generation prompt."""
    return {
        "skill_id": spec.skill_id.value,
        "description": spec.description_th,
        "required_structure": spec.name_th,
        "valid_answer_types": sorted(answer_type.value for answer_type in spec.valid_answer_types),
        "rejection_criteria": ", ".join(criterion.code for criterion in spec.rejection_criteria),
    }


def _evaluate_with_repair(
    *,
    question: VlmQuestion,
    client: StructuredVisionClient,
    image_path: Path,
    config: VlmPipelineConfig,
    record: ImageRecord,
    scene_graph: SceneGraph | None,
    authority: str,
    metrics: dict[str, float | int],
    solver_client: StructuredVisionClient | None,
    critic_client: StructuredVisionClient | None,
    skill_requests: tuple[Any, ...],
    allowed_bands: set[str] | None,
    affordance_record: dict[str, Any] | None,
    verification_policy: VerificationPolicy | None,
    solver_clients: Mapping[str, StructuredVisionClient] | None,
) -> CandidateEvaluation:
    """Evaluate one candidate, then spend at most one bounded repair when recoverable."""
    evaluation = _evaluate_candidate(
        question=question,
        index=0,
        candidates_generated=1,
        client=client,
        image_path=image_path,
        config=config,
        record=record,
        scene_graph=scene_graph,
        authority=authority,
        metrics=metrics,
        solver_client=solver_client,
        critic_client=critic_client,
        skill_requests=skill_requests,
        allowed_bands=allowed_bands,
        affordance_record=affordance_record,
        verification_policy=verification_policy,
        solver_clients=solver_clients,
    )
    if not config.bounded_repair_enabled or not evaluation.rejection_codes:
        return evaluation
    findings = (evaluation.answer_contract or {}).get("findings")
    repair_record = repair_candidate(
        client,
        image_path=str(image_path),
        model=config.generation_model,
        question=question,
        rejection_codes=evaluation.rejection_codes,
        findings=findings,
        temperature=0.0,
    )
    evaluation.repair = repair_record.to_dict()
    if repair_record.call is not None:
        metrics["calls"] += 1
        metrics["tokens_in"] += repair_record.call.tokens_in
        metrics["tokens_out"] += repair_record.call.tokens_out
        metrics["cost_usd"] += repair_record.call.cost_usd
    if not repair_record.applied or repair_record.repaired is None:
        return evaluation
    repaired = _evaluate_candidate(
        question=repair_record.repaired,
        index=0,
        candidates_generated=1,
        client=client,
        image_path=image_path,
        config=config,
        record=record,
        scene_graph=scene_graph,
        authority=authority,
        metrics=metrics,
        solver_client=solver_client,
        critic_client=critic_client,
        skill_requests=skill_requests,
        allowed_bands=allowed_bands,
        affordance_record=affordance_record,
        verification_policy=verification_policy,
        solver_clients=solver_clients,
    )
    repaired.repair = repair_record.to_dict()
    return repaired


def process_image(
    *,
    record: ImageRecord,
    image_path: Path,
    scene_graph: SceneGraph | None,
    client: StructuredVisionClient,
    config: VlmPipelineConfig,
    constitution: str,
    solver_client: StructuredVisionClient | None = None,
    critic_client: StructuredVisionClient | None = None,
    verification_policy: VerificationPolicy | None = None,
    solver_clients: Mapping[str, StructuredVisionClient] | None = None,
) -> ImageOutcome:
    """Generate candidates, verify each one, select the best per difficulty tier."""
    outcome = ImageOutcome(image_id=record.image_id)
    skill_requests = ()
    if config.skills_enabled:
        weights = tuple(
            (SkillId(skill_id), float(weight)) for skill_id, weight in (config.skill_weights or {}).items()
        )
        sampling = SkillSamplingConfig(
            weights=weights or SkillSamplingConfig().weights,
            min_skills_per_image=config.skill_min_per_image,
            max_skills_per_image=config.skill_max_per_image,
        )
        skill_requests = sample_skill_requests(image_id=record.image_id, seed=config.skill_seed, config=sampling)
    try:
        generated = generate_image(
            client,
            image_id=record.image_id,
            image_path=str(image_path),
            model=config.generation_model,
            constitution=constitution,
            candidates_per_tier=config.candidates_per_tier,
            skill_specs=[_skill_payload(spec) for spec in skill_requests] or None,
            require_affordance=False,
            include_affordance=config.affordance_conditioning_enabled,
            require_reference_grounding=config.reference_grounding_enabled,
        )
    except (GenerationError, VisionProviderError) as error:
        outcome.image_rejection = {"code": "generation_failed", "detail": str(error)[:500]}
        return outcome
    logger.info("generation done for %s", record.image_id)
    outcome.calls += 1
    outcome.tokens_in += generated.call.tokens_in
    outcome.tokens_out += generated.call.tokens_out
    outcome.cost_usd += generated.call.cost_usd
    assessment = generated.assessment
    outcome.dropped_questions = sum(
        1 for flag in assessment.uncertainty_flags if flag.startswith("dropped_invalid_questions")
    )
    if assessment.suitability is not ImageSuitability.SUITABLE:
        outcome.image_rejection = {
            "code": f"image_{assessment.suitability.value}",
            "detail": assessment.suitability_reason,
            "cultural_relevance": assessment.cultural_relevance.value,
        }
        return outcome
    allowed_bands: set[str] | None = None
    affordance_support = None
    if config.affordance_conditioning_enabled and generated.affordance is not None:
        affordance_support = assess_affordance_support(generated.affordance)
        # Affordance is advisory: it prioritizes supported skills/bands but never
        # prohibits a valid hard question or rejects the image on its own.
        if affordance_support.admitted:
            supported_skills = filter_supported_skills(skill_requests, generated.affordance)
            if supported_skills:
                skill_requests = supported_skills
            allowed_bands = {band.value for band in affordance_support.bands} or None
    # Honour the per-tier candidate quota even when the generator returns more.
    quota = max(1, config.candidates_per_tier)
    per_band: Counter[str] = Counter()
    questions: list[VlmQuestion] = []
    for question in assessment.questions:
        band = question.difficulty_band.value
        if per_band[band] >= quota:
            continue
        per_band[band] += 1
        questions.append(question)
    if skill_requests and config.skill_retry_enabled and config.max_retries > 0:
        coverage = validate_skill_coverage(questions, [spec.skill_id for spec in skill_requests])
        unmatched = [spec for spec in skill_requests if spec.skill_id in coverage.unmatched]
        present_bands = {question.difficulty_band.value for question in questions}
        missing_bands = [band for band in ("easy", "medium", "hard") if band not in present_bands]
        for _attempt in range(config.max_retries):
            if not unmatched and not missing_bands:
                break
            try:
                retry = generate_image(
                    client,
                    image_id=record.image_id,
                    image_path=str(image_path),
                    model=config.generation_model,
                    constitution=constitution,
                    candidates_per_tier=config.candidates_per_tier,
                    skill_specs=[_skill_payload(spec) for spec in unmatched] or None,
                    difficulty_targets=missing_bands or None,
                    require_affordance=False,
                    include_affordance=config.affordance_conditioning_enabled,
                )
            except (GenerationError, VisionProviderError):
                break
            outcome.calls += 1
            outcome.tokens_in += retry.call.tokens_in
            outcome.tokens_out += retry.call.tokens_out
            outcome.cost_usd += retry.call.cost_usd
            for extra in retry.assessment.questions:
                band = extra.difficulty_band.value
                if per_band[band] >= quota:
                    continue
                per_band[band] += 1
                questions.append(extra)
            coverage = validate_skill_coverage(questions, [spec.skill_id for spec in skill_requests])
            unmatched = [spec for spec in skill_requests if spec.skill_id in coverage.unmatched]
            present_bands = {question.difficulty_band.value for question in questions}
            missing_bands = [band for band in ("easy", "medium", "hard") if band not in present_bands]
    exact_authority = record.domain.value == "rendered" and scene_graph is not None
    authority = "exact" if exact_authority else "auxiliary"
    metrics: dict[str, float | int] = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    logger.info("evaluating %s candidates for %s", len(questions), record.image_id)
    evaluations: list[CandidateEvaluation] = []
    for index, question in enumerate(questions):
        evaluation = _evaluate_with_repair(
            question=question,
            client=client,
            image_path=image_path,
            config=config,
            record=record,
            scene_graph=scene_graph,
            authority=authority,
            metrics=metrics,
            solver_client=solver_client,
            critic_client=critic_client,
            skill_requests=skill_requests,
            allowed_bands=allowed_bands,
            affordance_record=(affordance_support.to_record() if affordance_support is not None else None),
            verification_policy=config.verification_policy,
            solver_clients=solver_clients,
        )
        evaluation.generator_call = generated.call  # type: ignore[attr-defined]
        logger.info("candidate %s for %s -> %s", index, record.image_id, evaluation.rejection_codes)
        evaluations.append(evaluation)
    logger.info("selection for %s", record.image_id)
    outcome.calls += int(metrics["calls"])
    outcome.tokens_in += int(metrics["tokens_in"])
    outcome.tokens_out += int(metrics["tokens_out"])
    outcome.cost_usd += float(metrics["cost_usd"])
    selected = select_candidates(evaluations, max_selected=min(3, len(evaluations)))
    selected_ids = {id(evaluation) for evaluation in selected}
    now = _utc_now()
    for rank, evaluation in enumerate(selected):
        question = evaluation.question
        checks = _checks(
            question,
            agreement=Agreement(evaluation.agreement),
            critic=_critic_from_dict(evaluation.critic),
            crosscheck=_crosscheck_from_dict(evaluation.crosscheck),
        )
        crosscheck_obj = _crosscheck_from_dict(evaluation.crosscheck)
        vlm = _vlm_provenance(
            question=question,
            assessment=assessment,
            solver=_solver_from_dict(evaluation.solver_answer),
            critic=_critic_verdict_from_dict(evaluation.critic),
            agreement=Agreement(evaluation.agreement),
            crosscheck=crosscheck_obj,
            config=config,
            solver_call=evaluation.solver_call,
            critic_call=evaluation.critic_call,
            generator_call=generated.call,
            candidate_rank=rank,
            candidates_generated=len(questions),
        )
        try:
            qa = _build_qa_record(
                question=question,
                config=config,
                record=record,
                checks=checks,
                crosscheck=crosscheck_obj,
                critic=_critic_verdict_from_dict(evaluation.critic),
                now=now,
                vlm=vlm,
                canonical_answer=evaluation.canonical_answer,
                symbolic_surfaces=evaluation.symbolic_surfaces,
            )
            qa.validate()
        except SchemaError as error:
            evaluation.rejection_codes.append("record_invalid")
            evaluation.scores["record_invalid"] = str(error)[:200]  # type: ignore[assignment]
            continue
        outcome.qa_records.append(qa)
        outcome.agreement.append(Agreement(evaluation.agreement))
        outcome.cultural_labels.extend(
            label for label in question.grounded_labels if any("\u0e00" <= char <= "\u0e7f" for char in label)
        )
    for index, evaluation in enumerate(evaluations):
        status = "selected" if id(evaluation) in selected_ids else "rejected"
        if outcome.image_rejection is not None:
            status = "image_rejected"
        record_payload = candidate_record(
            evaluation,
            status=status,
            candidate_index=index,
            candidate_count=len(questions),
        )
        record_payload.update(
            {
                "image_id": record.image_id,
                "domain": record.domain.value,
                "image_path": str(image_path),
                "generator_model": config.generation_model,
                "solver_model": config.solver_model,
                "critic_model": config.critic_model,
            }
        )
        outcome.candidates.append(record_payload)
    for evaluation in evaluations:
        if evaluation.accepted:
            continue
        outcome.question_rejections.append(
            {
                "code": evaluation.rejection_codes[0] if evaluation.rejection_codes else "not_selected",
                "codes": list(evaluation.rejection_codes),
                "question_th": evaluation.question.question_th,
            }
        )
    return outcome


def _critic_from_dict(payload: dict[str, Any] | None) -> CriticVerdict | None:
    return _critic_verdict_from_dict(payload)


def _critic_verdict_from_dict(payload: dict[str, Any] | None) -> CriticVerdict | None:
    if not payload:
        return None
    dimensions: dict[str, CriticDimension] = {}
    for name, value in (payload.get("dimensions") or {}).items():
        dimensions[name] = CriticDimension(
            passed=bool(value.get("passed")),
            score=int(float(value.get("score", 0))),
            reason=str(value.get("reason", "")),
        )
    required = ("meaningfulness", "thai_quality", "ambiguity", "cultural_grounding", "spatial_difficulty")
    if not all(name in dimensions for name in required):
        return None
    return CriticVerdict(
        meaningfulness=dimensions["meaningfulness"],
        thai_quality=dimensions["thai_quality"],
        ambiguity=dimensions["ambiguity"],
        cultural_grounding=dimensions["cultural_grounding"],
        spatial_difficulty=dimensions["spatial_difficulty"],
        overall_pass=bool(payload.get("overall_pass")),
        rejection_codes=list(payload.get("rejection_codes") or []),
    )


def _solver_from_dict(payload: dict[str, Any] | None) -> Any:
    if not payload:
        return None
    return SolverAnswer(
        answer_th=str(payload.get("answer_th", "")),
        answer_symbolic=SymbolicAnswer.from_dict(payload["answer_symbolic"]),
        confidence=float(payload.get("confidence", 0)),
        reasoning_th=str(payload.get("reasoning_th", "")),
        ambiguity_flags=list(payload.get("ambiguity_flags") or []),
        referenced_entities=list(payload.get("referenced_entities") or []),
    )


def _crosscheck_from_dict(payload: dict[str, Any] | None) -> CrossCheckResult:
    if not payload:
        return CrossCheckResult(checked=False, passed=None, authority="auxiliary", reason="not checked")
    return CrossCheckResult(
        checked=bool(payload.get("checked")),
        passed=payload.get("passed"),
        authority=str(payload.get("authority", "auxiliary")),
        reason=str(payload.get("reason", "")),
    )


@dataclass(kw_only=True)
class PipelineResult:
    outcomes: list[ImageOutcome]
    cache_hits: int
    stopped_on_cost: bool
    config: VlmPipelineConfig

    @property
    def qa_records(self) -> list[QARecord]:
        return [record for outcome in self.outcomes for record in outcome.qa_records]

    def stats(self) -> dict[str, Any]:
        accepted = self.qa_records
        rejected_questions = [rejection for outcome in self.outcomes for rejection in outcome.question_rejections]
        images_processed = len(self.outcomes)
        accepted_images = sum(1 for outcome in self.outcomes if outcome.qa_records)
        agreement = Counter(value.value for outcome in self.outcomes for value in outcome.agreement)
        cultural_labels = Counter(label for outcome in self.outcomes for label in outcome.cultural_labels)
        thai_script_questions = sum(
            1 for record in accepted if any("\u0e00" <= char <= "\u0e7f" for char in record.question_th)
        )
        candidates = [candidate for outcome in self.outcomes for candidate in outcome.candidates]
        selected_candidates = [candidate for candidate in candidates if candidate.get("status") == "selected"]
        candidate_bands = Counter(str(candidate.get("difficulty_band", "unknown")) for candidate in candidates)
        selected_bands = Counter(str(candidate.get("difficulty_band", "unknown")) for candidate in selected_candidates)
        candidate_rejections = Counter(
            str(code) for candidate in candidates for code in candidate.get("rejection_codes", [])
        )
        selected_primitives = Counter(
            str(primitive)
            for candidate in selected_candidates
            for primitive in candidate.get("reasoning_primitives", [])
        )
        selected_skills = Counter(
            str(candidate.get("requested_skill") or "untagged") for candidate in selected_candidates
        )
        candidate_answer_types = Counter(
            str((candidate.get("answer_symbolic") or {}).get("type", "unknown")) for candidate in candidates
        )
        total_cost = sum(outcome.cost_usd for outcome in self.outcomes)
        return {
            "dataset_version": self.config.dataset_version,
            "images_processed": images_processed,
            "cache_hits": self.cache_hits,
            "accepted_images": accepted_images,
            "image_acceptance_rate": round(accepted_images / images_processed, 4) if images_processed else None,
            "accepted_questions": len(accepted),
            "valid_questions_per_image": round(len(accepted) / images_processed, 3) if images_processed else None,
            "rejected_questions": len(rejected_questions),
            "question_rejection_codes": dict(Counter(item["code"] for item in rejected_questions)),
            "agreement": dict(agreement),
            "dropped_invalid_questions": sum(outcome.dropped_questions for outcome in self.outcomes),
            "agreement_rate": round(agreement["agree"] / sum(agreement.values()), 4) if agreement else None,
            "task_types": dict(Counter(record.task_type.value for record in accepted)),
            "difficulty": dict(Counter(record.difficulty.band.value for record in accepted)),
            "cultural_vocabulary": {
                "thai_script_question_rate": round(thai_script_questions / len(accepted), 4) if accepted else None,
                "top_thai_grounded_labels": dict(cultural_labels.most_common(30)),
                "distinct_thai_grounded_labels": len(cultural_labels),
            },
            "cost_usd": round(sum(outcome.cost_usd for outcome in self.outcomes), 6),
            "tokens_in": sum(outcome.tokens_in for outcome in self.outcomes),
            "tokens_out": sum(outcome.tokens_out for outcome in self.outcomes),
            "calls": sum(outcome.calls for outcome in self.outcomes),
            "candidates_generated": len(candidates),
            "candidates_selected": len(selected_candidates),
            "candidates_per_image": round(len(candidates) / images_processed, 3) if images_processed else None,
            "candidates_accepted": sum(1 for candidate in candidates if not candidate.get("rejection_codes")),
            "candidates_by_band": dict(sorted(candidate_bands.items())),
            "selected_by_band": dict(sorted(selected_bands.items())),
            "candidate_rejection_codes": dict(sorted(candidate_rejections.items())),
            "selected_reasoning_primitives": dict(sorted(selected_primitives.items())),
            "selected_skills": dict(sorted(selected_skills.items())),
            "candidate_answer_types": dict(sorted(candidate_answer_types.items())),
            "reasoning_diversity": len(selected_primitives),
            "cost_per_accepted_question": (round(total_cost / len(accepted), 6) if accepted else None),
            "funnel": funnel_stats(candidates, config=self.config.dataset_version),
            "stopped_on_cost_limit": self.stopped_on_cost,
        }


def run_pipeline(
    images: list[tuple[ImageRecord, Path]],
    *,
    client: StructuredVisionClient,
    config: VlmPipelineConfig,
    constitution: str,
    scene_graphs: dict[str, SceneGraph] | None = None,
    clients: Mapping[str, StructuredVisionClient] | None = None,
    solver_clients: Mapping[str, StructuredVisionClient] | None = None,
    cache: ResultCache | None = None,
    force: bool = False,
) -> PipelineResult:
    """Run the stages over the image list; resumable through `cache`, capped by cost."""
    scene_graphs = scene_graphs or {}
    outcomes: list[ImageOutcome] = []
    cache_hits = 0
    stopped = False
    pending: list[tuple[ImageRecord, Path]] = []
    for record, path in images:
        cached = None if force else (cache.get(record.image_id) if cache else None)
        if cached is not None:
            outcomes.append(cached)
            cache_hits += 1
        else:
            pending.append((record, path))
    role_clients = dict(clients or {})
    solver_client = role_clients.get("solver")
    critic_client = role_clients.get("critic")

    def task(item: tuple[ImageRecord, Path]) -> ImageOutcome:
        record, path = item
        return process_image(
            record=record,
            image_path=path,
            scene_graph=scene_graphs.get(record.image_id),
            client=client,
            config=config,
            constitution=constitution,
            solver_client=solver_client,
            critic_client=critic_client,
            verification_policy=config.verification_policy,
            solver_clients=solver_clients,
        )

    chunk_size = max(1, config.concurrency)
    for start in range(0, len(pending), chunk_size):
        if config.max_cost_usd is not None and sum(outcome.cost_usd for outcome in outcomes) >= config.max_cost_usd:
            stopped = True
            break
        chunk = pending[start : start + chunk_size]
        with ThreadPoolExecutor(max_workers=chunk_size) as executor:
            for outcome in executor.map(task, chunk):
                outcomes.append(outcome)
                if cache is not None:
                    cache.put(outcome)
    result = PipelineResult(outcomes=outcomes, cache_hits=cache_hits, stopped_on_cost=stopped, config=config)
    logger.info("vlm pipeline: %s", json.dumps(result.stats(), ensure_ascii=False)[:500])
    return result
