"""Offline scoring: join a predictions JSONL to the eval QA JSONL and score it deterministically.

The offline path needs no server and no GPU: it reads one completion per question,
extracts the delimited final answer, normalizes it through
`thai_spatial.rewards.normalization`, compares it with the symbolic gold, and grades
the Thai reasoning language. The same `CompletionScorer` is handed to the live runner,
so an offline predictions file and a server run are scored by exactly one code path.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.evaluation.config import EvalConfig
from thai_spatial.evaluation.leniency import recover_lenient_answer
from thai_spatial.evaluation.metrics import classify_language
from thai_spatial.rewards.answer_matching import match_answer
from thai_spatial.rewards.components import RewardConfig, score_reasoning_language
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.language import LanguageConfig
from thai_spatial.rewards.normalization import answers_equal
from thai_spatial.schemas import AnswerType, ImageRecord, QARecord, SymbolicAnswer, read_jsonl

#: A scored-row producer: `(qa_record, completion) -> evaluation row`.
Scorer = Callable[[QARecord, str], dict[str, Any]]

#: A completion counts as Thai-consistent when the rewards' language score over its
#: answer-free reasoning reaches this cut. The threshold is the rewards' own minimum
#: Thai share, and `min_chars=0` keeps a short but fully Thai trace from scoring zero.
THAI_CONSISTENCY_MIN_SCORE = 0.6


@dataclass(frozen=True)
class Prediction:
    """One model completion for one question; `sample_index` distinguishes repeated samples."""

    qa_id: str
    completion: str
    sample_index: int = 0


def load_qa_records(path: str | Path) -> dict[str, QARecord]:
    """Load a QA JSONL as `qa_id` to record; a duplicate or unknown-schema record raises."""
    records: dict[str, QARecord] = {}
    for record in read_jsonl(path, QARecord):
        if record.qa_id in records:
            raise ValueError(f"{path} repeats qa_id {record.qa_id}")
        records[record.qa_id] = record
    if not records:
        raise ValueError(f"{path} holds no QA records")
    return records


def load_images(path: str | Path) -> dict[str, ImageRecord]:
    """Load an image-record JSONL as `image_id` to record; a duplicate id raises."""
    records: dict[str, ImageRecord] = {}
    for record in read_jsonl(path, ImageRecord):
        if record.image_id in records:
            raise ValueError(f"{path} repeats image_id {record.image_id}")
        records[record.image_id] = record
    return records


def read_predictions(path: str | Path) -> list[Prediction]:
    """Read a predictions JSONL; `{qa_id, completion, sample_index?}` is the required shape."""
    predictions: list[Prediction] = []
    seen: set[tuple[str, int]] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            qa_id = row.get("qa_id")
            completion = row.get("completion")
            sample_index = row.get("sample_index", 0)
            if not isinstance(qa_id, str) or not qa_id:
                raise ValueError(f"{path}:{line_number} has no string qa_id")
            if not isinstance(completion, str):
                raise ValueError(f"{path}:{line_number} has no string completion")
            if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
                raise ValueError(f"{path}:{line_number} has a non-negative-integer sample_index")
            key = (qa_id, sample_index)
            if key in seen:
                raise ValueError(f"{path}:{line_number} repeats (qa_id, sample_index) {key}")
            seen.add(key)
            predictions.append(Prediction(qa_id=qa_id, completion=completion, sample_index=sample_index))
    if not predictions:
        raise ValueError(f"{path} holds no predictions")
    return predictions


def load_completions(path: str | Path, *, sample_index: int = 0) -> dict[str, str]:
    """Return the requested sample's completion per `qa_id`; a question missing that sample raises."""
    predictions = read_predictions(path)
    selected = [prediction for prediction in predictions if prediction.sample_index == sample_index]
    missing = sorted({prediction.qa_id for prediction in predictions} - {prediction.qa_id for prediction in selected})
    if missing:
        raise ValueError(f"{path} has no sample_index {sample_index} for {len(missing)} qa_id(s): {missing[:5]}")
    return {prediction.qa_id: prediction.completion for prediction in selected}


def check_images(qa_by_id: Mapping[str, QARecord], images: Mapping[str, ImageRecord], split: str) -> None:
    """Raise when an evaluated question names an image the image file does not hold."""
    missing = sorted(
        {record.image_id for record in qa_by_id.values() if record.split == split and record.image_id not in images}
    )
    if missing:
        raise ValueError(
            f"the image file is missing {len(missing)} image_id(s) used by split {split!r}: {missing[:5]}"
        )


def train_gold_rows(qa_by_id: Mapping[str, QARecord]) -> list[dict[str, Any]]:
    """Return the minimal gold rows the answer-prior baseline needs from the train split."""
    return [
        {
            "qa_id": record.qa_id,
            "gold_symbolic": record.answer_symbolic.to_dict(),
            "gold_answer_text": record.answer_th,
        }
        for record in qa_by_id.values()
        if record.split == "train"
    ]


def canonical_gold(qa: QARecord) -> SymbolicAnswer:
    """Return the gold answer with its type as the `AnswerType` enum.

    Records decoded from JSONL already carry the enum; a directly constructed record
    may carry the raw string, and normalization only accepts the enum.
    """
    gold = qa.answer_symbolic
    if isinstance(gold.type, AnswerType):
        return gold
    return SymbolicAnswer(type=AnswerType(gold.type), value=gold.value, label_th=gold.label_th)


def _label_aliases(qa: QARecord) -> list[str] | None:
    gold = canonical_gold(qa)
    if gold.type is not AnswerType.LABEL:
        return None
    candidates = [gold.label_th, *qa.answer_aliases_th, gold.value, qa.answer_th]
    aliases = [candidate for candidate in candidates if isinstance(candidate, str) and candidate.strip()]
    return aliases or None


@dataclass(frozen=True)
class CompletionScorer:
    """Score one completion under the strict policy and, optionally, the lenient one.

    The strict policy's `compliant`/`correct`/`parseable` fields are always
    produced: `compliant` is the formatting metric and `correct` is
    `accuracy_strict`. When lenient scoring is on, `correct_lenient` and
    `parseable_lenient` add credit for a natural Thai answer recovered by
    `recover_lenient_answer`. `correct` deliberately ignores compliance (an answer
    found by a strict-policy fallback still counts as correct) so accuracy and
    compliance stay separable and their joint rate is not just the product.
    """

    strict_extraction: ExtractionConfig
    lenient_extraction: ExtractionConfig
    language: LanguageConfig
    reward: RewardConfig
    score_lenient: bool
    #: "strict" keeps the legacy canonical-surface correctness; "semantic" adds the question-aware
    #: policy and additionally records `correct_strict` and `matching_basis` on every row.
    answer_matching: str = "strict"

    @classmethod
    def from_config(cls, config: EvalConfig) -> CompletionScorer:
        """Build the strict policy and the configured lenient policy from an eval config."""
        strict_extraction = ExtractionConfig()
        lenient_extraction = ExtractionConfig.from_mapping(config.extraction_lenient)
        language = LanguageConfig(min_chars=0)
        return cls(
            strict_extraction=strict_extraction,
            lenient_extraction=lenient_extraction,
            language=language,
            reward=RewardConfig(extraction=strict_extraction, language=language),
            score_lenient=config.extraction_mode != "strict",
        )

    def __call__(self, qa: QARecord, completion: str) -> dict[str, Any]:
        gold = canonical_gold(qa)
        aliases = _label_aliases(qa)
        result = extract_final_answer(completion, self.strict_extraction)
        predicted_text = result.text or ""
        strict_match = match_answer(
            predicted_text,
            qa,
            alias_lookup=aliases,
            symbolic_surfaces=qa.symbolic_surfaces,
            matching="strict",
        )
        match = (
            match_answer(
                predicted_text,
                qa,
                alias_lookup=aliases,
                symbolic_surfaces=qa.symbolic_surfaces,
                matching="semantic",
            )
            if self.answer_matching == "semantic"
            else strict_match
        )
        language_score = score_reasoning_language(qa, completion, result, self.reward)
        row: dict[str, Any] = {
            "qa_id": qa.qa_id,
            "image_id": qa.image_id,
            "domain": qa.domain.value,
            "difficulty": qa.difficulty.band.value,
            "task_type": qa.task_type.value,
            "program": qa.program,
            "answer_type": gold.type.value,
            "gold_symbolic": gold.to_dict(),
            "gold_answer_text": qa.answer_th,
            "predicted_text": predicted_text,
            "normalized_prediction": None if match.answer is None else match.answer.to_dict(),
            "compliant": result.compliant,
            "parseable": match.answer is not None,
            "correct": match.correct,
            "thai_language_score": language_score,
            "thai_consistent": language_score >= THAI_CONSISTENCY_MIN_SCORE,
            "language": classify_language(predicted_text),
        }
        if self.answer_matching == "semantic":
            row["correct_strict"] = strict_match.correct
            row["matching_basis"] = match.basis
        if self.score_lenient:
            lenient_result = extract_final_answer(completion, self.lenient_extraction)
            recovered = recover_lenient_answer(
                completion,
                lenient_result,
                gold=gold,
                aliases=aliases,
                symbolic_surfaces=qa.symbolic_surfaces,
            )
            lenient_text = "" if recovered is None else recovered.text
            row["predicted_text_lenient"] = lenient_text
            row["normalized_prediction_lenient"] = None if recovered is None else recovered.answer.to_dict()
            row["compliant_lenient"] = lenient_result.compliant
            row["parseable_lenient"] = recovered is not None
            row["correct_lenient"] = recovered is not None and answers_equal(
                recovered.answer, gold, symbolic_surfaces=qa.symbolic_surfaces
            )
            row["language"] = classify_language(predicted_text or lenient_text)
        return row


def score_predictions(
    *,
    qa_by_id: Mapping[str, QARecord],
    completions: Mapping[str, str],
    split: str,
    scorer: Scorer,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Score one completion per question of `split`; missing, extra or cross-split ids raise."""
    selected = sorted(
        (record for record in qa_by_id.values() if record.split == split), key=lambda record: record.qa_id
    )
    if not selected:
        raise ValueError(f"no QA records for split {split!r} in the QA file")
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit}")
        selected = selected[:limit]
    unknown = sorted(set(completions) - set(qa_by_id))
    if unknown:
        raise ValueError(f"predictions name {len(unknown)} qa_id(s) absent from the QA file: {unknown[:5]}")
    outside = sorted(qa_id for qa_id in completions if qa_by_id[qa_id].split != split)
    if outside:
        raise ValueError(f"predictions name {len(outside)} qa_id(s) outside split {split!r}: {outside[:5]}")
    missing = sorted(record.qa_id for record in selected if record.qa_id not in completions)
    if missing:
        raise ValueError(f"predictions are missing {len(missing)} qa_id(s) of split {split!r}: {missing[:5]}")
    return [{**scorer(record, completions[record.qa_id]), "split": split} for record in selected]
