"""Curation tests: answer extraction, every rejection filter, dedup, trace budget, and an end-to-end run.

The synthetic source trees under a temporary root carry a handful of rows that each
break exactly one rule, so a broken filter, dedup key, budget trim or licence verdict
changes a counted rejection or an output row and fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.curate_thai_reasoning import build_config, build_parser, main
from thai_spatial.config import ConfigError
from thai_spatial.data.curation.answers import (
    clean_answer,
    find_delimiter_issue,
    find_final_answer,
    find_format_issue,
    is_final_answer,
    render_assistant_content,
    split_final_line,
)
from thai_spatial.data.curation.dedup import (
    BenchmarkMatcher,
    NearDuplicateIndex,
    QuestionDedup,
    find_provenance_match,
    question_keys,
)
from thai_spatial.data.curation.filters import (
    FilterConfig,
    Rejection,
    find_answer_rejection,
    find_consistency_rejection,
    find_grounded_answer_rejection,
    find_instruction_question_rejection,
    find_question_rejection,
    find_reasoning_rejection,
    find_replay_rejection,
    find_trace_rejection,
    is_repetitive,
    is_truncated_draft,
)
from thai_spatial.data.curation.pipeline import (
    MANIFEST_FILE,
    REASONING_FILE,
    REPLAY_FILE,
    CurationConfig,
    CurationError,
    run_curation,
    sha256_file,
    validate_sft_row,
    write_curation,
)
from thai_spatial.data.curation.sources import (
    ROLE_REASONING,
    SOURCES,
    SourceReadError,
    build_source_record,
    is_upstream_allowed,
    license_verdict,
    resolve_source_files,
)
from thai_spatial.data.curation.trace_budget import (
    TraceBudget,
    estimate_tokens,
    resolve_budgeted_trace,
)
from thai_spatial.rewards.extraction import ExtractionConfig

EXTRACTION = ExtractionConfig()

THIRAPUT_REVISION = SOURCES["thiraput"].revision
TYPHOON_REVISION = SOURCES["typhoon_s"].revision


def _question(number: int) -> str:
    return f"จอห์นมีส้ม {number} ผล และซื้อเพิ่มอีก 2 ผล เขามีส้มทั้งหมดกี่ผล"


def _trace(number: int) -> str:
    return (
        f"เริ่มจากจำนวนส้มเดิม {number} ผล\n"
        "จากนั้นนำจำนวนที่ซื้อเพิ่มอีก 2 ผลมารวมกัน\n"
        f"{number} + 2 = {number + 2} ผล\n"
        f"ดังนั้นคำตอบคือ {number + 2} ผล หลังจากการรวมจำนวนทั้งสองส่วนเข้าด้วยกันแล้ว"
    )


def _solution(number: int) -> str:
    return f"ขั้นตอนการคำนวณ\n\n## คำตอบสุดท้าย\n**{number + 2} ผล**"


def _thiraput_row(number: int, *, row_id: str | None = None) -> dict:
    return {
        "id": row_id or f"orca_{number}",
        "thai_problem": _question(number),
        "thai_thinking": _trace(number),
        "thai_solution": _solution(number),
    }


def _typhoon_reasoning_answer(final_line: str) -> str:
    return (
        "เริ่มต้นจากการอ่านโจทย์ให้เข้าใจอย่างถี่ถ้วนก่อน\n"
        "จากนั้นนำเวลาที่ใช้ในแต่ละช่วงกิจกรรมมารวมเข้าด้วยกันทีละส่วน\n"
        "6 + 12 = 18 วินาที\n"
        f"ผลลัพธ์ที่ได้จึงเป็นข้อสรุปสุดท้ายของโจทย์ข้อนี้\n{final_line}"
    )


def _chat_row(question: str, assistant: str, *, source: str = "autoif", row_id: str = "x") -> dict:
    return {
        "messages": json.dumps(
            [{"role": "user", "content": question}, {"role": "assistant", "content": assistant}],
            ensure_ascii=False,
        ),
        "id": row_id,
        "source": source,
        "tools": None,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _source_root(tmp_path: Path, thiraput_rows: list[dict], typhoon_rows: list[dict]) -> Path:
    root = tmp_path / "sources"
    _write_jsonl(root / "thiraput" / "data" / "train.jsonl", thiraput_rows)
    _write_jsonl(root / "typhoon_s" / "data" / "sft.jsonl", typhoon_rows)
    return root


def _config(root: Path, out_dir: Path, *, max_reasoning: int = 100, max_replay: int = 100) -> CurationConfig:
    return CurationConfig(
        source_root=root,
        output_dir=out_dir,
        reasoning_sources=("thiraput", "typhoon_s"),
        replay_sources=("typhoon_s",),
        revisions={"thiraput": THIRAPUT_REVISION, "typhoon_s": TYPHOON_REVISION},
        max_reasoning_rows=max_reasoning,
        max_replay_rows=max_replay,
        seed=7,
        extraction=EXTRACTION,
        source_files={"thiraput": ("data/train.jsonl",), "typhoon_s": ("data/sft.jsonl",)},
    )


def _manifest_source(manifest: dict, source_id: str) -> dict:
    return next(source for source in manifest["sources"] if source["source_id"] == source_id)


# --- answer extraction -------------------------------------------------------------------


def test_find_final_answer_uses_boxed_before_sections() -> None:
    solution = "การคำนวณ\n\n## คำตอบสุดท้าย\n**62**\n\nตรวจสอบ: \\boxed{62}"
    answer = find_final_answer(solution, 120)
    assert answer is not None
    assert answer.text == "62"
    assert answer.method == "boxed"


def test_find_final_answer_reads_a_section_and_rejects_explanations() -> None:
    answer = find_final_answer("การคำนวณยืดยาว\n\n## คำตอบสุดท้าย\n**15 ปี**\n\nอธิบายเพิ่มเติม", 120)
    assert answer is not None
    assert answer.text == "15 ปี"
    assert find_final_answer("This explanation never states an answer", 120) is None


def test_clean_answer_keeps_balanced_brackets_and_strips_decoration() -> None:
    assert clean_answer("**คำตอบ: (i) ไม่ใช่**") == "(i) ไม่ใช่"
    assert clean_answer("C (ขัดแย้ง)") == "C (ขัดแย้ง)"
    assert clean_answer("d) ตัวเลือกนี้") == "ตัวเลือกนี้"


def test_is_final_answer_rejects_fragments_and_truncation() -> None:
    assert is_final_answer("18 วินาที", 120)
    assert is_final_answer("ใช่", 120)
    assert not is_final_answer("เพิ่มเตาเผา →", 120)
    assert not is_final_answer("learning", 120)
    assert not is_final_answer("คำถามนี้คืออะไร?", 120)
    assert not is_final_answer("x" * 121, 120)
    assert not is_final_answer("(ไม่ปิดวงเล็บ", 120)


def test_split_final_line_keeps_its_trace_and_rejects_question_lines() -> None:
    split = split_final_line("ขั้นแรกคำนวณ\n18 วินาที", 120)
    assert split is not None
    assert split[0] == "ขั้นแรกคำนวณ"
    assert split[1].text == "18 วินาที"
    assert split_final_line("ขั้นแรกคำนวณ\nเป็นอย่างไร?", 120) is None
    assert split_final_line("บรรทัดเดียว", 120) is None


def test_render_content_passes_the_reward_parser_and_checks_its_contract() -> None:
    content = render_assistant_content(_trace(3), "5 ผล", EXTRACTION)
    assert find_format_issue(content, EXTRACTION) is None
    doubled = f"{content}\n<answer>5 ผล</answer>"
    assert find_format_issue(doubled, EXTRACTION) == "multiple_answer_blocks"
    assert find_delimiter_issue("คำตอบคือ <answer>", "5", EXTRACTION) == "delimiter_in_source"


# --- filters -----------------------------------------------------------------------------


def test_question_filter_rejects_short_english_and_instruction_prompts() -> None:
    config = FilterConfig()
    assert find_question_rejection("สั้น", config) == Rejection.QUESTION_TOO_SHORT
    assert find_question_rejection("What is the answer to this question?", config) == Rejection.QUESTION_NOT_THAI
    statement = "เด็กที่เหนื่อยกำลังนอนพักอยู่ในรถเข็น ร้านค้าอยู่ไกลจากที่นั่น"
    assert find_question_rejection(statement, config) == Rejection.QUESTION_NOT_A_QUESTION
    assert find_instruction_question_rejection("1. Question: หา x 2. Requirement: Ensure your response") == (
        Rejection.QUESTION_HAS_INSTRUCTIONS
    )
    assert find_question_rejection(_question(1), config) is None


def test_trace_filter_rejects_short_english_truncated_and_repetitive_traces() -> None:
    config = FilterConfig(min_trace_chars=40)
    assert find_trace_rejection("สั้น", config) == Rejection.TRACE_TOO_SHORT
    english = "The reasoning is written only in English and never in Thai at all, so it is refused."
    assert find_trace_rejection(english, config) == Rejection.TRACE_NOT_THAI
    assert find_trace_rejection(_trace(1) + ":", config) == Rejection.TRACE_TRUNCATED
    repeated = "การคำนวณนี้ต้องระวังเป็นพิเศษและตรวจทานซ้ำอีกครั้ง" * 6
    assert is_repetitive(repeated + repeated, config)
    assert is_truncated_draft("ขั้นแรกเราต้องบวก และ")
    assert not is_truncated_draft(_trace(2))


def test_answer_filter_rejects_missing_malformed_and_restating_answers() -> None:
    config = FilterConfig()
    assert find_answer_rejection(_question(1), None, config, EXTRACTION) == Rejection.NO_FINAL_ANSWER
    assert find_answer_rejection(_question(1), "unknown", config, EXTRACTION) == Rejection.ANSWER_NOT_FINAL
    assert find_answer_rejection(_question(1), _question(1), config, EXTRACTION) == (
        Rejection.ANSWER_RESTATES_QUESTION
    )
    assert find_answer_rejection(_question(1), "5 ผล", config, EXTRACTION) is None


def test_consistency_filter_checks_derivation_rounding_and_contradiction() -> None:
    trace = "คำนวณได้ 12.5 ชิ้น และตรวจทานอีกครั้ง"
    assert find_consistency_rejection(trace, "13 ชิ้น") is None
    assert find_consistency_rejection(trace, "99 ชิ้น") == Rejection.ANSWER_NOT_IN_TRACE
    contradiction = f"{_trace(5)}\nคำตอบสุดท้าย: 5 ผล"
    assert find_consistency_rejection(contradiction, "7 ผล") == Rejection.ANSWER_CONTRADICTS_TRACE


def test_reasoning_composition_reports_one_reason_in_fixed_order() -> None:
    config = FilterConfig()
    assert find_reasoning_rejection("สั้น", _trace(1), "7 ผล", config, EXTRACTION) == Rejection.QUESTION_TOO_SHORT
    assert find_reasoning_rejection(_question(1), None, "7 ผล", config, EXTRACTION) == Rejection.TRACE_TOO_SHORT
    assert find_reasoning_rejection(_question(1), _trace(1), None, config, EXTRACTION) == Rejection.NO_FINAL_ANSWER
    restated = f"โจทย์คือ {_question(1)}\nโปรดตอบคำถามต่อไปนี้ให้ถูกต้อง\n{_question(1)}"
    assert find_reasoning_rejection(_question(1), restated, "1 ผล", config, EXTRACTION) == Rejection.QUESTION_RESTATED
    assert find_reasoning_rejection(_question(1), _trace(1), "3 ผล", config, EXTRACTION) is None


def test_grounded_answer_rule_applies_only_to_final_line_sources() -> None:
    config = FilterConfig()
    assert find_grounded_answer_rejection("เซนติเมตร") == Rejection.ANSWER_NOT_GROUNDED
    assert find_grounded_answer_rejection("18 วินาที") is None
    assert find_grounded_answer_rejection("ไม่ใช่") is None
    plain_chat = (
        "ฉันชอบสีฟ้ามากเพราะมันดูสงบและสบายตาอย่างที่ใครหลายคนก็ชอบเช่นกัน "
        "บางวันฉันก็นั่งมองท้องฟ้าแล้วรู้สึกผ่อนคลายเป็นพิเศษ "
        "สีฟ้ายังทำให้ฉันนึกถึงทะเลและวันหยุดพักผ่อนที่ได้ใช้เวลาอยู่กับครอบครัว"
    )
    assert find_reasoning_rejection(
        _question(1), plain_chat, "ใช่", config, EXTRACTION, grounded_answer=True
    ) == Rejection.TRACE_NOT_REASONING


def test_replay_filter_rejects_role_leak_refusal_and_english_answers() -> None:
    config = FilterConfig()
    question = "จงอธิบายว่าทำไมท้องฟ้าถึงเป็นสีฟ้า"
    assert find_replay_rejection(question, "ผู้ใช้: สวัสดี\nผู้ช่วย: สวัสดี", config, EXTRACTION) == (
        Rejection.SOURCE_MALFORMED
    )
    assert find_replay_rejection(question, "ขออภัย ฉันไม่สามารถตอบคำถามนี้ได้เลยเพราะไม่มีข้อมูล", config, EXTRACTION) == (
        Rejection.REFUSAL
    )
    english = "The sky is blue because of Rayleigh scattering in air."
    assert find_replay_rejection(question, english, config, EXTRACTION) == Rejection.ANSWER_NOT_THAI
    natural = "ท้องฟ้าเป็นสีฟ้าเพราะโมเลกุลในอากาศกระเจิงแสงสีฟ้าได้มากกว่าแสงสีอื่น"
    assert find_replay_rejection(question, natural, config, EXTRACTION) is None


# --- duplicate and benchmark identity ----------------------------------------------------


def test_question_keys_collapse_case_numbering_and_punctuation() -> None:
    first = question_keys("1. จอห์นมีส้ม 5 ผล!")
    second = question_keys("จอห์นมีส้ม 5 ผล")
    assert first.normalized == second.normalized
    assert question_keys("จอห์นมีส้ม 6 ผล").normalized != first.normalized


def test_question_dedup_reports_exact_normalized_and_near_duplicates() -> None:
    dedup = QuestionDedup()
    question = _question(1)
    dedup.add(question)
    assert dedup.find_duplicate(question) == Rejection.DUPLICATE_EXACT
    assert dedup.find_duplicate(f"  {question} ") == Rejection.DUPLICATE_EXACT
    assert dedup.find_duplicate(f"1. {question}") == Rejection.DUPLICATE_NORMALIZED
    long_question = (
        _question(1)
        + " และเขายังต้องการทราบว่าผลรวมนี้มากกว่าจำนวนเดิมเท่าใดด้วย โปรดอธิบายวิธีคิดอย่างละเอียดเป็นภาษาไทย"
    )
    dedup.add(long_question)
    altered = long_question.replace("เท่าใดด้วย", "เท่าไรด้วย")
    assert dedup.find_duplicate(altered) == Rejection.DUPLICATE_NEAR
    assert dedup.find_duplicate("คำถามอื่นโดยสิ้นเชิงที่ไม่มีส่วนใดซ้ำกับคำถามเดิมเลย") is None


def test_near_duplicate_index_threshold() -> None:
    index = NearDuplicateIndex(0.85)
    text = "การทดสอบความใกล้เคียงของคำถามภาษาไทยที่มีความยาวพอสมควรเพื่อให้ค่าแฮชมีเสถียรภาพ"
    index.add("first", text)
    assert index.find(text) is not None
    assert index.find("ข้อความอื่นที่ไม่เกี่ยวข้องกันเลยและสั้นมาก") is None


def test_benchmark_matcher_reports_exact_normalized_and_near() -> None:
    question = (
        _question(5)
        + " และเขายังต้องการทราบว่าผลรวมนี้มากกว่าจำนวนเดิมเท่าใดด้วย โปรดอธิบายวิธีคิดอย่างละเอียดเป็นภาษาไทย"
    )
    matcher = BenchmarkMatcher({"gsm8k": [question, "โจทย์อื่นที่แตกต่างกันอย่างสิ้นเชิง"]})
    assert matcher.match(question).kind == "exact"
    assert matcher.match(f"{question}!").kind == "normalized"
    altered = question.replace("เท่าใดด้วย", "เท่าไรด้วย")
    assert matcher.match(altered).kind == "near"
    assert matcher.match("คำถามที่ไม่มีอยู่ในชุดอ้างอิงเลยแม้แต่ข้อเดียว") is None


def test_provenance_match_names_a_benchmark_corpus() -> None:
    patterns = ("gsm8k", "gsm_", "metamath")
    assert find_provenance_match("gsm8k_12", None, patterns) == "gsm8k"
    assert find_provenance_match("metamath_3", None, patterns) == "metamath"
    assert find_provenance_match("orca_12", "tulu", patterns) is None


# --- trace budget ------------------------------------------------------------------------


def test_estimate_tokens_counts_character_classes() -> None:
    assert estimate_tokens("") == 2
    assert estimate_tokens("ก" * 100) == 28
    assert estimate_tokens("ก" * 100) < estimate_tokens("ก" * 200)
    assert estimate_tokens("1234567890") > estimate_tokens("aaaaaaaaaa")


def test_resolve_budgeted_trace_keeps_short_trims_long_and_drops_huge() -> None:
    budget = TraceBudget(max_tokens=120, hard_max_tokens=1000, min_kept_tokens=30)
    short = _trace(1)
    assert estimate_tokens(short) <= 120
    assert resolve_budgeted_trace(short, budget).text == short
    long_trace = "\n".join(f"ขั้นตอนที่ {index}: คำนวณค่า {index} แล้วบันทึกผลลัพธ์" for index in range(40))
    trimmed = resolve_budgeted_trace(long_trace, budget)
    assert trimmed.trimmed
    assert trimmed.text is not None
    assert estimate_tokens(trimmed.text) <= 120
    assert trimmed.text.endswith("บันทึกผลลัพธ์")
    huge = long_trace * 10
    assert resolve_budgeted_trace(huge, budget).text is None


def test_trace_budget_validates_its_order() -> None:
    with pytest.raises(ValueError):
        TraceBudget(max_tokens=100, hard_max_tokens=50, min_kept_tokens=10)
    with pytest.raises(ValueError):
        TraceBudget(max_tokens=100, hard_max_tokens=300, min_kept_tokens=200)


# --- sources and licence verdicts --------------------------------------------------------


def test_source_registry_pins_a_sha_and_records_the_assessed_licence() -> None:
    assert len(SOURCES) == 4
    for spec in SOURCES.values():
        assert len(spec.revision) == 40 and all(character in "0123456789abcdef" for character in spec.revision)
        assert spec.license
        assert spec.license_evidence
    assert license_verdict(SOURCES["thiraput"]).compatible
    assert license_verdict(SOURCES["typhoon_s"]).compatible
    iapp = license_verdict(SOURCES["iapp"])
    assert not iapp.compatible and "no license declared" in iapp.reasons[0]
    scifm = license_verdict(SOURCES["scifm"])
    assert not scifm.compatible
    assert any("cc-by-nc-4.0" in reason for reason in scifm.reasons)
    assert any("gated" in reason for reason in scifm.reasons)


def test_resolve_source_files_names_missing_patterns(tmp_path: Path) -> None:
    root = tmp_path / "sources"
    (root / "thiraput").mkdir(parents=True)
    with pytest.raises(ConfigError):
        resolve_source_files(SOURCES["thiraput"], root)
    _write_jsonl(root / "thiraput" / "data" / "train.jsonl", [_thiraput_row(1)])
    files = resolve_source_files(SOURCES["thiraput"], root, ("data/train.jsonl",))
    assert [record.relative for record in files] == ["data/train.jsonl"]


def test_build_source_record_for_thiraput_and_chat(tmp_path: Path) -> None:
    thiraput = build_source_record(SOURCES["thiraput"], _thiraput_row(2), 3)
    assert thiraput.row_id == "thiraput:3"
    assert thiraput.question == _question(2)
    assert thiraput.trace == _trace(2)
    assert thiraput.solution == _solution(2)
    chat = build_source_record(
        SOURCES["typhoon_s"],
        _chat_row("จงอธิบายเรื่องหนึ่ง", "คำตอบภาษาไทยที่ยาวพอสมควรและเป็นธรรมชาติ", source="autoif"),
        0,
    )
    assert chat.upstream_source == "autoif"
    assert chat.assistant == "คำตอบภาษาไทยที่ยาวพอสมควรและเป็นธรรมชาติ"
    assert is_upstream_allowed(SOURCES["typhoon_s"], chat)
    foreign = build_source_record(SOURCES["typhoon_s"], _chat_row("จงอธิบาย", "คำตอบ", source="tulu"), 0)
    assert not is_upstream_allowed(SOURCES["typhoon_s"], foreign)
    with pytest.raises(SourceReadError):
        build_source_record(SOURCES["typhoon_s"], {"messages": "not json"}, 0)


# --- end-to-end run ----------------------------------------------------------------------


def _end_to_end_rows() -> tuple[list[dict], list[dict]]:
    thiraput = [
        _thiraput_row(number) for number in range(1, 8)
    ]
    thiraput.append(_thiraput_row(9, row_id="gsm8k_9"))
    thiraput.append(
        {
            "id": "orca_10",
            "thai_problem": "What is the total count of oranges in the basket right now?",
            "thai_thinking": _trace(10),
            "thai_solution": _solution(10),
        }
    )
    export = "เป็นคำตอบปกติที่ไม่ได้อยู่ในเครื่องหมายคำตอบสุดท้าย"
    typhoon = [
        _chat_row(_question(20), _typhoon_reasoning_answer("18 วินาที"), row_id="autoif_20"),
        _chat_row(_question(25), _typhoon_reasoning_answer("เซนติเมตร"), row_id="autoif_25"),
        _chat_row(
            "จงอธิบายสั้น ๆ ว่าทำไมท้องฟ้าเป็นสีฟ้า",
            "ท้องฟ้าเป็นสีฟ้าเพราะโมเลกุลในอากาศกระเจิงแสงสีฟ้าได้มากกว่าแสงสีอื่น ๆ",
            row_id="autoif_21",
        ),
        _chat_row(
            "จงอธิบายเรื่องสั้นเกี่ยวกับท้องฟ้าและทะเลให้ฟังหน่อย",
            "ขออภัย ฉันไม่สามารถตอบคำถามนี้ได้เพราะไม่มีข้อมูลเพียงพอสำหรับการวิเคราะห์",
            row_id="autoif_22",
        ),
        _chat_row(
            "จงอธิบายเรื่องสั้นเกี่ยวกับท้องฟ้าและทะเลให้ฟังหน่อย",
            "ผู้ใช้: สวัสดี ขอให้วันนี้เป็นวันที่ดีและมีความสุขมาก ๆ นะ\nผู้ช่วย: สวัสดีเช่นกัน",
            row_id="autoif_23",
        ),
        _chat_row("จงอธิบายเรื่องสั้น", export, source="tulu", row_id="tulu_24"),
        {"messages": json.dumps([{"role": "user", "content": export}], ensure_ascii=False), "source": "autoif"},
    ]
    return thiraput, typhoon


def test_run_curation_filters_counts_and_writes_valid_rows(tmp_path: Path) -> None:
    thiraput_rows, typhoon_rows = _end_to_end_rows()
    root = _source_root(tmp_path, thiraput_rows, typhoon_rows)
    config = _config(root, tmp_path / "out")
    curation = run_curation(config)
    manifest = write_curation(curation, tmp_path / "out")

    assert len(curation.reasoning_rows) == len(curation.reasoning_row_ids)
    assert curation.reasoning_row_ids[0].startswith("thiraput:")
    assert all(
        row_id.startswith(("thiraput:", "typhoon_s:")) for row_id in curation.reasoning_row_ids
    )
    for row, row_id in zip(curation.reasoning_rows, curation.reasoning_row_ids, strict=True):
        validate_sft_row(row)
        content = row["messages"][1]["content"]
        parser_result = EXTRACTION
        from thai_spatial.rewards.extraction import extract_final_answer

        result = extract_final_answer(content, parser_result)
        assert result.compliant, row_id
        assert content.count(EXTRACTION.delimiters[0]) == 1
    # The replay rows keep the source's natural answer, not a wrapped final answer.
    for row in curation.replay_rows:
        validate_sft_row(row)
        assert EXTRACTION.delimiters[0] not in row["messages"][1]["content"]
    assert any("ท้องฟ้า" in row["messages"][1]["content"] for row in curation.replay_rows)

    sources = {source["source_id"]: source for source in manifest["sources"]}
    assert set(sources) == set(SOURCES)
    thiraput = sources["thiraput"]
    thiraput_rejections = thiraput["role_accounting"][ROLE_REASONING]["rejections"]
    assert thiraput_rejections["question_not_thai"] == 1
    assert thiraput_rejections["benchmark_provenance"] == 1
    assert thiraput_rejections.get("benchmark_exact", 0) == 0
    typhoon = sources["typhoon_s"]
    assert typhoon["role_accounting"][ROLE_REASONING]["rejections"]["answer_not_grounded"] >= 1
    assert typhoon["role_accounting"][ROLE_REASONING]["rejections"]["source_malformed"] >= 1
    assert typhoon["role_accounting"][ROLE_REASONING]["rejections"]["upstream_not_allowed"] >= 1
    assert typhoon["role_accounting"]["replay"]["rejections"]["refusal"] == 1
    assert manifest["outputs"][ROLE_REASONING]["rows"] == len(curation.reasoning_rows)
    assert manifest["outputs"]["replay"]["rows"] == len(curation.replay_rows)
    assert len(manifest["outputs"][ROLE_REASONING]["row_ids"]) == len(curation.reasoning_rows)
    assert manifest["outputs"][ROLE_REASONING]["sha256"] == sha256_file(tmp_path / "out" / REASONING_FILE)
    assert manifest["trace_length"]["before_trimming"]["count"] >= manifest["trace_length"]["after_trimming"]["count"]
    assert manifest["seed"] == config.seed
    assert manifest["budget"]["max_tokens"] == config.budget.max_tokens
    assert manifest["answer_format"]["delimiters"] == list(EXTRACTION.delimiters)
    assert (tmp_path / "out" / MANIFEST_FILE).is_file()


def test_run_curation_is_deterministic_and_honours_the_budget(tmp_path: Path) -> None:
    thiraput_rows, typhoon_rows = _end_to_end_rows()
    root = _source_root(tmp_path, thiraput_rows, typhoon_rows)
    config = _config(root, tmp_path / "out")
    write_curation(run_curation(config), tmp_path / "first")
    write_curation(run_curation(config), tmp_path / "second")
    assert (tmp_path / "first" / REASONING_FILE).read_bytes() == (tmp_path / "second" / REASONING_FILE).read_bytes()
    assert (tmp_path / "first" / REPLAY_FILE).read_bytes() == (tmp_path / "second" / REPLAY_FILE).read_bytes()
    assert (tmp_path / "first" / MANIFEST_FILE).read_bytes() == (tmp_path / "second" / MANIFEST_FILE).read_bytes()


def test_run_curation_trims_and_drops_over_budget_traces(tmp_path: Path) -> None:
    long_trace = "\n".join(f"ขั้นตอนที่ {index}: คำนวณค่า {index} แล้วบันทึกผลลัพธ์" for index in range(40))
    rows = [
        {
            "id": f"orca_{index}",
            "thai_problem": _question(index),
            "thai_thinking": long_trace,
            "thai_solution": _solution(index),
        }
        for index in range(3)
    ]
    root = _source_root(tmp_path, rows, [])
    config = CurationConfig(
        source_root=root,
        output_dir=tmp_path / "out",
        reasoning_sources=("thiraput",),
        replay_sources=(),
        revisions={"thiraput": THIRAPUT_REVISION},
        max_reasoning_rows=10,
        max_replay_rows=0,
        seed=1,
        extraction=EXTRACTION,
        budget=TraceBudget(max_tokens=400, hard_max_tokens=2000, min_kept_tokens=100),
        source_files={"thiraput": ("data/train.jsonl",)},
    )
    curation = run_curation(config)
    manifest = write_curation(curation, tmp_path / "out")
    accounting = _manifest_source(manifest, "thiraput")["role_accounting"][ROLE_REASONING]
    assert accounting["trimmed"] == len(curation.reasoning_rows)
    assert manifest["trace_length"]["before_trimming"]["max"] > manifest["trace_length"]["after_trimming"]["max"]
    assert all(row["messages"][1]["content"].endswith("</answer>") for row in curation.reasoning_rows)

    huge_trace = "\n".join(f"ขั้นตอนที่ {index}: คำนวณค่า {index} แล้วบันทึกผลลัพธ์" for index in range(400))
    huge_rows = [dict(row, thai_thinking=huge_trace) for row in rows]
    huge_root = _source_root(tmp_path / "huge", huge_rows, [])
    huge_config = CurationConfig(
        source_root=huge_root,
        output_dir=tmp_path / "huge-out",
        reasoning_sources=("thiraput",),
        replay_sources=(),
        revisions={"thiraput": THIRAPUT_REVISION},
        max_reasoning_rows=10,
        max_replay_rows=0,
        seed=1,
        extraction=EXTRACTION,
        budget=TraceBudget(max_tokens=400, hard_max_tokens=2000, min_kept_tokens=100),
        source_files={"thiraput": ("data/train.jsonl",)},
    )
    huge_manifest = write_curation(run_curation(huge_config), tmp_path / "huge-out")
    assert huge_manifest["outputs"][ROLE_REASONING]["rows"] == 0
    assert _manifest_source(huge_manifest, "thiraput")["role_accounting"][ROLE_REASONING]["rejections"][
        "trace_over_budget"
    ] == 3


def test_run_curation_refuses_an_excluded_source_unless_allowed(tmp_path: Path) -> None:
    thiraput_rows, typhoon_rows = _end_to_end_rows()
    root = _source_root(tmp_path, thiraput_rows, typhoon_rows)
    _write_jsonl(
        root / "iapp" / "train.jsonl",
        [{"id": "id_1", "problem": _question(30), "solution": _solution(30), "reannotated_assistant_content": (
            f"<think>{_trace(30)}</think>\n\n## คำตอบสุดท้าย\n**32 ผล**"
        )}],
    )
    config = CurationConfig(
        source_root=root,
        output_dir=tmp_path / "out",
        reasoning_sources=("thiraput", "iapp"),
        replay_sources=(),
        revisions={"thiraput": THIRAPUT_REVISION, "iapp": SOURCES["iapp"].revision},
        max_reasoning_rows=100,
        max_replay_rows=0,
        seed=3,
        extraction=EXTRACTION,
        source_files={"thiraput": ("data/train.jsonl",), "iapp": ("train.jsonl",)},
    )
    manifest = write_curation(run_curation(config), tmp_path / "out")
    iapp = _manifest_source(manifest, "iapp")
    assert not iapp["included"]
    assert iapp["scanned_rows"] == 0
    assert "no license declared" in iapp["exclusion_reasons"][0]
    assert all(not row_id.startswith("iapp:") for row_id in manifest["outputs"][ROLE_REASONING]["row_ids"])

    allowed = CurationConfig(
        source_root=root,
        output_dir=tmp_path / "allowed",
        reasoning_sources=("iapp",),
        replay_sources=(),
        revisions={"iapp": SOURCES["iapp"].revision},
        max_reasoning_rows=100,
        max_replay_rows=0,
        seed=3,
        extraction=EXTRACTION,
        source_files={"iapp": ("train.jsonl",)},
        allowed_sources=frozenset({"iapp"}),
    )
    allowed_manifest = write_curation(run_curation(allowed), tmp_path / "allowed")
    iapp_allowed = _manifest_source(allowed_manifest, "iapp")
    assert iapp_allowed["included"] and iapp_allowed["license_override"]
    assert allowed_manifest["outputs"][ROLE_REASONING]["rows"] == 1
    assert allowed_manifest["outputs"][ROLE_REASONING]["row_ids"] == ["iapp:0"]


def test_curation_config_refuses_unpinned_or_unknown_sources(tmp_path: Path) -> None:
    root = _source_root(tmp_path, [], [])
    with pytest.raises(CurationError):
        CurationConfig(
            source_root=root,
            output_dir=tmp_path / "out",
            reasoning_sources=("unknown",),
            replay_sources=(),
            revisions={"unknown": "0" * 40},
            max_reasoning_rows=1,
            max_replay_rows=0,
            seed=1,
            extraction=EXTRACTION,
        )
    with pytest.raises(CurationError):
        CurationConfig(
            source_root=root,
            output_dir=tmp_path / "out",
            reasoning_sources=("thiraput",),
            replay_sources=(),
            revisions={"thiraput": "0" * 40},
            max_reasoning_rows=1,
            max_replay_rows=0,
            seed=1,
            extraction=EXTRACTION,
        )
    with pytest.raises(CurationError):
        CurationConfig(
            source_root=root,
            output_dir=tmp_path / "out",
            reasoning_sources=("thiraput",),
            replay_sources=(),
            revisions={},
            max_reasoning_rows=1,
            max_replay_rows=0,
            seed=1,
            extraction=EXTRACTION,
        )


def test_validate_sft_row_refuses_a_wrong_shape() -> None:
    good = {"messages": [{"role": "user", "content": "คำถาม"}, {"role": "assistant", "content": "คำตอบ"}]}
    validate_sft_row(good)
    for bad in (
        {},
        {"messages": good["messages"], "images": []},
        {"messages": [{"role": "user", "content": "คำถาม"}]},
        {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "คำตอบ"}]},
        {"messages": [{"role": "user", "content": "คำถาม"}, {"role": "user", "content": "คำตอบ"}]},
    ):
        with pytest.raises(CurationError):
            validate_sft_row(bad)


# --- CLI ---------------------------------------------------------------------------------


def test_cli_build_config_requires_matching_revisions(tmp_path: Path) -> None:
    parser = build_parser()
    base = [
        "--source-root",
        str(tmp_path),
        "--out-dir",
        str(tmp_path / "out"),
        "--reasoning-source",
        "thiraput",
        "--max-reasoning-rows",
        "5",
        "--max-replay-rows",
        "0",
        "--seed",
        "1",
    ]
    with pytest.raises(CurationError):
        build_config(parser.parse_args(base))
    with pytest.raises(CurationError):
        build_config(parser.parse_args([*base, "--revision", f"thiraput={'0' * 40}"]))
    config = build_config(parser.parse_args([*base, "--revision", f"thiraput={THIRAPUT_REVISION}"]))
    assert config.extraction.delimiters == EXTRACTION.delimiters
    assert config.answer_format_sha256 is not None


def test_cli_main_writes_manifest_and_rows(tmp_path: Path) -> None:
    thiraput_rows, typhoon_rows = _end_to_end_rows()
    root = _source_root(tmp_path, thiraput_rows, typhoon_rows)
    out = tmp_path / "cli-out"
    exit_code = main(
        [
            "--source-root",
            str(root),
            "--out-dir",
            str(out),
            "--reasoning-source",
            "thiraput",
            "--reasoning-source",
            "typhoon_s",
            "--replay-source",
            "typhoon_s",
            "--revision",
            f"thiraput={THIRAPUT_REVISION}",
            "--revision",
            f"typhoon_s={TYPHOON_REVISION}",
            "--max-reasoning-rows",
            "100",
            "--max-replay-rows",
            "100",
            "--seed",
            "11",
            "--source-files",
            "thiraput=data/train.jsonl",
            "--source-files",
            "typhoon_s=data/sft.jsonl",
        ]
    )
    assert exit_code == 0
    assert (out / REASONING_FILE).is_file()
    assert (out / REPLAY_FILE).is_file()
    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["outputs"][ROLE_REASONING]["rows"] > 0
    assert manifest["row_id_scheme"].startswith("<source-id>:")
