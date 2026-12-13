# Supplementary: stored base/adapter outputs on a repaired row (legacy prompt)

- example id: `ex03b_malformed_question_repaired_row_outputs`
- dataset row: `real:qa_1c3005242012307e`
- image id: `real:img_1639842dff074fbb`
- split: val; source: real; answer type: direction; structural difficulty: intermediate
- contract: Mistral fixed 200-row legacy contract (prompt uses the original v1.0.0 wording, so the model is asked a literal yes/no question while gold is a direction); greedy, seed 0

**Original (v1.0.0) wording.** เก้าอี้ตัวนี้อยู่ทางด้านซ้ายของโต๊ะใบนี้หรือไม่?

*Gloss: Is this chair to the left of this table?*

**Repaired (v1.1.0) wording.** เมื่อเทียบกับ โต๊ะ แล้ว เก้าอี้ อยู่ทางด้านซ้ายหรือทางขวา?

*Gloss: Compared with the table, is the chair on the left or right?*

**Gold answer.** ด้านซ้าย (*left*)

**Base output (stored, greedy, legacy prompt).**

```text
เก้าอี้อยู่ทางด้านซ้ายของโต๊ะเมื่อมองจากมุมมุมมองของภาพ เนื่องจากส่วนใหญ่ของเก้าอี้ปรากฏอยู่ทางซ้ายของโต๊ะที่คนนั่งอยู่

<answer>ทางซ้าย</answer>
```

Parsed answer: `ทางซ้าย` — the literal answer is the direction word the gold also wants; the strict legacy comparator happens to accept it here.

**Ministral round-1 adapter output (stored, greedy, legacy prompt).**

```text
ในภาพนี้ โต๊ะตั้งอยู่ตรงกลางและมีคนนั่งอยู่บนเก้าอี้ด้านหน้า
เก้าอี้ที่คนนั่งนั้นอยู่ด้านหน้าของโต๊ะ แต่ถ้าพูดถึงเก้าอี้ทั้งหมดที่อยู่รอบโต๊ะแล้ว เก้าอี้ทั้งสองข้างของโต๊ะจะอยู่ทางด้านซ้ายและขวา
ถ้าพูดเฉพาะเก้าอี้ที่คนนั่งอยู่นั้น ก็อยู่ทางด้านหน้าโต๊ะมากกว่า

<answer>เก้าอี้ที่คนนั่งอยู่อยู่ทางด้านหน้าโต๊ะ (ไม่ใช่ทางซ้ายหรือขวาโดยตรง)</answer>
```

Parsed answer: `เก้าอี้ที่คนนั่งอยู่อยู่ทางด้านหน้าโต๊ะ (ไม่ใช่ทางซ้ายหรือขวาโดยตรง)` — the adapter hedges and refuses the direction; strict-wrong. This row is a format/instruction-drift symptom, not evidence of lost spatial ability (see `05_mistral_output_drift.md`).

**Provenance.** Ministral diagnostic artifacts: SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-diagnose-bbd60530/outcome/{base,trained}_predictions.jsonl; question/gold from the unified qa/val parquet

**Image attribution / licence.** Real photograph; per-row licence in the dataset images table.

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.
