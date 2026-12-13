# Before / after the malformed-question correction

- example id: `ex03_malformed_question_correction`
- dataset row: `real:qa_01739ee622ab6794`
- image id: `real:img_a1fe5fc313360436`
- split: test; source: real; answer type: direction; structural difficulty: intermediate
- contract: stored output is from the legacy combined contract (v1.0.0 wording: literal yes/no question with a direction gold); the corrected v1.1.0 wording is shown as the repair, and repaired rows are excluded from the clean evaluation contract

**v1.0.0 wording the model was evaluated on (original).** แม่น้ำอยู่ทางด้านซ้ายของหมู่บ้านนี้หรือไม่?

*Gloss: Is the river on the left of this village? (a literal yes/no question)*

**v1.1.0 repaired wording.** เมื่อเทียบกับ หมู่บ้าน แล้ว แม่น้ำ อยู่ทางด้านซ้ายหรือทางขวา?

*Gloss: Compared with the village, is the river on the left or right?*

**Gold answer.** ด้านซ้าย (*left*)

**Stored checkpoint output on the legacy wording (from `examples.md`).**

```text
จากภาพที่เห็นมีแม่น้ำสายใหญ่ไหลผ่านกลางภาพ และหมู่บ้านหรือชุมชนตั้งอยู่ทั้งสองฝั่งของแม่น้ำ โดยฝั่งซ้ายของภาพมีบ้านเรือนและพื้นที่สีเขียวอยู่ติดกับแม่น้ำ ดังนั้นเมื่อพิจารณาจากมุมมองของภาพแล้ว หมู่บ้านจึงอยู่ทางซ้ายของแม่น้ำ ไม่ใช่แม่น้ำอยู่ทางซ้ายของหมู่บ้าน  สรุปคือ คำตอบคือ "ไม่ใช่" เพราะหมู่บ้านตั้งอยู่ทั้งสองฝั่งของแม่น้ำ และฝั่งซ้ายของภาพเป็นส่วนของหมู่บ้าน </think>  ไม่ใช่ เพราะจากภาพจะเห็นหมู่บ้านตั้งอยู่ทั้งสองฝั่งของแม่น้ำสายใหญ่ที่ไหลผ่านกลางภาพ  <answer>ไม่ใช่</answer>
```

Parsed answer: `ไม่ใช่` — strict-wrong under the direction gold (`left`), although the literal yes/no reading of the old question makes "no" defensible. This is exactly the defect: 17,239 real questions (13.2 %) were yes/no-phrased while their gold answer type was direction, label or ordered.

**After the correction.** The question now asks the direction directly. The row is excluded from the clean evaluation contract by construction (clean rows are only rows whose original phrasing already matched), so the repaired wording never flatters the headline number; the clean contract exists to measure the recipe without this defect. Evidence of the effect on the base model: clean validation strict 0.465 vs legacy 0.321 overall, and 0.571 vs 0.288 on real-photo rows (base, native evaluator, n=800 each; `COMBINED_UNIFIED_EXPERIMENTS.md` §4b/§4c).

**Base output on this row.** Not stored in this repository for this legacy-contract row; do not invent one. The row's own question/gold/image id are above if it needs to be regenerated.

**Provenance.** original and corrected question/gold/image id from SmartWhatt/thai-spatial-unified@6c696f3c qa/test parquet; stored legacy-format completion from competition/handoff/combined-corrected/examples.md (checkpoint output, greedy, legacy contract)

**Image attribution / licence.** Real photograph; per-row licence in the dataset images table.

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.
