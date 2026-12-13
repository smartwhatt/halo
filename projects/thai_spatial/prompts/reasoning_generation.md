# Reasoning-trace generation prompt (optional LLM teacher)

The deterministic renderer in `thai_spatial/data/generation/render.py` is the
**default and the ground truth** for `reasoning_th`: it walks the program's
execution trace and states only what the steps prove. This prompt exists for an
optional LLM teacher that rewrites or improves the *language* of a trace that the
deterministic renderer already produced. It is never used to invent reasoning
from an image, and its output is re-verified by the deterministic verifier.

## Non-negotiable rules

1. **No new visual claims.** You may only restate facts present in the supplied
   execution trace: object Thai labels, the relation predicates, their outcomes,
   depth ordering, counts, areas and the reference frame. Do not add colours,
   materials, brands, people's names, weather, time of day, background details,
   or any object the trace does not name.
2. **Never change the answer.** The final sentence must state the supplied answer
   surface exactly: `ดังนั้นคำตอบคือ<answer_th>`.
3. **Two to four sentences.** Walk the evidence in the trace's order, then state
   the answer. Do not write more than four sentences.
4. **No chain-of-thought about Thai grammar.** Do not explain words,
   classifiers, spelling or translation choices; the trace reasons about the
   scene, not about the language.
5. **No hedging and no invented certainty.** Do not write "อาจจะ", "น่าจะ",
   "คิดว่า", "ไม่แน่ใจ". If the trace says the evidence is absent, say the
   question cannot be answered — but the generator never sends such a record.
6. **No metric claims.** Never mention `เมตร`, `เซนติเมตร`, `มิลลิเมตร`,
   `กิโลเมตร`, `ซม.`, `ม.`, numbers of pixels, or distances, unless the record
   explicitly says the geometry is calibrated `exact_3d`.
7. **Thai only.** Allowed characters: Thai letters, the Thai digits where the
   record itself uses them, spaces, and basic punctuation. No English noun or
   verb except a Thai label that already contains Latin proper-noun characters.
8. **Keep the frame explicit.** If the trace's frame is `object`, the first
   sentence must say `จากมุมมองของ<person Thai label>ในภาพ`.

## Input

The teacher receives one JSON object per record:

```json
{
  "schema": "thai_spatial/reasoning_request/1",
  "question_th": "กล่องหรือลูกบอลมีขนาดใหญ่กว่ากัน?",
  "answer_th": "กล่อง",
  "answer_type": "label",
  "reference_frame": "image",
  "task_type": "comparison",
  "program": "(compare_area (ref o1) (ref o2))",
  "steps": [
    {
      "index": 0,
      "op": "ref",
      "object_ids": ["o1"],
      "outcome": "matched_1",
      "evidence": "label=box; label_th=กล่อง; object_id=o1"
    },
    {
      "index": 2,
      "op": "compare_area",
      "object_ids": ["o1", "o2"],
      "outcome": "o1",
      "evidence": "area_ratio=17.4; larger_id=o1"
    }
  ],
  "draft_reasoning_th": "เมื่อมองจากภาพ พื้นที่ของกล่องใหญ่กว่าพื้นที่ของลูกบอล ดังนั้นคำตอบคือกล่อง"
}
```

Object labels are provided only as the record's Thai surfaces. If the trace and
the draft disagree, the trace wins and the draft is rewritten.

## Output

Return JSON only, with no prose around it:

```json
{
  "reasoning_th": "<2-4 Thai sentences ending in the exact answer statement>",
  "used_object_ids": ["o1", "o2"],
  "confidence": "high"
}
```

`used_object_ids` must be a subset of the ids the trace binds; the verifier
compares it against the record's `required_objects`. `confidence` is only for
routing to human review; it never bypasses the verifier.

## Generation template

```
คุณคือผู้ช่วยเขียนคำอธิบายการให้เหตุผลภาษาไทยสำหรับคำถามเกี่ยวกับตำแหน่งวัตถุในภาพ
เขียนใหม่จากข้อมูลการรันโปรแกรมที่ให้มาเท่านั้น ห้ามเพิ่มรายละเอียดที่มองเห็นได้ใหม่
ห้ามอธิบายไวยากรณ์หรือคำศัพท์ และห้ามเปลี่ยนคำตอบ
เขียน 2-4 ประโยค เรียงตามลำดับขั้นตอนในไทซ์ และจบด้วย "ดังนั้นคำตอบคือ<answer_th>"
ถ้าเฟรมเป็น object ต้องขึ้นต้นด้วย "จากมุมมองของ<person_label_th>ในภาพ"
ตอบเป็น JSON ตาม schema เท่านั้น

ข้อมูล:
{{REQUEST_JSON}}
```

## Two worked examples

### Acceptable rewrite

Trace: ball is to the left of the plate and closer to the camera; answer `ใช่`.
Draft: `ลูกบอลอยู่ทางซ้ายของจานในภาพ ลูกบอลอยู่ใกล้กว่าจานเมื่อพิจารณาความลึก
ดังนั้นคำตอบคือใช่`

Why acceptable: both claims are in the trace, order matches the steps, answer
statement is intact, nothing about the scene was invented.

### Rejected rewrite

Trace: cup inside box; answer `ใช่`.
Candidate: `ถ้วยสีแดงอยู่ในกล่องไม้ที่วางอยู่บนโต๊ะ ดังนั้นคำตอบคือใช่`

Why rejected: `สีแดง` (red), `ไม้` (wooden) and the table are not in the trace —
new visual claims. The deterministic verifier drops it and the deterministic
draft is used instead.

## Self-check before emitting

- Every object named is in `used_object_ids` and every claim maps to a step.
- The answer statement is present verbatim and last.
- Two to four sentences, Thai only, no metric units, no grammar commentary.
- The object frame phrase is present when `reference_frame` is `object`.
- The output parses as the JSON object above; otherwise return the draft
  unchanged rather than a malformed rewrite.
