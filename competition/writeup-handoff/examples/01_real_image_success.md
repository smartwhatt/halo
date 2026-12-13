# Real-image spatial question (checkpoint wins)

- example id: `ex01_real_image_success`
- dataset row: `real:qa_6c959975f6a70518`
- image id: `real:img_a34eb633adea468b`
- split: val; source: real; answer type: direction; structural difficulty: elementary
- contract: clean_combined_val, official 3-repeat run (repeat 0), native evaluator, greedy, prompt combined_system_th/2, max 1024 tokens
- base correct: **False**; checkpoint correct: **True**

**Question (Thai).** ไม้ดอกจันทน์นี้อยู่ทางด้านซ้ายหรือขวาของก้อนจันทน์หอม

*Gloss: Is this sandalwood stick to the left or right of the sandalwood lump?*

**Gold answer.** ด้านซ้าย (*left*)

**Base output (stored, greedy).**

```text
จากภาพที่เห็น วัตถุหลักๆ ที่เกี่ยวข้องคือ "ไม้ดอกจันทน์" (ซึ่งดูเหมือนจะเป็นก้อนไม้หรือรากจันทน์ที่วางอยู่ด้านบน) และ "ก้อนจันทน์หอม" (ซึ่งดูเหมือนจะเป็นก้อนไม้หรือรากจันทน์อีกก้อนหนึ่ง)

เมื่อสังเกตตำแหน่ง:
- ไม้ดอกจันทน์ (ก้อนไม้ด้านบน) อยู่ทางด้านขวาของภาพ
- ก้อนจันทน์หอม (ก้อนไม้ด้านล่าง) อยู่ทางด้านซ้ายของภาพ

ดังนั้น ไม้ดอกจันทน์นี้อยู่ทางด้านขวาของก้อนจันทน์หอม

คำตอบ: ทางขวา
</think>

ไม้ดอกจันทน์นี้อยู่ทางด้านขวาของก้อนจันทน์หอม

<answer>ทางขวา</answer>
```

Parsed answer: `ทางขวา` — strict-wrong (right instead of left).

**Checkpoint output (stored, greedy).**

```text
จากภาพที่เห็น ไม้ดอกจันทน์ (ซึ่งดูเหมือนจะเป็นก้อนไม้หรือรากจันทน์สีน้ำตาลเข้ม) อยู่ทางด้านซ้ายของก้อนจันทน์หอม (ซึ่งดูเหมือนจะเป็นก้อนไม้สีอ่อนกว่าหรืออาจเป็นไม้ชนิดอื่นวางอยู่ทางขวา)

ดังนั้น คำตอบคือ ทางซ้าย
</think>

ไม้ดอกจันทน์นี้อยู่ทางด้านซ้ายของก้อนจันทน์หอม

<answer>ทางซ้าย</answer>
```

Parsed answer: `ทางซ้าย` — strict-correct.

**Provenance.** base and checkpoint completions from SmartWhatt/thai-spatial-hfjobs/repro/repeat-eval-20261213T1014Z/{base,trained}-repeat0/predictions_combined.jsonl; per-row flags from .../evaluate/per_row.jsonl; question/gold/image id from SmartWhatt/thai-spatial-unified@6c696f3c qa/val parquet

**Image attribution / licence.** Real photograph. Per-row licence, attribution, author and source page are in the dataset images table for this image_id (columns license_id, license_name, license_url, attribution_text, author, source_page_url). Image bytes not embedded here; see fetch instruction in examples/README.md.

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.
