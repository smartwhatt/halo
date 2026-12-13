# Representative failure (checkpoint flips a correct answer)

- example id: `ex06_representative_failure`
- dataset row: `real:qa_6eaa72e474f0e86a`
- image id: `real:img_d569e243372fc63a`
- split: val; source: real; answer type: direction; structural difficulty: intermediate
- contract: clean_combined_val, official 3-repeat run (repeat 0), native evaluator, greedy
- base correct: **True**; checkpoint correct: **False**

**Question (Thai).** ดอกกุหลาบดวงนี้อยู่ทางด้านซ้ายหรือขวาของริบบิ้น?

*Gloss: Is this rose to the left or right of the ribbon?*

**Gold answer.** ด้านซ้าย (*left*)

**Base output (stored, greedy).**

```text
จากภาพที่เห็น มีริบบิ้นสีแดงขนาดใหญ่อยู่ด้านล่างกลางของแจกันดอกกุหลาบสีขาว และดอกกุหลาบสีแดงมีอยู่หลายดอก
เมื่อพิจารณาตำแหน่งของดอกกุหลาบสีแดงที่มีขนาดใหญ่และเด่นชัดที่สุด (ดอกกุหลาบสีแดงกลาง) จะอยู่ทางด้านซ้ายของริบบิ้นสีแดงขนาดใหญ่ที่ด้านล่าง
ดังนั้น คำตอบคือ ทางซ้าย
</think>

จากภาพจะเห็นริบบิ้นสีแดงขนาดใหญ่อยู่ด้านล่างกลางของแจกัน และดอกกุหลาบสีแดงขนาดใหญ่อยู่ทางด้านซ้ายของริบบิ้นนั้น

<answer>ทางซ้าย</answer>
```

Parsed answer: `ทางซ้าย` — strict-correct.

**Checkpoint output (stored, greedy).**

```text
จากภาพที่เห็น ดอกกุหลาบสีแดงมีอยู่หลายดอกและริบบิ้นสีแดงขนาดใหญ่อยู่ด้านล่างกลางภาพ
หากพิจารณาจากตำแหน่งของดอกกุหลาบสีแดงที่เด่นชัดอยู่ด้านบนกลางและขวาของริบบิ้นสีแดงขนาดใหญ่ ดอกกุหลาบดวงนี้จึงอยู่ทางขวาของริบบิ้น
</think>

ดอกกุหลาบสีแดงส่วนใหญ่ในภาพมีตำแหน่งอยู่ทางขวาของริบบิ้นสีแดงขนาดใหญ่ที่วางอยู่ด้านล่าง

<answer>ขวา</answer>
```

Parsed answer: `ขวา` — strict-wrong.

**Provenance.** same as ex01

**Image attribution / licence.** Real photograph; per-row licence in the dataset images table (see ex01).

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.

**Why this failure is representative.** The checkpoint's Thai reasoning is fluent and confident, and the answer block is compliant; the error is a genuine left/right mistake, not a format failure. The official repeat reports 24 such base-only rows against 142 trained-only rows — report both numbers, not only the gain.
