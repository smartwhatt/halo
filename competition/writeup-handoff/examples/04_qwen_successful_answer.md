# Successful checkpoint answer (answer-contract repair)

- example id: `ex04_qwen_successful_answer`
- dataset row: `real:qa_2c8aed3cc0750d2b`
- image id: `real:img_972401a185f73687`
- split: val; source: real; answer type: direction; structural difficulty: intermediate
- contract: clean_combined_val, official 3-repeat run (repeat 0), native evaluator, greedy
- base correct: **False**; checkpoint correct: **True**

**Question (Thai).** ประตูอยู่ทางด้านใดของเสานี้?

*Gloss: On which side of this pillar is the door?*

**Gold answer.** ด้านขวา (*right*)

**Base output (stored, greedy).**

```text
จากภาพที่เห็น ประตูไม้สีน้ำตาลขนาดใหญ่ตั้งอยู่ตรงกลางของโครงสร้างหลัก ส่วนเสาคู่ใหญ่สีขาวตั้งอยู่ทั้งสองข้างของประตู โดยประตูจะอยู่ระหว่างเสาคู่นี้ ดังนั้นประตูจึงอยู่ทางขวาของเสาซ้าย และอยู่ทางซ้ายของเสาขวา

เมื่อพิจารณาจากคำถาม "ประตูอยู่ทางด้านใดของเสานี้" โดยไม่ระบุว่าเป็นเสาข้างไหน แต่จากภาพประตูจะอยู่ทางขวาของเสาที่เห็นอยู่ด้านซ้ายของภาพ และอยู่ทางซ้ายของเสาที่เห็นอยู่ด้านขวาของภาพ

ดังนั้นคำตอบจะขึ้นอยู่กับว่าหมายถึงเสาข้างไหน แต่โดยทั่วไปถ้าดูจากองค์ประกอบหลัก ประตูจะอยู่ทางขวาของเสาซ้าย และอยู่ทางซ้ายของเสาขวา
</think>

ประตูอยู่ทางขวาของเสาซ้าย และอยู่ทางซ้ายของเสาขวา

<answer>ทางขวาของเสาซ้าย, ทางซ้ายของเสาขวา</answer>
```

Parsed answer: `ทางขวาของเสาซ้าย, ทางซ้ายของเสาขวา` — the base hedges between both pillars and does not give the single requested direction, so it is strict-wrong even though its reasoning is plausible.

**Checkpoint output (stored, greedy).**

```text
จากภาพจะเห็นประตูไม้สีน้ำตาลตั้งอยู่ตรงกลางของอาคาร ส่วนเสาคู่หนึ่งตั้งอยู่ทางซ้ายของประตู (เมื่อมองจากมุมมองของผู้ชม) ดังนั้นประตูจึงอยู่ทางขวาของเสา
</think>

ประตูอยู่ทางขวาของเสา

<answer>ขวา</answer>
```

Parsed answer: `ขวา` — strict-correct.

**Provenance.** same as ex01

**Image attribution / licence.** Real photograph; per-row licence in the dataset images table (see ex01).

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.

This pair shows the measured gain is not only "more Thai": the checkpoint commits to the answer convention the question asks for (one direction, one `<answer>` block), which is what the strict metric scores. The same pattern appears across the 142/24 discordant rows in the official repeat.
