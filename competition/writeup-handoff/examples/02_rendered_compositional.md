# Rendered compositional question (ordering)

- example id: `ex02_rendered_compositional`
- dataset row: `rendered:sp3d_easy_015361:hard`
- image id: `rendered:sp3d_easy_015361`
- split: val; source: rendered; answer type: ordered; structural difficulty: intermediate
- contract: clean_combined_val, official 3-repeat run (repeat 0), native evaluator, greedy, prompt combined_system_th/2, max 1024 tokens
- base correct: **False**; checkpoint correct: **True**

**Question (Thai).** จงเรียงลำดับ ปริซึมสามเหลี่ยมสีชมพู, ทรงกลมสีน้ำตาล, โดนัทสีม่วง และ ปริซึมสามเหลี่ยมสีฟ้า จากซ้ายไปขวา

*Gloss: Order the pink triangular prism, brown sphere, purple donut and blue triangular prism from left to right.*

**Gold answer.** โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า (เรียงจากซ้ายไปขวา)

*Gloss: purple donut -> brown sphere -> pink triangular prism -> blue triangular prism (left to right)*

**Base output (stored, greedy).**

```text
จากภาพที่เห็น วัตถุเรียงจากซ้ายไปขวาตามตำแหน่งในภาพคือ:
1.  ปริซึมสามเหลี่ยมสีฟ้า (อยู่ทางขวาสุด)
2.  ปริซึมสามเหลี่ยมสีชมพู (อยู่ทางขวาของกลาง)
3.  โดนัทสีม่วง (อยู่ทางซ้ายของกลาง)
4.  ทรงกลมสีน้ำตาล (อยู่ทางขวาของโดนัทสีม่วง)
5.  ปริซึมสามเหลี่ยมสีฟ้า (อยู่ทางขวาสุด)

เมื่อพิจารณาตำแหน่ง X (ซ้าย-ขวา) ของวัตถุแต่ละชิ้น:
- ปริซึมสามเหลี่ยมสีฟ้า (ชิ้นบน): อยู่ทางขวาสุด
- ปริซึมสามเหลี่ยมสีชมพู: อยู่ทางขวาของกลาง
- โดนัทสีม่วง: อยู่ทางซ้ายของกลาง
- ทรงกลมสีน้ำตาล: อยู่ทางขวาของโดนัทสีม่วง

ดังนั้นการเรียงลำดับจากซ้ายไปขวาคือ:
โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า

ตรวจสอบอีกครั้ง:
- โดนัทสีม่วง อยู่ทางซ้ายสุดของกลุ่มหลัก
- ทรงกลมสีน้ำตาล อยู่ถัดไปทางขวา
- ปริซึมสามเหลี่ยมสีชมพู อยู่ถัดไปทางขวา
- ปริซึมสามเหลี่ยมสีฟ้า อยู่ทางขวาสุด

ลำดับคือ: โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า
</think>

จากภาพวัตถุเรียงลำดับจากซ้ายไปขวาได้ดังนี้

<answer>โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า (โดนัทสีม่วง อยู่ทางซ้ายของ ทรงกลมสีน้ำตาล)</answer>
```

The base completion spends its budget describing the scene and never closes an answer; parsed answer `''` (no answer block), strict-wrong.

**Checkpoint output (stored, greedy).**

```text
จากภาพที่เห็น วัตถุเรียงจากซ้ายไปขวาเป็นดังนี้:
1.  ปริซึมสามเหลี่ยมสีฟ้า (อยู่ทางขวาสุด)
2.  ทรงกลมสีน้ำตาล (อยู่ทางซ้ายของปริซึมสีฟ้า)
3.  โดนัทสีม่วง (อยู่ทางซ้ายของทรงกลมสีน้ำตาล)
4.  ปริซึมสามเหลี่ยมสีชมพู (อยู่ทางขวาสุดของภาพด้านล่าง)

เมื่อพิจารณาตำแหน่งตามแกนซ้าย-ขวาของภาพ:
- ปริซึมสามเหลี่ยมสีฟ้า อยู่ทางขวาสุด
- ทรงกลมสีน้ำตาล อยู่ทางซ้ายของปริซึมสีฟ้า
- โดนัทสีม่วง อยู่ทางซ้ายของทรงกลมสีน้ำตาล
- ปริซึมสามเหลี่ยมสีชมพู อยู่ทางขวาสุดของภาพ (แต่ดูจากตำแหน่ง x-coordinates จะอยู่ทางขวาของโดนัทสีม่วงและทรงกลมสีน้ำตาล)

ลองดูตำแหน่ง x ที่ชัดเจน:
- ปริซึมสามเหลี่ยมสีฟ้า: ทางขวาสุด
- ปริซึมสามเหลี่ยมสีชมพู: ทางขวาของโดนัทสีม่วง แต่อยู่ทางซ้ายของปริซึมสีฟ้า
- ทรงกลมสีน้ำตาล: อยู่ระหว่างโดนัทสีม่วงและปริซึมสีฟ้า
- โดนัทสีม่วง: อยู่ทางซ้ายสุดของกลุ่มนี้

ดังนั้นการเรียงลำดับจากซ้ายไปขวาคือ:
โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า

ตรวจสอบอีกครั้ง:
- โดนัทสีม่วง (ซ้ายสุด)
- ทรงกลมสีน้ำตาล (อยู่ถัดไปทางขวา)
- ปริซึมสามเหลี่ยมสีชมพู (อยู่ถัดไปทางขวา)
- ปริซึมสามเหลี่ยมสีฟ้า (อยู่ทางขวาสุด)

คำตอบที่ถูกต้องคือ โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า
</think>

จากภาพวัตถุเรียงลำดับจากซ้ายไปขวาได้ดังนี้ โดนัทสีม่วง อยู่ทางซ้ายสุด ตามด้วยทรงกลมสีน้ำตาล, ปริซึมสามเหลี่ยมสีชมพู และปริซึมสามเหลี่ยมสีฟ้าซึ่งอยู่ทางขวาสุด

<answer>โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า</answer>
```

Parsed answer: `โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า` — strict-correct.

**Provenance.** same as ex01 (predictions/per_row at repeat-eval-20261213T1014Z; dataset qa/val parquet)

**Image attribution / licence.** Rendered 3D scene from the CC0 partition (50,000 scenes, Poly Haven CC0 assets; partition credit Gal1leo2425/Thai-Spatial-3D @c9a0e359). CC0 1.0, so embedding is compatible, but bytes are not copied here to keep the handoff small; see fetch instruction.

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.

This is the task's compositional end of the range: four objects, an explicit scan direction, and an ordered answer string compared exactly. The checkpoint improves the answer *contract* here (it emits a comparable ordered answer), which is why the rendered slice still trails the real slice in absolute accuracy.
