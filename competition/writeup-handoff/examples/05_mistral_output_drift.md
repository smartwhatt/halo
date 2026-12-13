# Mistral output-contract drift (stored outputs)

- example id: `ex05_mistral_output_drift`
- dataset row: `real:qa_4392deeecf1eb57d` (native qa id `qa_211ba1f9b056572f`)
- image id: `real:img_08928a4f804b13b7`
- split: train; source: real; answer type: direction; structural difficulty: not recorded
- contract: Ministral round-1 training-distribution row under the legacy wording; greedy outputs recorded by the diagnostic re-run (drift sample)
- base correct under strict: **True**; round-1 adapter correct: **False**
- stored rewards for this prompt's eight samples: [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]

**Question (Thai).** เมื่อเทียบกับ ต้นกล้วย แล้ว คน อยู่ด้านบนหรือด้านล่าง?

*Gloss: Compared with the banana plant, is the person above or below?*

**Gold answer.** ด้านล่าง (*below*)

**Base output (stored).**

```text
คนในภาพอยู่ด้านล่างของต้นกล้วย เนื่องจากต้นกล้วยปรากฏอยู่ทางด้านบนของภาพ ส่วนคนส่วนใหญ่ตั้งอยู่บริเวณพื้นดินห่างจากต้นกล้วย

<answer>ด้านล่าง</answer>
```

Parsed answer: `ด้านล่าง` (*below*) — strict-correct.

**Round-1 adapter output (stored).**

```text
ในภาพนี้ ต้นกล้วยอยู่ทางด้านซ้ายสุดและสูงขึ้นไปทางท้องฟ้า ส่วนคนที่นั่งพักอยู่ด้านหน้ากลางภาพ ซึ่งอยู่ต่ำกว่าต้นกล้วยและใกล้กับพื้นดินมากกว่า

<answer>คนอยู่ด้านล่าง</answer>
```

Parsed answer: `คนอยู่ด้านล่าง` (*the person is below*) — the same relation and direction, but the strict real-row comparator accepts only the bare surface, so it is strict-wrong. Under the project's semantic answer policy the two answers are equivalent.

**Provenance.** SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-diagnose-bbd60530/outcome/drift.json; unified row located by question text in the qa/train parquet (real:qa_4392deeecf1eb57d, image real:img_08928a4f804b13b7)

**Image attribution / licence.** Real photograph; per-row licence in the dataset images table. No image bytes embedded.

No image bytes are embedded in this handoff; the fetch instructions are in `examples/README.md`. For the rendered example the underlying licence is CC0; for real photos use only a row whose per-row licence permits reuse, and keep the author, licence URI and source page.

**Why this is the drift, measured.** Over the 100 real rows of the diagnostic contract, the base emits 69 bare/short vs 17 relation-phrase answer blocks; the adapter 26 vs 60 (figure f). Of the 37 real rows where only the base is strict-correct, 32 carry a relation phrase and 18 are semantically identical to base; 3 are genuine direction flips and 2 lost their answer block. The strict real-slice drop is therefore mostly answer-form rejection, while the semantic score falls only 3 points (0.530 -> 0.500). Do not write "the model lost spatial reasoning" from the strict number alone.
