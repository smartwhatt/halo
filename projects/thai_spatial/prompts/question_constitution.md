# Question constitution for Thai spatial-reasoning QA

This document is the contract every question in the Halo Thai spatial-reasoning
dataset must satisfy. The deterministic generator in
`thai_spatial/data/generation/` already obeys it; a human or an LLM teacher
writing, polishing or reviewing a Thai question must obey it too. When a rule
cannot be met, reject the question — never repair it by guessing.

A question is admissible only when all of the following hold:

## 1. One natural Thai question

- Write the question in Thai. The only Latin characters allowed are proper nouns
  that are already the object's annotated Thai label (a shop sign, a brand).
- Use the Thai classifier that fits the noun (`ถ้วย…ใบ`, `คน…คน`, `เก้าอี้…ตัว`);
  the shared classifier for an unknown noun is `ชิ้น`.
- One question, one ask. Do not stack two unrelated asks into one sentence.
- End with an ASCII question mark `?`. No doubled spaces, no line breaks, no
  tab characters, no markdown.
- Keep it under 160 characters. Short beats clever: a question a Thai primary
  school reader needs to parse twice is a bad question.
- Prefer the common spatial vocabulary (`ทางซ้าย`, `ทางขวา`, `ด้านบน`,
  `ด้านล่าง`, `ด้านหน้า`, `ด้านหลัง`, `ข้างใน`, `ใกล้`, `ไกล`) over literary or
  region-specific words.

## 2. It is grounded in the scene graph — every noun resolves

- Every noun phrase that refers to an object must resolve to exactly one
  annotated object, by its Thai label. If two objects share a Thai label, the
  label alone is not a reference: the question is ambiguous and is rejected
  unless a distinguishing annotated attribute is part of the noun phrase.
- Never introduce an object, attribute or relation the scene graph does not
  contain. "ถ้วยสีแดง" is admissible only if the red cup exists in the graph.
- The ground truth comes from executing the functional program over the scene
  graph, never from the wording of the question and never from world knowledge.

## 3. State the reference frame when it is not the viewer's

- Viewer frame is the default: "กล่องอยู่ทางซ้ายของจาน" means left in the image.
- For a depth question state that it is about camera depth:
  "เมื่อพิจารณาความลึก…" or "…อยู่ด้านหน้าของ…" is understood as the camera view.
- For an object frame (a person's left/right/front/behind) the question must say
  so: `จากมุมมองของ<คนในภาพ>ในภาพ …` and refer to the person with a pronoun
  (`เขา`). A perspective question without that phrase is rejected.
- Near/far, in front/behind are always relative to the camera unless a stated
  person frame overrides them.

## 4. Exactly one answer is derivable

- The program must evaluate to one well-defined answer with evidence above the
  configured confidence floor.
- Missing evidence is never an answer: if relative depth is absent, do not ask a
  front/behind question; if two objects sit within the depth tolerance, do not
  ask which is nearer; if apparent areas are close, do not ask which is larger.
- A boolean question may be asked with a negative answer only when the evidence
  supports the negation confidently. "ไม่ใช่" means "the relation is confidently
  false", not "we could not tell".
- Do not ask a direction question when two directions of the same axis hold (or
  neither does). Only a unique direction on its axis may be asked.

## 5. No linguistic shortcut

The question must require reading the image, not the sentence:

- Counting: never write a numeral or number word that is the answer
  (`มีถ้วย 3 ใบ…` and `มีถ้วยสามใบ…` are both banned). Ask `กี่…?`.
- Boolean: the answer surface (`ใช่`, `ไม่ใช่`) must not appear in the question.
- Direction: a direction word may appear only if the question offers the whole
  axis as a choice (`อยู่ทางซ้ายหรือทางขวาของ…`) or is a boolean question. A
  lone `อยู่ทางซ้ายของ…ไหม` must not be phrased so the word itself is the answer
  set.
- Comparison: name both candidates, not just the winner; never order them by
  the answer.
- Depth order: name all objects, but never list them already in near-to-far
  order.
- Existence: do not assert the object's presence in the question stem.

## 6. No metric claim without calibrated geometry

- Unless the scene graph's geometry is `exact_3d` with metric geometry
  available, no question or reasoning may contain a metric unit or distance:
  `เมตร`, `เซนติเมตร`, `มิลลิเมตร`, `กิโลเมตร`, `ซม.`, `ม.`, `กม.`, `cm`, `m`.
- Apparent size is not real size. Ask "ขนาดใหญ่กว่าเมื่อมองจากภาพ", never
  "สูงกว่า 30 เซนติเมตร".

## 7. Difficulty separation

- Easy: one hop, one relation or one count, large and confident objects.
- Medium: one extra composition — a perspective frame, an apparent-size
  comparison, a two-object depth order, or a question whose phrasing must be
  parsed carefully.
- Hard: at least two relations composed (multi-hop, conjunction, disjunction,
  negation), several distinct objects, or weak perceptual evidence (small,
  low-confidence, occluded objects).
- Difficulty comes from reasoning structure and perceptual evidence, not from
  longer or rarer Thai words. Do not make a question harder by making it vaguer.

## 8. Banned phrasings

- `ในภาพนี้มีอะไรบ้าง` — unanswerable, no program.
- `มี…กี่ชิ้น` for an object that does not exist in the scene graph.
- `อยู่ทางซ้ายของ…ถูกหรือไม่` when the left/right axis is not decided.
- `ห่างกันเท่าไร`, `กี่เมตร`, `ไกลแค่ไหน` — no calibrated metric geometry.
- `ด้านซ้ายบน` / `ด้านขวาล่าง` — combined diagonal labels are not in the
  canonical direction set.
- Any question whose answer is in the question: numerals, answer booleans,
  answer-only direction words, pre-sorted lists.
- Any English noun or verb that is not the object's own annotated Thai label.
- Two questions joined by `และ` where the second is not part of the same
  program.
- Rhetorical or teaching phrasing (`สังเกตว่าวัตถุนี้…`, `เราจะเห็นได้ว่า…`).

## 9. Worked examples

### Good — counting, easy

> ในภาพมีถ้วยทั้งหมดกี่ใบ?

Program: `(count (select_label cup))`; answer `สาม` (three cups annotated).
Why it passes: grounded noun phrase, classifier, no numeral, no leak.

### Bad — counting shortcut

> ในภาพมีถ้วยสามใบใช่หรือไม่?

Why it fails: the numeral `สาม` is the answer, so the question can be answered
without looking at the image. Reject with `no_linguistic_shortcut`.

### Good — perspective, medium

> จากมุมมองของผู้หญิงในภาพ กระเป๋าอยู่ทางซ้ายมือหรือทางขวามือของเขา?

Program: `(relation on_persons_left … answer=direction)` with the person's
facing attribute annotated. Why it passes: the frame is explicit, the person is
named, the whole axis is offered.

### Bad — perspective without a frame

> กระเป๋าอยู่ทางซ้ายมือของเขาหรือไม่?

Why it fails: the question never says from whose viewpoint; `เขา` is
ungrounded. Reject with `frame_explicit`.

### Good — comparison, medium

> เมื่อมองจากภาพ กล่องหรือลูกบอลมีขนาดใหญ่กว่ากัน?

Program: `(compare_area …)` with an apparent-area ratio above the size floor.
Why it passes: both candidates named, answer is the label, no apparent-size
overclaim, no answer ordering.

### Bad — metric overclaim

> โต๊ะตัวนี้สูงกว่ากล่องกี่เซนติเมตร?

Why it fails: the graph has only ordinal relative depth, so no centimetre
question is answerable. Reject with `no_metric_overclaim`.

### Good — multi-hop, hard

> กล่องอยู่ทางขวาของลูกบอล และลูกบอลอยู่ด้านบนของเก้าอี้ใช่หรือไม่?

Program: `(and (relation right_of …) (relation above …))`. Why it passes: two
confident relations, one shared object, one reference frame family, both outcome
branches possible.

### Bad — ambiguous depth order

> จานหรือชามอยู่ใกล้กว่ากัน?

when their annotated relative depths differ by less than the depth tolerance.
Why it fails: the scene graph cannot decide; a human annotator might say either.
Reject; do not ask.

## 10. Pre-emit checklist

1. Does every noun phrase resolve to exactly one annotated object?
2. Does the program execute to one answer without missing evidence?
3. Is the answer absent from the question (and, for lists, from the order the
   question lists the objects)?
4. Is the reference frame stated if it is not the viewer's?
5. Is every number in the question either a classifier or a non-answer ordinal?
6. Are there metric units without `exact_3d` geometry?
7. Is the question natural Thai, under the length bound, ending in `?`?
8. Does the reasoning trace use only the program's evidence and end with the
   answer?
