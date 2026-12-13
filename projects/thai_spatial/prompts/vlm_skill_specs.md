# Spatial Skill Specs — VLM Generation Fragment

Version: `spatial-skills/1.0`. This fragment is generated from
`thai_spatial/vlm/skills.py`; change both together. It is appended to the generation
prompt when the orchestrator conditions an image on a requested skill mix.

## How to use this fragment

Rather than asking for "some spatial questions", the orchestrator requests 2–3 named
skills per image. For each requested skill:

1. Produce exactly one candidate whose `operation_steps` exercise the skill's required
   structure and whose `answer_symbolic.type` is one of the skill's valid answer types.
2. Declare the declared `task_type` hint for that skill.
3. If the image cannot support the skill, reject that skill request; do not substitute a
   recognition question. Task rejection is allowed and preferred over fabrication.

A deterministic support check rejects a candidate that does not actually exercise its
requested skill. The check reads the typed operation chain only. `LOCATE` is entity
identification and never counts as a reasoning hop; a `COUNT`/`INTERSECT`/`EXCLUDE` only
counts when a meaningful operation feeds it; a condition repeated by a later operation,
or implied by an earlier stricter one, is dropped before counting.

Common rejections (every skill): missing operation chain; recognition-only chain;
existence question; trivial aggregation over raw detections; missing required
primitive; answer type outside the skill's list; too few meaningful operations; too
little dependency depth. Semantic criteria marked *(critic)* below are not checked
deterministically and must be respected by the generator and the critic.

## `conditional_counting` — การนับตามเงื่อนไขเชิงพื้นที่

Description (EN): Count only the objects that satisfy a spatial constraint and answer
with the count.
Description (TH): นับเฉพาะวัตถุที่ผ่านเงื่อนไขเชิงพื้นที่ แล้วตอบเป็นจำนวน

- Structure: a non-redundant `FILTER`/`INTERSECT`/`EXCLUDE` constraint, then a `COUNT`
  that consumes it. The count must not aggregate raw detection results.
- Dependency depth: at least 2 meaningful operations (constraint → count).
- `task_type` hint: `spatial_counting`. Valid answer type: `count`.
- Positive example:
  - Q: `บนหลังช้างมีคนนั่งอยู่กี่คน` — A: `2 คน` (`count: 2`)
  - Chain: `FILTER คนทั้งหมดในภาพ` (คัดเฉพาะคนที่นั่งบนช้าง) → `COUNT คนบนช้าง` ← 1
- Reject when: the count has no spatial constraint (`count_without_spatial_filter`);
  objects are cropped/occluded so the count is not unique *(critic)*.

## `multi_hop_reference` — การอ้างอิงวัตถุหลายทอด

Description (EN): Resolve an object through two or more chained spatial references
before answering.
Description (TH): อ้างอิงวัตถุผ่านการเชื่อมโยงเชิงพื้นที่อย่างน้อยสองทอดก่อนตอบ

- Structure: at least three meaningful operations at depth 3, with at least two
  meaningful operations consuming an earlier meaningful one, and at least one `RELATE`
  or `COMPARE` in the chain.
- `task_type` hint: `multi_hop`. Valid answer types: `label`, `direction`, `boolean`,
  `count`.
- Positive example:
  - Q: `ปุยฝ้ายวางอยู่หน้าขวดน้ำมันกี่ขวด โดยนับเฉพาะขวดที่ปุยฝ้ายบังอยู่ตรงฐานขวด`
  - A: `3 ขวด` (`count: 3`)
  - Chain: `LOCATE` ×2 → `RELATE ปุยฝ้ายกับฐานขวด` ← 1,2 → `FILTER ขวดที่ฐานถูกปุยฝ้ายบัง` ← 3 → `COUNT` ← 4
- Reject when: fewer than two chained meaningful hops (`insufficient_reference_hops`);
  an intermediate reference names an object that cannot be resolved in the image *(critic)*.

## `logical_composition` — การรวมเงื่อนไขเชิงตรรกะ

Description (EN): Combine two or more distinct spatial constraints with an intersection
or exclusion.
Description (TH): รวมเงื่อนไขเชิงพื้นที่ที่ต่างกันตั้งแต่สองเงื่อนไขด้วยการตัดกันหรือการตัดออก

- Structure: at least two non-redundant constraint operations, a `INTERSECT` or
  `EXCLUDE` among them, and dependency composition (a constraint consumes an earlier
  one). Two filters that repeat the same condition are one constraint, not two.
- `task_type` hint: `logical_composition`. Valid answer types: `count`, `label`, `set`,
  `ordered`, `boolean`.
- Positive example:
  - Q: `นับจำนวนรถโดยสารที่จอดอยู่ทางด้านซ้ายของรถคันหน้าและอยู่ไกลกว่ารถคันหน้า`
  - A: `หนึ่งคัน` (`count: 1`)
  - Chain: `LOCATE รถคันหน้า` → `FILTER รถทางซ้ายของรถคันหน้า` ← 1 → `INTERSECT อยู่ไกลกว่าด้วย` ← 2 → `COUNT` ← 3
- Reject when: a single filter is relabelled `INTERSECT` (`single_constraint_relabeled`);
  a constraint is repeated or implied (`redundant_constraints`); the combination is a
  tautology *(critic)*.

## `spatial_comparison` — การเปรียบเทียบเชิงพื้นที่

Description (EN): Compare one spatial property of two grounded objects, not a
commonsense property.
Description (TH): เปรียบเทียบสมบัติเชิงพื้นที่อย่างหนึ่งของวัตถุสองชิ้นที่ยืนยันได้จากภาพ

- Structure: at least one `COMPARE` operation between two objects named in
  `grounded_labels`. Ask about image-plane position, apparent size or relative depth
  explicitly.
- `task_type` hint: `comparison`. Valid answer types: `boolean`, `direction`, `label`.
- Positive example:
  - Q: `กระถางต้นไม้ที่วางอยู่หน้าเรือนไม้หลังใหญ่ อยู่สูงกว่าหรือต่ำกว่าผิวน้ำ`
  - A: `สูงกว่าผิวน้ำ` (`direction: above`)
  - Chain: `COMPARE กระถางต้นไม้กับผิวน้ำ` (ตำแหน่งแนวตั้ง)
- Reject when: fewer than two grounded references are named
  (`missing_grounded_references`); the comparison is answerable without the image
  *(critic)*; apparent size is asserted as physical size *(critic)*.

## `depth_ordering` — การเรียงลำดับความลึก

Description (EN): Order two or more objects along a depth dimension and answer with
the ordered list.
Description (TH): เรียงลำดับวัตถุตั้งแต่สองชิ้นตามมิติความลึก แล้วตอบเป็นรายการเรียงลำดับ

- Structure: at least one `ORDER` operation. The answer is an `ordered` list of at
  least two item surfaces, nearest-to-farthest (or the reverse) or front-to-behind.
  A `COMPARE` may feed the order; left-to-right ordering is a different skill.
- `task_type` hint: `depth_order`. Valid answer type: `ordered`.
- Positive example:
  - Q: `เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลที่สุด ระหว่างรถสีขาว รถสีเงิน และรถสีแดง`
  - A: `รถสีขาว รถสีเงิน รถสีแดง` (`ordered: [...]`)
  - Chain: `LOCATE รถสามคัน` → `ORDER ตามความใกล้–ไกล` ← 1
- Reject when: the ordered answer has fewer than two items
  (`ordered_answer_too_short`); the ordering uses a non-depth dimension such as
  left-right *(critic)*; adjacent items are not distinguishable *(critic)*.

## `perspective_transform` — การเปลี่ยนมุมมองเชิงพื้นที่

Description (EN): Reason in an alternative viewpoint that is grounded in the observed
layout.
Description (TH): ให้เหตุผลในมุมมองทางเลือกที่ยึดโยงกับตำแหน่งวัตถุที่เห็นในภาพ

- Structure: a `TRANSFORM` operation that consumes an earlier observation
  (`depends_on` is non-empty), followed by a relation/order evaluated in the new frame.
  State the viewpoint (from the front/back/side) instead of repeating a camera
  disclaimer.
- `task_type` hint: `perspective`. Valid answer types: `direction`, `boolean`, `label`.
- Positive example:
  - Q: `ถ้ามองจากด้านหลังชั้นวางวัตถุเหล่านี้ ขวดจุกสีแดงจะอยู่ทางซ้ายหรือขวาของขวดคอยาว`
  - A: `ทางขวา` (`direction: right`)
  - Chain: `LOCATE ขวดทั้งสอง` → `TRANSFORM มุมมองจากด้านหลังชั้นวาง` ← 1 → `RELATE ...ในมุมมองใหม่` ← 2
- Reject when: `TRANSFORM` stands alone without a dependency
  (`transform_without_dependency`); the new viewpoint is not visually inferable
  *(critic)*; a camera disclaimer is used instead of a viewpoint change *(critic)*.

## `relative_position` — ตำแหน่งสัมพัทธ์

Description (EN): Evaluate one image-frame relation between two visible objects.
Description (TH): ประเมินความสัมพันธ์เชิงตำแหน่งหนึ่งอย่างระหว่างวัตถุสองชิ้นในกรอบภาพ

- Structure: at least one `RELATE` operation on the image frame. Locate the two objects
  if needed; do not turn it into a perspective question.
- `task_type` hint: `relative_position`. Valid answer types: `boolean`, `direction`,
  `label`.
- Positive example:
  - Q: `รถสีเงินคันที่อยู่ตรงกลางภาพ จอดอยู่ข้างหน้าหรือข้างหลังรถสีแดง`
  - A: `จอดอยู่ข้างหน้ารถสีแดง` (`direction: front`)
  - Chain: `RELATE รถสีเงินกับรถสีแดง` (ความสัมพันธ์หน้า–หลัง)
- Reject when: the chain contains a `TRANSFORM` (`perspective_not_relative_position`);
  the relation follows from fixed object structure alone *(critic)*; either object is
  not uniquely identifiable *(critic)*.

## Default sampling distribution

| `skill_id` | weight | `task_type` hint | answer types |
| --- | --- | --- | --- |
| `conditional_counting` | 0.18 | spatial_counting | count |
| `multi_hop_reference` | 0.16 | multi_hop | label, direction, boolean, count |
| `logical_composition` | 0.16 | logical_composition | count, label, set, ordered, boolean |
| `spatial_comparison` | 0.16 | comparison | boolean, direction, label |
| `depth_ordering` | 0.14 | depth_order | ordered |
| `perspective_transform` | 0.10 | perspective | direction, boolean, label |
| `relative_position` | 0.10 | relative_position | boolean, direction, label |

Request 2–3 skills per image (without replacement). A candidate whose chain does not
satisfy its requested skill is rejected; a requested skill left uncovered is an
allowed task rejection and may be retried with a targeted prompt.
