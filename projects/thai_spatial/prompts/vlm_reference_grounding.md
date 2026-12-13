# Entity-Reference Grounding — VLM Prompt Fragment

Version: `reference-grounding/1.0`. This fragment is mirrored from
`thai_spatial/vlm/reference_grounding.py` (`GENERATOR_REFERENCE_FRAGMENT`,
`SOLVER_REFERENCE_FRAGMENT`); change both together.

## Why this fragment exists

A symbolic answer can agree while the two stages resolved different referents. In the
selected QC pair `revised_6::img_d47aaaa21570b159::0` the generator asked about a
`ขวดซีอิ๊ว` (soy-sauce bottle) with a green label; the blind solver independently read
that same green-label bottle as `ขวดน้ำปลา` (fish-sauce bottle). Both answered "left of
the fish-sauce group", so `compare_answers` reports `agree`. The answer is only grounded
if the two stages resolved the same object, which a symbolic direction comparison cannot
see. The generator and the blind solver therefore each declare their own
`referenced_entities`; a separate deterministic comparison marks a question for review
when the two resolutions disagree.

Blindness rule: the solver fragment is appended to the blind-solve prompt, which carries
only the image, the question text and the answer shape. The solver never sees the
generator's reference list, attributes or bbox.

## Generator fragment

Append to the generation prompt (the question object gains `referenced_entities`):

```
Reference grounding (required for every question):
Add "referenced_entities" to each question object: one entry for every object the
question identifies or compares, in the order the reasoning resolves them. Entry shape:
{"label_th": "<Thai noun phrase>", "attributes": ["<Thai qualifier>"], "bbox": [x1, y1, x2, y2]}
- label_th: the concrete Thai noun for that one visible object. Do not paste the whole
  describing phrase: a green-labelled soy-sauce bottle is label_th "ขวดซีอิ๊ว" with
  attributes ["ฉลากสีเขียว"].
- attributes: the short Thai qualifiers that single this object out among others of the
  same kind (colour, label, print, size, shelf/row). Use [] when the noun alone names it.
- bbox: optional normalized [x1, y1, x2, y2] in 0..1 image coordinates with x1 < x2 and
  y1 < y2, covering the whole visible object. Omit it when the edge is unclear: a wrong
  box is worse than no box.
Never list an object you cannot see, and never enter a region or a question phrase that
is not one object.
```

## Solver fragment

Append to the blind-solve prompt (the solver object gains `referenced_entities`):

```
Reference evidence (required for the blind solve):
Return "referenced_entities": every object you resolved from the image to answer the
question, each {"label_th": "<Thai noun phrase>", "attributes": ["<Thai qualifier>"],
"point": [x, y]}. Entry order is free.
- Name each object as the image shows it, never by copying a phrase you only assume the
  question author used. If the question says soy sauce and the bottle is fish sauce, the
  label is the fish sauce you see.
- attributes: the short Thai qualifiers you actually used to single the object out
  (colour, label, print, size, shelf/row). Use [] when the noun alone is unambiguous.
- point: optional normalized [x, y] in 0..1 image coordinates marking the object you
  resolved. Omit it when the object has no clear centre.
Never list an object you did not use. Use [] only when the question references no object.
```

## Findings

| Code | Meaning | Review |
| --- | --- | --- |
| `matched` | both stages resolved the same label; attributes and geometry agreed where comparable | no |
| `missing_reference` | the generator named an object the blind solver never independently resolved | yes |
| `extra_reference` | the solver resolved an object the generator did not declare | no |
| `attribute_mismatch` | a matched label's distinguishing attributes contradict (a subset on either side is compatible) | yes |
| `label_conflict` | both stages resolved the same object (agreeing geometry or a shared attribute) under different labels | yes |
| `geometry_mismatch` | a matched label's bbox/point evidence disagrees | yes |
| `invalid_geometry` | bbox/point outside the normalized contract; the evidence is dropped and the label still compares | yes |

`extra_reference` is recorded evidence but does not by itself trigger review: a solver
may name an anchor the question uses implicitly. A report that is not `checked` (either
stage omitted `referenced_entities` or returned an empty list) never requires review —
missing evidence is unverified, not a disagreement.

## Comparison API

```python
from thai_spatial.vlm.reference_grounding import (
    GroundingStage,
    compare_reference_grounding,
    grounding_agreement,
    parse_referenced_entities,
    reference_rejection_codes,
)

# Raw provider payloads: the question object and the solver object.
report = compare_reference_grounding(question_payload, solver_payload)
report.to_dict()          # JSON-safe evidence for a candidate record
report.review_required    # True when a review-triggering finding was emitted
grounding_agreement(report)  # AGREE / DISAGREE / UNVERIFIED, for the combined verdict
reference_rejection_codes(report)  # ("reference:label_conflict", ...)

# Parse one stage independently (for storing a candidate's own declaration).
declaration = parse_referenced_entities(question_payload, stage=GroundingStage.GENERATOR)
```

Each input may be a stage payload carrying `referenced_entities`, the bare entity list,
or an already-parsed `ReferenceDeclaration`. `compare_reference_grounding` accepts
`aliases={canonical: [surface, ...]}` (for example a scene object's label and aliases) and
the optional thresholds `min_bbox_iou` (default 0.5) and `point_tolerance` (default 0.1).
An alias surface several canonical labels accept is ambiguous and never matches, so an
alias can only add a true match, never a false one.

## Normalization

- Labels are compared with the reward surface normalizer
  (`thai_spatial.rewards.normalization.clean_surface`), casefolded and stripped of
  spaces: wrappers, zero-width characters, polite particles and SARA-AM variants
  normalize the same way they do in the reward. Matching is exact-key only; there is no
  substring or similarity fallback, so `ขวดน้ำปลา` and `น้ำปลา` stay different objects.
- Attribute keys are cleaned the same way plus the colour marker `สี`, so
  `ฉลากสีเขียว` and `ฉลากเขียว` agree while `ฉลากสีเขียว` and `ฉลากสีส้ม` contradict.
- A bbox is `[x1, y1, x2, y2]` with `0 <= x1 < x2 <= 1` and `0 <= y1 < y2 <= 1`; a point
  is `[x, y]` with both coordinates in `[0, 1]`. Geometry is optional per entity, and an
  invalid value is reported, dropped and never blocks the label comparison.

## Geometry agreement

Both sides carry a bbox: agree when IoU is at least `min_bbox_iou`. One side carries a
bbox and the other a point: agree when the point falls inside the box widened by
`point_tolerance`, so a small pointing error still agrees. Both sides carry
only points: agree when their distance is at most `point_tolerance`. A matched label with
comparable but disagreeing geometry emits `geometry_mismatch`; differing labels with
agreeing geometry emit `label_conflict`.
