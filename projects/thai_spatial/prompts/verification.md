# Verification checklist for an optional LLM verifier

The deterministic verifier in `thai_spatial/data/generation/verifier.py` is the
**gate**: a record enters the dataset only when every check in
`CHECK_NAMES` passes. An LLM verifier is an optional second pair of eyes that can
add rejections for quality problems the deterministic checks cannot see. It may
never approve a record the deterministic verifier rejected, and its approval
alone is not admission — the deterministic result is authoritative.

## How the LLM verifier is called

The verifier receives one record (question, answer, symbolic answer, program,
reasoning trace, required objects, reference frame) plus the scene graph summary
(Thai labels, labels, confidence, depth layer, geometry source). It returns:

```json
{
  "verdict": "pass" | "reject",
  "failed_checks": ["<code from the list below>"],
  "notes": "<one Thai or English sentence naming the concrete problem>"
}
```

Rules for the response:

- `reject` requires at least one code from the stable list; an empty list with
  `reject` is malformed.
- `pass` may never be returned if the deterministic verifier already rejected the
  record — the caller rejects it regardless.
- Do not repair the record. Name the problem and the code; the generator drops
  the question.
- When the image itself is not supplied, verify only language/grounding/
  consistency; do not pretend to have looked at pixels. If the record cannot be
  judged without pixels, return `pass` with a note and let the deterministic
  checks stand.

## Stable rejection codes

These are exactly the deterministic check names; an LLM verifier uses the same
vocabulary so downstream stats aggregate cleanly.

| Code | What must be true |
| --- | --- |
| `program_parses` | The program text is a canonical S-expression of the DSL. |
| `program_canonical` | Re-serializing the parsed program reproduces the stored text byte for byte. |
| `program_reexecutes` | Executing the parsed program over the scene graph reproduces `answer_symbolic` exactly. |
| `answer_type_matches` | The program's answer shape equals the record's `answer_symbolic.type`. |
| `required_objects_present` | Every object the program touches exists in the graph and equals `required_objects`. |
| `references_unique` | Every singleton noun phrase resolves to one object whose Thai label is unique in the graph. No distractor with the same Thai label. |
| `answer_parses` | `answer_th` parses back to `answer_symbolic` by the type's own rule. For SET/ORDERED, `symbolic_surfaces` must cover exactly the symbolic items, each surface must be the item's Thai label, and the rendered list must read back in the recorded order. |
| `question_grounded` | Every required object's Thai label occurs in the question; the question does not name a scene object the program does not use. |
| `no_linguistic_shortcut` | The answer is not derivable from the wording: no answer numeral in counting, no answer boolean, a direction word only with its axis alternative, a label answer only beside the other candidate, a list not pre-sorted into answer order. |
| `no_metric_overclaim` | No metric unit unless geometry is `exact_3d` with metric geometry. |
| `frame_explicit` | Object-frame questions record the person as `reference_object_id` and say `จากมุมมองของ<person>ในภาพ`; other frames match the derived frame. |
| `thai_naturalness` | Ends with `?`, no doubled spaces or line breaks, length inside the configured bounds, allowed characters only, no unintended English, no question mark inside the reasoning. |
| `reasoning_grounded` | The reasoning is present, names every required object, never raises a question, and ends with the answer statement. |
| `difficulty_features_match` | The stored difficulty features equal features re-derived from the program, scene and rendered question. |
| `difficulty_band_matches` | Re-scoring those features reproduces the stored band and axis scores. |

## Additional quality rejections (LLM only)

Use the closest code and explain in `notes`:

- **Wrong answer claim**: the reasoning states something the program did not
  evaluate — reject with `reasoning_grounded`.
- **Frame drift**: the reasoning silently switches from the stated person frame
  to the viewer frame — `frame_explicit`.
- **Classifier mismatch**: an implausible or wrong Thai classifier for the noun
  (`ถ้วย…ตัว`) — `thai_naturalness`.
- **Unnatural word order or an unparseable sentence** — `thai_naturalness`.
- **Invented detail**: colours, materials, brands, people, weather or background
  not in the scene graph — `reasoning_grounded` (and, if it is in the question,
  `question_grounded`).
- **Answer order leak**: the question lists objects in the exact near-to-far or
  left-to-right answer order — `no_linguistic_shortcut`.
- **Two questions in one** — `thai_naturalness` with a note; the generator's
  templates never do this.
- **Hedged answer** (`น่าจะ`, `อาจจะ`, `ไม่แน่ใจ`) — `answer_parses`.

## Review sequence

1. Re-read the question as a Thai speaker: can it be answered from one image?
2. Compare the question's nouns to `required_objects`; every noun must map to an
   annotated object, and no extra object may appear.
3. Execute the program mentally against the scene summary and compare with
   `answer_symbolic` and `answer_th`.
4. Read the reasoning trace: does every sentence restate an execution step, and
   does it end with the answer statement?
5. Check the frame, the classifier, the length and the leak rules.
6. Emit JSON. When in doubt, reject: a missing question costs nothing, a wrong
   ground truth costs a training run.
