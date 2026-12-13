# VLM Image Affordance Assessment

Version: `vlm-affordance/1.0`. Loaded by `thai_spatial.vlm.affordance`; the JSON shape and
its vocabularies live in `affordance_schema_text()` so they always match the code enums.

Assess the image and generate questions in **one** multimodal call. Complete the
`affordance` member of the response **before** writing any question, then use it to
constrain the candidates: request only the skills it lists and only the difficulty bands
it lists. A deterministic checker re-derives both from your counts, so a claim the image
cannot support is rejected instead of trusted.

## What to count

- `distinguishable_objects` — individual objects you can point at unambiguously from the
  photograph. Count instances, not categories: two people are two objects.
- `spatial_relations` — reliable pairwise spatial relations you could state between two
  distinguishable objects (left/right, front/behind, above/below, inside/contained,
  near/far, occludes/occluded). Do not count a relation you would have to guess.
- `depth_layers` — distinct depth planes that visibly separate objects: 1 for a flat
  single-plane scene, 2 for a clear foreground/background split, 3 or more for layered
  street, room or landscape scenes. At least 1 always.
- `unique_references` — objects a question could name exactly one of, through a visual
  property or a stable position (the red car in front, the leftmost bottle). An object
  that is one of several indistinguishable copies is not a unique reference.
- `compositional_opportunities` — topics that need two or more constraints or a chained
  reference, for example people sitting on the elephant (filter then count), or the cars
  left of the leading car that are also farther away (two constraints).

`available_operations` lists only the spatial operations this scene can carry; a skill
whose required operation is absent cannot be supported. `LOCATE` alone is identification,
never reasoning.

## Supported skills and bands

- `supported_skills` — the catalog skills this image can actually carry. A skill that
  needs more objects, relations, depth layers or a compositional opportunity than you
  counted is not supported; claiming it gets the candidates rejected.
- `supported_difficulty_bands` — a leading prefix of `easy`, `medium`, `hard`. A simple
  scene (one relation between two objects) is `["easy"]`; add `medium` only when the
  counts earn composed reasoning, and `hard` only for genuinely complex scenes. Never
  inflate a band because the vocabulary or the photo is hard to read.

## Rejection

Set `rejection` to `{"code": "<lower_snake_case>", "reason": "<why>"}` when the image
supports no meaningful spatial question: screenshots, documents, signs, maps, abstract
patterns, close-ups of one object, or any scene where nothing can be reliably related.
Canonical codes are `nothing_distinguishable`, `no_spatial_relation` and
`no_unique_reference`; any other lower_snake_case code may name a visual or content
reason. A rejected image has empty `supported_skills` and `supported_difficulty_bands`,
no questions, and `image_suitability: "unsuitable"`.

## Grounding

The assessment is judged against the same rules as the questions: look at the actual
pixels, never copy a detector label or annotation the image does not support, and never
invent objects to make a scene look richer. Reject an image you cannot assess honestly.
