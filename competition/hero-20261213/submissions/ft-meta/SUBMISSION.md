# Submission

<!-- SKELETON, prepared 2026-12-13 for the ft-meta hero track. Not submittable: every field below is
"pending" until the track's measured run and artifacts exist. State no number here that submission.yaml
does not hold; update this file in the same commit as the manifest. -->

## Track

- Track: ft-meta
- Model: pending — the Meta-track model's Hub ID, the same value as `extra.model`
- Category (optimization tracks): — (post-training track)
- Reference row (optimization tracks): — (post-training track)
- Best-use tracks: pending (add each platform to `partner_tracks` and to the writeup's "Platforms used")
- Team lead: @smartwhatt
- Branch of the public fork that holds the final code: pending (named at publication)

## What changed and why

pending — three to six sentences: what was changed, where in Halo or in the project code, and why it is
better. If Halo's own code is untouched, say so and name the project directory that was added. State the
Muse Spark refusals if Spark is the model (LoRA on text attention only, EP8 on one 8x B300 node, SFT and
offline GRPO only; no online RL, TP, CP, PP, ETP or image rows).

## Result

pending — the headline number without and with the change, the unit, and the conditions that fix it (GPU
type and count, model, decoding, seed, repeats). Then one line per measured point, slowdowns included.
Every number must come from the track ledger and be reproducible from `run.command`.

## How to reproduce

```bash
# pending — the one command from run.command in submission.yaml; measure with it before filling the field.
```

## What it builds on

pending — anyone else's published work reused, with links, or "nothing". The same entries as `builds_on`.

## Limits

pending — where it does not help, what it costs, what was not tested, and whether the reference is an
automated verifier or a human label.

## Acknowledgment

- Rules read and accepted by: @smartwhatt, 2026-12-09
