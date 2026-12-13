# Writeup handoff — Thai spatial reasoning, Halo Competition ft-hf

For the teammate building the public Hugging Face Space writeup. Everything here is
measured in the reports this directory cites; `results.json` is the machine-readable record
set and every claim below has an id there. `VERIFIED_CLAIMS.md` lists what may and may not
be claimed. Work only from this directory; the full experiment history is not needed.

Headline: a Halo-native offline image-GRPO pass on Qwen3.5-4B raises strict Thai spatial
answer accuracy on the fixed clean 800-question validation set from 0.44875 to 0.59625
(+14.75 percentage points, 142 questions won vs 24 lost, McNemar p ≈ 1.1e-19), measured
three times per side in one job. The same checkpoint scores 0.59125 strict on a sealed
800-question test set. Three other model families were trained on the same task contract;
their results are negative or not significant, and are reported as such. Nemotron and Inkling
were a design study, not training runs.

## 1. Objective and motivation

Build a Thai-native vision-language model that answers spatial questions about one image:
"is A left or right of B", "above or below", "near or far", "which object is between X
and Y", "order these objects left-to-right", "is it a yes/no", "what is the object". The
answer must be short Thai reasoning plus one machine-checkable final answer inside an
`<answer>…</answer>` block, so correctness can be scored deterministically without a
judge model.

Why it matters: Thai spatial VQA has little public, licence-clean, machine-checkable data.
The project builds one task contract — prompt, answer convention, scorer — and reuses it
across model families, so results are comparable evidence about the *recipe*, not one
model's lucky prompt. The Halo Competition ft-hf track judges a public fine-tune of
`Qwen/Qwen3.5-4B` (Apache-2.0), which no partner track names. The competition entry is the
Halo-native method, the corrected dataset, the evaluation contract and the reproducibility
package — not a leaderboard number on a public benchmark.

## 2. Dataset methodology and final counts

Release: `SmartWhatt/thai-spatial-unified`, tag `v1.1.0`, payload revision
`6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (private at run time; 47 files, 16.30 GB).

| Fact | Value |
| --- | ---: |
| Images | 65,843 (real 15,843 · rendered 50,000) |
| QA rows | 130,338 (real 30,338 · rendered 100,000) |
| Splits, QA | train 114,927 · val 7,772 · test 7,639 |
| Rendered scenes | 50,000 |
| Repaired questions | 17,239 (direction 16,737 · label 481 · ordered 21) |
| Quarantined rows | 36 (34 contract-invalid + 2 unrecoverable) |
| Image licences | CC0 50,403 · public domain 100 · CC BY 10,705 · CC BY-SA 4,635 |

Real partition. 15,843 photographs from Wikimedia Commons, YFCC100M, iNaturalist,
Openverse and Open Images under a licence allowlist; per-image licence, attribution and
source URL are kept. QA came from a frozen four-stage Mistral Batch pipeline: visual object
grounding with Thai labels and boxes, independent localization verification, deterministic
program construction and Thai verbalization, then semantic answer verification. The
generation config names `mistral-large-2512` as the generation, critic and final-generation
model; the Qwen4/GLM entries in the same config are pilot/candidate settings, not the
frozen pipeline. Labels are automated verifier accepts, not human annotations.

Rendered partition. 50,000 Blender/Cycles scenes from CC0 Poly Haven models, HDRIs and floor
textures, built by the teammate's `Gal1leo2425/Thai-Spatial-3D` pipeline at
`c9a0e359`; answers derive from exact scene geometry. All rendered images are CC0.

Ordering and splits: near-duplicate groups are assigned before QA flattening, so no group
straddles train/val/test. No rendered scene and real photo is a near-duplicate by the
project's hashing, and the rendered partition is scene-disjoint from the real evaluation
set. Exact and near-duplicate checks are recorded in the dataset metadata.

Licence reality: the package is a collection of separately licensed works. The 4,635 CC
BY-SA images (and their renditions) carry share-alike on redistribution; the collection
itself may carry a separate licence. A non-SA public core (61,208 images) exists but cannot
reproduce the reported numbers because it changes eval rows.

## 3. Why the malformed-question correction mattered

In v1.0.0, 17,239 real questions (13.2 % of all QA) were phrased as yes/no questions while
their gold answer type was direction (16,737), label (481) or ordered (21). Example:
"แม่น้ำอยู่ทางด้านซ้ายของหมู่บ้านนี้หรือไม่?" ("is the river on the left of the village?")
with gold "ด้านซ้าย" (left). A model that answers "ไม่ใช่" (no) answers the literal question
correctly and scores zero as a direction answer.

v1.1.0 repairs each row deterministically from its own functional program and grounding
metadata — no new grounding, no teacher generation. The intended question is reconstructed:
above example becomes "เมื่อเทียบกับ หมู่บ้าน แล้ว แม่น้ำ อยู่ทางด้านซ้ายหรือทางขวา?" ("compared
with the village, is the river on the left or right?"). Every repaired row keeps ids, gold,
split and provenance byte-identically; the original wording stays in `question_th_original`,
and the method/reason are recorded per row. Six correction columns are added.

Why this is load-bearing, measured rather than asserted: on the untouched base model, the
same model scores 0.465 strict on the *clean* 800-row validation set (originally well-posed
rows only) against 0.321 on the legacy contract (clean-validation base from the combined
run's selection table; `COMBINED_UNIFIED_EXPERIMENTS.md` §4c). On real-photo rows the gap
is 0.571 vs 0.288. That is the signal the malformed phrasing was destroying. The clean
contract — 800 questions each for val and sealed test, 400 real + 400 rendered, drawn only
from rows whose original phrasing already matched its answer type — is what every headline
number uses. Legacy sets are kept separate and never mixed. Full table: `results.json`
`dataset_contract`, `qwen_canonical_legacy_test`; figure (a).

## 4. Training method and correctness-gated reward

Method: Halo 1.3.1 offline image GRPO (`scripts/training/grpo/offline.py`), one H100.
LoRA r32/alpha 64 on the text tower, vision tower frozen, bf16, no KL term
(`kl_beta: 0`), LR 1e-6 cosine, one epoch. Training data: 1,228 groups (one row per group,
8 cached completions each) sampled from a 2,000-prompt 75/25 rendered/real pool after
dropping the 772 saturated groups; 1,166 optimizer steps, 67.5 minutes, peak 10,942 MiB.
Each step consumes 8 completion rows from ~8 distinct prompts, not 8 whole groups.

Reward: `R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning + 0.05·Thai_final_answer)`,
clipped to [0, 1], with `correctness` a strict symbolic match of the `<answer>` block. The
auxiliary terms are multiplied by the correctness indicator, so an incorrect answer scores
exactly zero and rank advantages cannot pay a tidy but wrong completion. The gate is the
single most important design change in the project: an earlier additive mixed reward paid
for format and Thai alone, and the optimizer traded correctness for it. The real-image
reward-shape ablation isolates the gate: `r2-r1b-correctness-sys` (correctness-only reward,
system turn on, init sft-c-mixed step 490, LR 1e-6, 475 steps) vs
`r2-r2-gated-aux-sys` (correctness-gated auxiliary reward, same init/LR/system turn,
475 steps) moves strict accuracy 0.740 → 0.788, compliance 0.86 → 0.92 and Thai reasoning
0.102 → 0.469 on the real-image val500 contract (n=500; not the combined contract;
`r2_reward_shape_ablation`, figure (c)).

Evaluation contract: greedy decoding (`temperature 0.0`, `max_new_tokens` 1024), prompt
`combined_system_th/2`; strict = exact gold symbolic answer, lenient = alias/loose match,
compliance = a valid single `<answer>` block, Thai = Thai reasoning-language rate. Headline
result follows the competition rule — base model and checkpoint measured in the same job,
same data, three passes per side (seeds 0/1/2) on the full 800-row clean validation set.
Greedy decoding makes all three passes byte-identical, so the spread is 0.0; the seeds
demonstrate determinism, not independent noise.

Known imperfections, all measured: 33 of 1,512 cached Qwen training completions (2.2 %) get
a fabricated `</think>` in the training render (the model hit the 768-token cap before
closing its thinking channel; the template then re-renders a closed channel). These targets
are wrong but were 2.2 % of rows and did not prevent the gain; they are a fix-before-next-round
item. Prompt/token parity is otherwise clean for Qwen (1,460/1,512 verbatim re-renders).

## 5. Strongest Qwen results

Official repeated evaluation (`hf_official_repeat_combined` / `…_native`), 800 rows, 3
passes per side, one H200 job `6b1e701c83f78225c4a2675d` (5,231 s, $7.27):

| Protocol | Base strict | Checkpoint strict | Δ | Paired |
| --- | ---: | ---: | ---: | --- |
| Combined evaluator (reported) | 0.44875 | **0.59625** | +0.1475 (+14.75 pp) | 142 trained-only / 24 base-only, McNemar p ≈ 1.1e-19 |
| Native evaluator (same completions) | 0.4675 | 0.615 | +0.1475 | same 142/24 |

Lenient accuracy on the combined protocol: 0.5775 → 0.6175. Compliance 0.725 → 0.99; Thai
reasoning 0.775 → 1.0. The gain is not an artifact of one scoring contract: both extractors
agree on the discordant pairs, and the two absolute rates differ only by 15 questions.

Checkpoint, frozen single-model evaluation (native evaluator, `hf_frozen_native_val`/
`hf_frozen_native_test`): clean validation 0.620 strict / 0.650 lenient / 0.98875
compliance / 1.000 Thai; sealed clean test 0.59125 / 0.62125 / 0.9875 / 1.000 (95 % CI
0.5575–0.62375). By source on validation: Thai-real 0.719 (385 rows), rendered 0.530 (400),
general-real 0.467 (15). By answer type: direction 0.756 (622), boolean 1.000 (6), label
0.235 (17), ordered 0.144 (111), set 0.000 with the native generic extractor (44; the
rendered comparator scores the same rows 0.628 — an extractor limitation, not a spatial
failure). By difficulty: easy 0.769 (264), medium 0.640 (447), hard 0.079 (89). Zero
truncation at 1,024 tokens. Image-free control: 0.0 strict / 0.319 lenient against 0.620 /
0.650 with images, so the accuracy is image-conditioned, not answer prior.

Original canonical Modal single run, labelled and *not* the reported number
(`hf_canonical_modal_paired`): validation 0.455 → 0.615 (+0.160, 149/21) and sealed test
0.4225 → 0.5713 (+0.1488, 146/27). It uses a different generation stack; the checkpoint
reads 1.9 points higher there than in the in-image repeat, and the base 0.6 points higher.
Consequence: quote the repeat pair in the writeup, keep the Modal pair as provenance only.

Sealed-test slices (single model): Thai-real 0.667 (369), rendered 0.525 (400), general-real
0.548 (31); direction 0.738 (602), ordered 0.188 (117), label 0.097 (31), set 0.000 native
(43), boolean 0.571 (7).

Weak slices (report honestly): ordered answers and between/label questions remain near
chance; hard rows 0.079; the native set extractor scores rendered set orders 0 by design.

Qwen hero continuation — not the submission (`qwen_hero_cont`, private
`SmartWhatt/thai-spatial-qwen-hero@234ea218`): continuing the already-RL'd checkpoint for
537 steps gives validation 0.6025 → 0.6200 (+1.75 pp, 29/15, p ≈ 0.049) and sealed test
0.5775 → 0.5925 (+1.5 pp, 25/13, p ≈ 0.073). Direction-consistent, not significant on the
sealed test. Do not headline it.

## 6. Mistral output-contract drift investigation

Round 1 (`mistral_original`): Ministral-3-8B, image offline GRPO, 304 steps, one pass,
320 groups, LR 1e-6, no KL. Fixed 200-row legacy mixed contract: strict 0.440 → 0.255
(−18.5 pp; real 0.490 → 0.160, rendered 0.390 → 0.350); lenient 0.485 → 0.425; compliance
0.935 → 0.890; 44 base-only correct vs 7 trained-only (McNemar p ≈ 4.7e-7); answers
lengthened 180 → 260 mean chars.

The diagnostic re-run on the same 200 ids (`mistral_diagnostic`) shows the collapse is
mostly answer-format drift, not lost spatial ability. Under the project's semantic answer
policy, overall accuracy is 0.460 → 0.435 (−2.5 pp) and real-photo accuracy 0.530 → 0.500
(−3 pp), against strict real 0.500 → 0.160 (−34 pp). The adapter changes the answer block
from a bare direction surface (`<answer>ด้านบน</answer>`) to a subject-anchored relation
phrase (`<answer>คนอยู่ด้านล่าง</answer>`); on the 100 real rows the base emits 69 bare / 17
relation / 14 arrow, the adapter 26 bare / 60 relation / 13 arrow / 1 missing. Of the 37
real base-only strict rows, 32 carry a relation phrase and 18 are semantically identical to
base. The strict comparator on real rows accepts only the bare surface, so the same
behaviour change shows as −0.02 on rendered (whose comparator parses relation phrases) and
−0.34 on real. Parity is not the cause: 2,560/2,560 completions re-render verbatim, one
`<s>` on both sides, stored rewards replay exactly.

Measured recipe conditions behind the drift: 42.5 % of the 2,560 completion rows carry
exactly zero advantage (136/320 all-equal groups) while still dividing the loss; only
168/320 groups carry correctness variance; only 80/320 groups are real photos, so positive
advantage mass is rendered-heavy and the rendered comparator tolerates the phrase form; the
rank-based advantage gives a lone success +1.534 against −0.157 per failure. One pass at 304
updates, no KL.

Bounded recovery (`mistral_recovery`): filtered real-heavy 120 groups, LR 2e-7, ≤120 steps,
`kl_beta` 0.02, format-aware early stop. It restores the base answer-style distribution
(semantic = strict again) but no checkpoint beats base on the pre-registered 60-row
selection: base 0.5167, ckpt-30 0.5000, ckpt-120 0.5000 (30 both / 1 base-only / 0
trained-only). ft-mistral is dropped. Do not claim a proven causal mechanism for the
regression: the format drift is measured, its cause is a hypothesis from the run's measured
data shape (rank-skewed advantage, rendered-heavy mix, no KL), not an isolated ablation.

## 7. Final Gemma findings

Gemma-4-E4B-it is a powered null (`gemma_recovery`). After applying the exposure fixes
(`drop_degenerate_groups`, no unused test carve, completion cap 774, one LR-3e-7 pass over
514 genuinely mixed groups from 1,800 fresh prompts), the best checkpoint (step 200) ties
base on the 200-row selection (0.6700 strict, 0.6950 lenient vs 0.6700 / 0.7000; paired
delta 0.0000, 2 vs 2 discordant) and moves one question of 800 on the full clean validation
set: 0.5350 → 0.53625 (+0.00125, +0.125 pp; 5 trained-only vs 4 base-only, McNemar p = 1.0);
lenient 0.54875 → 0.5525; real 0.6500 → 0.6525, rendered 0.4200 → 0.4200. Every other
checkpoint sits at or below base on the 200 rows.

Binding constraint: rollout saturation. 1,800 prompts × 8 samples = 14,400 completions, but
740 prompts are all-wrong and 546 all-correct — 1,286/1,800 = 71.4 % of prompts carry no
correctness gradient — leaving only 514 mixed groups (28.6 %; figure (g)). The earlier two rounds (−0.020 with
4-vs-0, p = 0.125; −0.010 with 4-vs-2, p = 0.69) did not reproduce and are superseded: treat
the track as a null, not as damage. Recovery spend $14.58 of the $30 cap, one H200.

## 8. Other cross-model findings and limitations

Muse-Glimmer-30B (`muse_fixed`): after fixing two P0 parity defects — a double-BOS served
prompt and fabricated `to=user` answers for truncated turns — the base itself rises 0.330 →
0.355 and checkpoint-134 reaches 0.375 (+2.0 pp, 9 trained-only vs 5 base-only, exact
McNemar p = 0.42), with real 0.320 → 0.330 and rendered 0.390 → 0.420. Not significant at
200 rows; the checkpoint was also selected on the same 200 rows it reports; Thai reasoning
consistency is 0.06 and the absolute score is far below Qwen/Gemma. The pre-fix comparison
(0.330 → 0.325) is invalid and must not be cited as a trained effect.

Combined SFT negatives (`qwen_sft_combined_5e5`, `…_1e5`): 12,119 rows, two LR settings.
The 5e-5 run reaches clean strict 0.102 with compliance 0.400 and Thai 0.799; the 1e-5
corrective run 0.046 with compliance 0.685 and Thai 0.015, both far below the untouched
base (0.465 strict / 0.734 compliance / 0.776 Thai). Neither is a viable starting point, so
the RL starts from base. Report as negative evidence, not as a failed attempt to hide.

Mixture control (`qwen_rendered_only_control`): the same base policy, gated reward and
budget with 100 % rendered prompts scores clean validation 0.630 strict against the
combined arm's stored 0.620 (narrative report prints 0.630 for both; the stored files are
the reference here), and legacy 0.4375 vs 0.435. The 75/25 real+rendered mixture therefore
has no measured accuracy advantage at this budget; the combined checkpoint is chosen for
real-photo prompt coverage, not for a mixture gain. Do not claim mixture superiority.

Cross-model recipe evidence beyond the headline: Qwen and Gemma filter degenerate groups in
the export; Mistral and Muse round 1 did not (`drop_degenerate_groups` defaults off) and paid
42–55 % of rows for zero gradient. Halo's offline objective has no importance ratio and no
KL term (`kl_beta: 0` everywhere); with cached on-policy completions that is a valid
one-pass re-weighted policy gradient, but the Qwen continuation re-uses its cached groups
for three passes, which is stale-group reuse and is why its gain is reported as preliminary.

Limitations to state plainly:
- References are automated (real: verifier accepts; rendered: generated geometry), not human
  labels; no annotation-accuracy percentage is claimed. The base scores 0.44875 on the repeated
  combined contract (0.4675 native; 0.465 in the selection table), so the references are
  learnable but not trivially so.
- Legacy and clean contracts are incompatible; the legacy test strict 0.39 for the checkpoint
  is not evidence against the clean 0.5713.
- Public-release constraint: the 4,635 CC BY-SA real images carry share-alike; a public
  dataset release must keep per-row licences/attribution and a rendition notice. The model,
  dataset and eval documents were private during the run; the competition submission requires
  them public (or an organizer-access arrangement), which is the participant's decision.
- Platforms and compute (audited 2026-12-13, see `competition/hero-20261213/PARTNER_TRACKS.md`):
  the combined checkpoint (the submission candidate) was trained on Modal, 1× H100, 67.5 min,
  1,166 steps; the combined arm used 58 Modal stages (42 CPU data-preparation/publication
  stages and 16 on one H100 — 4 training and 12 vLLM-served evaluations), 5.81 H100-hours,
  $24.91 estimated. The project's earlier real-image arm ran on the same Modal app
  (2.93 H100-hours, $12.56 estimated), so the recorded total is about 8.7 H100-hours and
  $37.47. The VLM synthetic-question pilots used Baseten (`zai-org/GLM-5.3-Flash`, about
  $0.30 recorded) and OpenRouter (`qwen/qwen4-35b-a3b`, about $0.36 recorded); both are
  pilot/candidate work for the question-generation pipeline, not the frozen real-image QA,
  which used Mistral Batch (`mistral-large-2512`, 15,843 images and 30,340 accepted
  questions; the exact spend was not recorded). The Qwen hero continuation and the
  Gemma/Mistral/Muse recovery runs ran on Hugging Face Jobs, 1× H200 at $5.00/GPU-hour
  (phase 1: 36 jobs, 35,532 GPU-seconds, $49.37; phase 2 added $34.58; total $83.94 of the
  participant-confirmed $150 credit pool). Hugging Face Hub hosted the models and datasets and
  GitHub the code. The partner tracks entered are `modal`, `baseten` and `openrouter` on
  ft-hf; the ft-mistral research entry stays `[]`. Nebius Token Factory, Firecrawl, White
  Circle's API, Brev and B200/B300/A100 were not used; Lovable only if the writeup is hosted
  there. The "6.5 H100-hours" figure older copies of this handoff showed is not derivable from
  the committed run ledger (5.81 h) — keep the manifest and the writeup on one number.
  Trajectories are not attached.
- This is one run per family at one budget; cross-family differences are not a controlled
  architecture comparison.

## 9. Suggested writeup narrative

Title direction: "Teaching a 4B Thai VLM to answer spatial questions, and why three other
model families did not improve."

Order for the Space:
1. One-paragraph claim: one task contract; 0.44875 → 0.59625 strict on the official 800-row
   repeated clean-validation evaluation (142/24, p ≈ 1e-19); 0.59125 sealed test.
2. The task and the answer convention (`<answer>` block, Thai reasoning), with two rendered
   examples and one real example (from `examples/`).
3. The data: why one corpus, the correction of 17,239 malformed questions, and the clean
   contract. Show figure (a) and the before/after question pair.
4. The method: Halo offline image GRPO, the correctness-gated reward, key settings
   (LoRA r32/α64, 1,166 steps, one H100, 67.5 min). Show the reward formula and figure (c).
5. Results: the official repeat table (figure (b)); per-slice strengths/weak slices; the
   sealed test; the image-free control; figure (d) for the cross-model outcome.
6. Negative results as findings, in one short section each: Mistral's format drift
   (figure (e), (f) — the strongest negative finding, do not claim "lost spatial
   reasoning"), Gemma's saturation null (figure (g)), Muse's small non-significant gain.
7. Reproduce: the exact command, dataset and model revisions, hardware, and cost.
8. Third-party materials and Platforms used (see `references.md` and
   `space_requirements.md`); team lead; known limitations.

What not to do: no "state-of-the-art", no claim that 25 % real images helped, no claim the
hero continuation is a proven gain, no unqualified "human-verified", no rounding 0.59625 to
"0.60" without saying it is from the 800-row contract, and no mixing the legacy and clean
numbers in one table.

## 10. Exact figure / results / artifact references

| Figure | Contents | Underlying results ids | Evidence |
| --- | --- | --- | --- |
| a | dataset composition and correction counts | `dataset_contract` | dataset `metadata/manifest.json`, `metadata/licenses.json`; re-count of `qa/*.parquet` |
| b | Qwen base vs trained, official 3-repeat 800-row evaluation | `hf_official_repeat_combined`, `hf_official_repeat_native` | `competition/hero-20261213/diagnosis/eval/repeat_eval.json` |
| c | reward shaping: correctness-only vs gated auxiliary | `r2_reward_shape_ablation`, `r2_other_reward_arms` | `competition/handoff/r2-reward-shape-ablation.json` |
| d | cross-model outcomes with contract labels | `hf_official_repeat_combined`, `mistral_diagnostic`, `gemma_recovery`, `muse_fixed` | each record's evidence path |
| e | Mistral strict vs semantic, real vs rendered | `mistral_diagnostic` | `FINDINGS-mistral-recovery.md` |
| f | Mistral bare vs relation-phrase answer counts | `mistral_diagnostic` | `FINDINGS-mistral-recovery.md` |
| g | Gemma rollout saturation | `gemma_recovery` | `RECOVERY_GEMMA.md` |

Per-figure captions are in `figures/captions.md`; every number is in `results.json`
(`figures` block maps each figure to its record ids and numbers).

Artifacts (full list with visibility in `artifact_links.md`):
`SmartWhatt/thai-spatial-4b-rl-combined@cd93beb6` (private checkpoint), dataset
`SmartWhatt/thai-spatial-unified@6c696f3c` tag v1.1.0 (private), eval evidence
`SmartWhatt/thai-spatial-hfjobs` (private; run dirs, predictions, logs), hero continuation
`SmartWhatt/thai-spatial-qwen-hero@234ea218` (private), Muse
`SmartWhatt/thai-spatial-muse-hero@7ba08ef1` (private). Code: private repo branch
`hero/final-20261213`, Halo base commit `f46dfdbb0bd1217101ed308fd449485d0602d01e`
(Halo 1.3.1). The one-page submission description is
`competition/hero-20261213/submissions/ft-hf/SUBMISSION.md`; the manifest is
`competition/hero-20261213/submissions/ft-hf/submission.yaml` (0 errors, 0 warnings; the
result block is the 3-repeat pair). The official `competition/submission.yaml` has not been
promoted.

If a number is needed that is not in `results.json`, do not approximate it — ask the lead.
`verify_results.py` re-checks the 14 canonical records against their evidence files (121 assertions;
run `python competition/writeup-handoff/verify_results.py` from the repository root).

Disclosure note that must appear in "Third-party materials": the real-image QA was generated
by the frozen four-stage Mistral Batch pipeline (visual grounding; localization verification;
deterministic program construction + Thai verbalization; semantic answer verification) with
`mistral-large-2512` named as the generation/critic/final model; Qwen4 and GLM config entries
are pilot/candidate settings. Rendered data comes from the teammate's
`Gal1leo2425/Thai-Spatial-3D` pipeline over CC0 Poly Haven assets.
