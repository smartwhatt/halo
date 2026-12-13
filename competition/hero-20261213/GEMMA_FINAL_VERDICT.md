# Gemma finalization verdict

Status 2026-12-13 20:34 ICT. This finalization was read-only: no training job ran and
GPU spend was $0. Every number below is read from the recovery job's own uploaded report
and checked against the preserved evidence archive.

## Decision

ft-gemma is not submitted as a standalone track entry. The recovery is a powered null, the
shared writeup carries it as a negative finding, and the adapters, reports and evidence
stay preserved. No checkpoint was deleted. No skeleton manifest was prepared; the section
on a skeleton manifest lists what it would be missing.

## The measured result

The run is Halo offline GRPO on image rows: LoRA r32 / alpha 64, learning rate 3e-7, 514
optimizer steps, exactly one pass, with `drop_degenerate_groups: true` in the trainer and
`test_size` unset so no group is carved into an unscored split. The completion cap is 774
so the template's assistant opener and turn terminator cannot displace sampled tail tokens.

| Run fact | Value |
| --- | --- |
| Base model | `google/gemma-4-E4B-it`, revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |
| Base model access | Public, ungated, Apache-2.0 (checked on the Hub at 20:33 ICT) |
| Data | `SmartWhatt/thai-spatial-unified` v1.1.0, payload revision `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` |
| Prompts rolled out | 1,800 (500 real photo, 1,300 rendered) |
| Completions | 14,400 at 8 samples per prompt, 1,752,960 new tokens in 2,666.2 s (657.5 tok/s) |
| Reward-variance groups | 515; the mixed filter dropped 1 more, so 514 groups trained |
| Training | 514 steps in 1,852.5 s (3.52 s/step); loss 0.1522 to 0.00744 on the final step (run mean 0.009507) |
| Gradient norm | 0.1748 to 0.09277; every step finite |
| Checkpoints | 10, at steps 100, 150, 200, 250, 300, 350, 400, 450, 500, 514 |
| Evaluation | Greedy, 1,024 max new tokens, prompt `combined_system_th/2`, base and candidate in the same job |
| Selection set | First 200 rows of the clean-validation contract, all real photos |
| Confirmation set | All 800 clean-validation rows (400 real photo, 400 rendered); sealed test not run |

The group statistics explain the outcome. At eight samples per prompt, 546 of 1,800 groups
were all-correct, 740 were all-wrong and 514 were mixed. The rates are 30.33%, 41.11% and
28.56%.
The saturated share is 1,285 of 1,800 groups (71.4%), so most sampled prompts carry no
reward variance; 1,285 is the count the job's scoring stage reports, and it equals 1,800
minus the 515 variance groups. Mixed groups were 199 of 500 real prompts and 315 of 1,300
rendered prompts, 39.8% and 24.2%.

### Selection on the 200 rows

The base scores strict 0.6700 and lenient 0.6950. Step 200, the best checkpoint, ties
strict at 0.6700 and reads lenient 0.7000; the paired strict delta is 0.0000 with 2
candidate-only and 2 base-only questions. The other nine checkpoints sit between 0.6350 and
0.6600 strict, every one at or below the base.

| Step | Strict | Lenient | Paired delta | Candidate-only | Base-only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.6550 | 0.6850 | -0.0150 | 0 | 3 |
| 150 | 0.6550 | 0.6850 | -0.0150 | 1 | 4 |
| 200 | 0.6700 | 0.7000 | 0.0000 | 2 | 2 |
| 250 | 0.6450 | 0.6800 | -0.0250 | 0 | 5 |
| 300 | 0.6550 | 0.6900 | -0.0150 | 2 | 5 |
| 350 | 0.6450 | 0.6800 | -0.0250 | 0 | 5 |
| 400 | 0.6550 | 0.6950 | -0.0150 | 1 | 4 |
| 450 | 0.6350 | 0.6850 | -0.0350 | 0 | 7 |
| 500 | 0.6600 | 0.6900 | -0.0100 | 2 | 4 |
| 514 | 0.6600 | 0.6900 | -0.0100 | 1 | 3 |

### Confirmation on the 800 rows

| Source | Rows | Base strict | Step 200 strict | Paired delta | Candidate-only | Base-only | Lenient base to step 200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Real | 400 | 0.6500 | 0.6525 | +0.0025 | 3 | 2 | 0.6775 to 0.6850 |
| Rendered | 400 | 0.4200 | 0.4200 | 0.0000 | 2 | 2 | 0.4200 to 0.4200 |
| Overall | 800 | 0.5350 | 0.53625 | +0.00125 | 5 | 4 | 0.54875 to 0.5525 |

Overall that is one question of 800 (429 against 428 correct), with 424 questions correct
on both sides. The discordance is 5 against 4, McNemar chi-square 0.00, exact sign-test
p = 1.0. A paired Wald 95% interval from those counts is about -0.6 to +0.9 percentage
points; the interval is derived here from the discordant counts and is not in the job
report. Compliance reads 0.9975 to 0.99625 and Thai reasoning consistency 1.0 on both
sides; truncation is 0.

Two readings are consistent with the data and this verdict does not choose between them:
(a) a single low-rate pass over about 500 mixed groups carries too little signal on a pool
where 71.4% of groups have no variance; (b) the objective fits the training completions
(loss 0.152 to 0.0074) without generalizing to held-out questions. The earlier slight
negatives did not reproduce, so the prior rounds stand as null results.

The job's report also carries `beats_base: true` and `decision: "positive"`. Those are
mechanical sign checks on a nonzero point delta of +0.00125. They are not a statistical
finding, and no writeup text should quote them as one.

### Earlier rounds, for context

Round 1 (600 prompts, 154 groups, 146 steps, LR 1e-6) read base 0.670 to trained 0.650 on
the 200-row selection, a paired -0.020 with 4 base-only and 0 candidate-only questions.
The retry (800 prompts, 215 groups, 204 steps) read 0.670 to 0.660, a paired -0.010 with 4
base-only and 2 candidate-only. The retry unpacked a code bundle from `HEAD` before its
runner commit landed, so it ran at LR 1e-6 with final-checkpoint evaluation; the authorized
LR 5e-7 selection contract was not exercised. `GEMMA_FEASIBILITY.md` records that caveat.
The powered recovery supersedes both rounds for the decision.

### Cost and artifacts

The recovery used four jobs, 10,493 job seconds (2.91 H200-hours) and $14.58 of its $30
cap. The full track used ten jobs over 5.24 H200-hours, $11.66 in phase 1 plus $14.58 in
recovery, for a recorded cost of $26.24. This finalization used $0.

| Artifact | Size | Location |
| --- | ---: | --- |
| Recovery report | 150,132 B | `gemma/recovery/gemma-recovery-1/recovery_report.json` |
| Recovery summary | 19,177 B | `gemma/recovery/gemma-recovery-1/recovery_summary.json` |
| Evidence archive, 52 files | 1,748,248 B | `gemma/recovery/gemma-recovery-1/recovery_evidence.tar.gz` |
| Training log | 863,127 B | `gemma/recovery/gemma-recovery-1/train.log` |
| Adapters for steps 100 to 500 | 139,603,320 B each | `gemma/recovery/gemma-recovery-1/checkpoints/step-XXXX/` |
| Final adapter, step 514, with processor files | 225,516,856 B | `gemma/recovery/gemma-recovery-1/trained_bundle.tar.gz` |

All of these are in the private dataset repository `SmartWhatt/thai-spatial-hfjobs`.
Nothing was published: `SmartWhatt/thai-spatial-gemma-hero` returns HTTP 404, and the
recovery ledger records `published: false`.

`RECOVERY_GEMMA.md` says every checkpoint adapter is under `checkpoints/step-XXXX/`. That
holds for steps 100 to 500. The runner packs the final adapter into the bundle instead of
uploading a step directory, so step 514 has no directory of its own. I checked this on the
Hub: `step-0514` returns 404. The bundle's `adapter_model.safetensors` has sha256
`71b67fbd...`, which differs from every per-step upload, and the runner passes its last
checkpoint to the bundle, so the bundle holds step 514.

## Eligibility reading

The model side is clear. `ft-gemma` is the post-training track for the Gemma family, and
its partner is Google DeepMind (`README.md:124`). The base checkpoint
`google/gemma-4-E4B-it` is the dense member of the supported `gemma4` class, public,
ungated and Apache-2.0 at the revision above. `GEMMA_FEASIBILITY.md` records the desk
check that the track follows the family and that E4B carries the same `model_type` as the
matrix row.

The result side is eligible in principle. No official text the team read disqualifies a
submission whose trained model does not beat its base. `OFFICIAL_REQUIREMENTS.md:58-64`
records that reading, with the Terms among its sources, and a negative-result entry is
eligible but unlikely to place. The official texts do not create a category where a null
is judged as a result. The post-training description asks for a model that "gets measurably
better at something useful" (`README.md:132`), and judging ranks results.

A standalone ft-gemma entry would need all of the following before the cutoff:

1. Its own public-fork branch with a filled `competition/submission.yaml` and
   `competition/SUBMISSION.md`, and `final_review: true` (`README.md:266`, template
   lines 132 to 136).
2. A base-versus-trained result measured in the same job, with the same seed and data, at
   least three times each (`AGENTS.md:78`, template line 76), with `repeats: 3` in the
   manifest.
3. A public model repository with a competition model card (`AGENTS.md:137`; Notion lines
   6 and 47).
4. Public training data and public eval data (`README.md:132`; Notion line 6).
5. A public writeup, open without sign-in, covering method, results, reproduce steps,
   third-party materials, the team lead and "Platforms used" (Notion lines 44 and 50 to 61).
6. An X post that links the writeup, in `finetune.post` (Notion line 45; template section 5).
7. One eval command that scores the base and the trained model on the same data
   (template section 5).

The gaps today are concrete:

1. Repeats. One greedy pass exists per side on the 800 rows. Greedy decoding makes a repeat
   reproducible in principle, but no second and third measurement exist, and the rule asks
   for measurements, not an argument that they would match. A compliant Gemma result needs
   a new GPU job. The recovery's 800-row passes took 431 s for the base and 667 s for step
   200, so three passes per side is about an hour of generation before model loads and data
   setup. The job would take new GPU time, and it sits on the critical path to the deadline.
2. Public model. The best adapter (step 200) is preserved privately; no public repository or
   model card exists.
3. Public data. `SmartWhatt/thai-spatial-unified` reports `private: true` on the Hub, and the
   eval documents are private too. The same publication work is a prerequisite for the ft-hf
   entry; a Gemma entry would still need its own model repository and its own card.
4. Writeup, X post and public-fork branch. None exist for Gemma.
5. Deadline. The cutoff is 2026-12-14 14:59 ICT, 18 h 25 min after the 20:34 ICT check.

The only rule-based reason to enter is that a negative result is eligible, and eligibility
is not the binding constraint. The binding constraint is the repeat rule, which needs new
GPU time, plus the publication surface above.

## Recommendation

Do not submit ft-gemma standalone. Preserve it as a finding in the shared writeup, and do
not prepare a skeleton manifest.

1. The manifest cannot claim `repeats: 3` from the data that exists, and a number that was
   not measured cannot go in the file (`AGENTS.md:78`). A skeleton with `pending` in
   `result` is not a submission; it is a file the judges cannot score.
2. The track expects measurable improvement and ranks results. A null entry is judged
   against that criterion, so it is unlikely to place, and the official texts give it no
   separate credit.
3. The team has earmarked ft-mistral as its negative-result entry
   (`OFFICIAL_REQUIREMENTS.md:63-64`); whether that entry is finally submitted is the lead's
   call, and this verdict does not depend on it. A second null on the same task contract
   adds no new result category.
4. A second entry needs its own model repository, public-fork branch, manifest, one-page
   description, writeup section and X post. Those hours compete with the ft-hf entry. It is
   the only measured gain: base 0.44875 to trained 0.59625, paired +0.1475, 142 against 24
   discordant questions, exact p about 1.1e-19, three byte-identical passes per side. That
   entry is not judge-ready yet. Its model and eval data are private, `writeup` is empty and
   `final_review` is false (`submissions/ft-hf/submission.yaml` lines 100, 117, 134 and
   141), and a private model or dataset is judged as missing (`AGENTS.md:137`).
5. The finding has a better home in the writeup. It supports the shared method and
   evaluation contract, and it shows the negative result was measured rather than dropped.

The verdict reverses only if the participant decides a second track entry justifies the
hours and authorizes a new three-pass-per-side job plus a public Gemma adapter repository,
or if the organizers state that a null result is judged as a result in its own category.
Neither holds at 20:34 ICT on 2026-12-13.

## Writeup handoff

### One-line claim

> A powered null on Gemma 4 E4B: one conservative offline-GRPO pass over 514
> mixed-correctness Thai image groups left strict spatial accuracy at the base model's level
> (0.5350 to 0.5363 on 800 clean-validation questions, 5 candidate-only against 4 base-only,
> exact McNemar p = 1.0), with 71.4% of groups carrying no reward variance at eight samples.

### Place and frame

Put it in a subsection of the results after the submitted result, titled "A negative result
on Gemma 4 E4B" or "What did not work". Label it as an experiment outside the submission,
rather than as a second result. Use the same contract names as the ft-hf result (clean
combined validation, strict symbolic accuracy, gated auxiliary reward) so a reader sees
that one contract was applied to two bases.

### Pasteable text

> We applied the same contract to Gemma 4 E4B (`google/gemma-4-E4B-it`, revision
> `4ecc2ba6`). Its untouched base is stronger than Qwen3.5-4B on these questions: 0.670
> strict on the 200-question selection and 0.535 on the full 800-question clean-validation
> set. One conservative Halo offline-GRPO pass did not move it. The run drew 14,400 fresh
> completions from 1,800 prompts from the frozen 2,000-prompt pool and kept the 514 groups
> whose eight samples mixed correct and wrong answers. It trained those groups with LoRA
> r32 / alpha 64 at a learning rate of 3e-7 for 514 steps, exactly one pass, with no KL term.
> The selected checkpoint (step 200, chosen on the 200-question selection) reads 0.5363 on
> the 800 questions against the base's 0.5350, one question of 800, with 5 candidate-only
> and 4 base-only questions (exact McNemar p = 1.0); the lenient score reads 0.5525 against
> 0.54875. The best of the ten checkpoints on the 200-question selection tied the base at
> 0.670, and the other nine read 0.635 to 0.660.
>
> The limiting factor is saturation. Eight samples left 546 of the 1,800 prompts all-correct
> (30.3%) and 740 all-wrong (41.1%), so 71.4% of groups carried no reward variance and the
> optimizer received about 500 mixed groups. The training loss fell from 0.152 to 0.0074
> while held-out accuracy stayed flat, which fits either too little signal or a fit to the
> sampled completions; we do not choose between those readings. We report this as a null
> and did not scale the recipe beyond one pass. It bounds a single low-rate direct-RL pass
> on a saturated base; it does not say a larger, KL-anchored or SFT-warm-started round could
> not help. The Gemma adapters and evaluation records are retained internally and are not
> part of this submission.

### Numbers the handoff may quote

| Item | Value |
| --- | --- |
| Base model | `google/gemma-4-E4B-it` revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, Apache-2.0 |
| Data | `SmartWhatt/thai-spatial-unified` v1.1.0, revision `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` |
| Rollouts | 1,800 prompts, 14,400 completions, 515 variance groups, 514 trained |
| Saturation | 546 all-correct (30.3%), 740 all-wrong (41.1%), 514 mixed (28.6%); 71.4% of groups carry no variance |
| Training | LoRA r32 / alpha 64, LR 3e-7, 514 steps, one pass, 1,852.5 s |
| Selection, 200 rows | Base strict 0.6700, lenient 0.6950; step 200 strict 0.6700, lenient 0.7000; 2 against 2 |
| Confirmation, 800 rows | Base strict 0.5350, lenient 0.54875; step 200 strict 0.53625, lenient 0.5525; +0.00125 and +0.00375 |
| Discordance | 5 candidate-only, 4 base-only, 424 both correct; McNemar chi-square 0.00, exact p = 1.0 |
| Split | Real 400: 0.6500 to 0.6525; rendered 400: 0.4200 to 0.4200 |
| Evaluation conditions | Greedy, 1,024 max new tokens, prompt `combined_system_th/2`, base and candidate in one job |
| Compute and cost | Recovery: 4 HF Jobs H200 jobs, 2.91 GPU-hours, $14.58; full track 5.24 GPU-hours, $26.24 |
| Artifacts | Report, summary, evidence archive, train log, nine intermediate adapters and the step-514 bundle, all private |

### Do not claim

- Do not write that Gemma improved, that it "beats the base", or that the +0.00125 is a gain.
- Do not quote the job's `beats_base: true` or `decision: "positive"` fields.
- Do not say three repeats exist; one pass per side exists.
- Do not present the 200-row selection as an independent result; it is a subset of the same
  800 rows and it selected the checkpoint.
- Do not imply the sealed clean test was used; it was not.
- Do not imply the Gemma adapter is part of the submitted model or published.
- Do not report the earlier -0.020 and -0.010 rounds as regression evidence. Both are
  within noise, and the retry ran at a different learning rate than its authorized contract.

### Disclosure

Add Hugging Face Jobs to the writeup's "Platforms used" section for this round: 4 H200
jobs, 2.91 GPU-hours, $14.58 recorded cost. The partner platform list does not change;
`partner_tracks` stays as it is for the submission. Third-party materials are already
required for the ft-hf result and cover this round too: Gemma 4 E4B at the Apache-2.0
revision above, and `SmartWhatt/thai-spatial-unified` v1.1.0 at the revision above. If the
dataset release is published for the submission, cite that public revision in both places.

### Keep out of competition/SUBMISSION.md

Do not put these numbers in `competition/SUBMISSION.md`. That file may repeat only numbers
the manifest holds, and the ft-hf manifest holds only the ft-hf result. The writeup is the
right place for the Gemma finding.

## What a skeleton manifest would be missing

No skeleton was prepared. If the lead overrides this verdict, a file would need, at minimum:

1. A three-pass-per-side base and trained measurement on the same 800 rows in one job, with
   the seeds and the per-pass values.
2. A public adapter repository, model card, base revision and dataset revision.
3. A public eval command that runs from a clean checkout on the public Halo image, against
   public eval data, with no token.
4. A public dataset release with per-row licences, or the licensed release the ft-hf entry
   needs anyway.
5. A writeup section, an X post address and a public-fork branch with its own manifest,
   `SUBMISSION.md` and `final_review: true`.
6. The held-out check the judges run for fresh items, which needs the public eval data first.

## Preservation and verification

Nothing was deleted or republished in this finalization. The Git branches `recovery/gemma`,
`hero/gemma` and `final/gemma` remain, the worktrees `.worktrees/recovery-gemma`,
`.worktrees/gemma` and `.worktrees/final-gemma` remain, and the private Hub artifacts in
section 1 remain at the paths and sizes shown. I downloaded copies of the report, summary,
evidence archive and adapter bundle to `/tmp/gemma-verify/` for checking only.

Verification method: I downloaded the job's uploaded `recovery_report.json`,
`recovery_summary.json`, `recovery_evidence.tar.gz` and `trained_bundle.tar.gz` from
`SmartWhatt/thai-spatial-hfjobs`, read the numbers in this file from them, and cross-checked
the summary against the evidence archive's metrics files, the group histogram against
1,800 groups, the per-source counts against the 800 rows, and the paired counts against the
per-source tables. I did not recompute scores from the raw predictions: the eval manifests
are private and the metrics files are the job's own scored output. I checked the model's
gating and licence through the Hub API, the dataset's visibility flag through the Hub API,
and the absence of a published Gemma repository through the Hub API.

## Sources

- `competition/hero-20261213/diagnosis/recovery/gemma/RECOVERY_GEMMA.md`
- `competition/hero-20261213/diagnosis/recovery/gemma/ledger.json`
- `competition/hero-20261213/GEMMA_FEASIBILITY.md`
- `competition/hero-20261213/ledger/gemma.json`
- `competition/hero-20261213/DIAGNOSIS_AND_RECOVERY.md`
- `competition/hero-20261213/OFFICIAL_REQUIREMENTS.md`, lines 58 to 64
- `competition/hero-20261213/OFFICIAL_NOTION_TEXT.txt`, lines 6, 23 to 27, 41 to 50, 59 to 61
- `README.md`, lines 121 to 136 and 265 to 276
- `AGENTS.md`, lines 78 and 137
- `competition/submission.yaml`, lines 76 and 130 to 141
- `competition/hero-20261213/submissions/ft-hf/submission.yaml`
- Job report and archives: `hf://datasets/SmartWhatt/thai-spatial-hfjobs/gemma/recovery/gemma-recovery-1/`
