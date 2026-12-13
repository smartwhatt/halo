# Figure captions

Each caption is written to be pasted under its figure in the Space (or shortened). The
files are SVG (editable text) and PNG (150 dpi). Underlying numbers: `../results.json`
(`figures` block maps each figure to its result-record ids). Percentage-point changes are
written "pp"; a change from 0.44875 to 0.59625 is +14.75 pp, not "14.75 %".

## a — `a_dataset_composition.svg` / `.png`

Dataset v1.1.0 (`SmartWhatt/thai-spatial-unified` @ `6c696f3c`, tag v1.1.0): 65,843 images
(15,843 real photographs + 50,000 rendered scenes) and 130,338 QA rows (train 114,927, val
7,772, test 7,639). The correction repaired 17,239 real questions — 16,737 direction, 481
label, 21 ordered — and 36 rows are quarantined. Images: 50,403 CC0 (all 50,000 rendered
plus 403 real), 100 public domain, 10,705 CC BY, 4,635 CC BY-SA. Counts re-counted from the
pinned release metadata and QA tables. Record: `dataset_contract`.

## b — `b_qwen_official_repeat.svg` / `.png`

Qwen3.5-4B base vs the combined checkpoint on the official 3-repeat evaluation: 800 rows
(400 real + 400 rendered), greedy, three passes per side in one H200 job, passes
byte-identical. Combined evaluator: strict 0.44875 → 0.59625 (+14.75 pp), lenient 0.5775 →
0.6175; 142 questions won vs 24 lost, McNemar p ≈ 1.1e-19. Native evaluator on the same
completions: strict 0.4675 → 0.615, lenient 0.63375 → 0.64375. Records:
`hf_official_repeat_combined`, `hf_official_repeat_native`.

## c — `c_reward_shaping.svg` / `.png`

Reward-shape ablation on the real-image 500-row contract (**not** the combined contract).
Correctness-only reward (`r2-r1b-correctness-sys`) vs correctness-gated auxiliary reward
(`r2-r2-gated-aux-sys`), same init (sft-c-mixed step 490), same LR 1e-6 and same system
turn, 475 steps each: strict 0.740 → 0.788, format compliance 0.86 → 0.92, Thai reasoning
0.102 → 0.469. The sft-c-mixed init scores 0.454 / 0.504 / 0.260 on the same rows. Records:
`r2_reward_shape_ablation`, `r2_other_reward_arms`.

## d — `d_cross_model_outcomes.svg` / `.png`

Base → trained strict accuracy per family, each on its own contract (only the direction of
change is comparable): Qwen clean 800 combined harness 0.44875 → 0.59625; Ministral legacy
200 0.445 → 0.265; Gemma clean 800 native 0.535 → 0.53625; Muse clean 200 native 0.355 →
0.375. Records: `hf_official_repeat_combined`, `mistral_diagnostic`, `gemma_recovery`,
`muse_fixed`.

## e — `e_mistral_strict_semantic.svg` / `.png`

Mistral round-1 adapter, 200-row legacy contract. Strict accuracy falls 0.445 → 0.265
overall and 0.500 → 0.160 on real photos, but the semantic answer policy falls only
0.460 → 0.435 and 0.530 → 0.500; rendered is flat (strict 0.390 → 0.370, semantic
0.390 → 0.370). Interpretation: the strict real-slice collapse is mostly answer-form
rejection, not lost spatial ability. Record: `mistral_diagnostic`.

## f — `f_mistral_answer_form.svg` / `.png`

Answer-block form on the 100 real rows: base 69 bare/short, 17 relation phrase, 14 arrow,
0 missing; round-1 adapter 26 bare/short, 60 relation phrase, 13 arrow, 1 missing. Of the 37
real base-only strict rows, 32 carry a relation phrase and 18 are semantically identical to
base (3 genuine flips, 2 lost blocks). Record: `mistral_diagnostic`.

## g — `g_gemma_saturation.svg` / `.png`

Gemma-4-E4B rollout saturation: 1,800 prompts × 8 samples = 14,400 completions. 740
prompts are all-wrong (41.1 %), 546 all-correct (30.3 %), and only 514 are mixed (28.6 %);
1,286/1,800 = 71.4 % carry no correctness gradient. This is why the 514-step, LR 3e-7
recovery pass is a null and why more steps on this pool cannot add signal. Record:
`gemma_recovery`.

## Regenerating

`generate_figures.py` in this directory regenerates all seven figures from the same values recorded in
`results.json`:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with matplotlib python \
  competition/writeup-handoff/figures/generate_figures.py
```

The script writes both `.svg` and `.png`; it has no GPU or network dependency.
