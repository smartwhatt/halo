# References

Links are grouped by what the writeup needs them for. Some point at repositories that were
private during the competition; a private link is marked **(private at run time)** and will
404 until the participant publishes it. The writeup must link only what is public by the
cutoff.

## Official competition instructions

| Item | Link |
| --- | --- |
| Notion, "How to submit" (writeup, manifest, deadline) | <https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8> |
| Competition Terms (binding) | <https://whitecircle.com/halo/competition/terms.md> |
| Halo repository (competition branch) | <https://github.com/whitecircle/halo/tree/competition> |
| Competition setup script | <https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh> |
| Official submission manifest template | `competition/submission.yaml` on the `competition` branch (fetched copy in the private repo is at `halo/competition`) |
| Official repeat rule helper | `competition/relaxed_repeats.py` on the `competition` branch; does not apply to `ft-*`, see `competition/hero-20261213/diagnosis/eval/REPEAT_EVAL.md` |
| Save the parsed official page locally | `competition/hero-20261213/OFFICIAL_NOTION_TEXT.txt`; checklist `competition/hero-20261213/OFFICIAL_REQUIREMENTS.md` |

## Halo documentation used directly

| Doc | Why |
| --- | --- |
| `AGENTS.md` (competition branch) | competition rules, manifest rules, writeup requirements |
| `README.md` (competition branch) | tracks, submission rules, measuring an optimization |
| `human-docs/quickstart.md` | first run / image use |
| `human-docs/choosing-a-method.md` | SFT vs offline GRPO choice for image data |
| `human-docs/training-methods/offline-grpo.md` | offline image GRPO contract |
| `human-docs/rollout-servers.md` | vLLM serving for rollouts |
| `human-docs/modal.md`, `human-docs/huggingface-jobs.md` | the two compute providers used |
| `agent-docs/training-methods/grpo/offline.md` | offline GRPO objective and rows |
| `agent-docs/training-methods/grpo/rewards/` | reward configuration |
| `agent-docs/models/README.md` | model-family compatibility matrix |
| `agent-docs/reference/checkpoints.md` | resume/merge rules used by the run scripts |
| `agent-docs/data/dataset-formats.md` | row format for image offline GRPO |

The writeup does not need to link every Halo doc; reproduce commands cite the relevant ones.

## Code and configs referenced by the results

| Item | Path |
| --- | --- |
| Offline image GRPO entry point | `scripts/training/grpo/offline.py` |
| Adapter merge for serving | `scripts/after_training/merge_peft_adapters.py --streaming` |
| Training recipe (reconstructed runtime YAML) | `competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` |
| Reproduce chain | `competition/hero-20261213/submissions/ft-hf/reproduce.sh`, `reproduce.md`, `repro/` |
| Official repeat harness | `competition/hero-20261213/repro/repeat_job.py`, `repro_common.py` (commit `fd503802`) |
| Combined evaluator / scoring | `projects/thai_spatial/scripts/evaluate_combined.py`, `projects/thai_spatial/thai_spatial/evaluation/` |
| Eval prompt and config | `projects/thai_spatial/configs/eval/combined.yaml`, prompt `combined_system_th/2` |
| Gated reward config | `projects/thai_spatial/configs/rl/rewards_gated_auxiliary.yaml` |
| RL data build | `projects/thai_spatial/scripts/build_corrected_dataset.py`, `build_clean_eval.py`, `prepare_combined_posttrain.py`, `build_combined_grpo_rows.py` |
| Repeat-eval evidence | `competition/hero-20261213/diagnosis/eval/repeat_eval.json` |

## Base models (third-party materials)

| Model | Revision | Licence | Link |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` (the submitted base) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Apache-2.0 | <https://huggingface.co/Qwen/Qwen3.5-4B> |
| `google/gemma-4-E4B-it` | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | Gemma licence | <https://huggingface.co/google/gemma-4-E4B-it> |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | not pinned in any run artifact (record this gap if listing revisions) | Mistral licence | <https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16> |
| `meta-models/Muse-Glimmer-30B` | `1297fd7dfeac4598948a5d15886968435c81c2b7` | per model card | <https://huggingface.co/meta-models/Muse-Glimmer-30B> |

## Datasets and data sources

| Material | Revision | Licence | Link / note |
| --- | --- | --- | --- |
| `SmartWhatt/thai-spatial-unified` (the training/eval dataset) | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5`, tag `v1.1.0` | per-row image licences; package `other` | <https://huggingface.co/datasets/SmartWhatt/thai-spatial-unified> **(private at run time; must be public at submission)** |
| `SmartWhatt/thai-spatial-real-frozen` (real partition source) | `0262f5c14eed9ffda4d4656513187aa7a73d41f9` | per-row; CC0/PD/CC BY/CC BY-SA mix | <https://huggingface.co/datasets/SmartWhatt/thai-spatial-real-frozen> **(private at run time)** |
| `Gal1leo2425/Thai-Spatial-3D` (rendered partition source) | `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` | CC0 (renders; Poly Haven assets CC0) | <https://huggingface.co/datasets/Gal1leo2425/Thai-Spatial-3D> (public) |
| Real photographs: Wikimedia Commons | — | per image | <https://commons.wikimedia.org> |
| Real photographs: YFCC100M | — | per image (Flickr CC) | <https://multimediacommons.wordpress.com/yfcc100m-workshop/> |
| Real photographs: iNaturalist | — | per image (CC) | <https://www.inaturalist.org> |
| Real photographs: Openverse | — | per image (CC) | <https://openverse.org> |
| Real photographs: Open Images | — | per image (CC) | <https://storage.googleapis.com/openimages/web/index.html> |
| Poly Haven (CC0 models, HDRIs, textures) | — | CC0 | <https://polyhaven.com/license> |
| Rendered QA generation | — | — | Blender/Cycles scenes from Poly Haven assets; partition credit `Gal1leo2425/Thai-Spatial-3D` |
| Real-image QA generation | — | Mistral Batch terms apply | Mistral Batch / Mistral API; generation, critic and final-generation model `mistral-large-2512`; Qwen4/GLM entries in the generation config are pilot/candidate settings |

Licence texts: CC0 <https://creativecommons.org/publicdomain/zero/1.0/>,
CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>,
CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>. The real partition uses
several CC BY and CC BY-SA versions (2.0/2.5/3.0/4.0); the per-row licence fields are
authoritative.

## Trained artifacts

| Artifact | Revision | Link |
| --- | --- | --- |
| Selected Qwen checkpoint | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | <https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-combined> **(private at run time; must be public at submission)** |
| Qwen hero continuation | `234ea21849c925dff300c0df0d8506a8734187a6` | <https://huggingface.co/SmartWhatt/thai-spatial-qwen-hero> (private, not the submission) |
| Muse fixed-path adapter | `7ba08ef1122cd95823907d1129df348e6e25858e` | <https://huggingface.co/SmartWhatt/thai-spatial-muse-hero> (private, not competitive) |
| Run artifacts, predictions, logs | `SmartWhatt/thai-spatial-hfjobs` branch `main` | <https://huggingface.co/datasets/SmartWhatt/thai-spatial-hfjobs> (private) |

The writeup should link the public model and dataset cards, not the private ones. If a release
keeps the CC BY-SA subset private, say so and describe the access arrangement.
