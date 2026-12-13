# Learning curves (sampled every 100 steps)

Source logs: `${HALO_DATA_ROOT}/runs/corrected-20261213-grpo-base-gated/train-20261212T200128Z/train.log`,
`${HALO_DATA_ROOT}/runs/corrected-20261213-sft-combined/train-20261212T172751Z/train.log`,
`${HALO_DATA_ROOT}/runs/corrected-20261213-sft-combined-lr1e5/train-20261212T190221Z/train.log`.

![Learning curves](learning-curves.svg)

## Corrected combined GRPO (base start, gated reward)

| step | loss | grad_norm |
| ---: | ---: | ---: |
| 1 | 0.1039 | 0.2715 |
| 100 | -0.2876 | 0.2773 |
| 200 | 0.0487 | 0.1240 |
| 300 | 0.0172 | 0.2217 |
| 400 | -0.0418 | 0.1680 |
| 500 | -0.1414 | 0.2539 |
| 600 | 0.0687 | 0.2852 |
| 700 | -0.0592 | 0.5625 |
| 800 | 0.0001 | 0.2832 |
| 900 | -0.3054 | 0.3242 |
| 1000 | 0.0075 | 0.2812 |
| 1100 | -0.0135 | 0.4238 |
| 1166 | 0.0908 | 0.3457 |

## Combined SFT 5e-5 (negative evidence)

| step | loss | grad_norm |
| ---: | ---: | ---: |
| 1 | 1.2610 | 4.8750 |
| 200 | 0.0410 | 0.3320 |
| 400 | 0.1408 | 0.5664 |
| 600 | 0.0514 | 0.2793 |
| 800 | 0.0487 | 0.4785 |
| 1000 | 0.0432 | 0.4492 |
| 1200 | 0.3998 | 0.8086 |
| 1400 | 0.0225 | 0.4160 |
| 1440 | 0.0224 | 0.4766 |

## Combined SFT 1e-5 corrective (negative evidence)

| step | loss | grad_norm |
| ---: | ---: | ---: |
| 1 | 1.2610 | 4.8750 |
| 200 | 0.0594 | 0.6484 |
| 400 | 0.1489 | 0.9062 |
| 600 | 0.0604 | 0.5352 |
| 800 | 0.0668 | 0.6602 |
| 1000 | 0.0610 | 0.6797 |
| 1200 | 0.4121 | 1.3050 |
| 1400 | 0.0273 | 1.0310 |
| 1440 | 0.0241 | 0.6523 |
