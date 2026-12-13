"""Generate the writeup handoff figures (SVG + PNG).

Every value plotted here is copied from the corresponding record in
competition/writeup-handoff/results.json (the record id is named in figures/captions.md).
Regenerate with:
  UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with matplotlib python generate_figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
})

BLUE = "#2a5d9f"
ORANGE = "#c4651a"
GREEN = "#2f7a4d"
RED = "#a83232"
GREY = "#8a8a8a"
LIGHT = "#c9d6e6"


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- (a) dataset
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))

ax = axes[0, 0]
parts = ["real", "rendered"]
vals = [15843, 50000]
bars = ax.barh(parts, vals, color=[BLUE, ORANGE], height=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_width() + 800, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=9)
ax.set_xlim(0, 62000)
ax.set_title("Images: 65,843 (real 15,843 / rendered 50,000)")
ax.set_xlabel("images")

ax = axes[0, 1]
splits = ["train", "val", "test"]
real = np.array([24927, 2772, 2639])
rendered = np.array([90000, 5000, 5000])
x = np.arange(3)
ax.bar(x, real, color=BLUE, label="real QA", width=0.55)
ax.bar(x, rendered, bottom=real, color=ORANGE, label="rendered QA", width=0.55)
for i in range(3):
    ax.text(i, real[i] + rendered[i] + 2500, f"{(real[i] + rendered[i]):,}", ha="center", fontsize=9)
ax.set_xticks(x, splits)
ax.set_ylim(0, 125000)
ax.set_title("QA: 130,338 (train 114,927 / val 7,772 / test 7,639)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_ylabel("QA rows")

ax = axes[1, 0]
classes = ["direction", "label", "ordered"]
counts = [16737, 481, 21]
bars = ax.barh(classes, counts, color=[BLUE, ORANGE, GREEN], height=0.55)
for b, v in zip(bars, counts):
    ax.text(b.get_width() + 250, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=9)
ax.set_xlim(0, 19000)
ax.set_title("Repaired questions: 17,239 (plus 36 quarantined)")
ax.set_xlabel("rows repaired from yes/no phrasing")

ax = axes[1, 1]
lic = ["CC0 1.0", "Public domain", "CC BY", "CC BY-SA"]
lc = [50403, 100, 10705, 4635]
bars = ax.barh(lic, lc, color=[GREEN, GREY, BLUE, RED], height=0.55)
for b, v in zip(bars, lc):
    ax.text(b.get_width() + 600, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=9)
ax.set_xlim(0, 58000)
ax.set_title("Image licences (CC0 includes 50,000 rendered)")
ax.set_xlabel("images")

fig.suptitle("Dataset v1.1.0 (SmartWhatt/thai-spatial-unified @6c696f3c), counts re-counted from the release", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.95])
save(fig, "a_dataset_composition")

# ---------------------------------------------------------------- (b) Qwen repeat
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
proto = [
    ("combined evaluator (reported)", 0.44875, 0.59625, 0.5775, 0.6175, "+14.75 pp strict; 142/24; p = 1.1e-19"),
    ("native evaluator (same completions)", 0.4675, 0.615, 0.63375, 0.64375, "+14.75 pp strict; 142/24; p = 1.1e-19"),
]
for ax, (name, bs, ts, bl, tl, note) in zip(axes, proto):
    xs = np.arange(2)
    ax.bar(xs, [bs, ts], width=0.5, color=[LIGHT, BLUE])
    ax.plot(xs, [bl, tl], "o", color="black", ms=5)
    for xi, v in zip(xs, [bs, ts]):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5)
    for xi, v in zip(xs, [bl, tl]):
        ax.text(xi + 0.10, v, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xticks(xs, ["base", "checkpoint"])
    ax.set_title(name, fontsize=9)
axes[0].set_ylabel("accuracy (fraction of 800)")
axes[0].set_ylim(0.35, 0.75)
fig.suptitle("Qwen3.5-4B: base vs combined checkpoint, official 3-repeat evaluation, 800 rows (400 real + 400 rendered)", fontsize=9.5)
fig.text(0.5, -0.03, "Bars = strict, dots = lenient; paired 142 trained-only / 24 base-only on both extractors, McNemar p = 1.1e-19; n = 800. Three greedy passes per side are byte-identical.", ha="center", fontsize=7.6)
fig.tight_layout(rect=[0, 0, 1, 0.93])
save(fig, "b_qwen_official_repeat")

# ---------------------------------------------------------------- (c) reward shaping
fig, ax = plt.subplots(figsize=(7.8, 3.8))
arms = ["sft-c-mixed\ninit (reference)", "correctness-only\nreward", "correctness-gated\nauxiliary reward"]
strict = [0.454, 0.740, 0.788]
compliance = [0.504, 0.860, 0.920]
thai = [0.2597, 0.1019, 0.4686]
x = np.arange(len(arms))
w = 0.26
ax.bar(x - w, strict, w, color=BLUE, label="strict accuracy")
ax.bar(x, compliance, w, color=ORANGE, label="format compliance")
ax.bar(x + w, thai, w, color=GREEN, label="Thai reasoning")
for xi, s, c, t in zip(x, strict, compliance, thai):
    ax.text(xi - w, s + 0.02, f"{s:.3f}", ha="center", fontsize=7.5)
    ax.text(xi, c + 0.02, f"{c:.3f}", ha="center", fontsize=7.5)
    ax.text(xi + w, t + 0.02, f"{t:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(x, arms, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("rate (500-row real-image val500)")
ax.set_title("Reward-shape ablation: correctness-only vs correctness-gated auxiliary\n(same init sft-c-mixed step 490, LR 1e-6, system turn on, 475 steps each)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.01, -0.02, "Real-image contract (val500), not the combined clean contract. A correctness-only run without the system turn scores 0.728 strict; starting from base with correctness only scores 0.348 strict / 0.670 semantic.", fontsize=7.2)
fig.tight_layout()
save(fig, "c_reward_shaping")

# ---------------------------------------------------------------- (d) cross model
fig, ax = plt.subplots(figsize=(8.0, 3.9))
rows = [
    ("Qwen3.5-4B\nclean val 800, combined harness", 0.44875, 0.59625, "+0.148 (142/24, p=1.1e-19)"),
    ("Ministral-3-8B\nlegacy 200, strict", 0.445, 0.265, "-0.180"),
    ("Gemma-4-E4B-it\nclean val 800, native", 0.535, 0.53625, "+0.001 (one question of 800)"),
    ("Muse-Glimmer-30B\nclean 200, native", 0.355, 0.375, "+0.020 (p=0.42)"),
]
for i, (name, b, t, note) in enumerate(rows):
    color = GREEN if t > b + 0.01 else (RED if t < b - 0.01 else GREY)
    ax.plot([b, t], [i, i], "-", color=color, lw=2, zorder=1)
    ax.plot(b, i, "o", color=BLUE, ms=7, zorder=2)
    ax.plot(t, i, "s", color=color, ms=7, zorder=2)
    ax.text((b + t) / 2, i - 0.24, note, ha="center", va="bottom", fontsize=8, color=color)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
ax.set_ylim(-0.6, len(rows) - 0.35)
ax.set_xlim(0.20, 0.70)
ax.set_xlabel("strict accuracy (fraction)")
ax.set_title("Base (blue circle) to trained (square) strict accuracy per family\ncontracts differ in n, data and evaluator: compare direction only")
ax.invert_yaxis()
fig.text(0.01, -0.03, "Contracts: Qwen clean_combined_val 800 combined harness; Mistral fixed 200-row legacy contract; Gemma clean_combined_val 800 native; Muse 200-row clean native. Sources in results.json records.", fontsize=7.2)
fig.tight_layout()
save(fig, "d_cross_model_outcomes")

# ---------------------------------------------------------------- (e) mistral strict/semantic
fig, ax = plt.subplots(figsize=(7.6, 3.6))
slices = ["overall (200)", "real (100)", "rendered (100)"]
bs = [0.445, 0.500, 0.390]
ts = [0.265, 0.160, 0.370]
bsem = [0.460, 0.530, 0.390]
tsem = [0.435, 0.500, 0.370]
x = np.arange(3)
w = 0.2
ax.bar(x - 1.5 * w, bs, w, color=BLUE, alpha=0.45, label="base strict")
ax.bar(x - 0.5 * w, ts, w, color=BLUE, label="adapter strict")
ax.bar(x + 0.5 * w, bsem, w, color=ORANGE, alpha=0.45, label="base semantic")
ax.bar(x + 1.5 * w, tsem, w, color=ORANGE, label="adapter semantic")
ax.set_xticks(x, slices)
ax.set_ylim(0, 0.62)
ax.set_ylabel("accuracy (fraction)")
ax.set_title("Mistral round-1 adapter: strict vs semantic answer policy, 200-row legacy contract")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
for xi, v in [(x[1] - 0.5 * w, ts[1]), (x[1] - 1.5 * w, bs[1])]:
    pass
fig.tight_layout()
save(fig, "e_mistral_strict_semantic")

# ---------------------------------------------------------------- (f) mistral answer form
fig, ax = plt.subplots(figsize=(7.2, 3.0))
cats = ["bare / short", "relation phrase", "arrow", "missing"]
base_c = [69, 17, 14, 0]
trained_c = [26, 60, 13, 1]
y = np.arange(2)
plt.rcParams["axes.spines.left"] = False
left = np.zeros(2)
colors = [BLUE, ORANGE, GREEN, GREY]
for i, (cat, col) in enumerate(zip(cats, colors)):
    vals = np.array([base_c[i], trained_c[i]])
    ax.barh(y, vals, left=left, color=col, label=cat, height=0.5)
    for j, v in enumerate(vals):
        if v >= 8:
            ax.text(left[j] + v / 2, y[j], str(v), ha="center", va="center", fontsize=8.5,
                    color="white" if col in (BLUE, GREEN, ORANGE) and v > 20 else "black")
    left += vals
ax.set_yticks(y, ["base", "round-1 adapter"], fontsize=9)
ax.set_xlim(0, 100)
ax.set_xlabel("answer-block form on the 100 real rows")
ax.set_title("Mistral answer form: bare direction surface to subject-anchored relation phrase")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
save(fig, "f_mistral_answer_form")

# ---------------------------------------------------------------- (g) gemma saturation
fig, ax = plt.subplots(figsize=(7.4, 3.3))
counts = [740, 71, 52, 43, 39, 83, 75, 151, 546]
xs = np.arange(9)
colors_g = [RED] + [ORANGE] * 6 + [GREEN] * 2
bars = ax.bar(xs, counts, color=colors_g, width=0.72)
for i, (b, v) in enumerate(zip(bars, counts)):
    if i in (0, 8):
        continue
    ax.text(b.get_x() + b.get_width() / 2, v + 14, str(v), ha="center", fontsize=8)
ax.set_xticks(xs)
ax.set_xlabel("correct completions out of 8 samples per prompt")
ax.set_ylabel("prompts")
ax.set_ylim(0, 830)
ax.set_title("Gemma-4-E4B rollout saturation: 1,800 prompts x 8 = 14,400 completions")
ax.text(0.44, 0.87, "all-wrong bars: 740 (41.1 %)", transform=ax.transAxes, fontsize=8.5, color=RED)
ax.text(0.30, 0.66, "mixed bars (1-7 correct): 514 (28.6 %)", transform=ax.transAxes, fontsize=8.5, color=ORANGE)
ax.text(0.55, 0.45, "all-correct bar: 546 (30.3 %)", transform=ax.transAxes, fontsize=8.5, color=GREEN)
fig.tight_layout()
save(fig, "g_gemma_saturation")

print("done")
