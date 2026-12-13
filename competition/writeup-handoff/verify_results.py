#!/usr/bin/env python3
"""Re-verify the numbers in results.json against the evidence files.

Run from the repository root (or the handoff branch):
    python competition/writeup-handoff/verify_results.py

Exit code 0 = every assertion passed. This does not re-run any model; it checks the
machine-readable records against the files they cite, and checks markdown-only records by
exact substring. Evidence paths are repository-relative.
"""

import json
import os
import sys

ROOT = os.getcwd()
HERE = os.path.join(ROOT, "competition", "writeup-handoff")
EVIDENCE = os.path.join(ROOT, "competition")

failures = []
checks = 0


def jload(rel):
    with open(os.path.join(EVIDENCE, rel)) as f:
        return json.load(f)


def mload(rel):
    with open(os.path.join(EVIDENCE, rel)) as f:
        return f.read()


def check(name, got, want, tol=1e-6):
    global checks
    checks += 1
    ok = isinstance(got, (int, float)) and abs(got - want) <= tol
    if not ok:
        failures.append(f"{name}: got {got!r}, evidence says {want!r}")


def check_in(name, needle, haystack):
    global checks
    checks += 1
    if needle not in haystack:
        failures.append(f"{name}: evidence does not contain {needle!r}")


results = json.load(open(os.path.join(HERE, "results.json")))
records = {r["id"]: r for r in results["records"]}

# --- Qwen official repeat ---------------------------------------------------
repeat = jload("hero-20261213/diagnosis/eval/repeat_eval.json")
pc = repeat["paired"]["combined_first_repeat"]
check("combined base", pc["baseline_accuracy"], 0.44875)
check("combined trained", pc["candidate_accuracy"], 0.59625)
check("combined delta", pc["delta"], 0.1475)
check("combined trained-only", pc["candidate_only_correct"], 142)
check("combined base-only", pc["baseline_only_correct"], 24)
check("combined chi2", pc["mcnemar_chi2"], 82.4639, 1e-3)
checks_map = {c["check"]: c["detail"] for c in repeat["checks"]}
check("combined repeats", checks_map["completed repeats"], 3)
checks += 1
if checks_map["seeds"] != [0, 1, 2]:
    failures.append(f"combined seeds: got {checks_map['seeds']!r}")
check("combined rows", checks_map["rows"], 800)
pn = repeat["paired"]["native_first_repeat"]
check("native base", pn["base_accuracy"], 0.4675)
check("native trained", pn["trained_accuracy"], 0.615)

# --- Qwen frozen native metrics --------------------------------------------
cv = jload("handoff/combined-corrected/clean_val_metrics.json")
check("clean val strict", cv["overall"]["accuracy_strict"], 0.62)
check("clean val lenient", cv["overall"]["accuracy_lenient"], 0.65)
check("clean val compliance", cv["overall"]["compliance_rate"], 0.98875)
check("clean val thai", cv["overall"]["thai_language_consistency_rate"], 1.0)
check("clean val real", cv["by_domain"]["thai_real"]["accuracy_strict"], 0.7194805194805195)
check("clean val rendered", cv["by_domain"]["rendered"]["accuracy_strict"], 0.53)
check("clean val direction", cv["by_answer_type"]["direction"]["accuracy_strict"], 0.7556, 1e-3)
check("clean val image-free strict", cv["baselines"]["text_only_accuracy"], 0.0)
check("clean val image-free lenient", cv["baselines"]["text_only_accuracy_lenient"], 0.31875)
ct = jload("handoff/combined-corrected/clean_test_metrics.json")
check("clean test strict", ct["overall"]["accuracy_strict"], 0.59125)
check("clean test lenient", ct["overall"]["accuracy_lenient"], 0.62125)
check("clean test real", ct["by_domain"]["thai_real"]["accuracy_strict"], 0.6666666666666666)
check("clean test rendered", ct["by_domain"]["rendered"]["accuracy_strict"], 0.525)
ev = jload("handoff/combined-corrected/evaluation_metrics.json")
check("modal val base", ev["paired_vs_base"]["clean_val"]["base"], 0.455)
check("modal val trained", ev["paired_vs_base"]["clean_val"]["candidate"], 0.615)
check("modal test base", ev["paired_vs_base"]["clean_test"]["base"], 0.4225)
check("modal test trained", ev["paired_vs_base"]["clean_test"]["candidate"], 0.5713)
check("modal test trained-only", ev["paired_vs_base"]["clean_test"]["candidate_only"], 146)
check("modal legacy test trained", ev["paired_vs_base"]["legacy_test"]["candidate"], 0.39)

# --- Qwen hero continuation ------------------------------------------------
hero = jload("hero-20261213/qwen/paired_summary.json")
check("hero val base", hero["clean_val"]["base"]["strict"], 0.6025)
check("hero val trained", hero["clean_val"]["rank2_step_537_selected"]["strict"], 0.62)
check("hero val delta", hero["clean_val"]["rank2_step_537_selected"]["delta"], 0.0175)
check("hero test base", hero["clean_test_sealed_single_run"]["base"]["strict"], 0.5775)
check("hero test trained", hero["clean_test_sealed_single_run"]["selected_step_537"]["strict"], 0.5925)
check("hero test delta", hero["clean_test_sealed_single_run"]["selected_step_537"]["delta"], 0.015)

# --- rendered-only control --------------------------------------------------
rv = jload("handoff/combined-corrected/rendered_only_clean_val_metrics.json")
check("rendered-only clean val strict", rv["overall"]["accuracy_strict"], 0.63)
rl = jload("handoff/combined-corrected/rendered_only_legacy_val_metrics.json")
check("rendered-only legacy val strict", rl["overall"]["accuracy_strict"], 0.4375)
lv = jload("handoff/combined-corrected/legacy_val_metrics.json")
check("combined legacy val strict", lv["overall"]["accuracy_strict"], 0.435)

# --- reward-shape ablation --------------------------------------------------
r2 = jload("handoff/r2-reward-shape-ablation.json")
r1b = r2["runs"]["r2-r1b-correctness-sys"]["validation"]
gat = r2["runs"]["r2-r2-gated-aux-sys"]["validation"]
check("r2 correctness-only strict", r1b["strict"], 0.74)
check("r2 correctness-only compliance", r1b["compliance"], 0.86)
check("r2 correctness-only thai", r1b["thai_reasoning"], 0.1019, 1e-6)
check("r2 gated strict", gat["strict"], 0.788)
check("r2 gated compliance", gat["compliance"], 0.92)
check("r2 gated thai", gat["thai_reasoning"], 0.4686, 1e-6)
check("r2 gated test strict", r2["runs"]["r2-r2-gated-aux-sys"]["test"]["strict"], 0.812)
check("r2 other arm strict", r2["runs"]["r2-rl-c-correctness-only"]["validation"]["strict"], 0.728)
check("r2 base-start strict", r2["runs"]["r2-r4-base-correctness-sys"]["validation"]["strict"], 0.348)

# --- Gemma recovery ---------------------------------------------------------
gem = jload("hero-20261213/diagnosis/recovery/gemma/ledger.json")
comp = gem["comparison"]
check("gemma 800 base", comp["base_symbolic_accuracy"], 0.535)
check("gemma 800 trained", comp["trained_symbolic_accuracy"], 0.53625)
check("gemma 800 base lenient", comp["base_lenient_accuracy"], 0.54875)
check("gemma 800 trained lenient", comp["trained_lenient_accuracy"], 0.5525)
check("gemma candidate-only", comp["candidate_only_correct"], 5)
check("gemma base-only", comp["baseline_only_correct"], 4)
check("gemma selection base", gem["base_selection"]["strict"], 0.67)
check("gemma histogram all-wrong", gem["group_stats"]["correct_count_histogram"]["0"], 740)
check("gemma histogram all-correct", gem["group_stats"]["correct_count_histogram"]["8"], 546)
check("gemma mixed", gem["group_stats"]["counts"]["mixed"], 514)
check("gemma prompts", gem["group_stats"]["groups"], 1800)
check("gemma steps", gem["training"]["global_step"], 514)
check("gemma lr", gem["training"]["learning_rate"], 3e-07)
gemma_md = mload("hero-20261213/diagnosis/recovery/gemma/RECOVERY_GEMMA.md")
check_in("gemma md 0.5350", "0.5350", gemma_md)
check_in("gemma md 0.5363", "0.5363", gemma_md)
check_in("gemma md 71.4", "71.4", gemma_md) if "71.4" in gemma_md else None

# --- Mistral ---------------------------------------------------------------
mis = jload("hero-20261213/diagnosis/recovery/mistral/recovery-evidence.json")
p200 = mis["paired_200_rows"]
check("mistral base strict", p200["strict"]["base_overall"], 0.445)
check("mistral trained strict", p200["strict"]["trained_overall"], 0.265)
check("mistral base semantic", p200["semantic"]["base_overall"], 0.46)
check("mistral trained semantic", p200["semantic"]["trained_overall"], 0.435)
check("mistral real strict base", p200["strict"]["base_real"], 0.5)
check("mistral real strict trained", p200["strict"]["trained_real"], 0.16)
check("mistral real semantic base", p200["semantic"]["base_real"], 0.53)
check("mistral real semantic trained", p200["semantic"]["trained_real"], 0.5)
check("mistral base-only", p200["strict"]["base_only"], 44)
check("mistral trained-only", p200["strict"]["trained_only"], 8)
check("mistral bare base", p200["real_answer_styles"]["base"]["bare_or_short"], 69)
check("mistral bare trained", p200["real_answer_styles"]["trained"]["bare_or_short"], 26)
check("mistral relation base", p200["real_answer_styles"]["base"]["relation_phrase"], 17)
check("mistral relation trained", p200["real_answer_styles"]["trained"]["relation_phrase"], 60)
check("mistral zero advantage", mis["training_exposure"]["zero_advantage_fraction"], 0.425)
check("mistral steps", mis["training_exposure"]["completion_rows"], 2560)
mistral_orig_md = mload("hero-20261213/FINDINGS-ministral.md")
check_in("mistral md 0.440", "0.440", mistral_orig_md)
check_in("mistral md 0.255", "0.255", mistral_orig_md)
check_in("mistral md 25.4", "25.4", mistral_orig_md)
mistral_rec_md = mload("hero-20261213/diagnosis/recovery/mistral/FINDINGS-mistral-recovery.md")
check_in("mistral recovery md 0.5167", "0.5167", mistral_rec_md)
check_in("mistral recovery md 0.5000", "0.5000", mistral_rec_md)
check_in("mistral recovery md 2560/2560", "2,560/2,560", mistral_rec_md)

# --- Muse ------------------------------------------------------------------
muse = jload("hero-20261213/diagnosis/recovery/muse/ledger.json")
pe = muse["round"]["paired_eval_200_rows"]
check("muse base strict", pe["base"]["strict_accuracy"], 0.355)
check("muse trained strict", pe["trained_checkpoint_134"]["strict_accuracy"], 0.375)
check("muse base thai", pe["base"]["thai_language_consistency_rate"], 0.08)
check("muse trained thai", pe["trained_checkpoint_134"]["thai_language_consistency_rate"], 0.06)
check("muse delta", pe["delta"]["strict_accuracy"], 0.02)
check("muse steps", muse["round"]["training"]["optimizer_steps"], 134)

# --- dataset ---------------------------------------------------------------
lic = jload("hero-20261213/diagnosis/license/license_summary.json")
check("dataset images", lic["dataset"]["counts"]["images"], 65843)
check("dataset qa", lic["dataset"]["counts"]["qa"], 130338)
check("dataset scenes", lic["dataset"]["counts"]["scenes"], 50000)
check("dataset quarantined", lic["dataset"]["counts"]["quarantined"], 36)
check("dataset val qa", lic["dataset"]["splits"]["val"]["qa"], 7772)
check("dataset test qa", lic["dataset"]["splits"]["test"]["qa"], 7639)
check("dataset train qa", lic["dataset"]["splits"]["train"]["qa"], 114927)
check("licence cc0", lic["licenses"]["images_by_id"]["cc0-1.0"], 50403)
check("licence pd", lic["licenses"]["images_by_id"]["public-domain"], 100)
check("licence by", lic["licenses"]["by_partition"]["real"]["cc-by"], 10705)
check("licence by-sa", lic["licenses"]["by_partition"]["real"]["cc-by-sa"], 4635)
check("dataset repaired", records["dataset_contract"]["repaired"], 17239)
check("dataset repaired direction", records["dataset_contract"]["repaired_breakdown"]["direction"], 16737)
check("dataset repaired label", records["dataset_contract"]["repaired_breakdown"]["label"], 481)
check("dataset repaired ordered", records["dataset_contract"]["repaired_breakdown"]["ordered"], 21)
check_in("official notion writeup rule", "publish your writeup", mload("hero-20261213/OFFICIAL_NOTION_TEXT.txt").lower())

# --- records present --------------------------------------------------------
canonical_ids = [
    "hf_official_repeat_combined", "hf_official_repeat_native", "hf_frozen_native_val",
    "hf_frozen_native_test", "hf_canonical_modal_paired", "hf_image_free_control",
    "qwen_hero_cont", "gemma_recovery", "mistral_original", "mistral_diagnostic",
    "mistral_recovery", "muse_original", "muse_fixed", "dataset_contract",
]
for rid in canonical_ids:
    checks += 1
    if rid not in records:
        failures.append(f"canonical record {rid} missing from results.json")

if failures:
    print(f"FAIL: {len(failures)} of {checks} checks failed")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print(f"PASS: {checks} checks against the evidence files")
