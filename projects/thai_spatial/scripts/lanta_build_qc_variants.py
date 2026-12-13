"""LANTA helper: build one combined comparison kit across controlled pilot variants."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "baseline_glm_6": ROOT / "data/vlm_ablation_glm/candidates_6",
    "contract_6": ROOT / "data/vlm_variant_contract",
    "skills_6": ROOT / "data/vlm_variant_skills",
    "revised_6": ROOT / "data/vlm_revised_pilot",
    "affordance_6": ROOT / "data/vlm_variant_affordance",
    "affordance_repair_6": ROOT / "data/vlm_variant_affordance_repair",
}


def main() -> int:
    out_root = ROOT / "data/qc_compare_variants"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)
    rows: list[dict] = []
    for label, run_dir in VARIANTS.items():
        if not (run_dir / "vlm_qa.jsonl").exists():
            print("skip missing", label)
            continue
        target = out_root / label
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.vlm_build_comparison",
                "--pilot-dir",
                "data/vlm_pilot",
                "--old-qa",
                "data/vlm_pilot/reviewed_old_qa.jsonl",
                "--new-qa",
                str(run_dir / "vlm_qa.jsonl"),
                "--outputs-dir",
                str(run_dir),
                "--candidates",
                str(run_dir / "vlm_candidates.jsonl"),
                "--config-label",
                label,
                "--out-dir",
                str(target),
            ],
            check=True,
        )
        for line in (target / "comparison.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                record["pair_id"] = f"{label}::{record['pair_id']}"
                rows.append(record)
        for name in ("thumb", "full"):
            source = target / name
            if source.is_dir():
                shutil.copytree(source, out_root / name, dirs_exist_ok=True)
    combined = out_root / "comparison.jsonl"
    combined.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_qc_kit",
            "--comparison",
            str(combined),
            "--out",
            str(ROOT / "data/qc_kit_variants"),
        ],
        check=True,
    )
    print(json.dumps({"pairs": len(rows), "kit": str(ROOT / "data/qc_kit_variants")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
