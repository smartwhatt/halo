"""Queue balanced hybrid-batch hero shards within a hard budget."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

COST_PER_IMAGE = 0.00308  # measured hybrid batch: $1.54 / 500 images
SHARD_SIZE = 500


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stage_cost(out_dir: Path) -> tuple[float, dict[str, int]]:
    cost = 0.0
    tokens = {"prompt": 0, "completion": 0}
    for stage in ("ground", "localize", "verbalize", "semantic_verify"):
        path = out_dir / f"{stage}-outputs.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            body = (json.loads(line).get("response") or {}).get("body") or {}
            usage = body.get("usage") or {}
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
            tokens["prompt"] += prompt
            tokens["completion"] += completion
            cost += prompt / 1_000_000 * 0.25 + completion / 1_000_000 * 0.75
    return cost, tokens


def build_shards(rows: list[dict[str, Any]], reused_ids: set[str], out_dir: Path) -> list[dict[str, Any]]:
    thai = [
        row
        for row in rows
        if (row.get("thai_relevance") or {}).get("label") == "thai" and row.get("image_id") not in reused_ids
    ]
    general = [
        row
        for row in rows
        if (row.get("thai_relevance") or {}).get("label") != "thai" and row.get("image_id") not in reused_ids
    ]
    shards = []
    index = 0
    while thai or general:
        picked = []
        for source in (thai, general):
            while source and len(picked) < 250 and len(picked) < SHARD_SIZE:
                picked.append(source.pop(0))
        while len(picked) < SHARD_SIZE and (thai or general):
            source = thai if thai else general
            picked.append(source.pop(0))
        shard_dir = out_dir / f"shard-{index:03d}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest = shard_dir / "images.jsonl"
        manifest.write_text(
            "".join(json.dumps({"image": row}, ensure_ascii=False) + "\n" for row in picked), encoding="utf-8"
        )
        shards.append({"index": index, "manifest": str(manifest), "images": len(picked), "status": "pending", "qa": 0})
        index += 1
    return shards


def run_shard(shard: dict[str, Any], out_root: Path, project: Path) -> dict[str, Any]:
    shard_dir = out_root / f"shard-{shard['index']:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    log_path = shard_dir / "run.log"
    command = [
        str(project / "env/bin/python"),
        "-u",
        "-m",
        "scripts.hybrid_batch",
        "--pilot-file",
        shard["manifest"],
        "--data-root",
        "data",
        "--out-dir",
        str(shard_dir),
        "--limit",
        str(shard["images"]),
        "--image-url-field",
        "",
    ]
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(command, cwd=project, stdout=handle, stderr=subprocess.STDOUT, timeout=6 * 3600)
    result = dict(shard)
    result["status"] = "done" if process.returncode == 0 else "failed"
    final_path = shard_dir / "final.jsonl"
    result["qa"] = (
        sum(1 for line in final_path.read_text().splitlines() if line.strip()) if final_path.is_file() else 0
    )
    result["cost"], result["tokens"] = stage_cost(shard_dir)
    result["exit_code"] = process.returncode
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--reuse-final", type=Path, default=Path("data/hybrid_batch500/final.jsonl"))
    parser.add_argument("--reuse-manifest", type=Path, default=Path("data/vlm_prehero500/pilot_images.jsonl"))
    parser.add_argument("--out-root", type=Path, default=Path("data/hero_hybrid"))
    parser.add_argument("--budget-usd", type=float, default=95.0)
    parser.add_argument("--concurrent-shards", type=int, default=8)
    args = parser.parse_args()
    project = Path.cwd()
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "state.json"
    rows = load_rows(args.manifest)
    reused = load_rows(args.reuse_manifest) if args.reuse_manifest.is_file() else []
    reused_ids = {str((row.get("image") or row).get("image_id")) for row in reused}
    state: dict[str, Any] = {
        "shards": build_shards(rows, reused_ids, out_root / "manifests")
        if not state_path.exists()
        else json.loads(state_path.read_text())["shards"],
        "spent_usd": 0.0,
        "budget_usd": args.budget_usd,
        "reused_shard": {
            "images": len(reused_ids),
            "final": str(args.reuse_final),
            "qa": sum(1 for line in args.reuse_final.read_text().splitlines()) if args.reuse_final.is_file() else 0,
        },
    }
    if state_path.exists():
        state["spent_usd"] = float(json.loads(state_path.read_text()).get("spent_usd", 0.0))

    def save() -> None:
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    for shard in state["shards"]:
        shard.setdefault("attempts", 0)
    pending = [shard for shard in state["shards"] if shard["status"] in {"pending", "failed"}]
    while pending:
        if state["spent_usd"] >= args.budget_usd:
            print("budget reached", state["spent_usd"], flush=True)
            break
        wave = pending[: args.concurrent_shards]
        pending = pending[args.concurrent_shards :]
        with ThreadPoolExecutor(max_workers=args.concurrent_shards) as pool:
            futures = {pool.submit(run_shard, shard, out_root, project): shard for shard in wave}
            for future in as_completed(futures):
                result = future.result()
                for i, shard in enumerate(state["shards"]):
                    if shard["index"] == result["index"]:
                        state["shards"][i] = result
                        break
                state["spent_usd"] = round(state["spent_usd"] + float(result.get("cost") or 0.0), 4)
                if result["status"] == "failed" and result.get("attempts", 0) < 2:
                    result["attempts"] = result.get("attempts", 0) + 1
                    result["status"] = "pending"
                    pending.append(result)
                save()
                print(
                    json.dumps(
                        {
                            "shard": result["index"],
                            "status": result["status"],
                            "qa": result["qa"],
                            "cost": round(result.get("cost", 0.0), 3),
                            "spent": state["spent_usd"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        if state["spent_usd"] >= args.budget_usd:
            break
    # cumulative export
    tier_b = []
    for shard in state["shards"]:
        final = out_root / f"shard-{shard['index']:03d}" / "final.jsonl"
        if final.is_file():
            tier_b.extend(load_rows(final))
    (out_root / "tier_b.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tier_b), encoding="utf-8"
    )
    state["summary"] = {
        "total_images": len(rows),
        "shards_total": len(state["shards"]),
        "shards_done": sum(shard["status"] == "done" for shard in state["shards"]),
        "shards_failed": sum(shard["status"] == "failed" for shard in state["shards"]),
        "images_processed": sum(shard["images"] for shard in state["shards"] if shard["status"] == "done"),
        "qa_tier_b": len(tier_b),
        "spent_usd": state["spent_usd"],
        "budget_usd": args.budget_usd,
    }
    save()
    print(json.dumps(state["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
