"""Run the VLM-first question pipeline over a pilot image list.

    # dry run: resolve config, count images and estimate cost (no API calls)
    python -m scripts.vlm_generate --pilot-file data_store/vlm_pilot/pilot_images.jsonl \
        --data-root data --config configs/data/vlm_generation.yaml --dry-run

    # live pilot (requires OPENROUTER_API_KEY / NEBIUS_API_KEY / BASETEN_API_KEY)
    python -m scripts.vlm_generate --pilot-file data_store/vlm_pilot/pilot_images.jsonl \
        --data-root data --out-dir data_store/vlm_pilot_out --max-images 200

Outputs: vlm_qa.jsonl, vlm_image_rejections.jsonl, vlm_question_rejections.jsonl,
vlm_stats.json plus the resumable cache (vlm_cache/images.jsonl).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import load_config
from thai_spatial.schemas import ImageRecord, SceneGraph, read_jsonl
from thai_spatial.vlm.pipeline import ResultCache, VlmPipelineConfig, run_pipeline
from thai_spatial.vlm.prompts import load_constitution

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
#: Rough per-call tokens used only by --dry-run estimates.
_ESTIMATED_INPUT_TOKENS = 1200
_ESTIMATED_OUTPUT_TOKENS = 400


def _load_secret_env(path: Path) -> None:
    """Load KEY=VALUE lines from the gitignored project secret file into os.environ."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _load_vlm_section(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    section = config.get("vlm", {})
    if not isinstance(section, dict):
        raise ValueError("config file must hold a 'vlm' mapping")
    return section


def _image_path(row: dict[str, Any], *, data_root: Path, preview_dir: Path | None) -> Path:
    image_id = row.get("image_id") or row.get("image", {}).get("image_id")
    if preview_dir is not None:
        for suffix in _IMAGE_SUFFIXES:
            candidate = preview_dir / f"{image_id}{suffix}"
            if candidate.is_file():
                return candidate

    record = ImageRecord.from_dict(row["image"])
    return data_root / record.content.storage_path


def _load_pilot(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    raise ValueError("pilot file must be JSONL rows or a JSON list")


def _load_scene_graphs(paths: Sequence[Path]) -> dict[str, SceneGraph]:
    graphs: dict[str, SceneGraph] = {}
    for path in paths:
        for graph in read_jsonl(path, SceneGraph):
            graphs.setdefault(graph.image_id, graph)
    return graphs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot-file", type=Path, required=True, help="pilot_images.jsonl from scripts.vlm_pilot")
    parser.add_argument("--data-root", type=Path, required=True, help="collection data root for original images")
    parser.add_argument("--preview-dir", type=Path, default=None, help="use copied images/<image>.jpg instead")
    parser.add_argument("--config", type=Path, default=_PROJECT_ROOT / "configs" / "data" / "vlm_generation.yaml")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--scene-graph", type=Path, action="append", default=[])
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--solver-model", default=None)
    parser.add_argument("--critic-model", default=None)
    parser.add_argument(
        "--solver-provider",
        default=None,
        help="provider for the blind solver (default: generation provider)",
    )
    parser.add_argument(
        "--critic-provider",
        default=None,
        help="provider for the critic (default: generation provider)",
    )
    parser.add_argument("--constitution", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--candidates-per-tier", type=int, default=None, help="candidate quota per difficulty band")
    parser.add_argument("--no-skills", action="store_true", help="disable skill-conditioned generation")
    parser.add_argument(
        "--no-verification-policy",
        action="store_true",
        help="use one blind-solver model without role-separated verification",
    )
    parser.add_argument("--no-answer-contract", action="store_true", help="disable semantic answer-contract checks")
    parser.add_argument("--no-difficulty-policy", action="store_true", help="disable three-axis difficulty checks")
    parser.add_argument(
        "--affordance-conditioning",
        action="store_true",
        help="assess image affordances and condition skills/difficulty on them",
    )
    parser.add_argument(
        "--bounded-repair",
        action="store_true",
        help="allow one bounded wording/contract repair for recoverable failures",
    )
    parser.add_argument("--shard-index", type=int, default=0, help="parallel bulk shard index (0-based)")
    parser.add_argument("--shard-count", type=int, default=1, help="number of parallel bulk shards")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="resolve config and estimate cost only")
    parser.add_argument("--force", action="store_true", help="ignore the per-image cache")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _load_secret_env(_PROJECT_ROOT / ".secrets" / "vlm.env")
    settings = _load_vlm_section(args.config)
    provider = args.provider or str(settings["provider"])
    models_by_provider = settings.get("models", {})
    provider_models = models_by_provider.get(provider) if isinstance(models_by_provider, dict) else None
    default_model = (
        provider_models.get("generation_model")
        if isinstance(provider_models, dict) and provider_models.get("generation_model")
        else settings["generation_model"]
    )
    generation_model = args.model or str(default_model)
    solver_model = args.solver_model or str(settings.get("solver_model", generation_model))
    critic_model = args.critic_model or str(settings.get("critic_model", generation_model))
    solver_provider = args.solver_provider or str(settings.get("solver_provider", provider))
    critic_provider = args.critic_provider or str(settings.get("critic_provider", provider))
    constitution_path = args.constitution or (_PROJECT_ROOT / str(settings["constitution"]))
    constitution = load_constitution(constitution_path)
    out_dir = (args.out_dir or Path(str(settings.get("output_dir", "data_store/vlm_pilot_out")))).resolve()
    cache_dir = (args.cache_dir or Path(str(settings.get("cache_dir", "data_store/vlm_cache")))).resolve()
    max_images = args.max_images
    rows = _load_pilot(args.pilot_file.resolve())
    if max_images is not None:
        rows = rows[:max_images]
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("--shard-count must be positive and --shard-index must be inside it")
    if args.shard_count > 1:
        rows = [row for index, row in enumerate(rows) if index % args.shard_count == args.shard_index]
    config = VlmPipelineConfig(
        provider=provider,
        generation_model=generation_model,
        solver_model=solver_model,
        critic_model=critic_model,
        dataset_version=str(settings.get("dataset_version", "vlm-pilot")),
        cache_namespace=str(settings.get("cache_namespace", "vlm-first-v2")),
        max_questions=int(settings.get("max_questions", 3)),
        candidates_per_tier=(
            args.candidates_per_tier
            if args.candidates_per_tier is not None
            else int(settings.get("candidates_per_tier", 3))
        ),
        selection_policy=str(settings.get("selection_policy", "best_per_difficulty_v1")),
        answer_contract_enabled=(not args.no_answer_contract and bool(settings.get("answer_contract_enabled", True))),
        difficulty_policy_enabled=(
            not args.no_difficulty_policy and bool(settings.get("difficulty_policy_enabled", True))
        ),
        skills_enabled=(not args.no_skills and bool(settings.get("skills_enabled", True))),
        affordance_conditioning_enabled=args.affordance_conditioning,
        bounded_repair_enabled=args.bounded_repair,
        max_repair_attempts=int(settings.get("max_repair_attempts", 1)),
        skill_seed=int(settings.get("skill_seed", 0)),
        skill_min_per_image=int(settings.get("skill_min_per_image", 2)),
        skill_max_per_image=int(settings.get("skill_max_per_image", 3)),
        skill_weights=settings.get("skill_weights"),
        require_critic_pass=bool(settings.get("require_critic_pass", True)),
        require_solver_agreement=bool(settings.get("require_solver_agreement", True)),
        rendered_requires_exact_crosscheck=bool(settings.get("rendered_requires_exact_crosscheck", True)),
        concurrency=args.concurrency or int(settings.get("concurrency", 4)),
        max_cost_usd=args.max_cost_usd if args.max_cost_usd is not None else settings.get("max_cost_usd"),
        split_seed=args.seed if args.seed is not None else int(settings.get("split_seed", 0)),
    )
    if args.shard_count > 1:
        config.cache_namespace = f"{config.cache_namespace}-shard{args.shard_index}"
    if args.dry_run:
        calls = len(rows) * (1 + 2 * min(9, config.candidates_per_tier * 3))
        price_in = float(settings.get("price_input_per_mtok", 0.0))
        price_out = float(settings.get("price_output_per_mtok", 0.0))
        estimated = (
            calls * _ESTIMATED_INPUT_TOKENS / 1e6 * price_in + calls * _ESTIMATED_OUTPUT_TOKENS / 1e6 * price_out
        )
        summary = {
            "dry_run": True,
            "provider": provider,
            "generation_model": generation_model,
            "solver_model": solver_model,
            "critic_model": critic_model,
            "images": len(rows),
            "candidates_per_tier": config.candidates_per_tier,
            "shard": f"{args.shard_index}/{args.shard_count}",
            "expected_calls": calls,
            "estimated_cost_usd": round(estimated, 4),
            "max_cost_usd": config.max_cost_usd,
            "out_dir": str(out_dir),
            "cache_dir": str(cache_dir),
            "constitution_version": config.constitution_version,
        }
        if len(rows) and not (out_dir / "pilot_images.jsonl").exists():
            summary["note"] = "pilot file passed directly"
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0
    key_env = {
        "openrouter": "OPENROUTER_API_KEY",
        "nebius": "NEBIUS_API_KEY",
        "baseten": "BASETEN_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "mistral": "MISTRAL_API_KEY",
    }.get(provider, "OPENAI_API_KEY")
    if not os.environ.get(key_env):
        print(
            f"error: {key_env} is not set; export the provider key (or run --dry-run). e.g. export {key_env}=...",
            file=sys.stderr,
        )
        return 2
    try:
        from thai_spatial.vlm.providers import ProviderConfig, build_client
    except ImportError as error:  # pragma: no cover - integration guard
        print(f"error: provider client module unavailable ({error})", file=sys.stderr)
        return 2
    from thai_spatial.schemas.qa import DifficultyBand
    from thai_spatial.vlm.verification_policy import ModelBackend, SecondaryTrigger, VerificationPolicy

    def _make_client(role_provider: str, role_model: str, *, supports_json_schema: bool = True) -> object:
        return build_client(
            ProviderConfig(
                name=role_provider,
                model=role_model,
                price_input_per_mtok=float(settings.get("price_input_per_mtok", 0.0)),
                price_output_per_mtok=float(settings.get("price_output_per_mtok", 0.0)),
                supports_json_schema=supports_json_schema,
                reasoning_enabled=settings.get("reasoning_enabled"),
                max_retries=int(settings.get("max_retries", 3)),
                timeout_seconds=float(settings.get("request_timeout_seconds", 180.0)),
            )
        )

    client = _make_client(provider, generation_model)
    solver_client = (
        client
        if (solver_provider, solver_model) == (provider, generation_model)
        else _make_client(solver_provider, solver_model)
    )
    critic_client = (
        client
        if (critic_provider, critic_model) == (provider, generation_model)
        else _make_client(critic_provider, critic_model)
    )
    role_clients = {"solver": solver_client, "critic": critic_client}
    solver_clients = {f"{solver_provider}/{solver_model}": solver_client}
    secondary_provider = str(settings.get("secondary_solver_provider", ""))
    secondary_model = str(settings.get("secondary_solver_model", ""))
    secondary_client = None
    if secondary_provider and secondary_model:
        # Nebius DeepSeek returns empty assistant text when a response_schema is
        # forced; the blind-solver prompt is enough, so keep schema off for this role.
        secondary_client = _make_client(secondary_provider, secondary_model, supports_json_schema=False)
        solver_clients[f"{secondary_provider}/{secondary_model}"] = secondary_client
    verification_enabled = not args.no_verification_policy and bool(settings.get("verification_enabled", True))
    verification_policy = VerificationPolicy(
        generation_model=ModelBackend(provider=provider, model=generation_model),
        primary_solver=ModelBackend(provider=solver_provider, model=solver_model),
        critic_model=ModelBackend(provider=critic_provider, model=critic_model),
        secondary_solver=(
            ModelBackend(provider=secondary_provider, model=secondary_model) if secondary_client is not None else None
        ),
        secondary_trigger=SecondaryTrigger(str(settings.get("secondary_trigger", "hard_or_disagreement"))),
        escalation_bands=frozenset(DifficultyBand(str(band)) for band in settings.get("escalation_bands", ["hard"])),
        require_secondary_agreement=bool(settings.get("require_secondary_agreement", True)),
        reject_critic_ambiguity=bool(settings.get("reject_critic_ambiguity", True)),
        reject_solver_ambiguity=bool(settings.get("reject_solver_ambiguity", True)),
        reject_low_confidence=bool(settings.get("reject_low_confidence", True)),
    )
    if verification_enabled:
        config.verification_policy = verification_policy
    data_root = args.data_root.resolve()
    preview_dir = args.preview_dir.resolve() if args.preview_dir else None
    images: list[tuple[ImageRecord, Path]] = []
    for row in rows:
        record = ImageRecord.from_dict(row["image"])
        images.append((record, _image_path(row, data_root=data_root, preview_dir=preview_dir)))
    graphs = _load_scene_graphs([path.resolve() for path in args.scene_graph])
    cache = ResultCache(cache_dir / "images.jsonl", config.cache_key())
    result = run_pipeline(
        images,
        client=client,
        config=config,
        constitution=constitution,
        scene_graphs=graphs,
        clients=role_clients,
        solver_clients=solver_clients if verification_enabled else None,
        cache=None if args.force else cache,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "vlm_qa.jsonl").open("w", encoding="utf-8") as handle:
        for record in result.qa_records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    with (out_dir / "vlm_image_rejections.jsonl").open("w", encoding="utf-8") as handle:
        for outcome in result.outcomes:
            if outcome.image_rejection is not None:
                payload = {"image_id": outcome.image_id, **outcome.image_rejection}
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    with (out_dir / "vlm_question_rejections.jsonl").open("w", encoding="utf-8") as handle:
        for outcome in result.outcomes:
            for rejection in outcome.question_rejections:
                payload = {"image_id": outcome.image_id, **rejection}
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    with (out_dir / "vlm_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for outcome in result.outcomes:
            for candidate in outcome.candidates:
                handle.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    stats = result.stats()
    stats["pilot_files"] = {
        "pilot": str(args.pilot_file),
        "out_dir": str(out_dir),
        "cache_dir": str(cache_dir),
        "shard": f"{args.shard_index}/{args.shard_count}",
    }
    stats["config"] = {
        "provider": provider,
        "generation_model": generation_model,
        "solver_provider": solver_provider,
        "solver_model": solver_model,
        "critic_provider": critic_provider,
        "critic_model": critic_model,
        "secondary_solver_provider": secondary_provider or None,
        "secondary_solver_model": secondary_model or None,
        "verification_policy": verification_policy.to_dict(),
        "affordance_conditioning_enabled": config.affordance_conditioning_enabled,
        "bounded_repair_enabled": config.bounded_repair_enabled,
        "max_repair_attempts": config.max_repair_attempts,
        "candidates_per_tier": config.candidates_per_tier,
        "selection_policy": config.selection_policy,
        "constitution_version": config.constitution_version,
    }
    (out_dir / "vlm_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
