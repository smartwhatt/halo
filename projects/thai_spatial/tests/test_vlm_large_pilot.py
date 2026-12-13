"""Offline tests for the frozen 200-image pilot harness: sample, variants, plan and report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.vlm_large_pilot import (
    VARIANTS,
    GenerateInterface,
    PilotError,
    RunLayout,
    build_comparison_command,
    build_generate_command,
    build_old_qa,
    build_parser,
    build_qc_kit_command,
    build_regression_command,
    build_sample,
    complexity_tier,
    estimate_variant,
    load_or_build_sample,
    load_reviewed_manifest,
    main,
    probe_generate_interface,
    require_variants_available,
    resolve_variant_availability,
    run_pilot,
    sample_fingerprint,
    scan_image_index,
    scan_scene_graphs,
)
from tests import support

_SAMPLE_SIZE = 12


# --------------------------------------------------------------------------------------
# Synthetic data root
# --------------------------------------------------------------------------------------

#: (objects, relations, depth_layers) per Thai image; the first ten get a scene graph.
_THAI_SCENES = (
    (0, 0, 0),
    (2, 1, 1),
    (5, 3, 2),
    (10, 8, 4),
    (3, 2, 1),
    (7, 5, 3),
    (1, 0, 1),
    (9, 6, 3),
    (4, 2, 2),
    (6, 4, 2),
)

_CONFIG_YAML = """\
vlm:
  candidates_per_tier: 2
  concurrency: 2
  max_cost_usd: 1.0
  price_input_per_mtok: 0.06
  price_output_per_mtok: 0.36
  skill_weights:
    conditional_counting: 0.6
    relative_position: 0.4
"""


def _image_id(index: int) -> str:
    return f"img_{index:016x}"


def _payload(index: int, domain: str) -> dict:
    record = support.make_image_record(image_id=_image_id(index))
    payload = record.to_dict()
    payload["domain"] = domain
    payload["content"]["storage_path"] = f"images/{record.image_id}.jpg"
    return payload


def _scene(image_id: str, objects: int, relations: int, depth_layers: int) -> dict:
    return {
        "image_id": image_id,
        "objects": [{"object_id": f"o{number}"} for number in range(objects)],
        "relations": [{} for _ in range(relations)],
        "depth_layers": list(range(depth_layers)),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _prepare_dataset(tmp_path: Path, *, with_scene_graphs: bool = True) -> dict:
    """Build a tiny data root: 15 Thai + 15 general images and 3 reviewed regression images."""
    data_root = tmp_path / "data"
    data_root.mkdir()
    payloads = [_payload(index, "thai_real" if index < 15 else "general_real") for index in range(30)]
    _write_jsonl(data_root / "images.jsonl", payloads)
    if with_scene_graphs:
        thai_scenes = [
            _scene(_image_id(index), objects, relations, layers)
            for index, (objects, relations, layers) in enumerate(_THAI_SCENES)
        ]
        general_counts = [(12, 9, 5)] * 8 + [(5, 3, 2)] * 4 + [(2, 1, 1)] * 2 + [(0, 0, 0)]
        general_scenes = [
            _scene(_image_id(index), objects, relations, layers)
            for index, (objects, relations, layers) in zip(range(15, 30), general_counts, strict=True)
        ]
        _write_jsonl(data_root / "thai_scenes.jsonl", thai_scenes)
        _write_jsonl(data_root / "general_scenes.jsonl", general_scenes)
    reviewed_indices = (3, 4, 20)
    reviewed_rows = [
        {"image": payloads[index], "image_id": _image_id(index), "reviewed": True, "stratum": "rich"}
        for index in reviewed_indices
    ]
    reviewed_path = data_root / "vlm_pilot" / "reviewed_images.jsonl"
    _write_jsonl(reviewed_path, reviewed_rows)
    config_path = tmp_path / "vlm_generation.yaml"
    config_path.write_text(_CONFIG_YAML, encoding="utf-8")
    return {
        "data_root": data_root,
        "out_dir": tmp_path / "pilot",
        "config_path": config_path,
        "reviewed_path": reviewed_path,
        "payloads": payloads,
        "reviewed_ids": [_image_id(index) for index in reviewed_indices],
    }


def _build(dataset: dict, *, out_dir: Path | None = None):
    reviewed_rows, reviewed_meta = load_reviewed_manifest(dataset["reviewed_path"])
    return (
        build_sample(
            data_root=dataset["data_root"],
            out_dir=out_dir or dataset["out_dir"],
            reviewed_rows=reviewed_rows,
            reviewed_meta=reviewed_meta,
            sample_size=_SAMPLE_SIZE,
            seed=20261209,
            copy_images=False,
        ),
        reviewed_meta,
    )


def _argv(dataset: dict, *extra: str) -> list[str]:
    return [
        "--data-root",
        str(dataset["data_root"]),
        "--out-dir",
        str(dataset["out_dir"]),
        "--config",
        str(dataset["config_path"]),
        "--sample-size",
        str(_SAMPLE_SIZE),
        "--no-copy-images",
        *extra,
    ]


# --------------------------------------------------------------------------------------
# Deterministic stratified selection
# --------------------------------------------------------------------------------------


def test_select_stratified_is_deterministic_and_domain_balanced(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    (manifest_a, rows_a), _ = _build(dataset)
    (manifest_b, rows_b), _ = _build(dataset, out_dir=tmp_path / "pilot_again")
    ids_a = [row["image_id"] for row in rows_a]
    ids_b = [row["image_id"] for row in rows_b]
    assert len(ids_a) == _SAMPLE_SIZE
    assert len(set(ids_a)) == _SAMPLE_SIZE
    assert ids_a == ids_b
    assert manifest_a["sample"]["sample_fingerprint"] == manifest_b["sample"]["sample_fingerprint"]
    assert manifest_a["sample"]["counts_by_domain"] == {"general_real": 6, "thai_real": 6}
    # Quotas are pinned: one unknown, four simple, four moderate, three rich for this fixture.
    assert manifest_a["sample"]["counts_by_tier"] == {"moderate": 4, "rich": 3, "simple": 4, "unknown": 1}
    assert manifest_a["sample"]["selected"] == _SAMPLE_SIZE
    assert manifest_a["sample"]["scene_graphs"]["mode"] == "scene_graph"


def test_select_stratified_is_independent_of_input_line_order(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    (_, rows), _ = _build(dataset)
    ids = [row["image_id"] for row in rows]
    # Reverse the image index and both scene files; the selected ids must not move.
    shuffled = tmp_path / "shuffled"
    shuffled.mkdir()
    for name in ("images.jsonl", "thai_scenes.jsonl", "general_scenes.jsonl"):
        lines = (dataset["data_root"] / name).read_text(encoding="utf-8").splitlines()
        (shuffled / name).write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    reviewed_dir = shuffled / "vlm_pilot"
    reviewed_dir.mkdir()
    (reviewed_dir / "reviewed_images.jsonl").write_bytes(dataset["reviewed_path"].read_bytes())
    (shuffled / "images").mkdir()
    shuffled_dataset = {**dataset, "data_root": shuffled, "out_dir": tmp_path / "pilot_shuffled"}
    (manifest, shuffled_rows), _ = _build(shuffled_dataset)
    assert [row["image_id"] for row in shuffled_rows] == ids
    # The source bytes differ, so the recorded fingerprints must differ even though the sample matches.
    (original_manifest, _), _ = _build(dataset, out_dir=tmp_path / "pilot_original")
    assert manifest["sample"]["source"]["sha256"] != original_manifest["sample"]["source"]["sha256"]


def test_strata_shortfall_is_backfilled_not_stranded(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    (manifest, rows), _ = _build(dataset)
    strata = {entry["key"]: entry for entry in manifest["sample"]["strata"]}
    # general has no unknown-scene images, so that quota must be filled from leftovers.
    general_unknown = strata["general_real:unknown"]
    assert general_unknown["available"] == 0
    assert general_unknown["selected"] == 0
    assert general_unknown["shortfall"] == general_unknown["quota"]
    filled = sum(entry["filled_from_other_strata"] for entry in strata.values())
    shortfall = sum(entry["shortfall"] for entry in strata.values())
    assert filled == shortfall
    assert sum(entry["selected"] for entry in strata.values()) == len(rows)


def test_scene_complexity_tiers_use_objects_relations_and_depth(tmp_path: Path) -> None:
    assert complexity_tier(0, 0, 0) == "empty"
    assert complexity_tier(0, 9, 5) == "empty"
    assert complexity_tier(2, 1, 1) == "simple"
    assert complexity_tier(3, 2, 1) == "simple"
    assert complexity_tier(4, 3, 2) == "moderate"
    assert complexity_tier(5, 7, 2) == "rich"
    assert complexity_tier(5, 3, 4) == "rich"
    assert complexity_tier(10, 0, 0) == "rich"
    images = tmp_path / "scenes.jsonl"
    _write_jsonl(
        images,
        [
            _scene("img_a", 5, 3, 2),
            _scene("img_b", 9, 6, 3),
            {"image_id": "img_c", "objects": [], "relations": [], "depth_layers": []},
            {"image_id": "img_unknown", "objects": [{}], "relations": [], "depth_layers": []},
        ],
    )
    complexity, stats = scan_scene_graphs([images], {"img_a", "img_b", "img_c"})
    assert stats["skipped_lines"] == 1
    assert complexity["img_a"].tier == "moderate"
    assert complexity["img_a"].relation_count == 3
    assert complexity["img_a"].depth_layers == 2
    assert complexity["img_b"].tier == "rich"
    assert complexity["img_c"].tier == "empty"
    assert "img_unknown" not in complexity


def test_source_proxy_strata_when_scene_graphs_are_unavailable(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path, with_scene_graphs=False)
    (manifest, rows), _ = _build(dataset)
    sample = manifest["sample"]
    assert sample["scene_graphs"]["mode"] == "source_proxy"
    assert sample["scene_graphs"]["coverage"]["with_scene_graph"] == 0
    assert sample["counts_by_tier"] == {}
    assert all(entry["tier"] is None for entry in sample["strata"])
    assert {entry["key"] for entry in sample["strata"]} == {
        "thai_real:wikimedia_commons",
        "general_real:wikimedia_commons",
    }
    assert sample["counts_by_domain"] == {"general_real": 6, "thai_real": 6}
    assert len(rows) == _SAMPLE_SIZE


# --------------------------------------------------------------------------------------
# Regression set preservation
# --------------------------------------------------------------------------------------


def test_reviewed_regression_set_is_preserved_and_never_mixed(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    source_hash = dataset["reviewed_path"].read_bytes()
    (manifest, rows), _reviewed_meta = _build(dataset)
    assert dataset["reviewed_path"].read_bytes() == source_hash
    pilot_ids = {row["image_id"] for row in rows}
    assert pilot_ids.isdisjoint(set(dataset["reviewed_ids"]))
    assert manifest["regression"]["count"] == len(dataset["reviewed_ids"])
    assert manifest["regression"]["image_ids"] == dataset["reviewed_ids"]
    assert manifest["regression"]["excluded_from_pilot"] is True
    regression_rows = [
        json.loads(line)
        for line in (dataset["out_dir"] / "regression_images.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["image_id"] for row in regression_rows] == dataset["reviewed_ids"]
    assert all(row["reviewed"] is False for row in rows)


def test_frozen_sample_reuse_refuses_drift_and_resample_rebuilds(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    reviewed_rows, reviewed_meta = load_reviewed_manifest(dataset["reviewed_path"])

    def load(*, resample: bool, sample_size: int = _SAMPLE_SIZE):
        return load_or_build_sample(
            data_root=dataset["data_root"],
            out_dir=dataset["out_dir"],
            reviewed_rows=reviewed_rows,
            reviewed_meta=reviewed_meta,
            sample_size=sample_size,
            seed=20261209,
            copy_images=False,
            resample=resample,
        )

    manifest, rows = load(resample=False)
    frozen_ids = [row["image_id"] for row in rows]
    assert load(resample=False)[0]["sample"]["sample_fingerprint"] == manifest["sample"]["sample_fingerprint"]
    with pytest.raises(PilotError, match="--resample"):
        load(resample=False, sample_size=_SAMPLE_SIZE + 1)
    pilot_path = dataset["out_dir"] / "pilot_images.jsonl"
    _write_jsonl(pilot_path, [json.loads(line) for line in pilot_path.read_text(encoding="utf-8").splitlines()][:-1])
    with pytest.raises(PilotError, match="--resample"):
        load(resample=False)
    rebuilt, rebuilt_rows = load(resample=True)
    assert [row["image_id"] for row in rebuilt_rows] == frozen_ids
    assert rebuilt["sample"]["selected"] == _SAMPLE_SIZE


def test_sample_fingerprint_is_order_independent() -> None:
    assert sample_fingerprint(["a", "b"], seed=1, target=2) == sample_fingerprint(["b", "a"], seed=1, target=2)
    assert sample_fingerprint(["a", "b"], seed=1, target=2) != sample_fingerprint(["a", "b"], seed=2, target=2)
    assert sample_fingerprint(["a", "b"], seed=1, target=2) != sample_fingerprint(["a", "b"], seed=1, target=3)


def test_scan_image_index_fingerprints_the_source(tmp_path: Path) -> None:
    dataset = _prepare_dataset(tmp_path)
    index, meta = scan_image_index(dataset["data_root"] / "images.jsonl")
    assert len(index) == 30
    assert meta["rows"] == 30
    assert len(meta["sha256"]) == 64
    assert index[_image_id(0)].domain == "thai_real"
    assert index[_image_id(29)].domain == "general_real"


# --------------------------------------------------------------------------------------
# Dry-run estimate math
# --------------------------------------------------------------------------------------


def test_dry_run_estimate_matches_generate_dry_run_formula() -> None:
    estimate = estimate_variant(
        variant=VARIANTS[0],
        images=200,
        candidates_per_tier=2,
        price_input_per_mtok=0.06,
        price_output_per_mtok=0.36,
        max_cost_usd=3.0,
    )
    assert estimate["candidates_per_image"] == 6
    assert estimate["candidates_total"] == 1200
    assert estimate["calls"] == {"generation": 200, "solver": 1200, "critic": 1200, "repair": 0, "total": 2600}
    assert estimate["estimated_input_tokens"] == 2600 * 1200
    assert estimate["estimated_output_tokens"] == 2600 * 400
    assert estimate["estimated_cost_usd"] == pytest.approx(0.5616, abs=1e-9)
    assert estimate["max_cost_usd"] == 3.0


def test_dry_run_estimate_adds_bounded_repair_calls() -> None:
    estimate = estimate_variant(
        variant=VARIANTS[2],
        images=200,
        candidates_per_tier=2,
        price_input_per_mtok=0.06,
        price_output_per_mtok=0.36,
        max_cost_usd=None,
    )
    # 25% of 1200 candidates take one attempt of regenerate + re-solve + re-criticise.
    assert estimate["repair_candidates"] == 300
    assert estimate["calls"]["repair"] == 900
    assert estimate["calls"]["total"] == 3500
    assert estimate["estimated_cost_usd"] == pytest.approx(0.756, abs=1e-9)
    assert estimate["assumptions"]["repair_attempts"] == 1
    assert estimate["assumptions"]["repair_candidate_rate"] == 0.25


def test_dry_run_estimate_image_conditioned_matches_revised_calls() -> None:
    revised = estimate_variant(
        variant=VARIANTS[0],
        images=50,
        candidates_per_tier=3,
        price_input_per_mtok=1.0,
        price_output_per_mtok=2.0,
        max_cost_usd=None,
    )
    conditioned = estimate_variant(
        variant=VARIANTS[1],
        images=50,
        candidates_per_tier=3,
        price_input_per_mtok=1.0,
        price_output_per_mtok=2.0,
        max_cost_usd=None,
    )
    assert revised["calls"] == conditioned["calls"]
    assert revised["estimated_cost_usd"] == conditioned["estimated_cost_usd"]


# --------------------------------------------------------------------------------------
# Variant command construction
# --------------------------------------------------------------------------------------


def test_variant_generation_commands_carry_exactly_their_flags(tmp_path: Path) -> None:
    base = {
        "pilot_file": tmp_path / "pilot_images.jsonl",
        "data_root": tmp_path / "data",
        "config_path": tmp_path / "vlm_generation.yaml",
        "out_dir": tmp_path / "runs" / "shard-00",
        "shard_index": 0,
        "shard_count": 4,
        "preview_dir": tmp_path / "images",
        "concurrency": 3,
        "seed": 7,
        "max_cost_usd": 0.5,
    }
    commands = {variant.key: build_generate_command(variant=variant, **base) for variant in VARIANTS}
    assert "--affordance-conditioning" not in commands["revised"]
    assert "--bounded-repair" not in commands["revised"]
    assert commands["image_conditioned"][-1] == "--affordance-conditioning"
    assert commands["image_conditioned"].count("--bounded-repair") == 0
    assert commands["image_conditioned_repair"][-2:] == ["--affordance-conditioning", "--bounded-repair"]
    for command in commands.values():
        assert command[:3] == [command[0], "-u", "-m"]
        assert "scripts.vlm_generate" in command
        assert command[command.index("--shard-index") + 1] == "0"
        assert command[command.index("--shard-count") + 1] == "4"
        assert command[command.index("--max-cost-usd") + 1] == "0.500000"
        assert command[command.index("--preview-dir") + 1] == str(tmp_path / "images")
        assert command[command.index("--config") + 1] == str(tmp_path / "vlm_generation.yaml")


def test_generation_command_omits_optional_arguments(tmp_path: Path) -> None:
    command = build_generate_command(
        variant=VARIANTS[0],
        pilot_file=tmp_path / "pilot_images.jsonl",
        data_root=tmp_path / "data",
        config_path=tmp_path / "vlm_generation.yaml",
        out_dir=tmp_path / "shard-00",
        shard_index=0,
        shard_count=1,
        preview_dir=None,
        concurrency=2,
        seed=1,
        max_cost_usd=None,
    )
    assert "--preview-dir" not in command
    assert "--max-cost-usd" not in command


def test_comparison_qc_and_regression_commands(tmp_path: Path) -> None:
    variant = VARIANTS[2]
    comparison = build_comparison_command(
        variant=variant,
        pilot_dir=tmp_path / "pilot",
        old_qa=tmp_path / "old_qa.jsonl",
        new_qa=tmp_path / "merged" / "vlm_qa.jsonl",
        outputs_dir=tmp_path / "merged",
        candidates=tmp_path / "merged" / "vlm_candidates.jsonl",
        out_dir=tmp_path / "comparison" / variant.key,
    )
    assert comparison[comparison.index("-m") + 1] == "scripts.vlm_build_comparison"
    assert comparison[comparison.index("--config-label") + 1] == "image_conditioned_repair"
    assert "--all-pilot-images" in comparison
    assert comparison[comparison.index("--pilot-dir") + 1] == str(tmp_path / "pilot")
    qc_kit = build_qc_kit_command(comparison=tmp_path / "comparison.jsonl", out_dir=tmp_path / "qc_kit")
    assert "scripts.build_qc_kit" in qc_kit
    assert qc_kit[qc_kit.index("--comparison") + 1] == str(tmp_path / "comparison.jsonl")
    regression = build_regression_command(
        variant=variant,
        reviewed_manifest=tmp_path / "reviewed_images.jsonl",
        data_root=tmp_path / "data",
        preview_dir=tmp_path / "data" / "vlm_pilot" / "images",
        config_path=tmp_path / "vlm_generation.yaml",
        out_dir=tmp_path / "regression" / variant.key,
        concurrency=3,
        seed=1,
        max_cost_usd=2.0,
    )
    assert regression[regression.index("--pilot-file") + 1] == str(tmp_path / "reviewed_images.jsonl")
    assert regression[-2:] == ["--affordance-conditioning", "--bounded-repair"]


def test_variant_definitions_record_flags_and_config_fields() -> None:
    assert [variant.key for variant in VARIANTS] == ["revised", "image_conditioned", "image_conditioned_repair"]
    assert VARIANTS[0].generate_flags == ()
    assert VARIANTS[1].generate_flags == ("--affordance-conditioning",)
    assert VARIANTS[2].generate_flags == ("--affordance-conditioning", "--bounded-repair")
    assert VARIANTS[2].config_fields == {
        "affordance_conditioning_enabled": True,
        "bounded_repair_enabled": True,
        "max_repair_attempts": 1,
    }


# --------------------------------------------------------------------------------------
# Integration availability
# --------------------------------------------------------------------------------------


def test_variants_pending_integration_are_reported_with_missing_names() -> None:
    current = GenerateInterface(
        flags=frozenset({"--dry-run", "--shard-index"}),
        config_fields=frozenset({"max_questions", "skills_enabled"}),
    )
    availability = {item.key: item for item in resolve_variant_availability(current, VARIANTS)}
    assert availability["revised"].status == "available"
    assert availability["image_conditioned"].status == "pending_integration"
    assert availability["image_conditioned"].missing_flags == ("--affordance-conditioning",)
    assert availability["image_conditioned"].missing_config_fields == ("affordance_conditioning_enabled",)
    assert availability["image_conditioned_repair"].missing_flags == (
        "--affordance-conditioning",
        "--bounded-repair",
    )
    assert availability["image_conditioned_repair"].missing_config_fields == (
        "affordance_conditioning_enabled",
        "bounded_repair_enabled",
        "max_repair_attempts",
    )
    with pytest.raises(PilotError) as error:
        require_variants_available(tuple(availability.values()))
    message = str(error.value)
    assert "--affordance-conditioning" in message
    assert "--bounded-repair" in message
    assert "affordance_conditioning_enabled" in message
    assert "bounded_repair_enabled" in message
    assert "max_repair_attempts" in message


def test_complete_interface_makes_every_variant_available() -> None:
    interface = GenerateInterface(
        flags=frozenset({"--affordance-conditioning", "--bounded-repair", "--dry-run"}),
        config_fields=frozenset(
            {"affordance_conditioning_enabled", "bounded_repair_enabled", "max_repair_attempts", "max_questions"}
        ),
    )
    availability = resolve_variant_availability(interface, VARIANTS)
    assert all(item.status == "available" for item in availability)
    require_variants_available(availability)


def test_probe_reads_the_current_generation_interface() -> None:
    interface = probe_generate_interface()
    assert "--dry-run" in interface.flags
    assert "max_questions" in interface.config_fields


def test_run_layout_places_every_artifact() -> None:
    layout = RunLayout(root=Path("/pilot"), variant=VARIANTS[1])
    assert layout.run_dir == Path("/pilot/runs/image_conditioned")
    assert layout.merged_dir == Path("/pilot/runs/image_conditioned/merged")
    assert layout.frozen_dir == Path("/pilot/frozen/image_conditioned")
    assert layout.comparison_dir == Path("/pilot/comparison/image_conditioned")
    assert layout.shard_dir(2) == Path("/pilot/runs/image_conditioned/shard-02")
    assert layout.shard_log(2) == Path("/pilot/runs/image_conditioned/shard-02.log")


# --------------------------------------------------------------------------------------
# Old QA reference
# --------------------------------------------------------------------------------------


def test_build_old_qa_keeps_only_sampled_images(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    rows = [
        {"qa_id": "qa_1", "image_id": "img_a", "question_th": "ก"},
        {"qa_id": "qa_2", "image_id": "img_b", "question_th": "ข"},
        {"qa_id": "qa_1", "image_id": "img_a", "question_th": "ก"},
    ]
    _write_jsonl(data_root / "all_qa.jsonl", rows)
    result = build_old_qa(data_root=data_root, image_ids=["img_a"], out_path=tmp_path / "old_qa.jsonl")
    written = [json.loads(line) for line in (tmp_path / "old_qa.jsonl").read_text(encoding="utf-8").splitlines()]
    assert result["rows"] == 1
    assert written[0]["qa_id"] == "qa_1"


# --------------------------------------------------------------------------------------
# Dry run and execute orchestration
# --------------------------------------------------------------------------------------


def _complete_interface() -> GenerateInterface:
    return GenerateInterface(
        flags=frozenset({"--affordance-conditioning", "--bounded-repair", "--dry-run", "--shard-index"}),
        config_fields=frozenset(
            {"affordance_conditioning_enabled", "bounded_repair_enabled", "max_repair_attempts", "max_questions"}
        ),
    )


def test_dry_run_writes_manifests_plan_and_makes_no_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _prepare_dataset(tmp_path)
    monkeypatch.setattr("scripts.vlm_large_pilot.probe_generate_interface", _complete_interface)

    def fail_run(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("dry run must not launch a subprocess")

    monkeypatch.setattr("scripts.vlm_large_pilot._run_command", fail_run)
    code = main(_argv(dataset))
    assert code == 0
    out_dir = dataset["out_dir"]
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "pilot_images.jsonl").is_file()
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "variants.json").is_file()
    assert (out_dir / "regression_images.jsonl").is_file()
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "dry_run"
    assert plan["totals"]["images"] == _SAMPLE_SIZE
    assert plan["totals"]["variants"] == 3
    assert plan["totals"]["expected_calls"] == 3 * 156 + 54
    assert plan["regression"]["count"] == 3
    assert plan["regression"]["excluded_from_pilot"] is True
    assert all(variant["availability"]["status"] == "available" for variant in plan["variants"])
    assert plan["variants"][2]["estimate"]["calls"]["repair"] == 54
    assert "--execute" in plan["execute_command"]
    assert "None" not in plan["execute_command"]
    command = plan["variants"][0]["commands"][0]
    assert command[command.index("--pilot-file") + 1] == str(out_dir / "pilot_images.jsonl")
    assert command[command.index("--out-dir") + 1] == str(out_dir / "runs" / "revised" / "shard-00")


def test_execute_refuses_missing_integration_before_any_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _prepare_dataset(tmp_path)
    monkeypatch.setattr(
        "scripts.vlm_large_pilot.probe_generate_interface",
        lambda: GenerateInterface(flags=frozenset({"--dry-run"}), config_fields=frozenset({"max_questions"})),
    )
    launched: list[list[str]] = []
    monkeypatch.setattr(
        "scripts.vlm_large_pilot._run_command",
        lambda command, log_path: launched.append(list(command)),
    )
    args = build_parser().parse_args(_argv(dataset, "--execute"))
    with pytest.raises(PilotError) as error:
        run_pilot(args)
    assert "--affordance-conditioning" in str(error.value)
    assert "--bounded-repair" in str(error.value)
    assert launched == []


def _fake_commands(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    launched: list[list[str]] = []

    def run(command, log_path):
        launched.append(list(command))
        module = command[command.index("-m") + 1]
        if module == "scripts.vlm_generate":
            out_dir = Path(command[command.index("--out-dir") + 1])
            pilot_file = Path(command[command.index("--pilot-file") + 1])
            shard_index = int(command[command.index("--shard-index") + 1])
            shard_count = int(command[command.index("--shard-count") + 1])
            rows = [json.loads(line) for line in pilot_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            shard_rows = rows[shard_index::shard_count]
            out_dir.mkdir(parents=True, exist_ok=True)
            qa_rows = [
                {
                    "qa_id": f"qa_{shard_index}_{number}",
                    "image_id": row["image_id"],
                    "task_type": "relative_position",
                    "difficulty": {"band": "medium"},
                }
                for number, row in enumerate(shard_rows[:2])
            ]
            _write_jsonl(out_dir / "vlm_qa.jsonl", qa_rows)
            _write_jsonl(
                out_dir / "vlm_candidates.jsonl",
                [
                    {
                        "image_id": shard_rows[0]["image_id"] if shard_rows else "img_missing",
                        "status": "selected",
                        "requested_skill": "conditional_counting",
                        "reasoning_primitives": ["RELATE"],
                        "rejection_codes": [],
                    },
                    {
                        "image_id": shard_rows[0]["image_id"] if shard_rows else "img_missing",
                        "status": "rejected",
                        "requested_skill": "relative_position",
                        "rejection_codes": ["critic_rejected", "skill:missing_required_primitives"],
                    },
                ],
            )
            rejected_image_id = shard_rows[0]["image_id"] if shard_rows else "img_missing"
            _write_jsonl(
                out_dir / "vlm_question_rejections.jsonl",
                [
                    {
                        "image_id": rejected_image_id,
                        "code": "answer_contract:answer_th_not_normalizable",
                    }
                ],
            )
            _write_jsonl(
                out_dir / "vlm_image_rejections.jsonl",
                [{"image_id": rejected_image_id, "code": "image_no_objects"}],
            )
            (out_dir / "vlm_stats.json").write_text(
                json.dumps(
                    {
                        "images_processed": len(shard_rows),
                        "accepted_images": min(2, len(shard_rows)),
                        "accepted_questions": min(2, len(shard_rows)),
                        "cost_usd": 0.01,
                        "calls": 5,
                        "tokens_in": 100,
                        "tokens_out": 50,
                        "cache_hits": 0,
                    }
                ),
                encoding="utf-8",
            )
        elif module == "scripts.vlm_build_comparison":
            out_dir = Path(command[command.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            _write_jsonl(
                out_dir / "comparison.jsonl",
                [{"pair_id": "img_x::0", "image_id": "img_x", "variant_a": {}, "variant_b": {}}],
            )
            (out_dir / "comparison_meta.json").write_text(json.dumps({"pairs": 1, "images": 1}), encoding="utf-8")
            (out_dir / "thumb").mkdir(exist_ok=True)
            (out_dir / "full").mkdir(exist_ok=True)
        elif module == "scripts.build_qc_kit":
            out_dir = Path(command[command.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "index.html").write_text("<html></html>", encoding="utf-8")
        else:  # pragma: no cover - unexpected module
            raise AssertionError(f"unexpected command module {module}")

    monkeypatch.setattr("scripts.vlm_large_pilot._run_command", run)
    return launched


def test_execute_writes_report_frozen_pools_and_qc_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _prepare_dataset(tmp_path)
    monkeypatch.setattr("scripts.vlm_large_pilot.probe_generate_interface", _complete_interface)
    launched = _fake_commands(monkeypatch)
    args = build_parser().parse_args(_argv(dataset, "--execute", "--shards", "2"))
    result = run_pilot(args)
    report = result["report"]
    out_dir = dataset["out_dir"]
    assert report["status"] == "executed"
    assert report["sample"]["selected"] == _SAMPLE_SIZE
    assert report["sample"]["counts_by_domain"] == {"general_real": 6, "thai_real": 6}
    assert report["regression"]["count"] == 3
    assert report["pending_human_qc"]["human_verified_accuracy"] is None
    assert report["pending_human_qc"]["thai_naturalness"] is None
    assert report["pending_human_qc"]["status"].startswith("pending manual QC review")
    assert len(report["variants"]) == 3
    for variant in report["variants"]:
        metrics = variant["metrics"]
        assert variant["status"] == "completed"
        assert metrics["acceptance_yield"]["accepted_questions"] == 4
        assert metrics["acceptance_yield"]["valid_questions_per_image"] == round(4 / _SAMPLE_SIZE, 3)
        assert metrics["cost_usd"] == pytest.approx(0.02)
        assert metrics["cost_per_accepted_qa"] == pytest.approx(0.005)
        assert metrics["skill_coverage"]["distinct_skills_covered"] == 1
        assert metrics["rejection_funnel"]["status"] == "placeholder_derived_from_rejection_codes"
        assert metrics["yield_by_stratum"]
        assert variant["human_review"]["human_verified_accuracy"] is None
        assert variant["human_review"]["thai_naturalness"] is None
    assert report["totals"]["accepted_questions"] == 12
    assert report["totals"]["calls"] == 30
    assert report["totals"]["cost_usd"] == pytest.approx(0.06)
    # Two generation shards per variant plus comparison and QC-kit commands.
    assert len(launched) == 3 * 2 + 3 + 1
    # Frozen pools and the combined comparison bundle exist with hashes recorded.
    frozen_index = json.loads((out_dir / "frozen" / "index.json").read_text(encoding="utf-8"))
    assert set(frozen_index["pools"]) == {"revised", "image_conditioned", "image_conditioned_repair"}
    for variant in report["variants"]:
        frozen_dir = out_dir / "frozen" / variant["key"]
        manifest = json.loads((frozen_dir / "frozen_manifest.json").read_text(encoding="utf-8"))
        assert manifest["sample_fingerprint"] == report["sample"]["sample_fingerprint"]
        assert manifest["flags"] == variant["flags"]
        assert "vlm_candidates.jsonl" in manifest["files"]
        assert len(manifest["files"]["vlm_candidates.jsonl"]["sha256"]) == 64
    combined = [
        json.loads(line)
        for line in (out_dir / "comparison" / "comparison.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(combined) == 3
    assert {row["pair_id"].split("::")[0] for row in combined} == {
        "revised",
        "image_conditioned",
        "image_conditioned_repair",
    }
    assert (out_dir / "report.json").is_file()
    markdown = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "pending manual QC" in markdown
    assert "image_conditioned_repair" in markdown
    assert (out_dir / "qc_kit" / "index.html").is_file()
