"""Config and difficulty-scoring tests.

Both are load-bearing for reproducibility: a config change must change the hash,
an undeclared CLI override must fail, and the difficulty bands must move
monotonically with their features.
"""

from __future__ import annotations

import pytest

from thai_spatial.config import (
    ConfigError,
    apply_overrides,
    content_hash,
    deep_merge,
    get_path,
    load_config,
    resolve_env,
)
from thai_spatial.schemas import DifficultyBand
from thai_spatial.spatial.difficulty import (
    DifficultyConfig,
    DifficultyFeatures,
    score_difficulty,
)


def test_deep_merge_replaces_scalars_and_merges_mappings() -> None:
    merged = deep_merge({"a": {"b": 1, "c": 2}, "d": [1]}, {"a": {"c": 3}, "d": [2]})
    assert merged == {"a": {"b": 1, "c": 3}, "d": [2]}


def test_overrides_apply_to_existing_keys_only() -> None:
    config = {"a": {"b": 1}, "list": [1, 2]}
    assert apply_overrides(config, ["a.b=5", "list=[3]"])["a"]["b"] == 5
    assert apply_overrides(config, ["list=[3]"])["list"] == [3]
    with pytest.raises(ConfigError, match="undeclared key"):
        apply_overrides(config, ["a.missing=1"])
    with pytest.raises(ConfigError, match="passes through non-mapping"):
        apply_overrides(config, ["list.0=1"])
    with pytest.raises(ConfigError, match="key=value"):
        apply_overrides(config, ["nonsense"])


def test_load_config_hashes_content_deterministically(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\nb:\n  c: two\n", encoding="utf-8")
    first = load_config(path)
    second = load_config(path)
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 16
    assert content_hash({"b": 2, "a": 1}) == content_hash({"a": 1, "b": 2})
    changed = load_config(path, ["a=2"])
    assert changed.sha256 != first.sha256
    snapshot = first.write_snapshot(tmp_path / "out")
    assert snapshot.exists()
    assert (tmp_path / "out" / "config.sha256").read_text(encoding="utf-8").strip() == first.sha256


def test_load_config_rejects_missing_and_non_mapping(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)


def test_get_path_and_env_resolution(monkeypatch) -> None:
    assert get_path({"a": {"b": 2}}, "a.b") == 2
    assert get_path({"a": {}}, "a.b", default="x") == "x"
    monkeypatch.setenv("SOME_ROOT", "/tmp/root")
    assert resolve_env("${SOME_ROOT}/images") == "/tmp/root/images"
    with pytest.raises(ConfigError, match="is not set"):
        resolve_env("${MISSING_VAR_XYZ}/images")


def test_difficulty_is_monotone_on_each_axis() -> None:
    easy = score_difficulty(DifficultyFeatures())
    hard_compositional = score_difficulty(
        DifficultyFeatures(program_hops=3, logical_ops=2, relation_families=3, distinct_objects=5)
    )
    hard_perceptual = score_difficulty(
        DifficultyFeatures(detection_confidence_mean=0.4, min_object_area=0.005, occlusion=True, depth_layers=3)
    )
    hard_linguistic = score_difficulty(
        DifficultyFeatures(template_characters=120, direction_alias_ambiguity=0.8, frame_is_explicit=False)
    )
    assert hard_compositional.compositional > easy.compositional
    assert hard_perceptual.perceptual > easy.perceptual
    assert hard_linguistic.linguistic > easy.linguistic
    assert easy.band is DifficultyBand.EASY
    assert hard_compositional.overall > easy.overall


def test_difficulty_bands_are_configurable() -> None:
    features = DifficultyFeatures(
        program_hops=3, logical_ops=2, relation_families=3, distinct_objects=5, template_characters=110
    )
    strict = DifficultyConfig(band_easy_max=0.05, band_medium_max=0.20)
    assert score_difficulty(features, strict).band is DifficultyBand.HARD
    lenient = DifficultyConfig(band_easy_max=0.90, band_medium_max=0.95)
    assert score_difficulty(features, lenient).band is DifficultyBand.EASY


def test_difficulty_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="unknown difficulty config"):
        DifficultyConfig.from_mapping({"nope": 1})
    with pytest.raises(ValueError, match="at least 2"):
        DifficultyConfig(hops_at_saturation=1)
    with pytest.raises(ValueError, match="increasing"):
        DifficultyConfig(band_easy_max=0.8, band_medium_max=0.7)
    with pytest.raises(ValueError, match="non-negative"):
        DifficultyConfig(confidence_weight=-0.1)


def test_difficulty_features_refuse_out_of_range_values() -> None:
    with pytest.raises(ValueError, match="detection_confidence_mean"):
        DifficultyFeatures(detection_confidence_mean=1.5)
    with pytest.raises(ValueError, match="program_hops"):
        DifficultyFeatures(program_hops=0)
    with pytest.raises(ValueError, match="min_object_area"):
        DifficultyFeatures(min_object_area=-0.1)
