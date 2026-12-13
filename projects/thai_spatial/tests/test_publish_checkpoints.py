"""Unit tests for the publication helpers: ancestry, file staging, comparison and model cards.

No test touches the network or a GPU; the Hugging Face upload itself runs only inside the publish stage.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from scripts.publish_checkpoints import (
    ADAPTER_REPO_FILES,
    _publish_repository,
    compare_merged_trees,
    copy_adapter_repo_files,
    main,
    merged_model_facts,
    read_adapter_facts,
    render_model_card,
    rewrite_adapter_base,
    sha256_file,
    tree_checksums,
    validate_adapter_ancestry,
)

BASE_HUB = "Qwen/Qwen3.5-4B"
BASE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def write_adapter(directory: Path, *, base: str, revision: str | None, alpha: int = 64) -> None:
    """Write a minimal adapter directory with the files a repository needs."""
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "base_model_name_or_path": base,
        "revision": revision,
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": alpha,
        "target_modules": ".*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj))",
        "task_type": "CAUSAL_LM",
    }
    for name in ADAPTER_REPO_FILES:
        if name == "adapter_config.json":
            continue
        payload = b"weights" if name.endswith(".safetensors") else b"{}"
        (directory / name).write_bytes(payload)
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")


def test_adapter_facts_read_the_ancestry_and_weight_checksum(tmp_path: Path) -> None:
    directory = tmp_path / "sft"
    write_adapter(directory, base=BASE_HUB, revision=BASE_REV)
    facts = read_adapter_facts(directory)
    assert facts.base_model_name_or_path == BASE_HUB
    assert facts.base_revision == BASE_REV
    assert facts.peft_type == "LORA"
    assert facts.rank == 32 and facts.alpha == 64
    assert facts.adapter_sha256 == sha256_file(directory / "adapter_model.safetensors")
    with pytest.raises(FileNotFoundError):
        read_adapter_facts(tmp_path / "missing")


def test_validate_ancestry_accepts_base_sft_then_merged_sft_delta(tmp_path: Path) -> None:
    sft_dir, rl_dir = tmp_path / "sft", tmp_path / "rl"
    merged_sft = str(tmp_path / "sft-merged")
    write_adapter(sft_dir, base=BASE_HUB, revision=BASE_REV)
    write_adapter(rl_dir, base=merged_sft, revision=None)
    sft = read_adapter_facts(sft_dir)
    rl = read_adapter_facts(rl_dir)
    ancestry = validate_adapter_ancestry(BASE_HUB, BASE_REV, sft, rl, merged_sft)
    assert ancestry["verdict"] == "rl_adapter_is_a_delta_on_the_merged_sft_checkpoint"
    assert ancestry["apply_order"][0].startswith("merge the SFT adapter")
    assert "do not merge both adapters" in ancestry["warning"]


def test_validate_ancestry_refuses_a_cumulative_or_unknown_rl_adapter(tmp_path: Path) -> None:
    sft_dir, rl_dir = tmp_path / "sft", tmp_path / "rl"
    merged_sft = str(tmp_path / "sft-merged")
    write_adapter(sft_dir, base=BASE_HUB, revision=BASE_REV)
    write_adapter(rl_dir, base=BASE_HUB, revision=BASE_REV)
    sft = read_adapter_facts(sft_dir)
    rl = read_adapter_facts(rl_dir)
    with pytest.raises(ValueError, match="not the mixed-SFT merged checkpoint"):
        validate_adapter_ancestry(BASE_HUB, BASE_REV, sft, rl, merged_sft)
    write_adapter(rl_dir, base=merged_sft, revision=None)
    rl = read_adapter_facts(rl_dir)
    with pytest.raises(ValueError, match="SFT adapter's base revision"):
        validate_adapter_ancestry(BASE_HUB, "other-revision", sft, rl, merged_sft)


def test_adapter_repo_staging_requires_every_servable_file(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    write_adapter(adapter, base=BASE_HUB, revision=BASE_REV)
    target = tmp_path / "repo"
    copied = copy_adapter_repo_files(adapter, target)
    assert sorted(copied) == sorted(ADAPTER_REPO_FILES)
    assert (target / "adapter_model.safetensors").is_file()
    (adapter / "chat_template.jinja").unlink()
    with pytest.raises(FileNotFoundError, match="chat_template"):
        copy_adapter_repo_files(adapter, tmp_path / "repo2")


def test_rewrite_adapter_base_points_at_the_fresh_sft_merge(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    write_adapter(adapter, base="/old/merged", revision=None)
    rewrite_adapter_base(adapter, "/fresh/sft")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["base_model_name_or_path"] == "/fresh/sft"


def write_safetensors(path: Path, dtype: str, tensor_count: int = 2) -> None:
    """Write a valid safetensors file: an 8-byte header length, the JSON header, then the payload."""
    header = {
        f"tensor_{index}": {"dtype": dtype, "shape": [1], "data_offsets": [index * 2, index * 2 + 2]}
        for index in range(tensor_count)
    }
    payload = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + b"\x00" * (tensor_count * 2))


def write_merged(
    directory: Path, *, readme: bytes = b"base readme", dtype: str = "BF16", tensor_count: int = 2
) -> None:
    """Write the files a merged checkpoint must carry, with two shards and a vision key."""
    directory.mkdir(parents=True, exist_ok=True)
    write_safetensors(directory / "model-00001-of-00002.safetensors", dtype, tensor_count)
    write_safetensors(directory / "model-00002-of-00002.safetensors", dtype, tensor_count)
    index = {
        "weight_map": {
            "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.visual.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors",
        }
    }
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    config = {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "torch_dtype": "bfloat16"}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name in (
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        (directory / name).write_text("{}", encoding="utf-8")
    (directory / "README.md").write_bytes(readme)


def test_merged_model_facts_keep_the_vision_tower_and_flag_bf16(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    write_merged(merged)
    facts = merged_model_facts(merged)
    assert facts["vision_tensor_count"] == 1
    assert facts["tensor_count"] == 3
    assert facts["torch_dtype"] == "bfloat16"
    assert facts["bf16_weights"] is True
    assert facts["no_quantization"] is True
    assert facts["safetensors_dtypes"] == {"BF16": 4}
    assert facts["has_generation_config"] is False
    (merged / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config"):
        merged_model_facts(merged)


def test_compare_merged_trees_decides_on_weight_shards_config_and_template(tmp_path: Path) -> None:
    reference, produced = tmp_path / "reference", tmp_path / "produced"
    write_merged(reference)
    write_merged(produced, readme=b"a different copied readme")
    comparison = compare_merged_trees(tree_checksums(reference), tree_checksums(produced))
    assert comparison["weights_identical"] is True
    assert "README.md" in comparison["non_critical_mismatch"]
    write_merged(produced, readme=b"a different copied readme", tensor_count=3)
    comparison = compare_merged_trees(tree_checksums(reference), tree_checksums(produced))
    assert comparison["weights_identical"] is False
    assert comparison["weight_mismatch"]


def _card_context() -> dict:
    return {
        "base": {"hub_id": BASE_HUB, "revision": BASE_REV},
        "repos": {
            "sft_adapter": "SmartWhatt/thai-spatial-4b-sft-real",
            "rl_adapter": "SmartWhatt/thai-spatial-4b-rl-real-lora",
            "rl_merged": "SmartWhatt/thai-spatial-4b-rl-real",
        },
        "dataset": {
            "repo_id": "SmartWhatt/thai-spatial-real-frozen",
            "revision": "0262f5c14eed9ffda4d4656513187aa7a73d41f9",
            "version": "real-v1.0.0",
            "yesno_question_share": 0.539,
            "label_defect": "35.3% of the label-answer rows are",
        },
        "evaluation": {
            "fixed_set_name": "val500",
            "fixed_set_rows": 500,
            "prompt_version": "eval_system_th/1",
            "val_rows": 500,
            "test_rows": 500,
            "val_strict": 0.788,
            "test_strict": 0.812,
            "val_lenient": 0.856,
            "test_lenient": 0.886,
            "val_compliance": 0.92,
            "test_compliance": 0.906,
            "val_thai": 0.469,
            "test_thai": 0.426,
            "val_well_posed": 0.847,
            "test_well_posed": 0.810,
        },
        "recipe": {
            "sft": {
                "rows": 4119,
                "prompt_version": "eval_system_th/1",
                "lora_r": 32,
                "lora_alpha": 64,
                "steps": 490,
                "learning_rate": 5e-5,
            },
            "rl": {
                "prompt_pool": 500,
                "group_size": 8,
                "steps": 475,
                "learning_rate": 1e-6,
                "lora_r": 32,
                "lora_alpha": 64,
                "behaviour_step": 490,
            },
        },
        "halo_release": "1.3.1",
        "license": {"base_license": "apache-2.0", "base_gated": False},
        "ancestry": {"merged_sft_reference": "${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/merged"},
        "published_revision_line": "Published private revision: `abc123`",
        "precision": {
            "dtype": "bfloat16",
            "bf16_weights": True,
            "no_quantization": True,
            "safetensors_dtypes": {"BF16": 100},
            "quantization_note": "The checkpoint is not quantized",
            "generation_config": (
                "the upstream base ships no generation_config.json; one is written here from the "
                "base text config's token ids only"
            ),
        },
        "loading": "See the loading commands.",
    }


@pytest.mark.parametrize("kind", ["sft_adapter", "rl_adapter", "rl_merged"])
def test_model_cards_state_the_contract_limitations_and_competition_position(kind: str) -> None:
    card = render_model_card(kind, _card_context())
    assert "not human-verified" in card
    assert "yes/no" in card
    assert "private" in card
    assert "White Circle Halo Competition" in card
    assert "apache-2.0" in card
    assert "Published private revision: `abc123`" in card
    assert "78.8%" in card and "81.2%" in card
    if kind == "rl_adapter":
        assert "**delta**" in card
        assert "do not merge it into the base model without the SFT stage" in card
    if kind == "rl_merged":
        assert "vision tower" in card
        assert "exactly once" in card


def test_model_cards_count_the_publication_and_refuse_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown model card kind"):
        render_model_card("something_else", _card_context())


class _Sibling:
    def __init__(self, path: str, size: int = 1) -> None:
        self.rfilename = path
        self.size = size
        self.lfs = None


class _RepoInfo:
    def __init__(self, private: bool) -> None:
        self.private = private
        self.sha = "a" * 40
        self.siblings = [_Sibling("README.md")]


class _FakeApi:
    """Minimal HfApi double for the upload-ordering contract."""

    def __init__(self, *, exists: bool, private_before: bool = False, private_after: bool = True) -> None:
        self.exists = exists
        self.private_before = private_before
        self.private_after = private_after
        self.uploads = 0
        self.created = 0

    def repo_exists(self, repo_id: str) -> bool:
        return self.exists

    def repo_info(self, repo_id: str, files_metadata: bool = False) -> _RepoInfo:
        return _RepoInfo(self.private_before)

    def create_repo(self, repo_id: str, private: bool, exist_ok: bool) -> None:
        assert private is True
        self.created += 1
        self.exists = True

    def upload_folder(self, repo_id: str, folder_path: str, commit_message: str) -> object:
        self.uploads += 1
        self.private_before = self.private_after
        return type("Commit", (), {"oid": "b" * 40})()


def test_publish_repository_refuses_a_public_repo_before_uploading(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("card", encoding="utf-8")
    api = _FakeApi(exists=True, private_before=False)
    with pytest.raises(RuntimeError, match="public"):
        _publish_repository(api, "SmartWhatt/weights", tmp_path, private=True, commit_message="upload")
    assert api.uploads == 0


def test_publish_repository_creates_private_and_verifies_after_upload(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("card", encoding="utf-8")
    api = _FakeApi(exists=False, private_after=True)
    repo = _publish_repository(api, "SmartWhatt/weights", tmp_path, private=True, commit_message="upload")
    assert api.created == 1 and api.uploads == 1
    assert repo["private"] is True


def test_main_returns_two_for_a_malformed_job(tmp_path: Path) -> None:
    job = tmp_path / "job.json"
    job.write_text('{"stage": "publish"}', encoding="utf-8")
    assert main(["--job", str(job)]) == 2


def test_merged_model_facts_aggregate_every_shard_dtype(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    write_merged(merged)
    write_safetensors(merged / "model-00002-of-00002.safetensors", "F32", 2)
    facts = merged_model_facts(merged)
    assert facts["safetensors_dtypes"] == {"BF16": 2, "F32": 2}
    assert facts["bf16_weights"] is False
    assert facts["no_quantization"] is True
