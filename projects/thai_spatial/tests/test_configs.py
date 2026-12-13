"""Every config key must be declared by a Halo config class or a documented TRL/HF field.

Halo refuses a key none of the script's dataclasses declares (``agent-docs/reference/
configuration-reference.md`` → Parsing), but that check lives in `halo.configs.parser`, which imports
torch and is therefore not importable on this host. So this test rebuilds the same verdict statically:

- Halo's own config sources (``halo/configs/*.py``) are read with `ast`, resolving dataclass
  inheritance and skipping ``ClassVar`` and ``init=False`` fields (which the parser cannot set), so
  the allowlist is the actual declared field set of the script/classes the recipe targets.
- Fields declared by TRL/HF classes (``ModelConfig``, ``SFTConfig``, ``TrainingArguments``) are listed
  in `EXTERNAL_FIELDS`, each with the class that declares it and a Halo doc page that documents it; a
  test asserts every listed field appears in its cited page, and that the documented tables agree with
  the list.
- The documented config tables (SFTConfig, OfflineGRPOConfig, CommonScriptArguments,
  SFTScriptArguments) must all fall inside the derived allowlist, so a doc/AST drift fails here.

A typo'd key, or a key another script declares but this one does not (offline GRPO's hard-coded
prompt/completions/rewards columns are not ``prompt_field``/``completions_field``/``rewards_field``
YAML keys), fails `test_every_config_key_is_declared`.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

from thai_spatial.data.export.halo_offline_grpo import OFFLINE_GRPO_IMAGES_FIELD
from thai_spatial.data.export.halo_sft import SFT_CONVERSATION_FIELD, SFT_IMAGES_FIELD

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
HALO_CONFIGS_DIR = REPO_ROOT / "halo" / "configs"
CONFIG_REFERENCE = REPO_ROOT / "agent-docs" / "reference" / "configuration-reference.md"
SFT_CONFIG_DIR = PROJECT_ROOT / "configs" / "sft"
RL_CONFIG_DIR = PROJECT_ROOT / "configs" / "rl"


@dataclass(frozen=True)
class ClassFields:
    """One Halo config class's annotated fields and its base names (as written)."""

    module: str
    bases: tuple[str, ...]
    fields: frozenset[str]


@dataclass(frozen=True)
class ExternalField:
    """A field declared outside ``halo/configs`` and the Halo doc page that documents it."""

    declared_by: str
    doc: str


# Fields declared by the upstream classes. `ModelArguments` (halo/configs/script_arguments.py) subclasses
# TRL's ModelConfig; SFTConfig is TRL's SFTConfig; OfflineGRPOConfig subclasses transformers'
# TrainingArguments. Prose evidence: agent-docs/reference/configuration-reference.md, "Trainer-to-config
# quick reference" ("All configs also accept standard TrainingArguments fields ... ModelArguments ... is TRL's
# ModelConfig plus trust_remote_code") and agent-docs/optimization/peft.md#configuration (the LoRA fields).
EXTERNAL_FIELDS: dict[str, ExternalField] = {
    "model_name_or_path": ExternalField("ModelConfig", "agent-docs/reference/configuration-reference.md"),
    "model_revision": ExternalField("ModelConfig", "agent-docs/reference/configuration-reference.md"),
    "dtype": ExternalField("ModelConfig", "agent-docs/reference/configuration-reference.md"),
    "attn_implementation": ExternalField("ModelConfig", "agent-docs/reference/configuration-reference.md"),
    "use_peft": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_r": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_alpha": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_dropout": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_target_modules": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_task_type": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_modules_to_save": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "lora_target_parameters": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "use_dora": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "use_rslora": ExternalField("ModelConfig", "agent-docs/optimization/peft.md"),
    "max_length": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "packing": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "packing_strategy": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "eval_packing": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "padding_free": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "dataset_text_field": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "dataset_kwargs": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "chat_template_path": ExternalField("SFTConfig", "agent-docs/reference/configuration-reference.md"),
    "output_dir": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "per_device_train_batch_size": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "per_device_eval_batch_size": ExternalField("TrainingArguments", "agent-docs/parallelism/pipeline-parallelism.md"),
    "gradient_accumulation_steps": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "num_train_epochs": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "learning_rate": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "weight_decay": ExternalField("TrainingArguments", "agent-docs/optimization/flash-adamw.md"),
    "lr_scheduler_type": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "warmup_steps": ExternalField("TrainingArguments", "agent-docs/training-methods/sft.md"),
    "gradient_checkpointing": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "gradient_checkpointing_kwargs": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "save_steps": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "save_total_limit": ExternalField("TrainingArguments", "agent-docs/parallelism/large-scale-scenarios.md"),
    "save_only_model": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "eval_strategy": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "eval_steps": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "logging_steps": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "logging_first_step": ExternalField("TrainingArguments", "human-docs/huggingface-jobs.md"),
    "report_to": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "remove_unused_columns": ExternalField("TrainingArguments", "agent-docs/reference/configuration-reference.md"),
    "dataloader_num_workers": ExternalField("TrainingArguments", "agent-docs/infrastructure/docker.md"),
    "dataloader_drop_last": ExternalField("TrainingArguments", "agent-docs/reference/configuration-reference.md"),
    "bf16": ExternalField("TrainingArguments", "human-docs/configuration.md"),
    "use_liger_kernel": ExternalField("TrainingArguments", "agent-docs/reference/configuration-reference.md"),
    "logging_nan_inf_filter": ExternalField("TrainingArguments", "agent-docs/reference/configuration-reference.md"),
    "accelerator_config": ExternalField("TrainingArguments", "agent-docs/reference/configuration-reference.md"),
}

#: The halo classes each family's ``parse_script_args`` call builds; every key must be declared by this union.
FAMILY_CLASSES: dict[str, tuple[str, ...]] = {
    "sft": ("SFTScriptArguments", "SFTConfig", "ModelArguments", "ParallelismArguments"),
    "offline_grpo": ("OfflineGRPOScriptArguments", "OfflineGRPOConfig", "ModelArguments", "ParallelismArguments"),
}

#: External classes with no fields of their own that we still need: SFTConfig extends TrainingArguments.
EXTERNAL_PARENTS: dict[str, tuple[str, ...]] = {"SFTConfig": ("TrainingArguments",)}

#: Halo bases that own no YAML field, so resolving stops there.
NON_FIELD_BASES: frozenset[str] = frozenset({"ValidatedConfig"})


def _class_fields(node: ast.ClassDef) -> set[str]:
    """The YAML-settable field names of one class body: ClassVar and ``init=False`` fields are excluded."""
    names: set[str] = set()
    for statement in node.body:
        if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
            continue
        if ast.unparse(statement.annotation).startswith("ClassVar"):
            continue
        if _field_has_init_false(statement.value):
            continue
        names.add(statement.target.id)
    return names


def _field_has_init_false(value: ast.expr | None) -> bool:
    """Whether an annotation's value is ``field(..., init=False)``, which the YAML parser cannot set."""
    if not isinstance(value, ast.Call) or ast.unparse(value.func) != "field":
        return False
    return any(keyword.arg == "init" and ast.unparse(keyword.value) == "False" for keyword in value.keywords)


def halo_config_classes() -> dict[str, ClassFields]:
    """Every class in ``halo/configs/*.py`` with its annotated field names, ClassVar and init=False dropped."""
    classes: dict[str, ClassFields] = {}
    assert HALO_CONFIGS_DIR.is_dir(), f"Halo config sources not found at {HALO_CONFIGS_DIR}"
    for path in sorted(HALO_CONFIGS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            assert node.name not in classes, f"Halo config class {node.name} is defined in two modules"
            classes[node.name] = ClassFields(
                module=path.name,
                bases=tuple(ast.unparse(base) for base in node.bases),
                fields=frozenset(_class_fields(node)),
            )
    return classes


def resolve_halo_fields(name: str, *, _seen: frozenset[str] = frozenset()) -> set[str]:
    """The fields ``name`` declares plus everything its bases declare, external bases included."""
    if name in _seen:
        return set()
    classes = halo_config_classes()
    if name not in classes:
        raise AssertionError(f"{name} is not a class in halo/configs/*.py")
    entry = classes[name]
    fields = set(entry.fields)
    for base in entry.bases:
        if base in NON_FIELD_BASES:
            continue
        if base in classes:
            fields |= resolve_halo_fields(base, _seen=_seen | {name})
        else:
            fields |= resolve_external_fields(base)
    return fields


def resolve_external_fields(name: str) -> set[str]:
    """The documented upstream fields of ``name`` and of the upstream class it extends."""
    declared = {field for field, spec in EXTERNAL_FIELDS.items() if spec.declared_by == name}
    for parent in EXTERNAL_PARENTS.get(name, ()):
        declared |= resolve_external_fields(parent)
    return declared


@cache
def allowed_keys(family: str) -> frozenset[str]:
    """Every YAML key the classes of ``family`` declare."""
    allowed: set[str] = set()
    for name in FAMILY_CLASSES[family]:
        allowed |= resolve_halo_fields(name) if name in halo_config_classes() else resolve_external_fields(name)
    return frozenset(allowed)


def undeclared_keys(data: dict[str, Any], family: str) -> list[str]:
    """The top-level keys of ``data`` no class of ``family`` declares."""
    return sorted(set(data) - allowed_keys(family))


def family_config_paths(family: str) -> list[Path]:
    """The YAML recipes of one family, deterministically ordered."""
    if family == "sft":
        return sorted(SFT_CONFIG_DIR.glob("*.yaml"))
    return sorted(RL_CONFIG_DIR.glob("offline_grpo*.yaml"))


def load_config_data(path: Path) -> dict[str, Any]:
    """A recipe as a mapping; a non-mapping or empty file is a broken recipe."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path} must hold a mapping"
    assert data, f"{path} is empty"
    return data


def markdown_table_keys(text: str, heading: str) -> set[str]:
    """The backticked field names in the first column of the table under ``heading``."""
    lines = text.splitlines()
    level = len(heading) - len(heading.lstrip("#"))
    try:
        start = next(index for index, line in enumerate(lines) if line.startswith(heading))
    except StopIteration:  # pragma: no cover - a doc rename must fail loudly
        raise AssertionError(f"heading {heading!r} is absent from {CONFIG_REFERENCE}") from None
    keys: set[str] = set()
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("#"):
            if len(stripped) - len(stripped.lstrip("#")) <= level:
                break
            continue
        if not stripped.startswith("|"):
            continue
        first = next(cell.strip() for cell in stripped.strip("|").split("|"))
        if not first or first.lower() == "parameter" or set(first) <= {"-", ":", " "}:
            continue
        found = [key for key in re.findall(r"`([^`]+)`", first) if not key.endswith("*")]
        keys.update(found)
    return keys


def test_halo_ast_extraction_finds_the_declared_fields() -> None:
    """The AST extractor must see real fields, and must drop fields the YAML parser cannot set."""
    assert "conversation_field" in resolve_halo_fields("SFTScriptArguments")
    assert "assistant_message_template" in resolve_halo_fields("SFTScriptArguments")
    assert "max_prompt_length" in resolve_halo_fields("OfflineGRPOConfig")
    assert "max_length" in allowed_keys("sft"), "TRL SFTConfig declares max_length"
    assert "max_length" not in resolve_halo_fields("OfflineGRPOConfig"), "init=False fields are not YAML keys"
    assert "prompt_field" in resolve_halo_fields("OnlineGRPOScriptArguments")
    assert "prompt_field" not in allowed_keys("offline_grpo"), "online-only keys must not be allowed here"
    assert "expert_parallel_size" in resolve_halo_fields("ParallelismArguments")


@pytest.mark.parametrize("family", ["sft", "offline_grpo"])
def test_every_config_key_is_declared(family: str) -> None:
    """Every key of every recipe is declared by the script/config classes that recipe targets."""
    paths = family_config_paths(family)
    assert paths, f"no config files found for {family}"
    for path in paths:
        undeclared = undeclared_keys(load_config_data(path), family)
        assert not undeclared, (
            f"{path.name} sets {undeclared}, which {FAMILY_CLASSES[family]} do not declare (Halo would refuse "
            "them as unknown keys)"
        )


def test_typo_and_wrong_script_keys_are_rejected() -> None:
    """A typo, and a key another script declares, both fail the check the recipes pass through."""
    config = load_config_data(SFT_CONFIG_DIR / "qwen3.5-4b-vl-thai-spatial.yaml")
    typo = dict(config, max_lenght=16384)
    assert undeclared_keys(typo, "sft") == ["max_lenght"]
    offline = load_config_data(RL_CONFIG_DIR / "offline_grpo-qwen3.5-4b.yaml")
    for key in ("prompt_field", "completions_field", "rewards_field", "rewards"):
        assert undeclared_keys(dict(offline, **{key: "prompt"}), "offline_grpo") == [key]


def test_external_fields_are_documented_where_cited() -> None:
    """Every upstream field we allow appears in the Halo doc page its entry cites."""
    assert CONFIG_REFERENCE.is_file()
    reference = CONFIG_REFERENCE.read_text(encoding="utf-8")
    for key, spec in EXTERNAL_FIELDS.items():
        assert spec.declared_by in {"ModelConfig", "SFTConfig", "TrainingArguments"}
        cited = REPO_ROOT / spec.doc
        assert cited.is_file(), f"{key} cites missing doc {spec.doc}"
        assert key in cited.read_text(encoding="utf-8"), f"{key} is not documented in {spec.doc}"
        if spec.declared_by == "TrainingArguments":
            assert spec.doc != "agent-docs/reference/configuration-reference.md" or key in reference


def test_documented_config_tables_agree_with_the_allowlists() -> None:
    """The docs' field tables must fall inside the derived allowlists (docs/AST drift fails here)."""
    reference = CONFIG_REFERENCE.read_text(encoding="utf-8")
    sft_table = markdown_table_keys(reference, "### SFTConfig")
    assert {"max_length", "padding_free"} <= sft_table
    assert sft_table <= allowed_keys("sft"), sorted(sft_table - allowed_keys("sft"))
    common_table = markdown_table_keys(reference, "### CommonScriptArguments")
    assert {"dataset", "pad_token", "moe_balancing"} <= common_table
    assert common_table <= allowed_keys("sft"), sorted(common_table - allowed_keys("sft"))
    script_table = markdown_table_keys(reference, "### SFTScriptArguments")
    assert {"conversation_field", "images_field", "assistant_message_template"} <= script_table
    assert script_table <= allowed_keys("sft"), sorted(script_table - allowed_keys("sft"))
    offline_table = markdown_table_keys(reference, "## OfflineGRPOConfig")
    assert {"loss_type", "max_prompt_length", "use_chunked_grpo_logprobs"} <= offline_table
    assert offline_table <= allowed_keys("offline_grpo"), sorted(offline_table - allowed_keys("offline_grpo"))


def test_recipes_cite_their_reference_recipe() -> None:
    """Each recipe's comments name the Halo recipe/doc it was adapted from."""
    for family in ("sft", "offline_grpo"):
        for path in family_config_paths(family):
            text = path.read_text(encoding="utf-8")
            assert "Recipe basis:" in text, f"{path.name} does not cite its reference recipe"
            assert "examples/" in text or "agent-docs/" in text, f"{path.name} cites no Halo source"
            assert text.lstrip().startswith("#"), f"{path.name} must open with a comment block"


def test_sft_image_run_requirements() -> None:
    """Every SFT-VLM recipe carries the image-run keys the verified Halo path needs."""
    paths = family_config_paths("sft")
    assert len(paths) >= 5, "expected the 0.8B/2B/4B/4B-LoRA Qwen recipes and the Nemotron recipe"
    for path in paths:
        data = load_config_data(path)
        dataset = data["dataset"]
        assert isinstance(dataset, list) and len(dataset) == 1, f"{path.name}: one local JSONL source"
        assert isinstance(dataset[0], str) and dataset[0].startswith("/") and dataset[0].endswith(".jsonl")
        assert data["conversation_field"] == SFT_CONVERSATION_FIELD
        assert data["images_field"] == SFT_IMAGES_FIELD
        if path.name.endswith("-combined.yaml"):
            # The combined arm is the teammate's measured shorter-sequence, higher-batch LoRA SFT
            # recipe (4,096-token rows, bs2 x GA4), so the 8192-token/bs1 image-run floor does not apply.
            assert data["max_length"] == 4096
            assert data["per_device_train_batch_size"] == 2
        else:
            assert isinstance(data["max_length"], int) and data["max_length"] >= 8192
            assert data["per_device_train_batch_size"] == 1
        assert data["remove_unused_columns"] is False
        assert data["save_only_model"] is True
        assert data["report_to"] == "none"
        assert data["train_on_completions_only"] is True
        assert "assistant" in data["assistant_message_template"]
        assert data["test_size"] == 0.05
        for refused in ("packing", "padding_free", "text_only_model"):
            assert refused not in data, f"{path.name} must not set {refused} on an image run"
        assert data["output_dir"].startswith("/data/thai-spatial/ckpt/")


def test_qwen_sft_recipes_are_full_fine_tunes_on_a_pixel_processor() -> None:
    """The three Qwen3.5 SFT recipes pin FA2, cap pixels and train full weights."""
    paths = sorted(SFT_CONFIG_DIR.glob("qwen3.5-*-vl-thai-spatial.yaml"))
    assert [path.name for path in paths] == [
        "qwen3.5-0.8b-vl-thai-spatial.yaml",
        "qwen3.5-2b-vl-thai-spatial.yaml",
        "qwen3.5-4b-vl-thai-spatial.yaml",
    ]
    for path in paths:
        data = load_config_data(path)
        assert data["model_name_or_path"] in {"Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"}
        assert data["attn_implementation"] == "flash_attention_2"
        assert data["max_length"] == 16384
        assert data["max_pixels"] == 1003520
        assert "min_pixels" not in data
        assert data["pad_token"] == "<|endoftext|>"
        assert data["eos_token"] == "<|im_end|>"
        assert data["use_peft"] is False
        assert data["gradient_accumulation_steps"] == 8
        assert data["learning_rate"] == 1.0e-05
        assert data["lr_scheduler_type"] == "cosine"
        assert data["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
        assert "expert_parallel_size" not in data


def test_qwen_lora_recipe_targets_the_text_tower_only() -> None:
    """The 4B LoRA recipe uses the shipped LoRA keys and a regex that excludes the vision tower."""
    data = load_config_data(SFT_CONFIG_DIR / "qwen3.5-4b-vl-thai-spatial-lora.yaml")
    assert data["use_peft"] is True
    assert data["lora_r"] == 16
    assert data["lora_alpha"] == 32
    assert data["lora_dropout"] == 0.05
    pattern = data["lora_target_modules"]
    assert isinstance(pattern, str), "a list would also adapt the vision tower"
    assert "language_model" in pattern and "visual" not in pattern
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert projection in pattern


def test_nemotron_sft_recipe_is_the_ep8_image_run() -> None:
    """The Nemotron image recipe keeps the reference EP8 knobs and drops text_only_model/packing."""
    data = load_config_data(SFT_CONFIG_DIR / "nemotron-3.5-super-vl-ep8-thai-spatial.yaml")
    assert data["model_name_or_path"] == "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
    assert data["expert_parallel_size"] == 8
    assert data["fp32_grad_reduce"] is True
    assert data["moe_balancing"] == "bias_update"
    assert data["max_length"] == 8192
    assert data["learning_rate"] == 5.0e-06
    assert data["warmup_steps"] == 32
    assert data["save_steps"] == 1000
    assert data["pad_token"] == "<unk>"
    assert data["freeze_vision_tower"] is True
    assert data["use_peft"] is False
    for absent in ("attn_implementation", "min_pixels", "max_pixels", "text_only_model", "packing"):
        assert absent not in data, f"the Nemotron image recipe must not set {absent}"


def test_offline_grpo_recipes_are_image_runs() -> None:
    """Every offline-GRPO recipe carries the verified image-run keys and constraints."""
    paths = family_config_paths("offline_grpo")
    assert [path.name for path in paths] == [
        "offline_grpo-nemotron-3.5-super-vl-ep8.yaml",
        "offline_grpo-qwen3.5-4b-combined.yaml",
        "offline_grpo-qwen3.5-4b.yaml",
    ]
    for path in paths:
        data = load_config_data(path)
        dataset = data["dataset"]
        assert isinstance(dataset, list) and len(dataset) == 1 and str(dataset[0]).endswith(".jsonl")
        assert str(dataset[0]).startswith("/")
        assert data["images_field"] == OFFLINE_GRPO_IMAGES_FIELD
        assert data["generate_eval_examples"] is False
        assert data["loss_type"] == "grpo"
        assert data["advantage_method"] == "quantile_norm"
        assert data["policy_gradient_formulation"] == "prob_weighted"
        assert data["use_chunked_grpo_logprobs"] is True
        assert data["per_device_train_batch_size"] == 1
        assert data["per_device_eval_batch_size"] == 1
        assert data["gradient_accumulation_steps"] == 8
        assert data["max_prompt_length"] == 8192
        # The combined 75/25 recipe reuses one SFT LoRA base for both image sources and its behaviour
        # policy emits 512-token completions; the real-only recipes train full weights at 1024 tokens.
        combined_recipe = "combined" in path.name
        assert data["max_completion_length"] == (512 if combined_recipe else 1024)
        assert data["gradient_checkpointing"] is True
        assert data["test_size"] == 0.05
        assert data["report_to"] == "none"
        assert data["save_only_model"] is True
        assert data["remove_unused_columns"] is False
        assert data["dataloader_drop_last"] is True
        assert data["use_peft"] is bool(combined_recipe)
        for absent in ("prompt_field", "completions_field", "rewards_field", "packing", "max_length", "padding_free"):
            assert absent not in data, f"{path.name} must not set {absent} on the image run"


def test_offline_grpo_family_knobs() -> None:
    """EP reentrancy and the pixel-count cap follow the family: Nemotron EP8, Qwen FA2 + max_pixels."""
    qwen = load_config_data(RL_CONFIG_DIR / "offline_grpo-qwen3.5-4b.yaml")
    assert qwen["model_name_or_path"] == "Qwen/Qwen3.5-4B"
    assert qwen["attn_implementation"] == "flash_attention_2"
    assert qwen["max_pixels"] == 1003520
    assert qwen["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert qwen["pad_token"] == "<|endoftext|>"
    assert qwen["eos_token"] == "<|im_end|>"
    assert "expert_parallel_size" not in qwen
    nemotron = load_config_data(RL_CONFIG_DIR / "offline_grpo-nemotron-3.5-super-vl-ep8.yaml")
    assert nemotron["model_name_or_path"] == "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
    assert nemotron["expert_parallel_size"] == 8
    assert nemotron["gradient_checkpointing_kwargs"] == {"use_reentrant": True}
    assert nemotron["freeze_vision_tower"] is True
    assert nemotron["moe_balancing"] == "none"
    assert nemotron["pad_token"] == "<unk>"
    for absent in ("attn_implementation", "min_pixels", "max_pixels"):
        assert absent not in nemotron


# --- Launch wrappers --------------------------------------------------------------------------------------

LAUNCH_CASES = (
    ("scripts/launch_sft.sh", "configs/sft/qwen3.5-4b-vl-thai-spatial.yaml", "scripts/training/sft.py"),
    ("scripts/launch_offline_grpo.sh", "configs/rl/offline_grpo-qwen3.5-4b.yaml", "scripts/training/grpo/offline.py"),
)


def launch_env(**overrides: str | None) -> dict[str, str]:
    """A process environment without the execute permission, with the given names set (None removes them)."""
    env = dict(os.environ)
    env.pop("HALO_LAUNCH_ALLOW", None)
    for name, value in overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


@pytest.mark.parametrize(("script", "config", "target"), LAUNCH_CASES)
def test_launch_wrappers_are_shell_valid(script: str, config: str, target: str) -> None:
    """Both wrappers pass ``bash -n`` and print the in-image command on a dry run."""
    bash = shutil.which("bash")
    if bash is None:  # pragma: no cover - the competition hosts run bash
        pytest.skip("bash is not installed")
    checked = subprocess.run([bash, "-n", str(PROJECT_ROOT / script)], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr
    dry = subprocess.run(
        [bash, str(PROJECT_ROOT / script), config],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=launch_env(),
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "dry run" in dry.stdout
    assert f"torchrun --nproc_per_node=8 {target}" in dry.stdout
    assert "whitehalo shell" in dry.stdout
    assert "HALO_SCRATCH" in dry.stdout


@pytest.mark.parametrize(("script", "config", "target"), LAUNCH_CASES)
def test_launch_wrappers_refuse_execute_without_permission(script: str, config: str, target: str) -> None:
    """--execute without HALO_LAUNCH_ALLOW=1 exits non-zero and names the variable."""
    bash = shutil.which("bash")
    if bash is None:  # pragma: no cover
        pytest.skip("bash is not installed")
    executed = subprocess.run(
        [bash, str(PROJECT_ROOT / script), config, "--execute"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=launch_env(),
        check=False,
    )
    assert executed.returncode == 3
    assert "HALO_LAUNCH_ALLOW" in executed.stderr
    assert f"torchrun --nproc_per_node=8 {target}" in executed.stdout, "the plan is printed before the refusal"
    refused = subprocess.run(
        [bash, str(PROJECT_ROOT / script), config, "--env", "LD_PRELOAD=/tmp/evil.so"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=launch_env(),
        check=False,
    )
    assert refused.returncode == 2
    assert "not whitelisted" in refused.stderr
