"""Build the combined real+rendered Halo SFT JSONL and its sealed manifest.

A thin CLI over `thai_spatial.data.export.combined_sft`: it takes the recovered native records, the
two curated Thai conversation files and the one combined system prompt, then writes the mixed image +
text rows and the manifest naming every realized count, input hash and skipped row. The prompt comes
from a text file or from the combined config's ``system_prompt``; exactly one source is required,
because ``prompts/combined_system_th.txt`` is not checked in and the training rows must carry the same
prompt the evaluation sends. It uses only the standard library and PyYAML, so it runs on the Modal CPU
image and on a laptop alike, and it never reads the network.

    python -m scripts.build_combined_sft \\
        --records-dir <export>/records \\
        --curated-reasoning /tmp/thai_reasoning.jsonl \\
        --curated-replay /tmp/thai_replay.jsonl \\
        --combined-config configs/posttrain/combined.yaml \\
        --output <export>/sft/combined_train.jsonl \\
        --manifest-out <export>/sft/combined_train.manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, load_yaml
from thai_spatial.data.export.combined_sft import (
    DEFAULT_PROMPT_VERSION,
    CombinedSft,
    CombinedSftError,
    SftTargets,
    build_combined_sft,
    write_combined_sft,
)
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.schemas import SchemaError


def build_parser() -> argparse.ArgumentParser:
    """The combined SFT build command's argument parser."""
    defaults = SftTargets()
    parser = argparse.ArgumentParser(
        prog="build_combined_sft",
        description="Build the combined real+rendered Halo SFT JSONL and its sealed manifest.",
    )
    parser.add_argument(
        "--records-dir",
        type=Path,
        required=True,
        help="directory holding the recovered images.jsonl and qa.jsonl (the image storage root is its parent)",
    )
    parser.add_argument(
        "--curated-reasoning", type=Path, required=True, help="curated Thai reasoning conversations JSONL"
    )
    parser.add_argument(
        "--curated-replay", type=Path, required=True, help="curated Thai instruction-replay conversations JSONL"
    )
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="file holding the combined system prompt text",
    )
    prompt_source.add_argument(
        "--combined-config",
        type=Path,
        default=None,
        help="combined YAML whose system_prompt (and prompt_version) the rows and manifest carry",
    )
    parser.add_argument("--output", type=Path, required=True, help="combined SFT JSONL to write")
    parser.add_argument(
        "--manifest-out", type=Path, required=True, help="sealed manifest JSON to write beside the JSONL"
    )
    parser.add_argument(
        "--rendered-rows", type=int, default=defaults.rendered_rows, help="rendered image rows to sample"
    )
    parser.add_argument(
        "--real-rows", type=int, default=defaults.real_rows, help="real image rows to sample"
    )
    parser.add_argument(
        "--text-rows", type=int, default=defaults.text_rows, help="curated text rows to mix in"
    )
    parser.add_argument("--seed", type=int, default=defaults.seed, help="seed of the deterministic hash rank")
    return parser


def read_system_prompt_file(path: str | Path) -> str:
    """The prompt text from a file, without the exporter's one trailing newline."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise CombinedSftError(f"the system prompt file {target} does not exist")
    prompt = target.read_text(encoding="utf-8").rstrip("\r\n")
    if not prompt.strip():
        raise CombinedSftError(f"the system prompt file {target} is empty")
    return prompt


def read_combined_prompt(path: str | Path) -> tuple[str, str]:
    """The combined config's system prompt and prompt revision, refusing an absent or blank prompt."""
    target = Path(path).expanduser()
    document = load_yaml(target)
    prompt = document.get("system_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise CombinedSftError(f"the combined config {target} carries no non-empty system_prompt")
    version = document.get("prompt_version", DEFAULT_PROMPT_VERSION)
    if not isinstance(version, str) or not version.strip():
        raise CombinedSftError(f"the combined config {target} carries an empty prompt_version")
    return prompt, version


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Write one deterministic JSON manifest (sorted keys, UTF-8, one trailing newline)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(manifest), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the build; returns 0 on success and 2 on a refused input."""
    args = build_parser().parse_args(argv)
    try:
        if args.combined_config is not None:
            system_prompt, prompt_version = read_combined_prompt(args.combined_config)
        else:
            system_prompt = read_system_prompt_file(args.system_prompt_file)
            prompt_version = DEFAULT_PROMPT_VERSION
        targets = SftTargets(
            rendered_rows=args.rendered_rows,
            real_rows=args.real_rows,
            text_rows=args.text_rows,
            seed=args.seed,
        )
        built: CombinedSft = build_combined_sft(
            args.records_dir,
            args.curated_reasoning,
            args.curated_replay,
            system_prompt,
            targets,
            prompt_version=prompt_version,
        )
        output_entry = write_combined_sft(args.output, built)
        write_manifest(args.manifest_out, {**built.manifest, "output": output_entry})
    except (CombinedSftError, ExportError, SchemaError, ConfigError, FileNotFoundError) as exc:
        print(f"build_combined_sft: {exc}", file=sys.stderr)
        return 2
    summary = {
        **built.summary,
        "output": output_entry,
        "manifest": str(args.manifest_out),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
