"""Shared pieces for the clean-export reproduction smoke: selection, images, generation, scoring.

Both reproduction jobs (the 40-row smoke and the three-repeat base-vs-trained measurement) run
the same steps from one import, so the prompt, the row selection, the native record rebuild and
the evaluator call cannot drift between them.

The module is stdlib + pyarrow + Pillow at import time; torch and transformers load inside
`load_model` so the CPU-side selection helpers stay usable without a GPU.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

#: This file lives at competition/hero-20261213/repro/; the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO_ROOT / "projects" / "thai_spatial"

#: The evaluation config whose system prompt every combined-arm run used.
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "eval" / "combined.yaml"

#: The published RL checkpoint (private) the combined arm's evaluation describes.
MODEL_REPO = "SmartWhatt/thai-spatial-4b-rl-combined"
MODEL_REVISION = "cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511"

#: The untouched base policy the adapter was trained from (public).
BASE_MODEL_REPO = "Qwen/Qwen3.5-4B"
BASE_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

#: The immutable payload revision of dataset tag v1.1.0 (private).
DATASET_REPO = "SmartWhatt/thai-spatial-unified"
DATASET_REVISION = "6c696f3c3265b225f703a565cf9c71a3e2cdf5d5"

#: The private dataset the job bundles and reproduction results are stored in.
HFJOBS_REPO = "SmartWhatt/thai-spatial-hfjobs"

#: Decoding settings the published evaluation records (`decoding` in evaluation_metrics.json).
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.0
SEED = 0

sys.path.insert(0, str(PROJECT_DIR))

from thai_spatial.data.ingest.unified_recovery import _qa_record  # noqa: E402
from thai_spatial.evaluation.config import load_eval_config  # noqa: E402
from thai_spatial.schemas import write_jsonl  # noqa: E402


def write_json(path: str | Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def sha256_bytes(payload: bytes) -> str:
    """Hex SHA-256 of one byte string."""
    return hashlib.sha256(payload).hexdigest()


def sha256_json(payload: Any) -> str:
    """Hex SHA-256 of a JSON-serializable value, serialized deterministically."""
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_clean_document(path: str | Path) -> dict[str, Any]:
    """Read the frozen clean-validation document built by `build_clean_val.py`."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not document.get("rows"):
        raise SystemExit(f"{path} holds no evaluation rows")
    if not document.get("native_qa_ids"):
        raise SystemExit(f"{path} holds no native_qa_ids map; it is not a clean-eval document")
    return document


def select_rows(document: dict[str, Any], limit: int, offset: int = 0, stride: int = 1) -> list[dict[str, Any]]:
    """Take a deterministic sample of the frozen selection, in document order.

    `stride=1` is the document prefix. A stride above one spreads a small sample across both
    sources: the document lists its 400 real-photo rows first, so `stride=20, limit=40` is 20 real
    plus 20 rendered rows and a small rerun check can speak to the mixed set.
    """
    if stride < 1:
        raise SystemExit(f"stride must be at least 1, got {stride}")
    rows = document["rows"][offset::stride][:limit]
    if len(rows) != limit:
        raise SystemExit(
            f"the frozen selection holds {len(document['rows'])} rows; {limit} requested from offset {offset} at stride {stride}"
        )
    return rows


def resolve_images(image_dir: str | Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    """Read the wanted unified image ids' bytes and recorded SHA-256 from the local image shards."""
    found: dict[str, dict[str, Any]] = {}
    for shard in sorted(Path(image_dir).glob("*.parquet")):
        table = pq.read_table(shard, columns=["image_id", "image", "sha256"])
        image_ids = table.column("image_id").to_pylist()
        payloads = table.column("image").combine_chunks().field("bytes").to_pylist()
        digests = table.column("sha256").to_pylist()
        for index, image_id in enumerate(image_ids):
            if image_id in wanted and image_id not in found:
                payload = payloads[index]
                digest = sha256_bytes(payload)
                if digest != digests[index]:
                    raise SystemExit(f"{shard}: image {image_id} bytes do not hash to its recorded sha256")
                found[image_id] = {"bytes": payload, "sha256": digests[index]}
        if len(found) == len(wanted):
            return found
    missing = sorted(wanted - set(found))
    raise SystemExit(f"{image_dir} is missing {len(missing)} image(s), e.g. {missing[:5]}")


def native_image_id(image_record: dict[str, Any]) -> str:
    """The native `img_<sha16>` id every image record carries, derived from the image's SHA-256."""
    return "img_" + str(image_record["sha256"])[:16]


def build_native_qa(rows: list[dict[str, Any]], image_records: dict[str, dict[str, Any]], out_path: Path) -> dict[str, str]:
    """Rebuild the native QARecord JSONL for the selected rows and return question_id -> qa_id."""
    records = []
    mapping: dict[str, str] = {}
    for row in rows:
        record = _qa_record(row, native_image_id=native_image_id(image_records[row["image_id"]]))
        mapping[row["question_id"]] = record.qa_id
        records.append(record)
    records.sort(key=lambda record: record.qa_id)
    write_jsonl(out_path, records)
    return mapping


def load_model(model_dir: str | Path) -> tuple[Any, Any]:
    """Load the repo's own processor and model class; greedy generation needs no custom code.

    FlashAttention-2 is tried before SDPA: on the H200 a multimodal prefill is several times
    faster with it, and the decoded text is the same greedy completion either way.
    """
    import torch
    import transformers

    processor = transformers.AutoProcessor.from_pretrained(str(model_dir))
    processor.tokenizer.padding_side = "left"
    errors: list[str] = []
    auto_class_names = tuple(
        name for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel") if getattr(transformers, name, None) is not None
    )
    for attention in ("flash_attention_2", "sdpa"):
        for name in auto_class_names:
            try:
                model = getattr(transformers, name).from_pretrained(
                    str(model_dir), dtype=torch.bfloat16, attn_implementation=attention
                )
                model.to("cuda:0")
                model.eval()
                print(f"[load] {model_dir}: {name} ({attention})", flush=True)
                return processor, model
            except Exception as exc:  # noqa: BLE001 - try the next class/backend, report every failure
                errors.append(f"{name}/{attention}: {type(exc).__name__}: {exc}")
    raise SystemExit("no transformers auto class loaded the model: " + " | ".join(errors))


def build_conversations(processor: Any, rows: list[dict[str, Any]], images: dict[str, bytes], system_prompt: str) -> list[tuple[str, Any]]:
    """Render the evaluator's chat messages through the model's native template."""
    conversations: list[tuple[str, Any]] = []
    for row in rows:
        image = Image.open(io.BytesIO(images[row["image_id"]]["bytes"])).convert("RGB")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": row["question_th"]}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        conversations.append((text, image))
    return conversations


def generate_completions(
    processor: Any,
    model: Any,
    conversations: list[tuple[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Greedy-decode one completion per conversation, batched; returns texts and per-batch timings."""
    import torch

    tokenizer = processor.tokenizer
    completions: list[str] = []
    timings: list[dict[str, Any]] = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start : start + batch_size]
        inputs = processor(
            text=[text for text, _ in batch],
            images=[image for _, image in batch],
            return_tensors="pt",
            padding=True,
        )
        moved = {key: (value.to("cuda:0") if torch.is_tensor(value) else value) for key, value in inputs.items()}
        prompt_width = int(moved["input_ids"].shape[1])
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **moved,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - started
        new_tokens = generated[:, prompt_width:]
        completions.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        generated_tokens = int((new_tokens != tokenizer.pad_token_id).sum())
        timings.append(
            {
                "batch_index": start // batch_size,
                "rows": len(batch),
                "seconds": round(elapsed, 2),
                "generated_tokens": generated_tokens,
                "tokens_per_second": round(generated_tokens / elapsed, 1) if elapsed else None,
            }
        )
        print(f"[generate] batch {start // batch_size + 1} rows={len(batch)} seconds={elapsed:.1f}", flush=True)
    return completions, timings


def write_predictions(
    rows: list[dict[str, Any]],
    completions: list[str],
    native_ids: dict[str, str],
    *,
    native_path: Path,
    combined_path: Path,
) -> None:
    """Write the two predictions files the two project evaluators read."""
    native_lines: list[dict[str, Any]] = []
    combined_lines: list[dict[str, Any]] = []
    for row, completion in zip(rows, completions, strict=True):
        native_lines.append({"qa_id": native_ids[row["question_id"]], "completion": completion, "sample_index": 0})
        combined_lines.append({"question_id": row["question_id"], "completion": completion, "sample_index": 0})
    native_path.parent.mkdir(parents=True, exist_ok=True)
    native_path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in native_lines), encoding="utf-8")
    combined_path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in combined_lines), encoding="utf-8")


def run_evaluate(
    *,
    native_qa: Path,
    native_predictions: Path,
    config_path: Path,
    output_dir: Path,
    model_id: str,
    model_revision: str | None,
    seed: int = SEED,
) -> tuple[str, dict[str, Any]]:
    """Score offline predictions with the project's evaluator; returns its command and metrics."""
    command = [
        sys.executable,
        "-m",
        "scripts.evaluate",
        "--model",
        model_id,
        "--qa",
        str(native_qa),
        "--split",
        "val",
        "--predictions",
        str(native_predictions),
        "--output-dir",
        str(output_dir),
        "--config",
        str(config_path),
        "--seed",
        str(seed),
    ]
    if model_revision is not None:
        command.extend(["--model-revision", model_revision])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PROJECT_DIR)
    completed = subprocess.run(command, cwd=str(PROJECT_DIR), env=environment, capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"scripts.evaluate failed ({completed.returncode}):\n{completed.stderr[-4000:]}")
    metrics = json.loads((Path(output_dir) / "metrics.json").read_text(encoding="utf-8"))
    return " ".join(command), metrics


def run_evaluate_combined(
    *,
    manifest: Path,
    combined_predictions: Path,
    baseline_predictions: Path | None = None,
    output_dir: Path,
    model_id: str,
    model_revision: str | None,
) -> tuple[str, dict[str, Any]]:
    """Cross-check the strict accuracy with the combined-manifest evaluator; returns its command and metrics.

    `baseline_predictions` adds the evaluator's paired comparison (discordant counts and McNemar).
    """
    command = [
        sys.executable,
        "-m",
        "scripts.evaluate_combined",
        "--manifest",
        str(manifest),
        "--predictions",
        str(combined_predictions),
        "--output-dir",
        str(output_dir),
        "--model",
        model_id,
    ]
    if baseline_predictions is not None:
        command.extend(["--baseline", str(baseline_predictions)])
    if model_revision is not None:
        command.extend(["--model-revision", model_revision])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PROJECT_DIR)
    completed = subprocess.run(command, cwd=str(PROJECT_DIR), env=environment, capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"scripts.evaluate_combined failed ({completed.returncode}):\n{completed.stderr[-4000:]}")
    metrics = json.loads((Path(output_dir) / "metrics.json").read_text(encoding="utf-8"))
    return " ".join(command), metrics


def aggregate_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    """The strict/lenient/compliance/Thai block the manifest and the report quote."""
    overall = metrics["overall"]
    keys = (
        "num_rows",
        "accuracy_strict",
        "accuracy_lenient",
        "compliance_rate",
        "thai_language_consistency_rate",
        "unparseable_answers",
    )
    return {key: overall.get(key) for key in keys}


def upload_results(out_dir: Path, run_id: str) -> dict[str, Any]:
    """Upload one result directory to the private job-dataset repo under `repro/<run_id>`."""
    from huggingface_hub import HfApi

    api = HfApi()
    url = api.upload_folder(
        repo_id=HFJOBS_REPO,
        repo_type="dataset",
        folder_path=str(out_dir),
        path_in_repo=f"repro/{run_id}",
        commit_message=f"reproduction {run_id}",
    )
    return {"repo_id": HFJOBS_REPO, "path_in_repo": f"repro/{run_id}", "commit": getattr(url, "oid", None)}


def prompt_identity(config_path: Path) -> dict[str, Any]:
    """The prompt's identity, so a metric can be traced to the exact wording that produced it."""
    config = load_eval_config(config_path)
    return {
        "config": str(config_path),
        "prompt_version": config.prompt_version,
        "system_prompt": config.system_prompt,
        "system_prompt_sha256": sha256_bytes(config.system_prompt.encode("utf-8")),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
