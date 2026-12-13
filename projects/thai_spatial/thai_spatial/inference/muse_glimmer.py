"""In-process Muse Glimmer inference for the Thai spatial hero run: load, render, sample, parse.

The HF Jobs container runs one process with no rollout server, so rollouts and evaluations go
through transformers in this process. Prompts render with the same pinned Muse Glimmer template the
trainer pins, images read with the release processor, and a generated turn splits back into its
native ``to=self`` reasoning segment and its ``to=user`` answer segment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

#: The pinned Halo template, relative to the checkout root.
TEMPLATE_RELATIVE_PATH = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

#: The native segment opener: a sender head, then the body up to its closer.
_SEGMENT_RE = re.compile(
    r"<\|start\|>(?P<head>[^<]*?)<\|message\|>(?P<body>.*?)(?P<close><\|eom\|>|<\|eot\|>|$)",
    re.DOTALL,
)

#: A draft answer block the model may write inside its own reasoning before the final segment.
_DRAFT_ANSWER_RE = re.compile(r"<\s*answer\s*>.*?<\s*/\s*answer\s*>", re.DOTALL | re.IGNORECASE)

#: The recipient a reasoning segment addresses, and the one an answer segment addresses.
_RECIPIENT_SELF = "self"
_RECIPIENT_USER = "user"


@dataclass(frozen=True)
class NativeReply:
    """One generated turn split into the pieces the trainer stores and the reward scores."""

    reasoning: str
    answer: str
    has_reasoning: bool
    has_answer: bool
    ended: bool

    @property
    def clean_text(self) -> str:
        """The marker-free text the reward scores: reasoning first, then the answer.

        A draft ``<answer>`` block the model writes inside its reasoning is not the answer the turn
        ends on: the final ``to=user`` segment is. Removing the drafts keeps the reward's single-block
        extraction honest instead of rejecting the turn for carrying two blocks.
        """
        reasoning = self.reasoning
        if self.has_answer:
            reasoning = _DRAFT_ANSWER_RE.sub(" ", reasoning)
        parts = [part for part in (reasoning.strip(), self.answer) if part]
        return "\n\n".join(parts)

    def completion_message(self) -> dict[str, Any]:
        """The assistant message Halo renders, which the template splits back into native segments.

        Raises for a turn that never wrote a final ``to=user`` segment: the template closes every assistant
        turn it renders, so rendering such a turn would supervise a whole answer segment the model never
        sampled. Callers drop those turns from the export instead.
        """
        if not self.has_answer or not self.answer.strip():
            raise ValueError(
                "a generated turn with no final to=user answer segment has no assistant message to render; "
                "drop it from the export instead of synthesizing an answer"
            )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": [{"type": "text", "text": self.answer}],
        }
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return message


def load_model(
    path: str,
    revision: str | None = None,
    *,
    device: str = "cuda",
    adapter: str | None = None,
    attn_implementation: str | None = None,
):
    """The bf16 composite on one device, optionally with a trained LoRA adapter applied."""
    import torch
    import transformers

    model_class = getattr(transformers, "MuseGlimmerForConditionalGeneration", None)
    if model_class is None:
        model_class = transformers.AutoModelForImageTextToText
    kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if revision is not None:
        kwargs["revision"] = revision
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = model_class.from_pretrained(path, **kwargs)
    model.to(device)
    model.eval()
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    return model


def render_prompt(processor, system_prompt: str, question_th: str) -> str:
    """The chat-template text of one system+image+question prompt, ending on the assistant opener."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question_th}]},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_groups(
    processor,
    model,
    texts: list[str],
    images: list,
    *,
    num_samples: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_new_tokens: int = 768,
    do_sample: bool = True,
    device: str = "cuda",
) -> list[list[str]]:
    """Generate ``num_samples`` turns per one-image prompt; returns one decoded list per prompt.

    The processor tensors carry no batch dimension for the text and image columns, so callers pass one
    prompt per call; a group of samples is one call with ``num_return_sequences``.
    """
    import torch

    if len(texts) != len(images):
        raise ValueError(f"{len(texts)} prompts but {len(images)} images; one image belongs to each prompt")
    inputs = dict(processor(text=texts, images=images, return_tensors="pt", add_special_tokens=False))
    inputs = {name: (value.to(device) if hasattr(value, "to") else value) for name, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            top_k=0,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_samples,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    decoder = processor.tokenizer
    decoded = [
        decoder.decode(outputs[row, prompt_length:], skip_special_tokens=False) for row in range(outputs.shape[0])
    ]
    return [decoded[index * num_samples : (index + 1) * num_samples] for index in range(len(texts))]


def parse_native_turn(text: str) -> NativeReply:
    """Split one generated assistant turn into its native reasoning and answer segments.

    A turn that emits no segment marker at all is scored as a plain answer, so only the format check
    sees the difference rather than the reward silently paying nothing. The decoded text starts just
    after the prompt's ``<|start|>assistant`` opener, so that opener is restored before scanning.
    """
    if not text.startswith("<|start|>"):
        text = "<|start|>assistant" + text
    reasoning_parts: list[str] = []
    answer = ""
    has_reasoning = False
    has_answer = False
    ended = False
    for match in _SEGMENT_RE.finditer(text):
        head = match.group("head").strip()
        if not head.startswith("assistant"):
            continue
        body = match.group("body").strip()
        recipient = _recipient(head)
        ended = match.group("close") == "<|eot|>"
        if recipient == _RECIPIENT_SELF:
            has_reasoning = True
            if body:
                reasoning_parts.append(body)
        elif recipient in (None, _RECIPIENT_USER):
            has_answer = True
            answer = body
    if not has_answer and not has_reasoning:
        stripped = _strip_markers(text).strip()
        return NativeReply(reasoning="", answer=stripped, has_reasoning=False, has_answer=bool(stripped), ended=ended)
    return NativeReply(
        reasoning="\n\n".join(reasoning_parts),
        answer=answer,
        has_reasoning=has_reasoning,
        has_answer=has_answer,
        ended=ended,
    )


def _recipient(head: str) -> str | None:
    for token in head.split():
        if token.startswith("to="):
            return token[len("to=") :].strip()
    return None


def _strip_markers(text: str) -> str:
    return _SEGMENT_RE.sub(lambda match: match.group("body"), text).replace("<|start|>assistant", "")


#: The per-token tensors a processor output carries that pad along the sequence axis.
_SEQUENCE_KEYS = frozenset({"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"})


def load_processor(model_id: str, revision: str | None, template_path: str | Path):
    """The release processor with the pinned Halo template installed on its tokenizer.

    The template renders its own BOS and the tokenizer's post-processor prepends a second one, so every
    serving, rollout and evaluation prompt is tokenized with ``add_special_tokens=False`` and the single
    BOS the training render carries. :func:`verify_single_bos` checks that contract on the loaded
    processor.
    """
    from transformers import AutoProcessor

    kwargs = {"revision": revision} if revision is not None else {}
    processor = AutoProcessor.from_pretrained(model_id, **kwargs)
    processor.tokenizer.chat_template = Path(template_path).read_text(encoding="utf-8")
    processor.tokenizer.padding_side = "left"
    verify_single_bos(processor)
    return processor


def verify_single_bos(processor) -> list[int]:
    """Raise unless the serving tokenization path carries exactly one BOS, at position 0.

    Renders and tokenizes a probe prompt through the same path every rollout and evaluation uses, so a
    processor that starts prepending a special token again fails here instead of conditioning the policy
    on a prompt the trainer never renders. Returns the probe's token ids.
    """
    tokenizer = processor.tokenizer
    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is None:
        raise ValueError(f"{type(processor).__name__} carries no BOS token, so the single-BOS contract cannot hold")
    text = render_prompt(processor, "ตรวจสอบจำนวนโทเคน", "ตรวจสอบจำนวนโทเคน")
    items = prepare_single_prompt(processor, [text], [Image.new("RGB", (640, 480))])
    input_ids = items[0]["input_ids"][0].tolist()
    if input_ids[0] != bos_token_id or input_ids.count(bos_token_id) != 1:
        raise ValueError(
            f"the serving prompt must start with exactly one BOS (id {bos_token_id}) and carries "
            f"{input_ids.count(bos_token_id)} of {input_ids[:8]}; tokenize with add_special_tokens=False"
        )
    return input_ids


def prepare_single_prompt(processor, texts: list[str], images: list) -> list[dict[str, Any]]:
    """The processor tensors of each one-image prompt, unbatched (one row per call).

    ``add_special_tokens=False`` because the pinned template already renders its own BOS: the processor
    default prepends a second one, which the trainer's render never carries.
    """
    return [
        dict(processor(text=[text], images=[image], return_tensors="pt", add_special_tokens=False))
        for text, image in zip(texts, images, strict=True)
    ]


def collate_prompt_inputs(processor, items: list[dict[str, Any]], repeats: int = 1) -> dict[str, Any]:
    """Left-pad a list of single-prompt processor outputs into one generation batch.

    The sequence tensors pad on the left so every row's last token is the assistant opener; image
    tensors concatenate along their image axis, the layout the model splits with its grid tensor.
    """
    import torch
    import torch.nn.functional as torch_functional

    expanded = [item for item in items for _ in range(repeats)]
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    width = max(int(item["input_ids"].shape[1]) for item in expanded)
    columns: dict[str, Any] = {}
    for name in expanded[0]:
        tensors = [item[name] for item in expanded]
        if name in _SEQUENCE_KEYS:
            padded = []
            for tensor in tensors:
                missing = width - int(tensor.shape[1])
                if missing == 0:
                    padded.append(tensor)
                    continue
                fill = 1 if name == "attention_mask" else (pad_id if name == "input_ids" else 0)
                padded.append(torch_functional.pad(tensor, (missing, 0), value=fill))
            columns[name] = torch.cat(padded, dim=0)
        else:
            columns[name] = torch.cat(tensors, dim=0)
    if "attention_mask" not in columns:
        columns["attention_mask"] = torch.ones_like(columns["input_ids"])
    return columns


def generate_prompt_batch(
    processor,
    model,
    texts: list[str],
    images: list,
    *,
    num_samples: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_new_tokens: int = 768,
    do_sample: bool = True,
    device: str = "cuda",
) -> tuple[list[list[str]], list[list[int]]]:
    """Generate ``num_samples`` turns per prompt for a batch of prompts in one ``generate`` call.

    Every prompt is processed alone (the processor takes one text and one image per call) and the
    per-prompt tensors are collated here, so a batch mixes images of any size. Returns one decoded
    list per prompt, plus each sample's generated token count for throughput accounting.
    """
    import torch

    if len(texts) != len(images):
        raise ValueError(f"{len(texts)} prompts but {len(images)} images; one image belongs to each prompt")
    items = prepare_single_prompt(processor, texts, images)
    inputs = collate_prompt_inputs(processor, items, repeats=num_samples)
    inputs = {name: (value.to(device) if hasattr(value, "to") else value) for name, value in inputs.items()}
    prompt_length = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            top_k=0,
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    decoder = processor.tokenizer
    generated = outputs[:, prompt_length:]
    pad_id = processor.tokenizer.pad_token_id
    lengths = [
        int((generated[row] != pad_id).sum().item()) if pad_id is not None else int(generated.shape[1])
        for row in range(generated.shape[0])
    ]
    decoded = [decoder.decode(generated[row], skip_special_tokens=False) for row in range(generated.shape[0])]
    groups = []
    token_groups = []
    for index in range(len(texts)):
        start = index * num_samples
        groups.append(decoded[start : start + num_samples])
        token_groups.append(lengths[start : start + num_samples])
    return groups, token_groups
