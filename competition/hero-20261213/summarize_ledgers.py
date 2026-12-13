"""Render the per-track hero ledgers into one status table.

Reads every ``.worktrees/*/competition/hero-20261213/ledger/*.json`` and prints a
Markdown table plus a per-track job list. ``--write`` also updates STATUS.md beside it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime
from pathlib import Path


LEDGER_GLOB = ".worktrees/*/competition/hero-20261213/ledger/*.json"
STATUS = Path(__file__).with_name("STATUS.md")


def load_ledgers() -> list[dict]:
    ledgers = []
    for path in sorted(glob.glob(LEDGER_GLOB)):
        try:
            ledgers.append(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            ledgers.append({"track": os.path.basename(path)[:-5], "blocker": f"unreadable ledger: {exc}"})
    return ledgers


def money(value: object) -> str:
    return "pending" if value is None else f"${float(value):.2f}"


def render(ledgers: list[dict]) -> str:
    lines = [
        "# Hero-run status",
        "",
        f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')} from "
        f"{len(ledgers)} track ledgers.",
        "",
        "| Track | Model | Stage | Spent / cap | Jobs | Checkpoint | Evaluation | Blocker |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    total = 0.0
    for ledger in ledgers:
        spent = ledger.get("spent_usd") or 0
        total += float(spent)
        checkpoint = ledger.get("checkpoint") or ledger.get("selected_checkpoint")
        if not checkpoint and ledger.get("checkpoints"):
            first = ledger["checkpoints"][0]
            if first.get("adapter_repo"):
                checkpoint = f"{first['adapter_repo']}@{str(first.get('adapter_revision', ''))[:8]}"
        checkpoint = checkpoint or "—"
        evaluation = ledger.get("evaluation") or {}
        eval_state = evaluation.get("status", "—") if isinstance(evaluation, dict) else str(evaluation)
        blocker = (ledger.get("blocker") or "—").replace("|", "/")
        lines.append(
            "| {track} | {model} | {stage} | {spent} / {cap} | {jobs} | {checkpoint} | {eval} | {blocker} |".format(
                track=ledger.get("track", "?"),
                model=ledger.get("model", "?"),
                stage=ledger.get("stage", "?"),
                spent=money(spent),
                cap=money(ledger.get("budget_usd")),
                jobs=len(ledger.get("jobs") or []),
                checkpoint=checkpoint,
                eval=eval_state,
                blocker=blocker,
            )
        )
    lines += ["", f"Recorded spend across ledgers: **{money(total)}**.", "", "## Jobs", ""]
    for ledger in ledgers:
        jobs = ledger.get("jobs") or []
        if not jobs:
            continue
        lines.append(f"### {ledger.get('track', '?')}")
        lines.append("")
        for job in jobs:
            lines.append(
                "- `{id}` — {purpose} — **{status}**, {seconds}s, {cost}".format(
                    id=job.get("id", "?"),
                    purpose=(job.get("purpose") or "—").replace("|", "/"),
                    status=job.get("status", "?"),
                    seconds=job.get("seconds") if job.get("seconds") is not None else "?",
                    cost=money(job.get("cost_usd")),
                )
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="also write STATUS.md")
    args = parser.parse_args()
    text = render(load_ledgers())
    print(text)
    if args.write:
        STATUS.write_text(text, encoding="utf-8")
        print(f"wrote {STATUS}")


if __name__ == "__main__":
    main()

