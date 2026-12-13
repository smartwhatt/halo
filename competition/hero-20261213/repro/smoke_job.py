"""Score one model on the clean-validation selection (compatibility entry point).

The submission package's reproduce script calls this name for its single-model path; the work is
`evaluate_clean.main`, which is the one implementation. Arguments are forwarded unchanged except
that `--model-dir` is accepted as an alias for `--model`.

    python smoke_job.py --clean-doc <dir>/clean_combined_val.json --image-dir <dir> \
        --model-dir <dir> --out-dir <dir> --limit 40 --batch-size 8 --no-upload
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_clean import main as evaluate_clean_main


def main(argv: list[str] | None = None) -> int:
    """Forward to `evaluate_clean.main`, mapping `--model-dir` onto `--model`."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    translated: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--model-dir":
            translated.extend(["--model", arguments[index + 1]])
            index += 2
            continue
        if argument.startswith("--model-dir="):
            translated.append("--model=" + argument.split("=", 1)[1])
            index += 1
            continue
        translated.append(argument)
        index += 1
    return evaluate_clean_main(translated)


if __name__ == "__main__":
    raise SystemExit(main())
