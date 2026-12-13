"""Download the annotation models into the shared HF cache (run on an internet node).

LANTA's compute nodes are offline, so the Grounding DINO detector and the Depth
Anything V2 Small estimator must be cached on the transfer node before a GPU job
starts. This script only loads the processor/model classes; it trains nothing and
reads no image.

    HF_HOME=/project/lt200525-supera/shared/hf sg lt200525 -c \
      '<env>/bin/python scripts/lanta_prefetch_models.py'
"""

from __future__ import annotations

from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
)

DETECTOR = "IDEA-Research/grounding-dino-tiny"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"


def main() -> int:
    print(f"caching processor/model: {DETECTOR}")
    AutoProcessor.from_pretrained(DETECTOR)
    AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR)
    print(f"caching processor/model: {DEPTH}")
    AutoImageProcessor.from_pretrained(DEPTH)
    AutoModelForDepthEstimation.from_pretrained(DEPTH)
    print("annotation models cached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
