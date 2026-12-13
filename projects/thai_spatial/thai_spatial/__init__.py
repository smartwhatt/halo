"""Thai spatial-reasoning VLM data pipeline for the Halo Competition.

The package is deliberately CPU-only and dependency-light: schemas, the spatial
program engine, Thai answer normalization and reward scoring use the standard
library alone, so they run both on a laptop and inside Halo's training image.
Pillow and pyarrow are optional extras used only by collection and export.
"""

__version__ = "0.1.0"
