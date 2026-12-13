"""The ingest error: a package, a record or a requested sample the preparation path cannot use."""

from __future__ import annotations


class IngestError(ValueError):
    """A frozen package, a reconstructed record or a requested artifact cannot be used as asked."""
