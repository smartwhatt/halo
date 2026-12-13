"""Image validation and content hashing.

A downloaded candidate is admitted only after it decodes, has sane dimensions and
format, and fits the byte/pixel budget. Validation returns either a
`ValidatedImage` with every field `ContentInfo` needs (sha256, dimensions,
perceptual hashes) or typed rejections, so the pipeline never stores a corrupt or
half-written file and never needs a second decode pass.
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

#: Stable rejection codes; the collection manifest and review gallery group by them.
REJECT_CORRUPT = "corrupt_image"
REJECT_TOO_SMALL_PIXELS = "resolution_below_minimum"
REJECT_TOO_LARGE_PIXELS = "resolution_above_maximum"
REJECT_UNSUPPORTED_FORMAT = "unsupported_format"
REJECT_TOO_SMALL_BYTES = "file_too_small"
REJECT_TOO_LARGE_BYTES = "file_too_large"
REJECT_ASPECT_RATIO = "aspect_ratio_out_of_range"


@dataclass(frozen=True, kw_only=True)
class ImageValidationConfig:
    """Thresholds a downloaded image must meet to be admitted."""

    min_width: int = 640
    min_height: int = 480
    min_bytes: int = 20_000
    max_bytes: int = 25_000_000
    max_pixels: int = 40_000_000
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    min_aspect_ratio: float = 0.25
    max_aspect_ratio: float = 4.0
    #: Decode every pixel (catches truncated files that open but cannot load).
    verify_pixels: bool = True

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ImageValidationConfig:
        """Build from YAML, refusing unknown keys."""
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown validation config key(s): {unknown}")
        values = dict(mapping)
        if "allowed_formats" in values:
            values["allowed_formats"] = tuple(values["allowed_formats"])
        return cls(**values)


@dataclass
class ValidationRejection:
    """A validation outcome that keeps the image out of the dataset."""

    code: str
    detail: str


@dataclass
class ValidatedImage:
    """Everything `ContentInfo` and the dedup index need about a stored image."""

    sha256: str
    width: int
    height: int
    image_format: str
    byte_size: int
    dhash: str
    phash: str
    orientation_applied: bool = False


@dataclass
class ValidationResult:
    """Either the validated image or the reasons it was rejected."""

    image: ValidatedImage | None = None
    rejections: list[ValidationRejection] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.image is not None and not self.rejections


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream a file through SHA-256 (used for both downloads and stored images)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Hash in-memory bytes (the download path hashes while streaming too)."""
    return hashlib.sha256(data).hexdigest()


def _to_gray(image: Image.Image, size: tuple[int, int]) -> list[int]:
    """Resize to a small grayscale grid and return row-major pixels."""
    resized = image.convert("L").resize(size, Image.Resampling.LANCZOS)
    return list(resized.getdata())


def dhash64(image: Image.Image) -> str:
    """Difference hash: 64 bits of horizontal gradient signs, as 16 hex chars."""
    pixels = _to_gray(image, (9, 8))
    bits = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:016x}"


def _dct_1d(values: list[float]) -> list[float]:
    """Naive orthonormal DCT-II, small enough for the 32-wide pHash grid."""
    count = len(values)
    output = [0.0] * count
    factor = math.pi / count
    for frequency in range(count):
        total = 0.0
        for index, value in enumerate(values):
            total += value * math.cos((index + 0.5) * frequency * factor)
        scale = math.sqrt(1.0 / count) if frequency == 0 else math.sqrt(2.0 / count)
        output[frequency] = total * scale
    return output


def phash64(image: Image.Image) -> str:
    """Perceptual hash: low-frequency DCT signs of a 32x32 grayscale grid."""
    pixels = _to_gray(image, (32, 32))
    rows = [_dct_1d([float(value) for value in pixels[row * 32 : (row + 1) * 32]]) for row in range(32)]
    columns = [_dct_1d([rows[row][column] for row in range(32)]) for column in range(32)]
    low = [columns[column][row] for row in range(8) for column in range(8)]
    # The DC term carries brightness, not structure; its median ignores it anyway.
    median = sorted(low[1:])[len(low[1:]) // 2]
    bits = 0
    for value in low:
        bits = (bits << 1) | (1 if value > median else 0)
    return f"{bits:016x}"


def validate_image_bytes(data: bytes, config: ImageValidationConfig) -> ValidationResult:
    """Validate one downloaded image held in memory.

    Runs size and format gates first (cheap), then decodes the pixels, then hashes
    the decoded image. Returns every failing gate rather than stopping at the
    first, so the manifest explains a rejection fully.
    """
    rejections: list[ValidationRejection] = []
    byte_size = len(data)
    if byte_size < config.min_bytes:
        rejections.append(ValidationRejection(REJECT_TOO_SMALL_BYTES, f"{byte_size} < {config.min_bytes} bytes"))
    if byte_size > config.max_bytes:
        rejections.append(ValidationRejection(REJECT_TOO_LARGE_BYTES, f"{byte_size} > {config.max_bytes} bytes"))
    if rejections:
        return ValidationResult(rejections=rejections)
    try:
        probe = Image.open(io.BytesIO(data))
        image_format = (probe.format or "").upper()
        probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(rejections=[ValidationRejection(REJECT_CORRUPT, f"does not decode: {exc}")])
    if image_format not in config.allowed_formats:
        rejections.append(ValidationRejection(REJECT_UNSUPPORTED_FORMAT, f"{image_format or 'unknown'} not allowed"))
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(rejections=[ValidationRejection(REJECT_CORRUPT, f"pixel load failed: {exc}")])
    oriented = ImageOps.exif_transpose(image)
    width, height = oriented.size
    if width < config.min_width or height < config.min_height:
        rejections.append(
            ValidationRejection(
                REJECT_TOO_SMALL_PIXELS, f"{width}x{height} below {config.min_width}x{config.min_height}"
            )
        )
    if width * height > config.max_pixels:
        rejections.append(
            ValidationRejection(REJECT_TOO_LARGE_PIXELS, f"{width * height} > {config.max_pixels} pixels")
        )
    aspect = width / height if height else 0.0
    if not config.min_aspect_ratio <= aspect <= config.max_aspect_ratio:
        rejections.append(ValidationRejection(REJECT_ASPECT_RATIO, f"aspect {aspect:.3f} out of range"))
    if rejections:
        return ValidationResult(rejections=rejections)
    oriented = oriented.convert("RGB") if oriented.mode not in ("RGB", "L") else oriented
    return ValidationResult(
        image=ValidatedImage(
            sha256=hashlib.sha256(data).hexdigest(),
            width=width,
            height=height,
            image_format=image_format,
            byte_size=byte_size,
            dhash=dhash64(oriented),
            phash=phash64(oriented),
            orientation_applied=oriented is not image,
        )
    )


def validate_image_file(path: str | Path, config: ImageValidationConfig) -> ValidationResult:
    """Read a stored file and validate it through the in-memory path."""
    return validate_image_bytes(Path(path).read_bytes(), config)
