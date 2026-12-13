"""CLI and pilot tests: plan resolution, license merge, end-to-end runs and pilot reports.

The end-to-end tests replace the source adapter with a fake one and serve real PNG
bytes from a local HTTP server, so the frozen pipeline, the manifest and the
contact sheet are exercised without network access.
"""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from PIL import Image

from scripts import collect, pilot
from thai_spatial.config import ConfigError
from thai_spatial.data.annotation.backends import read_sidecar
from thai_spatial.data.collectors.base import CandidateImage, SourceAdapter
from thai_spatial.data.collectors.license import (
    build_license_info,
    compose_attribution,
    parse_license_text,
)
from thai_spatial.schemas import (
    BackendRun,
    Domain,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    VerificationMethod,
    read_jsonl,
)


def _png_bytes(seed: int, size: tuple[int, int] = (64, 48)) -> bytes:
    image = Image.new("RGB", size)
    pixels = image.load()
    value = seed * 37
    for x in range(size[0]):
        for y in range(size[1]):
            pixels[x, y] = ((x * 7 + value) % 256, (y * 5 + value * 3) % 256, (x * y + value) % 256)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class _ImageHandler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, tuple[int, bytes]]] = {}
    call_counts: ClassVar[dict[str, int]] = {}

    def do_GET(self) -> None:
        _ImageHandler.call_counts[self.path] = _ImageHandler.call_counts.get(self.path, 0) + 1
        status, body = _ImageHandler.routes.get(self.path, (404, b"missing"))
        self.send_response(status)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture()
def image_server() -> Iterator[tuple[str, dict[str, tuple[int, bytes]]]]:
    _ImageHandler.routes = {}
    _ImageHandler.call_counts = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ImageHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", _ImageHandler.routes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _write_collect_config(tmp_path: Path, *, licenses: dict[str, object] | None = None) -> Path:
    data: dict[str, object] = {
        "domain": "general_real",
        "open_images": {"split": "validation"},
        "collection": {
            "validation": {
                "min_width": 32,
                "min_height": 24,
                "min_bytes": 100,
                "allowed_formats": ["PNG"],
            },
            "dedup": {"duplicate_max_hamming": 2, "group_max_hamming": 10},
            "download": {
                "user_agent": "thai-spatial-test/0.1",
                "min_host_interval_seconds": 0.0,
                "max_retries": 1,
                "backoff_base_seconds": 0.01,
                "timeout_seconds": 5.0,
                "max_bytes": 5_000_000,
                "concurrency": 2,
            },
            "max_run_bytes": 5_000_000,
            "min_free_bytes": 0,
            "batch_size": 2,
        },
    }
    if licenses is not None:
        data["licenses"] = licenses
    path = tmp_path / "collect.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _candidate(url: str, *, key: str, policy) -> CandidateImage:
    license_info = build_license_info(
        "CC BY 4.0",
        policy=policy,
        source=ImageSource.OPEN_IMAGES,
        verification_method=VerificationMethod.SOURCE_API,
    )
    return CandidateImage(
        domain=Domain.GENERAL_REAL,
        source=ImageSource.OPEN_IMAGES,
        source_key=key,
        source_url=f"https://example.org/{key}",
        file_url=url,
        license=license_info,
        attribution=compose_attribution(
            author="Example Author",
            credit=None,
            license_info=license_info,
            source_url=f"https://example.org/{key}",
            source_name="Open Images",
        ),
        annotations=[
            {
                "label": "Cup",
                "label_th": "ถ้วย",
                "bbox": [0.1, 0.2, 0.3, 0.4],
                "score": 0.9,
                "class_id": "/m/cup",
                "attributes": [
                    {"name": "occluded", "value": "false", "confidence": 1.0},
                    {"name": "truncated", "value": "false", "confidence": 1.0},
                    {"name": "group_of", "value": "false", "confidence": 1.0},
                    {"name": "classifier_th", "value": "ใบ", "confidence": 1.0},
                ],
            }
        ],
    )


class _FakeAdapter(SourceAdapter):
    name = ImageSource.OPEN_IMAGES

    def __init__(self, urls: list[str]) -> None:
        self.urls = urls

    def iter_candidates(self, config, policy):  # type: ignore[override]
        for index, url in enumerate(self.urls):
            yield _candidate(url, key=f"fake-{index}", policy=policy)


@pytest.mark.parametrize(
    "source",
    ["wikimedia_commons", "flickr", "openverse", "open_images"],
)
def test_print_only_prints_the_plan_without_touching_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str
) -> None:
    config_path = _write_collect_config(tmp_path)
    data_root = tmp_path / "data"
    code = collect.main(
        ["--source", source, "--config", str(config_path), "--data-root", str(data_root), "--print-only"]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert f"source: {source}" in output
    assert "adapter: thai_spatial.data.collectors." in output
    assert "domain: general_real" in output
    assert "storage_prefix: general_real/" + source in output
    assert "license policy:" in output
    assert "queries:" in output
    assert not data_root.exists()


def test_license_policy_merges_config_section_and_opt_in_flag(tmp_path: Path) -> None:
    config_path = _write_collect_config(
        tmp_path,
        licenses={
            "trusted_license_sources": ["wikimedia_commons", "flickr", "open_images"],
            "aggregator_claims": "opt_in",
        },
    )
    plan = collect.build_plan(source=ImageSource.OPEN_IMAGES, config_path=config_path, create_data_root=False)
    assert plan.policy.allow_families == ("cc0", "public-domain", "cc-by")
    assert plan.policy.trusted_license_sources == ("wikimedia_commons", "flickr", "open_images")
    assert plan.policy.aggregator_claims == "opt_in"
    assert plan.policy.accept_opt_in is False

    opted_in = collect.build_plan(
        source=ImageSource.OPEN_IMAGES,
        config_path=config_path,
        accept_opt_in=True,
        create_data_root=False,
    )
    assert opted_in.policy.accept_opt_in is True
    claim = parse_license_text("CC BY 4.0")
    decision, _reason = opted_in.policy.classify(
        claim, source=ImageSource.OPENVERSE, verification_method=VerificationMethod.AGGREGATOR
    )
    assert decision is LicenseDecision.OPT_IN
    assert opted_in.policy.admits(decision)


def test_unknown_license_policy_key_fails_loud(tmp_path: Path) -> None:
    config_path = _write_collect_config(tmp_path, licenses={"not_a_policy_key": True})
    with pytest.raises(ConfigError, match="license policy"):
        collect.build_plan(source=ImageSource.OPEN_IMAGES, config_path=config_path, create_data_root=False)


def test_missing_source_module_fails_with_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _write_collect_config(tmp_path)
    monkeypatch.setitem(
        collect._ADAPTER_TARGETS, ImageSource.OPEN_IMAGES, ("thai_spatial.no_such_adapter", "MissingAdapter")
    )
    code = collect.main(
        [
            "--source",
            "open_images",
            "--config",
            str(config_path),
            "--data-root",
            str(tmp_path / "data"),
            "--run-id",
            "missing",
        ]
    )
    assert code == 2
    assert "unavailable" in capsys.readouterr().err


def test_collect_end_to_end_with_a_fake_adapter(
    tmp_path: Path,
    image_server,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base, routes = image_server
    routes["/one.png"] = (200, _png_bytes(1))
    routes["/two.png"] = (200, _png_bytes(2))
    routes["/three.png"] = (200, _png_bytes(3))
    config_path = _write_collect_config(
        tmp_path, licenses={"trusted_license_sources": ["wikimedia_commons", "flickr", "open_images"]}
    )
    data_root = tmp_path / "data"
    contact_sheet = data_root / "reports" / "contact.html"
    adapter = _FakeAdapter([f"{base}/one.png", f"{base}/two.png", f"{base}/three.png"])
    monkeypatch.setattr(collect, "build_adapter", lambda source, config, root: adapter)
    argv = [
        "--source",
        "open_images",
        "--config",
        str(config_path),
        "--data-root",
        str(data_root),
        "--limit",
        "2",
        "--run-id",
        "cli-run",
        "--contact-sheet",
        str(contact_sheet),
    ]
    assert collect.main(argv) == 0
    output = capsys.readouterr().out
    assert "accepted=2" in output
    manifest_line = next(line for line in output.splitlines() if line.startswith("manifest: "))
    manifest_path = Path(manifest_line.removeprefix("manifest: "))
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["counts"]["accepted"] == 2
    assert manifest["query_plan"] == ["open_images:validation"]

    records = list(read_jsonl(data_root / "images.jsonl", ImageRecord))
    assert len(records) == 2
    assert all((data_root / record.content.storage_path).is_file() for record in records)
    assert all(record.provenance.source_metadata == {} for record in records)
    sidecar = data_root / "annotations" / "open_images" / f"{records[0].image_id}.json"
    assert sidecar.is_file()
    annotation = read_sidecar(
        sidecar,
        expected_image_id=records[0].image_id,
        default_run=BackendRun(task="sidecar", model="open_images_v7", revision="validation-2018_04"),
    )
    assert [obj.label for obj in annotation.objects] == ["Cup"]
    assert annotation.objects[0].label_th == "ถ้วย"
    assert contact_sheet.is_file()
    contact_html = contact_sheet.read_text(encoding="utf-8")
    assert "Example Author" in contact_html
    assert all(record.image_id in contact_html for record in records)

    # A rerun resumes: accepted candidates are skipped, not downloaded again.
    calls_before = dict(_ImageHandler.call_counts)
    assert collect.main(argv) == 0
    resumed_output = capsys.readouterr().out
    assert "skipped=2" in resumed_output
    assert "accepted=1" in resumed_output
    assert dict(_ImageHandler.call_counts) == {**calls_before, "/three.png": 1}
    resumed_records = list(read_jsonl(data_root / "images.jsonl", ImageRecord))
    assert len(resumed_records) == 3
    assert len({record.content.sha256 for record in resumed_records}) == 3

    # A third run finds every candidate already observed: no fetch, no new record.
    calls_after = dict(_ImageHandler.call_counts)
    assert collect.main(argv) == 0
    assert "accepted=0" in capsys.readouterr().out
    assert dict(_ImageHandler.call_counts) == calls_after
    assert len(list(read_jsonl(data_root / "images.jsonl", ImageRecord))) == 3


def _write_pilot_config(tmp_path: Path, collect_config: Path, *, limit: int = 4) -> Path:
    path = tmp_path / "pilot.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "report": "reports/pilot_report.json",
                "contact_sheet_dir": "reports/contact_sheets",
                "phases": [
                    {
                        "name": "general_real",
                        "source": "open_images",
                        "config": str(collect_config),
                        "limit": limit,
                        "domain": "general_real",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_pilot_dry_run_prints_the_resolved_phases(capsys: pytest.CaptureFixture[str]) -> None:
    assert pilot.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "phase: thai_real (source wikimedia_commons, limit 25000)" in output
    assert "phase: general_real (source open_images, limit 25000)" in output
    assert "phase: general_real_test (source open_images, limit 13000)" in output
    assert "source: wikimedia_commons" in output
    assert "source: open_images" in output
    assert "total planned images: 63000" in output


def test_pilot_runs_phases_and_writes_the_report(
    tmp_path: Path,
    image_server,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base, routes = image_server
    routes["/one.png"] = (200, _png_bytes(11))
    routes["/two.png"] = (200, _png_bytes(12))
    routes["/three.png"] = (200, _png_bytes(13))
    collect_config = _write_collect_config(
        tmp_path, licenses={"trusted_license_sources": ["wikimedia_commons", "flickr", "open_images"]}
    )
    pilot_config = _write_pilot_config(tmp_path, collect_config, limit=4)
    data_root = tmp_path / "data"
    adapter = _FakeAdapter([f"{base}/one.png", f"{base}/two.png", f"{base}/three.png"])
    monkeypatch.setattr(collect, "build_adapter", lambda source, config, root: adapter)
    code = pilot.main(
        ["--config", str(pilot_config), "--data-root", str(data_root), "--limit-scale", "0.5", "--run-id", "pilot"]
    )
    assert code == 0
    report_path = data_root / "reports" / "pilot_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    phase = report["phases"][0]
    assert phase["name"] == "general_real"
    assert phase["limit"] == 2  # 4 scaled by 0.5
    assert phase["counts"]["accepted"] == 2
    assert phase["license_counts"] == {"cc-by-4.0": 2}
    assert phase["rejection_counts"] == {}
    assert Path(phase["manifest"]).is_file()
    assert Path(phase["contact_sheet"]).is_file()
    assert report["totals"]["accepted"] == 2
    assert report["totals"]["bytes_accepted"] > 0
    output = capsys.readouterr().out
    assert "general_real" in output
    assert "report: " in output


def test_pilot_skips_a_phase_whose_source_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    collect_config = _write_collect_config(tmp_path)
    pilot_config = _write_pilot_config(tmp_path, collect_config, limit=2)
    data_root = tmp_path / "data"

    def _unavailable(source, config, root):
        raise ConfigError("environment variable FLICKR_API_KEY is not set")

    monkeypatch.setattr(collect, "build_adapter", _unavailable)
    code = pilot.main(["--config", str(pilot_config), "--data-root", str(data_root)])
    assert code == 0
    report = json.loads((data_root / "reports" / "pilot_report.json").read_text(encoding="utf-8"))
    assert report["totals"]["skipped_phases"] == 1
    assert "FLICKR_API_KEY" in report["phases"][0]["skipped_reason"]
    assert "skipped" in capsys.readouterr().out
