"""Soft difficulty verification checks must not produce an unexportable QA record."""

from __future__ import annotations

from thai_spatial.schemas import VerificationCheck, VerificationStatus
from thai_spatial.vlm.pipeline import _verification
from thai_spatial.vlm.verification import CrossCheckResult


def test_soft_spatial_difficulty_check_is_calibrated_into_verified_record() -> None:
    checks = [
        VerificationCheck(name="generation_contract", passed=True),
        VerificationCheck(name="critic_spatial_difficulty", passed=False, detail="band mismatch"),
    ]
    crosscheck = CrossCheckResult(checked=False, passed=None, authority=None, reason="no scene graph")
    info = _verification(checks, crosscheck=crosscheck)
    assert info.status is VerificationStatus.VERIFIED
    assert all(check.passed for check in info.checks)
    assert any("soft calibration accepted: critic_spatial_difficulty" in note for note in info.notes)
    info.validate()


def test_hard_failed_check_is_not_silently_calibrated() -> None:
    checks = [VerificationCheck(name="critic_ambiguity", passed=False, detail="ambiguous")]
    crosscheck = CrossCheckResult(checked=False, passed=None, authority=None, reason="no scene graph")
    info = _verification(checks, crosscheck=crosscheck)
    assert any(not check.passed for check in info.checks)
