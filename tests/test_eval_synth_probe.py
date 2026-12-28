"""Tests for synth probe threshold loading without implicit legacy baseline reads."""

from __future__ import annotations

import json

import pytest

import scripts.eval_synth_probe as sp


def test_default_thresholds_use_probe_rules_without_reading_baseline():
    thresholds, source = sp._synth_thresholds()
    assert source == "default"
    assert thresholds == {
        "sec_per_char_min": sp.SEC_PER_CHAR_MIN,
        "sec_per_char_max": sp.SEC_PER_CHAR_MAX,
        "elapsed_max_s": sp.ELAPSED_MAX_S,
        "degrade_ms_max": sp.DEGRADE_MS_MAX,
    }
    assert not hasattr(sp, "BASELINE")


def test_explicit_thresholds_file_is_read(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps({"sec_per_char_max": 0.5, "degrade_ms_max": 1200}), encoding="utf-8"
    )
    thresholds, source = sp._synth_thresholds(str(path))
    assert source == "input"
    assert thresholds["sec_per_char_max"] == 0.5
    assert thresholds["degrade_ms_max"] == 1200
    assert thresholds["sec_per_char_min"] == sp.SEC_PER_CHAR_MIN


def test_explicit_thresholds_accepts_synth_thresholds_section(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps({"synth": {"thresholds": {"elapsed_max_s": 90}}}), encoding="utf-8"
    )
    thresholds, source = sp._synth_thresholds(str(path))
    assert source == "input"
    assert thresholds["elapsed_max_s"] == 90


def test_explicit_thresholds_reject_bad_input(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"sec_per_char_max": "fast"}), encoding="utf-8")
    with pytest.raises(ValueError):
        sp._synth_thresholds(str(path))
    with pytest.raises(FileNotFoundError):
        sp._synth_thresholds(str(tmp_path / "missing.json"))
