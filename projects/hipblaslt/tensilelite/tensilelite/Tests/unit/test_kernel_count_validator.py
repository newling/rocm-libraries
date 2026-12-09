# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for scripts/kernel_count_validator.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

import kernel_count_validator as kcv  # noqa: E402


def _write_baseline(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data))
    return path


def test_run_single_yaml_fails_on_nonzero_exit_without_counts(tmp_path, monkeypatch):
    baseline = _write_baseline(
        tmp_path,
        {"gemm/foo.yaml": {"gfx950": {"problem_0": {"actual": 4, "expected": 4}}}},
    )
    yaml_path = tmp_path / "gemm" / "foo.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text("BenchmarkProblems: []\n")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="ModuleNotFoundError: rocisa")

    monkeypatch.setattr(kcv.subprocess, "run", fake_run)
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    _, passed, msg = validator._run_single_yaml(yaml_path, "gfx950", tmp_path / "Tensile", tmp_path)
    assert passed is False
    assert "[FAIL]" in msg


def test_run_single_yaml_fails_on_nonzero_exit_after_partial_counts(tmp_path, monkeypatch):
    baseline = _write_baseline(
        tmp_path,
        {"gemm/foo.yaml": {"gfx950": {"problem_0": {"actual": 4, "expected": 4}}}},
    )
    yaml_path = tmp_path / "gemm" / "foo.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text("BenchmarkProblems: []\n")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0],
            1,
            stdout="# Actual Solutions: 4 / 4 after SolutionStructs\n",
            stderr="Fatal: KernelWriter crashed",
        )

    monkeypatch.setattr(kcv.subprocess, "run", fake_run)
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    _, passed, msg = validator._run_single_yaml(yaml_path, "gfx950", tmp_path / "Tensile", tmp_path)
    assert passed is False
    assert "[FAIL]" in msg


def test_run_single_yaml_fails_when_zero_counts_emitted(tmp_path, monkeypatch):
    baseline = _write_baseline(
        tmp_path,
        {"gemm/foo.yaml": {"gfx950": {"problem_0": {"actual": 4, "expected": 4}}}},
    )
    yaml_path = tmp_path / "gemm" / "foo.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text("BenchmarkProblems: []\n")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="no counts here\n", stderr="")

    monkeypatch.setattr(kcv.subprocess, "run", fake_run)
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    _, passed, msg = validator._run_single_yaml(yaml_path, "gfx950", tmp_path / "Tensile", tmp_path)
    assert passed is False
    assert "[FAIL]" in msg


def test_run_and_verify_fails_when_no_valid_yamls_found(tmp_path):
    baseline = _write_baseline(tmp_path, {})
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    tensile_stub = tmp_path / "Tensile"
    tensile_stub.write_text("#!/usr/bin/env python3\n")

    validator = kcv.KernelCountValidator(baseline_path=baseline)
    assert validator.run_and_verify(empty_dir, arch="gfx950", tensile_path=tensile_stub) is False


def test_verify_from_logs_dir_fails_when_empty(tmp_path):
    baseline = _write_baseline(tmp_path, {})
    empty_logs = tmp_path / "logs"
    empty_logs.mkdir()
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    assert validator.verify_from_logs_dir(empty_logs, arch="gfx950") is False
