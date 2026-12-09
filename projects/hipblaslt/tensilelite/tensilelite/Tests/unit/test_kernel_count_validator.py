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


def test_run_and_verify_parallel_uses_unique_workdirs_and_propagates_worker_count(
    tmp_path, monkeypatch
):
    baseline = _write_baseline(
        tmp_path,
        {
            "a/fp32_tn.yaml": {"gfx950": {"problem_0": {"actual": 2, "expected": 2}}},
            "b/fp32_tn.yaml": {"gfx950": {"problem_0": {"actual": 2, "expected": 2}}},
        },
    )
    yaml_dir = tmp_path / "common"
    for sub in ("a", "b"):
        p = yaml_dir / sub / "fp32_tn.yaml"
        p.parent.mkdir(parents=True)
        p.write_text(
            "TestParameters:\n  marks: [skip-gfx900]\nBenchmarkProblems: []\n"
        )
    tensile_stub = tmp_path / "Tensile"
    tensile_stub.write_text("#!/usr/bin/env python3\n")

    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    seen_workdirs = []
    seen_worker_counts = []

    def fake_run(cmd, *args, **kwargs):
        seen_workdirs.append(cmd[3])
        seen_worker_counts.append(kwargs.get("env", {}).get("PYTEST_XDIST_WORKER_COUNT"))
        return subprocess.CompletedProcess(
            cmd, 0, stdout="# Actual Solutions: 2 / 2 after SolutionStructs\n", stderr=""
        )

    monkeypatch.setattr(kcv.subprocess, "run", fake_run)
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    assert validator.run_and_verify(yaml_dir, arch="gfx950", parallel=2, tensile_path=tensile_stub)
    assert len(set(seen_workdirs)) == 2
    assert seen_worker_counts == ["2", "2"]


def test_validate_tensile_log_handles_dict_baseline_and_regression(tmp_path):
    baseline = _write_baseline(
        tmp_path,
        {
            "gemm/fp32_tn.yaml": {
                "gfx950": {
                    "problem_0": {"actual": 10, "expected": 20},
                }
            },
            "benchmark_runs/fp32_tn.yaml": {
                "gfx950": {
                    "problem_0": {"actual": 80, "expected": 160},
                }
            },
        },
    )
    log_pass = tmp_path / "pass.log"
    log_pass.write_text(
        "# Config: tensilelite/Tests/common/benchmark_runs/fp32_tn.yaml\n"
        "# Actual Solutions: 80 / 160 after SolutionStructs\n"
        "# Actual Solutions: 80 / 80 after KernelWriter\n"
    )
    log_fail = tmp_path / "fail.log"
    log_fail.write_text(
        "# Config: tensilelite/Tests/common/benchmark_runs/fp32_tn.yaml\n"
        "# Actual Solutions: 40 / 160 after SolutionStructs\n"
    )
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    assert validator.validate_tensile_log(log_pass, arch="gfx950") is True
    assert validator.validate_tensile_log(log_fail, arch="gfx950") is False


def test_run_and_update_baseline_unpacks_actual_attempted_tuples(tmp_path, monkeypatch):
    baseline = _write_baseline(tmp_path, {})
    yaml_dir = tmp_path / "common"
    yp = yaml_dir / "gemm" / "sample.yaml"
    yp.parent.mkdir(parents=True)
    yp.write_text(
        "TestParameters:\n"
        "  marks: [skip-gfx900]\n"
        "BenchmarkProblems:\n"
        "  - - DataType: s\n"
        "      TransposeA: False\n"
        "      TransposeB: True\n"
        "    - ForkParameters:\n"
        "        - DepthU: [16, 32]\n"
    )
    monkeypatch.setattr(
        kcv.KernelCountValidator,
        "run_tensile_and_get_actual",
        lambda self, *a, **kw: [(1, 2)],
    )
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    validator.run_and_update_baseline(yaml_dir, arch="gfx950", tensile_path=tmp_path / "Tensile")
    saved = json.loads(baseline.read_text())
    entry = saved["gemm/sample.yaml"]["gfx950"]["problem_0_s_NT"]
    assert entry == {"expected": 2, "actual": 1}


def test_arch_filtering_honors_requested_arch(tmp_path, monkeypatch):
    baseline = _write_baseline(
        tmp_path,
        {"gemm/gfx942_only.yaml": {"gfx942": {"problem_0": {"actual": 4, "expected": 4}}}},
    )
    yaml_dir = tmp_path / "common"
    yp = yaml_dir / "gemm" / "gfx942_only.yaml"
    yp.parent.mkdir(parents=True)
    yp.write_text(
        "TestParameters:\n"
        "  marks: [skip-gfx950, skip-gfx900]\n"
        "BenchmarkProblems:\n"
        "  - - DataType: s\n"
        "    - ForkParameters:\n"
        "        - DepthU: [16]\n"
    )
    tensile_stub = tmp_path / "Tensile"
    tensile_stub.write_text("#!/usr/bin/env python3\n")

    monkeypatch.setattr(
        kcv.subprocess,
        "run",
        lambda cmd, *a, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout="# Actual Solutions: 4 / 4 after SolutionStructs\n", stderr=""
        ),
    )
    validator = kcv.KernelCountValidator(baseline_path=baseline)
    assert validator.run_and_verify(yaml_dir, arch="gfx942", tensile_path=tensile_stub) is True


def test_default_yaml_dir_points_to_tensilelite_tree():
    src = (scripts_dir / "kernel_count_validator.py").read_text()
    assert 'default=Path("tensilelite/Tests/common")' in src
