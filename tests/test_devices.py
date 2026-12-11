"""The device a scan is simulated on, from what blochsim and bartorch can run on."""

import argparse
import logging

import bartorch
import blochsim as blochsim_
import pytest
import torch
from blochsim import _gpu_launch

from pulserver import _devices
from pulserver._devices import (
    RECONSTRUCTION,
    SIMULATION,
    simulation_device,
    unusable_cuda,
)
from pulserver.virtual._command import check_device


@pytest.fixture
def card(monkeypatch):
    """A CUDA 12 torch that sees a card; each library's query answers as set."""
    unusable_cuda.cache_clear()
    _devices._warn.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.6")

    def libraries(*, blochsim=True, bartorch_=True, transform=None):
        monkeypatch.setattr(blochsim_, "cuda_available", lambda: blochsim)
        monkeypatch.setattr(bartorch, "cuda_available", lambda: bartorch_)
        monkeypatch.setattr(
            _devices, "_bartorch_transform_on_device", lambda: transform
        )

    yield libraries
    unusable_cuda.cache_clear()
    _devices._warn.cache_clear()


def test_a_scan_is_simulated_on_the_card_where_both_libraries_run_on_it(card):
    card()
    assert unusable_cuda(SIMULATION) is None
    assert simulation_device() == torch.device("cuda")


@pytest.mark.parametrize(
    ("blochsim", "bartorch_", "named"),
    [
        (False, True, ["blochsim[cu12]"]),
        (True, False, ["bartorch[cu12]"]),
        (False, False, ["blochsim[cu12]", "bartorch[cu12]"]),
    ],
)
def test_a_scan_is_simulated_on_the_cpu_where_a_library_cannot_run_on_the_card(
    card, caplog, blochsim, bartorch_, named
):
    card(blochsim=blochsim, bartorch_=bartorch_)
    with caplog.at_level(logging.WARNING, logger="pulserver._devices"):
        assert simulation_device() == torch.device("cpu")
    assert all(package in caplog.text for package in named)


def test_reconstruction_stays_on_the_host_where_bartorch_fails_on_the_card(card):
    card(
        transform="bartorch failed on the CUDA device (BART could not use CUDA device 0)"
    )
    assert "BART could not use CUDA device 0" in unusable_cuda(RECONSTRUCTION)
    assert simulation_device() == torch.device("cpu")


def test_a_bartorch_failure_on_the_card_is_reported_with_torch_cuda(monkeypatch):
    def refused(*args, **kwargs):
        raise RuntimeError("BART could not use CUDA device 0")

    cpu_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **k: cpu_zeros(*a, **k))
    monkeypatch.setattr(bartorch, "fft", refused)
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    reason = _devices._bartorch_transform_on_device()
    assert "BART could not use CUDA device 0" in reason
    assert "CUDA 12.6" in reason


def test_a_card_named_that_a_library_cannot_run_on_is_refused_with_the_package(card):
    card(bartorch_=False)
    with pytest.raises(
        RuntimeError, match=r"cannot simulate on cuda:0: .*bartorch\[cu12\]"
    ):
        simulation_device("cuda:0")


def test_a_blochsim_build_for_another_cuda_is_refused_with_its_own_reason(
    card, monkeypatch
):
    card()

    def mismatched():
        raise _gpu_launch.CudaBuildMismatch("install blochsim[cu12]==1.0")

    monkeypatch.setattr(blochsim_, "cuda_available", mismatched)
    with pytest.raises(RuntimeError, match=r"blochsim\[cu12\]==1\.0"):
        simulation_device("cuda")


def test_the_cpu_named_does_not_ask_the_libraries(card, monkeypatch):
    def asked():
        raise AssertionError("asked")

    monkeypatch.setattr(blochsim_, "cuda_available", asked)
    monkeypatch.setattr(bartorch, "cuda_available", asked)
    assert simulation_device("cpu") == torch.device("cpu")


def test_without_a_card_torch_is_the_reason(monkeypatch):
    unusable_cuda.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        assert unusable_cuda(SIMULATION) == "torch sees no CUDA device"
        assert simulation_device() == torch.device("cpu")
    finally:
        unusable_cuda.cache_clear()


def test_the_scan_command_refuses_a_device_it_cannot_simulate_on(card, capsys):
    card(blochsim=False)
    with pytest.raises(SystemExit) as exited:
        check_device(argparse.ArgumentParser(prog="pulserver scan"), "cuda")
    assert exited.value.code == 2
    assert "blochsim[cu12]" in capsys.readouterr().err


def test_blochsim_work_on_the_host_stays_there_where_its_kernels_do_not_load(
    monkeypatch,
):
    # The policy a CPU simulation relies on: blochsim keeps a problem past its
    # crossover on the host where torch sees a card its kernels do not load on.
    from blochsim import _execution

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(_execution, "_free_bytes", lambda device, reserve: 1 << 30)
    monkeypatch.setattr(_execution, "_WARNED", True)
    large = {
        "work": 10**12,
        "voxels": 4096,
        "bytes_per_voxel": 8,
        "crossover": 1.0,
        "home": torch.device("cpu"),
    }
    monkeypatch.setattr(_gpu_launch, "available", lambda: True)
    assert _execution.choose(**large) is not None
    monkeypatch.setattr(_gpu_launch, "available", lambda: False)
    assert not blochsim_.cuda_available()
    assert _execution.choose(**large) is None
