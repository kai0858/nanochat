"""
Tests for nanochat/common.py utilities.

python -m pytest tests/test_common.py -v
"""

import os
import logging
import torch

from nanochat.common import (
    ColoredFormatter,
    DummyWandb,
    _DTYPE_MAP,
    _detect_compute_dtype,
    autodetect_device_type,
    get_base_dir,
    get_dist_info,
    get_peak_flops,
    is_ddp_initialized,
    is_ddp_requested,
    print0,
    print_banner,
    setup_default_logging,
)


# --------------------------------------------------------------------------- #
# _detect_compute_dtype / COMPUTE_DTYPE
# --------------------------------------------------------------------------- #

class TestDetectComputeDtype:

    def test_env_override_bfloat16(self, monkeypatch):
        monkeypatch.setenv("NANOCHAT_DTYPE", "bfloat16")
        dtype, reason = _detect_compute_dtype()
        assert dtype is torch.bfloat16
        assert "NANOCHAT_DTYPE=bfloat16" in reason

    def test_env_override_float16(self, monkeypatch):
        monkeypatch.setenv("NANOCHAT_DTYPE", "float16")
        dtype, reason = _detect_compute_dtype()
        assert dtype is torch.float16
        assert "NANOCHAT_DTYPE=float16" in reason

    def test_env_override_float32(self, monkeypatch):
        monkeypatch.setenv("NANOCHAT_DTYPE", "float32")
        dtype, reason = _detect_compute_dtype()
        assert dtype is torch.float32
        assert "NANOCHAT_DTYPE=float32" in reason

    def test_no_env_no_cuda(self, monkeypatch):
        monkeypatch.delenv("NANOCHAT_DTYPE", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        dtype, reason = _detect_compute_dtype()
        assert dtype is torch.float32
        assert "no CUDA" in reason

    def test_dtype_map_keys(self):
        assert set(_DTYPE_MAP.keys()) == {"bfloat16", "float16", "float32"}


# --------------------------------------------------------------------------- #
# get_base_dir
# --------------------------------------------------------------------------- #

class TestGetBaseDir:

    def test_default_base_dir(self, monkeypatch):
        monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
        base_dir = get_base_dir()
        expected = os.path.join(os.path.expanduser("~"), ".cache", "nanochat")
        assert base_dir == expected
        assert os.path.isdir(base_dir)

    def test_custom_base_dir(self, monkeypatch, tmp_path):
        custom = str(tmp_path / "custom_nanochat")
        monkeypatch.setenv("NANOCHAT_BASE_DIR", custom)
        result = get_base_dir()
        assert result == custom
        assert os.path.isdir(custom)


# --------------------------------------------------------------------------- #
# print0 / print_banner
# --------------------------------------------------------------------------- #

class TestPrint0:

    def test_rank0_prints(self, monkeypatch, capsys):
        monkeypatch.setenv("RANK", "0")
        print0("hello")
        assert "hello" in capsys.readouterr().out

    def test_nonzero_rank_silent(self, monkeypatch, capsys):
        monkeypatch.setenv("RANK", "1")
        print0("should not appear")
        assert capsys.readouterr().out == ""

    def test_no_rank_env_defaults_to_0(self, monkeypatch, capsys):
        monkeypatch.delenv("RANK", raising=False)
        print0("visible")
        assert "visible" in capsys.readouterr().out

    def test_print_banner_no_crash(self, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        print_banner()


# --------------------------------------------------------------------------- #
# DDP helpers
# --------------------------------------------------------------------------- #

class TestDDPHelpers:

    def test_is_ddp_requested_false(self, monkeypatch):
        for var in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            monkeypatch.delenv(var, raising=False)
        assert is_ddp_requested() is False

    def test_is_ddp_requested_true(self, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        assert is_ddp_requested() is True

    def test_is_ddp_initialized_false(self):
        # dist.is_initialized() should be False in test
        assert is_ddp_initialized() is False

    def test_get_dist_info_no_ddp(self, monkeypatch):
        for var in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            monkeypatch.delenv(var, raising=False)
        ddp, rank, local_rank, world_size = get_dist_info()
        assert ddp is False
        assert rank == 0
        assert local_rank == 0
        assert world_size == 1

    def test_get_dist_info_with_env(self, monkeypatch):
        monkeypatch.setenv("RANK", "2")
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "4")
        ddp, rank, local_rank, world_size = get_dist_info()
        assert ddp is True
        assert rank == 2
        assert local_rank == 1
        assert world_size == 4


# --------------------------------------------------------------------------- #
# autodetect_device_type
# --------------------------------------------------------------------------- #

class TestAutodetectDeviceType:

    def test_cpu_fallback(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert autodetect_device_type() == "cpu"


# --------------------------------------------------------------------------- #
# DummyWandb
# --------------------------------------------------------------------------- #

class TestDummyWandb:

    def test_log_noop(self):
        w = DummyWandb()
        w.log({"loss": 0.5}, step=1)

    def test_finish_noop(self):
        w = DummyWandb()
        w.finish()


# --------------------------------------------------------------------------- #
# get_peak_flops
# --------------------------------------------------------------------------- #

class TestGetPeakFlops:

    def test_h100_sxm(self):
        assert get_peak_flops("NVIDIA H100 80GB HBM3") == 989e12

    def test_h100_pcie(self):
        assert get_peak_flops("NVIDIA H100 PCIe") == 756e12

    def test_a100(self):
        assert get_peak_flops("NVIDIA A100-SXM4-80GB") == 312e12

    def test_rtx_4090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 4090") == 165.2e12

    def test_rtx_3090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 3090") == 71e12

    def test_h200(self):
        assert get_peak_flops("NVIDIA H200") == 989e12

    def test_b200(self):
        assert get_peak_flops("NVIDIA B200") == 2.25e15

    def test_mi300x(self):
        assert get_peak_flops("AMD Instinct MI300X") == 1.3074e15

    def test_l40s(self):
        assert get_peak_flops("NVIDIA L40S") == 362e12

    def test_l4(self):
        assert get_peak_flops("NVIDIA L4") == 121e12

    def test_unknown_gpu_returns_inf(self):
        result = get_peak_flops("Unknown GPU XYZ")
        assert result == float('inf')

    def test_case_insensitive(self):
        assert get_peak_flops("nvidia a100") == 312e12

    def test_rtx_5090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 5090") == 209.5e12


# --------------------------------------------------------------------------- #
# ColoredFormatter
# --------------------------------------------------------------------------- #

class TestColoredFormatter:

    def test_format_info(self):
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Shard 3 processed 100 docs", args=(), exc_info=None,
        )
        formatted = formatter.format(record)
        assert "Shard" in formatted
        assert "100" in formatted

    def test_format_error(self):
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname="", lineno=0,
            msg="something broke", args=(), exc_info=None,
        )
        formatted = formatter.format(record)
        assert "something broke" in formatted


# --------------------------------------------------------------------------- #
# setup_default_logging
# --------------------------------------------------------------------------- #

class TestSetupDefaultLogging:

    def test_no_crash(self):
        setup_default_logging()
