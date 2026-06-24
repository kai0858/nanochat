"""
Tests for nanochat/checkpoint_manager.py utilities.

python -m pytest tests/test_checkpoint_manager.py -v
"""

import json
import os

import torch

from nanochat.checkpoint_manager import (
    _patch_missing_config_keys,
    _patch_missing_keys,
    find_largest_model,
    find_last_step,
    load_checkpoint,
    save_checkpoint,
)
from nanochat.gpt import GPTConfig


# --------------------------------------------------------------------------- #
# _patch_missing_config_keys
# --------------------------------------------------------------------------- #

class TestPatchMissingConfigKeys:

    def test_adds_window_pattern(self):
        cfg = {"n_layer": 4, "n_embd": 128}
        _patch_missing_config_keys(cfg)
        assert cfg["window_pattern"] == "L"

    def test_preserves_existing_window_pattern(self):
        cfg = {"window_pattern": "SSSL"}
        _patch_missing_config_keys(cfg)
        assert cfg["window_pattern"] == "SSSL"


# --------------------------------------------------------------------------- #
# _patch_missing_keys (model data)
# --------------------------------------------------------------------------- #

class TestPatchMissingKeys:

    def test_adds_resid_lambdas(self):
        data = {}
        config = GPTConfig(n_layer=4)
        _patch_missing_keys(data, config)
        assert "resid_lambdas" in data
        assert torch.equal(data["resid_lambdas"], torch.ones(4))

    def test_adds_x0_lambdas(self):
        data = {}
        config = GPTConfig(n_layer=3)
        _patch_missing_keys(data, config)
        assert "x0_lambdas" in data
        assert torch.equal(data["x0_lambdas"], torch.zeros(3))

    def test_preserves_existing(self):
        existing_resid = torch.tensor([0.5, 0.6, 0.7])
        data = {"resid_lambdas": existing_resid, "x0_lambdas": torch.ones(3)}
        config = GPTConfig(n_layer=3)
        _patch_missing_keys(data, config)
        assert torch.equal(data["resid_lambdas"], existing_resid)
        assert torch.equal(data["x0_lambdas"], torch.ones(3))


# --------------------------------------------------------------------------- #
# save_checkpoint / load_checkpoint
# --------------------------------------------------------------------------- #

class TestSaveLoadCheckpoint:

    def test_roundtrip(self, tmp_path):
        ckpt_dir = str(tmp_path / "checkpoints")
        model_data = {"weight": torch.randn(4, 4)}
        optimizer_data = {"state": torch.randn(2, 2)}
        meta_data = {"model_config": {"n_layer": 2}, "step": 100}

        save_checkpoint(ckpt_dir, 100, model_data, optimizer_data, meta_data, rank=0)

        loaded_model, loaded_opt, loaded_meta = load_checkpoint(
            ckpt_dir, 100, device="cpu", load_optimizer=True, rank=0,
        )
        assert torch.allclose(loaded_model["weight"], model_data["weight"])
        assert torch.allclose(loaded_opt["state"], optimizer_data["state"])
        assert loaded_meta["step"] == 100

    def test_save_no_optimizer(self, tmp_path):
        ckpt_dir = str(tmp_path / "checkpoints")
        model_data = {"w": torch.zeros(2)}
        meta_data = {"info": "test"}

        save_checkpoint(ckpt_dir, 50, model_data, None, meta_data, rank=0)

        loaded_model, loaded_opt, loaded_meta = load_checkpoint(
            ckpt_dir, 50, device="cpu", load_optimizer=False,
        )
        assert loaded_opt is None
        assert loaded_meta["info"] == "test"

    def test_only_rank0_saves_model(self, tmp_path):
        ckpt_dir = str(tmp_path / "checkpoints")
        model_data = {"w": torch.ones(3)}
        meta_data = {"step": 10}

        save_checkpoint(ckpt_dir, 10, model_data, None, meta_data, rank=1)

        # rank=1 should NOT create model or meta files
        assert not os.path.exists(os.path.join(ckpt_dir, "model_000010.pt"))
        assert not os.path.exists(os.path.join(ckpt_dir, "meta_000010.json"))

    def test_meta_json_format(self, tmp_path):
        ckpt_dir = str(tmp_path / "ckpt")
        meta = {"model_config": {"n_layer": 6}, "tokens_seen": 1000000}
        save_checkpoint(ckpt_dir, 200, {"w": torch.zeros(1)}, None, meta, rank=0)

        meta_path = os.path.join(ckpt_dir, "meta_000200.json")
        with open(meta_path) as f:
            loaded = json.load(f)
        assert loaded["tokens_seen"] == 1000000


# --------------------------------------------------------------------------- #
# find_largest_model
# --------------------------------------------------------------------------- #

class TestFindLargestModel:

    def test_finds_largest_d_model(self, tmp_path):
        (tmp_path / "d12").mkdir()
        (tmp_path / "d24").mkdir()
        (tmp_path / "d6").mkdir()
        result = find_largest_model(str(tmp_path))
        assert result == "d24"

    def test_single_model(self, tmp_path):
        (tmp_path / "d8").mkdir()
        result = find_largest_model(str(tmp_path))
        assert result == "d8"

    def test_non_d_tags_fallback(self, tmp_path):
        (tmp_path / "base").mkdir()
        (tmp_path / "sft").mkdir()
        result = find_largest_model(str(tmp_path))
        # Falls back to most recently modified
        assert result in ("base", "sft")

    def test_no_checkpoints_raises(self, tmp_path):
        try:
            find_largest_model(str(tmp_path))
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- #
# find_last_step
# --------------------------------------------------------------------------- #

class TestFindLastStep:

    def test_finds_highest_step(self, tmp_path):
        for step in [100, 500, 200]:
            (tmp_path / f"model_{step:06d}.pt").touch()
        result = find_last_step(str(tmp_path))
        assert result == 500

    def test_single_checkpoint(self, tmp_path):
        (tmp_path / "model_000042.pt").touch()
        result = find_last_step(str(tmp_path))
        assert result == 42

    def test_no_checkpoints_raises(self, tmp_path):
        try:
            find_last_step(str(tmp_path))
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError:
            pass
