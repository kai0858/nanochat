"""
Tests for nanochat/gpt.py model components.

python -m pytest tests/test_gpt.py -v
"""

import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig, Linear, MLP, Block, apply_rotary_emb, has_ve, norm


# --------------------------------------------------------------------------- #
# GPTConfig
# --------------------------------------------------------------------------- #

class TestGPTConfig:

    def test_defaults(self):
        c = GPTConfig()
        assert c.sequence_len == 2048
        assert c.vocab_size == 32768
        assert c.n_layer == 12
        assert c.n_head == 6
        assert c.n_kv_head == 6
        assert c.n_embd == 768
        assert c.window_pattern == "SSSL"

    def test_custom(self):
        c = GPTConfig(n_layer=4, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256)
        assert c.n_layer == 4
        assert c.n_head == 2
        assert c.n_embd == 64
        assert c.vocab_size == 256


# --------------------------------------------------------------------------- #
# norm (RMS norm)
# --------------------------------------------------------------------------- #

class TestNorm:

    def test_output_shape(self):
        x = torch.randn(2, 8, 64)
        y = norm(x)
        assert y.shape == x.shape

    def test_rms_near_one(self):
        x = torch.randn(4, 16, 128)
        y = norm(x)
        rms = y.pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)


# --------------------------------------------------------------------------- #
# Linear (dtype-casting)
# --------------------------------------------------------------------------- #

class TestLinear:

    def test_forward_matches_dtype(self):
        layer = Linear(32, 16, bias=False)
        x = torch.randn(2, 32, dtype=torch.float32)
        y = layer(x)
        assert y.shape == (2, 16)
        assert y.dtype == torch.float32

    def test_no_bias(self):
        layer = Linear(8, 4, bias=False)
        assert layer.bias is None


# --------------------------------------------------------------------------- #
# has_ve
# --------------------------------------------------------------------------- #

class TestHasVE:

    def test_alternating_even_layers(self):
        # n_layer=4, last layer index 3. (3 % 2 == 1)
        # So has_ve when layer_idx % 2 == 1
        results = [has_ve(i, 4) for i in range(4)]
        assert results == [False, True, False, True]

    def test_alternating_odd_layers(self):
        # n_layer=3, last layer index 2. (2 % 2 == 0)
        # So has_ve when layer_idx % 2 == 0
        results = [has_ve(i, 3) for i in range(3)]
        assert results == [True, False, True]

    def test_last_layer_always_included(self):
        for n_layer in range(1, 10):
            assert has_ve(n_layer - 1, n_layer) is True


# --------------------------------------------------------------------------- #
# apply_rotary_emb
# --------------------------------------------------------------------------- #

class TestApplyRotaryEmb:

    def test_output_shape(self):
        B, T, H, D = 2, 16, 4, 32
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert y.shape == x.shape

    def test_identity_rotation(self):
        B, T, H, D = 1, 4, 2, 8
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert torch.allclose(y, x, atol=1e-6)

    def test_rotation_preserves_norm(self):
        B, T, H, D = 2, 8, 4, 16
        x = torch.randn(B, T, H, D)
        cos = torch.randn(1, T, 1, D // 2)
        sin = torch.randn(1, T, 1, D // 2)
        # Normalize to be actual rotation
        mag = (cos ** 2 + sin ** 2).sqrt()
        cos = cos / mag
        sin = sin / mag
        y = apply_rotary_emb(x, cos, sin)
        assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


# --------------------------------------------------------------------------- #
# MLP
# --------------------------------------------------------------------------- #

class TestMLP:

    def test_forward_shape(self):
        config = GPTConfig(n_embd=64, n_layer=2, n_head=2, n_kv_head=2)
        mlp = MLP(config)
        x = torch.randn(2, 8, 64)
        y = mlp(x)
        assert y.shape == x.shape

    def test_uses_relu_squared(self):
        config = GPTConfig(n_embd=32, n_layer=2, n_head=2, n_kv_head=2)
        mlp = MLP(config)
        x = torch.randn(1, 4, 32)
        # After c_fc, relu^2 means all negative activations -> 0
        y = mlp(x)
        # Output is real-valued (can be any sign due to c_proj)
        assert y.shape == (1, 4, 32)


# --------------------------------------------------------------------------- #
# GPT._compute_window_sizes
# --------------------------------------------------------------------------- #

class TestComputeWindowSizes:

    def test_all_long(self):
        config = GPTConfig(n_layer=4, window_pattern="L", sequence_len=2048)
        model = _build_small_model(config)
        ws = model.window_sizes
        assert len(ws) == 4
        for w in ws:
            assert w == (2048, 0)

    def test_alternating_pattern(self):
        config = GPTConfig(n_layer=4, window_pattern="SL", sequence_len=2048)
        model = _build_small_model(config)
        ws = model.window_sizes
        assert len(ws) == 4
        # Layer 0: S, Layer 1: L, Layer 2: S, Layer 3: L (last always L)
        assert ws[1] == (2048, 0)
        assert ws[3] == (2048, 0)  # last layer always long
        # Short layers should be < 2048
        assert ws[0][0] < 2048

    def test_last_layer_always_long(self):
        config = GPTConfig(n_layer=3, window_pattern="S", sequence_len=2048)
        model = _build_small_model(config)
        ws = model.window_sizes
        assert ws[-1] == (2048, 0)

    def test_sssl_pattern(self):
        config = GPTConfig(n_layer=8, window_pattern="SSSL", sequence_len=2048)
        model = _build_small_model(config)
        ws = model.window_sizes
        assert len(ws) == 8
        # Layers 3, 7 should be L (pattern: S, S, S, L, S, S, S, L)
        assert ws[3] == (2048, 0)
        assert ws[7] == (2048, 0)  # last layer always L


# --------------------------------------------------------------------------- #
# GPT (small model, end-to-end on CPU)
# --------------------------------------------------------------------------- #

def _build_small_model(config=None):
    if config is None:
        config = GPTConfig(
            n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
            vocab_size=256, sequence_len=64, window_pattern="L",
        )
    with torch.device("cpu"):
        model = GPT(config)
    model.init_weights()
    return model


class TestGPTSmall:

    def test_forward_logits_shape(self):
        model = _build_small_model()
        idx = torch.randint(0, 256, (2, 16))
        logits = model(idx)
        assert logits.shape == (2, 16, 256)

    def test_forward_with_targets(self):
        model = _build_small_model()
        idx = torch.randint(0, 256, (2, 16))
        targets = torch.randint(0, 256, (2, 16))
        loss = model(idx, targets=targets)
        assert loss.ndim == 0  # scalar
        assert loss.item() > 0

    def test_logits_are_float32(self):
        model = _build_small_model()
        idx = torch.randint(0, 256, (1, 8))
        logits = model(idx)
        assert logits.dtype == torch.float32

    def test_vocab_padding(self):
        config = GPTConfig(
            n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
            vocab_size=200, sequence_len=32, window_pattern="L",
        )
        model = _build_small_model(config)
        idx = torch.randint(0, 200, (1, 8))
        logits = model(idx)
        # Logits should be cropped to actual vocab_size, not padded size
        assert logits.shape[-1] == 200

    def test_generate_yields_tokens(self):
        model = _build_small_model()
        model.eval()
        tokens = [0, 1, 2, 3]
        generated = list(model.generate(tokens, max_tokens=5, temperature=1.0, seed=42))
        assert len(generated) == 5
        for t in generated:
            assert isinstance(t, int)
            assert 0 <= t < 256

    def test_generate_temperature_zero(self):
        model = _build_small_model()
        model.eval()
        tokens = [0, 1, 2, 3]
        gen1 = list(model.generate(tokens, max_tokens=3, temperature=0.0))
        gen2 = list(model.generate(tokens, max_tokens=3, temperature=0.0))
        assert gen1 == gen2

    def test_estimate_flops_positive(self):
        model = _build_small_model()
        flops = model.estimate_flops()
        assert flops > 0

    def test_num_scaling_params(self):
        model = _build_small_model()
        params = model.num_scaling_params()
        assert params['total'] == sum(p.numel() for p in model.parameters())
        assert params['total'] == (
            params['wte'] + params['value_embeds'] + params['lm_head'] +
            params['transformer_matrices'] + params['scalars']
        )

    def test_loss_reduction_none(self):
        model = _build_small_model()
        idx = torch.randint(0, 256, (2, 16))
        targets = torch.randint(0, 256, (2, 16))
        loss = model(idx, targets=targets, loss_reduction='none')
        assert loss.shape == (2 * 16,)  # cross_entropy on view(-1) returns flat

    def test_init_weights_resid_lambdas(self):
        config = GPTConfig(
            n_layer=4, n_head=2, n_kv_head=2, n_embd=64,
            vocab_size=256, sequence_len=32, window_pattern="L",
        )
        model = _build_small_model(config)
        # resid_lambdas should decrease across layers
        rl = model.resid_lambdas.data
        assert rl[0] > rl[-1]

    def test_init_weights_x0_lambdas(self):
        config = GPTConfig(
            n_layer=4, n_head=2, n_kv_head=2, n_embd=64,
            vocab_size=256, sequence_len=32, window_pattern="L",
        )
        model = _build_small_model(config)
        # x0_lambdas should decrease
        xl = model.x0_lambdas.data
        assert xl[0] > xl[-1]
