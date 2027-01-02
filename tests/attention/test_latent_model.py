"""Tests for running a whole model on latent caches."""

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from kvflow.attention.latent import mixed_attention
from kvflow.attention.latent_cache import LatentCacheConfig
from kvflow.attention.latent_model import (
    LatentAttention,
    attach_latent_attention,
)
from kvflow.calibration.head_basis import HeadBases, HeadLayout, fit_head_bases

LAYERS, QUERY_HEADS, KV_HEADS, HEAD_DIM, VOCAB = 3, 6, 2, 16, 97
TOKENS = 40
PROTECT = LatentCacheConfig(sink_tokens=3, window_tokens=6)
LOGIT_TOLERANCE = 2e-4

MODELS = {
    "qwen2": (Qwen2Config, Qwen2ForCausalLM),
    "llama": (LlamaConfig, LlamaForCausalLM),
}


def _model(kind: str = "qwen2") -> torch.nn.Module:
    config_class, model_class = MODELS[kind]
    torch.manual_seed(0)
    config = config_class(
        vocab_size=VOCAB,
        hidden_size=QUERY_HEADS * HEAD_DIM,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=QUERY_HEADS,
        num_key_value_heads=KV_HEADS,
        max_position_embeddings=256,
    )
    return model_class(config).eval()


def _bases(seed: int = 0) -> HeadBases:
    layout = HeadLayout(LAYERS, KV_HEADS, HEAD_DIM)
    rng = np.random.default_rng(seed)
    rows = [
        rng.normal(size=(200, layout.num_features)) * 2
        + rng.normal(size=layout.num_features)
        for _ in range(2)
    ]
    return fit_head_bases(rows[0], rows[1], layout)


def _ids(tokens: int = TOKENS, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (1, tokens), generator=generator)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_full_rank_logits_match_the_unmodified_model(kind):
    model, ids = _model(kind), _ids()
    with torch.no_grad():
        expected = model(input_ids=ids).logits

    latent = attach_latent_attention(model, _bases(), PROTECT)
    logits = latent.step(ids)

    assert latent.layers[0].cache.latent_tokens == TOKENS - 9
    torch.testing.assert_close(logits, expected, atol=LOGIT_TOLERANCE, rtol=0)


def test_feeding_tokens_one_at_a_time_gives_the_same_logits():
    model, ids = _model(), _ids()
    latent = attach_latent_attention(model, _bases().truncated(5, 9), PROTECT)
    together = latent.step(ids)

    latent.reset()
    apart = torch.cat([latent.step(ids[:, i : i + 1]) for i in range(TOKENS)], dim=1)

    torch.testing.assert_close(apart, together, atol=1e-5, rtol=0)


def test_exact_prefill_matches_the_unmodified_model_and_fills_the_cache():
    model, ids = _model(), _ids()
    with torch.no_grad():
        expected = model(input_ids=ids).logits
    latent = attach_latent_attention(model, _bases().truncated(5, 9), PROTECT)

    logits = latent.prefill(ids)

    torch.testing.assert_close(logits, expected, atol=LOGIT_TOLERANCE, rtol=0)
    assert all(layer.cache.tokens == TOKENS for layer in latent.layers)
    assert all(layer.cache.latent_tokens == TOKENS - 9 for layer in latent.layers)
    assert not any(layer.exact_prefill for layer in latent.layers)
    with pytest.raises(ValueError, match="empty cache"):
        latent.prefill(ids)


def test_full_rank_steps_after_an_exact_prefill_match_the_unmodified_model():
    model, ids = _model(), _ids()
    with torch.no_grad():
        expected = model(input_ids=ids).logits
    latent = attach_latent_attention(model, _bases(), PROTECT)

    latent.prefill(ids[:, :25])
    logits = latent.step(ids[:, 25:])

    torch.testing.assert_close(logits, expected[:, 25:], atol=LOGIT_TOLERANCE, rtol=0)


def test_low_rank_layer_output_matches_the_numpy_reference():
    model = _model()
    bases = _bases().truncated(key_rank=5, value_rank=9)
    latent = attach_latent_attention(model, bases, PROTECT)
    layer = latent.layers[1]
    hidden = torch.randn(1, TOKENS, QUERY_HEADS * HEAD_DIM)

    with torch.no_grad():
        output, _ = layer(hidden)
        queries = layer.inner.q_proj(hidden).view(TOKENS, QUERY_HEADS, HEAD_DIM)
        keys = layer.inner.k_proj(hidden).view(TOKENS, KV_HEADS, HEAD_DIM)
        values = layer.inner.v_proj(hidden).view(TOKENS, KV_HEADS, HEAD_DIM)
        group = QUERY_HEADS // KV_HEADS
        mixed = np.zeros((TOKENS, QUERY_HEADS, HEAD_DIM))
        for step in range(TOKENS):
            for head in range(KV_HEADS):
                rows = slice(head * group, (head + 1) * group)
                mixed[step, rows] = mixed_attention(
                    queries[step, rows].numpy(),
                    keys[: step + 1, head].numpy(),
                    values[: step + 1, head].numpy(),
                    bases.head("key", 1, head),
                    bases.head("value", 1, head),
                    np.arange(step + 1),
                    step,
                    PROTECT.sink_tokens,
                    PROTECT.window_tokens,
                    layer.theta,
                )
        expected = layer.inner.o_proj(
            torch.tensor(mixed, dtype=torch.float32).reshape(1, TOKENS, -1)
        )

    torch.testing.assert_close(output, expected, atol=2e-5, rtol=0)


def test_low_rank_changes_the_logits_and_stores_fewer_numbers():
    model, ids = _model(), _ids()
    full = attach_latent_attention(model, _bases(), PROTECT)
    exact = full.step(ids)
    full_numbers = full.stored_numbers()
    full.detach()

    short = attach_latent_attention(model, _bases().truncated(4, 4), PROTECT)
    lossy = short.step(ids)

    per_layer = KV_HEADS * (9 * 2 * HEAD_DIM + (TOKENS - 9) * 8)
    assert short.stored_numbers() == LAYERS * per_layer
    assert short.stored_numbers() < full_numbers
    assert (lossy - exact).abs().max() > 1e-3


def test_greedy_generation_at_full_rank_matches_the_unmodified_model():
    model, ids = _model(), _ids(12)
    expected = model.generate(
        ids, max_new_tokens=15, do_sample=False, pad_token_id=0, eos_token_id=None
    )[:, 12:]
    latent = attach_latent_attention(model, _bases(), PROTECT)

    stepped = latent.generate(ids, max_new_tokens=15)
    prefilled = latent.generate(ids, max_new_tokens=15, exact_prefill=True)

    assert stepped.tolist() == expected.tolist()
    assert prefilled.tolist() == expected.tolist()


def test_generation_stops_at_a_stop_token():
    model, ids = _model(), _ids(12)
    latent = attach_latent_attention(model, _bases(), PROTECT)
    free = latent.generate(ids, max_new_tokens=8)

    stopped = latent.generate(ids, max_new_tokens=8, stop_ids=[int(free[0, 2])])

    assert stopped.shape[1] <= 3
    assert stopped.tolist()[0] == free.tolist()[0][: stopped.shape[1]]
    assert latent.generate(ids, max_new_tokens=0).shape == (1, 0)


def test_batched_generation_matches_one_sequence_at_a_time():
    model = _model()
    prompts = torch.cat([_ids(12, seed=3), _ids(12, seed=4), _ids(12, seed=5)])
    latent = attach_latent_attention(model, _bases().truncated(6, 10), PROTECT)
    alone = [latent.generate(prompts[i : i + 1], max_new_tokens=14) for i in range(3)]
    stop = int(alone[1][0, 4])

    together = latent.generate(prompts, max_new_tokens=14, stop_ids=[stop])

    for row, single in zip(together.tolist(), alone, strict=True):
        expected = single[0].tolist()
        if stop in expected:
            cut = expected.index(stop) + 1
            expected = expected[:cut] + [stop] * (len(row) - cut)
        assert row == expected[: len(row)]
    assert together[1].tolist().index(stop) <= 4


def test_batches_share_one_pass():
    model = _model()
    ids = torch.cat([_ids(seed=1), _ids(seed=2)])
    with torch.no_grad():
        expected = model(input_ids=ids).logits
    latent = attach_latent_attention(model, _bases(), PROTECT)

    logits = latent.step(ids)

    torch.testing.assert_close(logits, expected, atol=LOGIT_TOLERANCE, rtol=0)


def test_detach_restores_the_model_and_reset_empties_the_caches():
    model, ids = _model(), _ids()
    with torch.no_grad():
        expected = model(input_ids=ids).logits
    latent = attach_latent_attention(model, _bases().truncated(4, 4), PROTECT)
    latent.step(ids)

    latent.reset()
    assert latent.stored_numbers() == 0
    assert all(isinstance(layer, LatentAttention) for layer in latent.layers)
    latent.detach()

    with torch.no_grad():
        restored = model(input_ids=ids).logits
    torch.testing.assert_close(restored, expected)


def test_rejects_bases_that_do_not_fit_the_model():
    model = _model()
    bases = _bases()
    fewer_layers = HeadBases(
        *(getattr(bases, name)[:2] for name in (
            "key_components", "key_mean", "key_variance",
            "value_components", "value_mean", "value_variance",
        ))
    )  # fmt: skip
    fewer_heads = HeadBases(
        *(getattr(bases, name)[:, :1] for name in (
            "key_components", "key_mean", "key_variance",
            "value_components", "value_mean", "value_variance",
        ))
    )  # fmt: skip
    with pytest.raises(ValueError, match="attention layers"):
        attach_latent_attention(model, fewer_layers)
    with pytest.raises(ValueError, match="key/value heads"):
        attach_latent_attention(model, fewer_heads)
    layer = attach_latent_attention(model, bases).layers[0]
    with pytest.raises(ValueError, match="multiple of"):
        LatentAttention(layer.inner, layer.key_basis, layer.value_basis, 5)
