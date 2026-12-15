# SPDX-License-Identifier: Apache-2.0
"""Affine GGUF scale/bias dtype policy (``VLLM_METAL_GGUF_SCALE_DTYPE``)."""

from __future__ import annotations

import gguf
import mlx.core as mx
import numpy as np
import pytest

from tests.gguf_kquant_fixtures import build_kquant_blocks
from tests.test_gguf_loader import _build_dense_fixture, _build_qwen3moe_fixture
from vllm_metal.gguf.decode import decode_quant_tensor
from vllm_metal.gguf.loader import GGUFModelLoader
from vllm_metal.gguf.mlx_native import _FP32_SCALE_TYPES, GGUFMLXQuantizedTensor
from vllm_metal.gguf.wrappers import GGUFEmbedding, GGUFLinear, GGUFSwitchLinear

QT = gguf.GGMLQuantizationType


@pytest.mark.parametrize("scale_dtype", [mx.float16, mx.bfloat16])
def test_kquant_scale_dtype_override_and_permute(scale_dtype: mx.Dtype) -> None:
    raw = build_kquant_blocks(16, 512, QT.Q4_K)
    qt = decode_quant_tensor(raw, (16, 512), QT.Q4_K, scale_dtype=scale_dtype)
    assert isinstance(qt, GGUFMLXQuantizedTensor)
    assert qt.scales.dtype == scale_dtype
    assert qt.biases.dtype == scale_dtype
    assert qt.scale_dtype == scale_dtype

    permuted = qt.permute_rows(mx.arange(15, -1, -1, dtype=mx.int32))
    assert permuted.scales.dtype == scale_dtype
    assert permuted.scale_dtype == scale_dtype

    x = mx.random.normal((4, 512)).astype(scale_dtype)
    out = qt.matmul(x)
    oracle = gguf.quants.dequantize(raw, QT.Q4_K).astype(np.float32)
    expected = mx.matmul(x.astype(mx.float32), mx.array(oracle).T, stream=mx.cpu)
    mx.eval(out, expected)

    assert out.dtype == scale_dtype
    ref_max = float(mx.max(mx.abs(expected)))
    tol = 2.5e-2 if scale_dtype == mx.bfloat16 else 5e-3
    np.testing.assert_allclose(
        np.array(out.astype(mx.float32)),
        np.array(expected),
        rtol=0,
        atol=max(ref_max * tol, 1e-3),
    )


@pytest.mark.parametrize(
    ("env_val", "target_dtype", "expected"),
    [
        ("legacy", mx.bfloat16, None),
        ("target", mx.bfloat16, mx.bfloat16),
        ("target", mx.float16, mx.float16),
        ("target", mx.float32, None),
        ("float16", mx.bfloat16, mx.float16),
        ("bfloat16", mx.float16, mx.bfloat16),
        ("float32", mx.bfloat16, mx.float32),
    ],
)
def test_loader_resolves_scale_dtype(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
    target_dtype: mx.Dtype,
    expected: mx.Dtype | None,
) -> None:
    monkeypatch.setenv("VLLM_METAL_GGUF_SCALE_DTYPE", env_val)
    loader = GGUFModelLoader.__new__(GGUFModelLoader)
    loader._target_dtype = target_dtype
    assert loader._resolve_scale_dtype() == expected


def _affine_tensors(model) -> list[GGUFMLXQuantizedTensor]:
    wrappers = (GGUFLinear, GGUFSwitchLinear, GGUFEmbedding)
    return [
        module.tensor
        for module in model.modules()
        if isinstance(module, wrappers)
        and isinstance(module.tensor, GGUFMLXQuantizedTensor)
    ]


@pytest.mark.parametrize("mode", ["legacy", "target"])
@pytest.mark.parametrize("target_dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda path: _build_dense_fixture(path, "qwen3", has_qk_norm=True),
            id="dense-q8_0",
        ),
        pytest.param(
            lambda path: _build_qwen3moe_fixture(
                path, expert_type=QT.Q4_K, down_type=QT.Q4_K
            ),
            id="moe-q4_k",
        ),
    ],
)
def test_loaded_affine_scales_follow_policy(
    tmp_path, monkeypatch, mode, target_dtype, build
) -> None:
    monkeypatch.setenv("VLLM_METAL_GGUF_SCALE_DTYPE", mode)
    gguf_path, cfg_dir = build(tmp_path)
    model = GGUFModelLoader(
        gguf_path, config_dir=cfg_dir, target_dtype=target_dtype
    ).load()

    tensors = _affine_tensors(model)
    assert tensors, "fixture should load affine GGUF tensors"
    for qt in tensors:
        assert qt.scales.dtype == qt.biases.dtype
        if mode == "target" and target_dtype != mx.float32:
            assert qt.scales.dtype == target_dtype
        else:
            legacy = mx.float32 if qt.qweight_type in _FP32_SCALE_TYPES else mx.float16
            assert qt.scales.dtype == legacy

    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.dtype == target_dtype
