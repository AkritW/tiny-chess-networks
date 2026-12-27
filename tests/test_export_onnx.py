"""Tests for `scripts/export_onnx.py`."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_chess.games import make_game
from tiny_chess.network import encode
from tiny_chess.training.checkpoints import build_network, save_checkpoint
from tiny_chess.training.settings import NetworkSettings, Settings

REPO = Path(__file__).resolve().parents[1]
RULES_5 = ["attacks", "pins", "moves", "counts", "material"]


def _has_onnx_stack() -> bool:
    for mod in ("onnx", "onnxruntime", "onnxscript"):
        if importlib.util.find_spec(mod) is None:
            return False
    return True


HAS_ONNX = _has_onnx_stack()
requires_onnx = pytest.mark.skipif(
    not HAS_ONNX,
    reason="optional export deps (onnx, onnxruntime, onnxscript) not installed",
)


@pytest.fixture
def export_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    if "export_onnx" in sys.modules:
        return importlib.reload(sys.modules["export_onnx"])
    return importlib.import_module("export_onnx")


def _make_settings(game: str = "chess", **network_overrides) -> Settings:
    kwargs: dict[str, object] = {
        "body": "square_transformer",
        "d_model": 16,
        "heads": 4,
        "blocks": 1,
        "loops": 1,
        "ffn_mult": 2,
        "value_hidden": 16,
        "policy_head": "attention",
        "policy_key_size": 8,
    }
    kwargs.update(network_overrides)
    return Settings(game=game, seed=0, device="cpu", network=NetworkSettings(**kwargs))


def test_policy_only_module_omits_value_head_and_matches_network(export_mod):
    settings = _make_settings(
        game="chess-marks",
        rule_features=RULES_5,
        loops=3,
        loop_signal="later_passes",
        loop_dynamics="momentum",
        relative_keys="shared",
        value_hidden=24,
    )
    torch.manual_seed(7)
    net = build_network(settings)
    with torch.no_grad():
        net.body.loop_step_log_scale.copy_(torch.tensor([0.1, -0.15, 0.2]))
        net.body.loop_momentum.copy_(torch.tensor([0.25, -0.3]))
    net.eval()

    wrapper = export_mod.PolicyOnlyModule(net)
    assert not hasattr(wrapper, "value_head")

    full_total, full_nz = export_mod.count_module_weights(net)
    pol_total, pol_nz = export_mod.count_module_weights(wrapper)
    val_total = sum(p.numel() for p in net.value_head.parameters())
    assert full_total - pol_total == val_total
    assert pol_nz <= pol_total and full_nz <= full_total

    game = make_game(settings.game, settings.network.rule_features)
    pos = game.initial_position()
    inputs_np, masks_np = encode([pos])
    with torch.no_grad():
        raw_wrapper = wrapper(torch.from_numpy(inputs_np))
        masked_net, _ = net(torch.from_numpy(inputs_np), torch.from_numpy(masks_np))
    mask_t = torch.from_numpy(masks_np)
    assert torch.allclose(raw_wrapper[mask_t], masked_net[mask_t], atol=1e-6)


@requires_onnx
@pytest.mark.parametrize(
    "name,game,overrides",
    [
        ("base_square_head", "chess", {"policy_head": "square", "value_hidden": 0}),
        ("base_attn_head", "chess", {"policy_head": "attention", "value_hidden": 16}),
        (
            "rules_shared_rk_loops",
            "chess",
            {
                "rule_features": RULES_5,
                "relative_keys": "shared",
                "loops": 4,
                "loop_signal": "later_passes",
                "policy_head": "attention",
                "value_hidden": 0,
            },
        ),
        (
            "rules_marks_momentum",
            "chess-marks",
            {
                "rule_features": RULES_5,
                "relative_keys": "shared",
                "loops": 4,
                "loop_signal": "later_passes",
                "loop_dynamics": "momentum",
                "policy_head": "attention",
                "value_hidden": 16,
            },
        ),
        (
            "rules_marks_square_head",
            "chess-marks",
            {
                "rule_features": RULES_5,
                "loops": 2,
                "loop_signal": "every_pass",
                "policy_head": "square",
                "value_hidden": 0,
            },
        ),
        (
            "per_block_rk_rmsnorm",
            "chess",
            {
                "rule_features": RULES_5,
                "relative_keys": "per_block",
                "norm_type": "rmsnorm",
                "qk_norm": True,
                "policy_head": "attention",
                "value_hidden": 0,
            },
        ),
    ],
)
def test_export_variants_fp32_and_fp16_parity(export_mod, tmp_path: Path, name, game, overrides):
    import onnx

    settings = _make_settings(game=game, **overrides)
    torch.manual_seed(123)
    net = build_network(settings)
    if overrides.get("loop_dynamics") == "momentum":
        with torch.no_grad():
            net.body.loop_step_log_scale.fill_(0.15)
            net.body.loop_momentum.fill_(0.25)
    net.eval()

    fp32_path = tmp_path / f"{name}_fp32.onnx"
    meta32 = export_mod.export_network_to_onnx(net, settings, fp32_path, dtype="fp32")
    assert fp32_path.exists()
    assert not (tmp_path / f"{name}_fp32.onnx.data").exists()
    report32 = export_mod.verify_onnx_parity(net, settings, fp32_path, dtype="fp32")
    assert report32["max_abs_diff"] < 1e-4
    assert report32["top1_matches"] == report32["positions"]

    model32 = onnx.load(str(fp32_path))
    init_names = [init.name for init in model32.graph.initializer]
    assert not any("value_head" in n for n in init_names)

    fp16_path = tmp_path / f"{name}_fp16.onnx"
    meta16 = export_mod.export_network_to_onnx(net, settings, fp16_path, dtype="fp16")
    assert fp16_path.exists()
    assert meta16["onnx_bytes"] < meta32["onnx_bytes"]
    report16 = export_mod.verify_onnx_parity(net, settings, fp16_path, dtype="fp16")
    assert report16["top1_matches"] == report16["positions"]

    expected_planes = (
        14 + (9 if overrides.get("rule_features") else 0) + (2 if game == "chess-marks" else 0)
    )
    expected_scalars = 6 + (6 if overrides.get("rule_features") else 0)
    assert meta32["planes"] == expected_planes
    assert meta32["scalars"] == expected_scalars
    assert meta32["input_size"] == expected_planes * 64 + expected_scalars
    assert meta32["policy_size"] == 1858


@requires_onnx
def test_export_pruned_checkpoint_and_dynamic_batch_cli(export_mod, tmp_path: Path):
    import onnxruntime as ort

    settings = _make_settings(
        game="chess-marks",
        rule_features=RULES_5,
        relative_keys="shared",
        loops=4,
        loop_signal="later_passes",
        loop_dynamics="momentum",
        policy_head="attention",
        value_hidden=16,
    )
    torch.manual_seed(99)
    net = build_network(settings)

    with torch.no_grad():
        net.body.loop_step_log_scale.copy_(torch.tensor([0.05, -0.1, 0.2, -0.05]))
        net.body.loop_momentum.copy_(torch.tensor([0.3, -0.2, 0.15]))
        for name, param in net.named_parameters():
            if param.ndim >= 2 and not name.endswith("bias"):
                flat = param.view(-1)
                flat[::2] = 0.0

    expected_full_nz = sum(int(torch.count_nonzero(p).item()) for p in net.parameters())
    expected_val_nz = sum(int(torch.count_nonzero(p).item()) for p in net.value_head.parameters())
    expected_policy_nz = expected_full_nz - expected_val_nz
    assert expected_full_nz < net.weights()

    ckpt_path = save_checkpoint(tmp_path / "run", 42, settings, net)

    out_onnx = tmp_path / "out" / "pruned.onnx"
    export_mod.main([str(ckpt_path), "-o", str(out_onnx), "--fp16", "--dynamic-batch", "--verify"])

    meta_path = out_onnx.with_suffix(".json")
    assert out_onnx.exists() and meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["iteration"] == 42
    assert meta["weights_total"] == net.weights()
    assert meta["weights_nonzero"] == expected_full_nz
    assert meta["policy_weights_nonzero"] == expected_policy_nz
    assert meta["dynamic_batch"] is True
    assert meta["dtype"] == "fp16"

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    batch3 = np.zeros((3, meta["input_size"]), dtype=np.float32)
    out3 = sess.run(["logits"], {"input": batch3})[0]
    assert out3.shape == (3, 1858)
    assert np.all(np.isfinite(out3))
