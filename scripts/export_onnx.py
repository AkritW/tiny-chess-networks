"""Export a tiny_chess Network checkpoint (or config) to a policy-only ONNX model.

With `--fp16`, non-scalar float32 weight initializers are stored as float16 with a
graph-level Cast back to float32 (folded at session load by ONNX Runtime).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
from torch import nn

from tiny_chess.games import make_game
from tiny_chess.games.chess import RULE_GROUPS
from tiny_chess.network import (
    ILLEGAL_LOGIT,
    AttentionPolicyHead,
    Network,
    SquarePolicyHead,
    encode,
    input_size,
)
from tiny_chess.training.checkpoints import build_network, load_checkpoint
from tiny_chess.training.settings import Settings

INPUT_NAME = "input"
OUTPUT_NAME = "logits"

VERIFY_FENS: tuple[str, ...] = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/P1k5/8/8/8/8/5K1p/8 w - - 0 1",
    "8/P1k5/8/8/8/8/5K1p/8 b - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K2R w K - 40 60",
)


class PolicyOnlyModule(nn.Module):
    def __init__(self, network: Network) -> None:
        super().__init__()
        self.body = network.body
        self.policy_head = network.policy_head
        self.temperature = network.temperature

    def _run_policy_head(self, features: torch.Tensor) -> torch.Tensor:
        # Avoid `len(x)` so symbolic dynamic batch sizes stay dynamic during torch.export.
        head = self.policy_head
        if isinstance(head, AttentionPolicyHead):
            keys = head.key(features)
            pairs = torch.einsum("bfk,btk->bft", head.query(features), keys) * head.scale
            promotions = head.promotion(keys).flatten(1)
            zeros = promotions.new_zeros((features.shape[0], 1))
            padded = torch.cat([zeros, promotions], dim=1)
            return pairs.flatten(1).index_select(1, head.squares) + padded.index_select(
                1, head.offsets
            )
        if isinstance(head, SquarePolicyHead):
            return head.linear(features).flatten(1).index_select(1, head.index)
        return head(features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.body(inputs)
        logits = self._run_policy_head(features)
        if self.temperature != 1.0:
            logits = logits / self.temperature
        return logits


def count_module_weights(module: nn.Module) -> tuple[int, int]:
    total = 0
    nonzero = 0
    for param in module.parameters():
        total += param.numel()
        nonzero += int(torch.count_nonzero(param).item())
    return total, nonzero


def _strip_debug_metadata(model: Any) -> Any:
    del model.metadata_props[:]
    model.doc_string = ""
    model.graph.doc_string = ""
    for node in model.graph.node:
        del node.metadata_props[:]
        node.doc_string = ""
    for vi in model.graph.value_info:
        del vi.metadata_props[:]
        vi.doc_string = ""
    return model


def _compact_int64_initializers(model: Any) -> Any:
    # Pack large INT64 index tables as UINT8/INT16 + Cast back to INT64 (folded at session load).
    from onnx import TensorProto, helper, numpy_helper

    new_initializers = []
    cast_nodes = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.INT64:
            arr = numpy_helper.to_array(init)
            if arr.size >= 64:
                lo, hi = int(arr.min()), int(arr.max())
                compact_arr: np.ndarray | None = None
                if lo >= 0 and hi <= 255:
                    compact_arr = arr.astype(np.uint8)
                elif lo >= -32768 and hi <= 32767:
                    compact_arr = arr.astype(np.int16)
                if compact_arr is not None:
                    compact_name = f"{init.name}__idx"
                    new_initializers.append(numpy_helper.from_array(compact_arr, name=compact_name))
                    cast_nodes.append(
                        helper.make_node(
                            "Cast",
                            inputs=[compact_name],
                            outputs=[init.name],
                            to=TensorProto.INT64,
                            name=f"cast_idx_{len(cast_nodes)}",
                        )
                    )
                    continue
        new_initializers.append(init)

    if cast_nodes:
        del model.graph.initializer[:]
        model.graph.initializer.extend(new_initializers)
        existing_nodes = list(model.graph.node)
        del model.graph.node[:]
        model.graph.node.extend(cast_nodes)
        model.graph.node.extend(existing_nodes)
    return model


def _convert_initializers_to_fp16(model: Any) -> Any:
    # Store non-scalar fp32 weights as fp16 + Cast to fp32 to keep fp32 I/O and avoid fp16 overflow.
    from onnx import TensorProto, helper, numpy_helper

    new_initializers = []
    cast_nodes = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size > 1:
                fp16_name = f"{init.name}__fp16"
                arr_fp16 = arr.astype(np.float16)
                if not np.all(np.isfinite(arr_fp16)):
                    raise ValueError(
                        f"initializer {init.name!r} overflows float16 "
                        f"(max abs {float(np.max(np.abs(arr))):.3g})"
                    )
                new_initializers.append(numpy_helper.from_array(arr_fp16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"cast_fp16_{len(cast_nodes)}",
                    )
                )
                continue
        new_initializers.append(init)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)

    existing_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes)
    model.graph.node.extend(existing_nodes)
    return model


def _canonical_rule_features(rule_features: list[str]) -> list[str]:
    selected = set(rule_features)
    return [group for group in RULE_GROUPS if group in selected]


def export_network_to_onnx(
    network: Network,
    settings: Settings,
    output_path: Path,
    *,
    dtype: str = "fp32",
    dynamic_batch: bool = False,
    iteration: int = 0,
    opset_version: int = 18,
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    import onnx

    if dtype not in ("fp32", "fp16"):
        raise ValueError(f"dtype must be 'fp32' or 'fp16', not {dtype!r}")

    network.eval()
    game = make_game(settings.game, settings.network.rule_features)
    in_features = input_size(game)

    policy_module = PolicyOnlyModule(network).cpu().eval()
    # Batch size 2 avoids torch.export's 0/1 specialization for dynamic batch.
    dummy_batch = 2 if dynamic_batch else 1
    dummy_input = torch.zeros((dummy_batch, in_features), dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "opset_version": opset_version,
        "dynamo": True,
        # Keep optimize=False so shared tables are not expanded per loop pass.
        "optimize": False,
        "external_data": False,
    }
    if dynamic_batch:
        export_kwargs["dynamic_shapes"] = {"inputs": {0: torch.export.Dim("batch", min=1)}}

    with torch.no_grad():
        onnx_program = torch.onnx.export(policy_module, (dummy_input,), **export_kwargs)
    assert onnx_program is not None

    model = onnx_program.model_proto
    model = _strip_debug_metadata(model)
    model = _compact_int64_initializers(model)
    if dtype == "fp16":
        model = _convert_initializers_to_fp16(model)
    onnx.checker.check_model(model)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_path), save_as_external_data=False)

    weights_total = network.weights()
    _, weights_nonzero = count_module_weights(network)
    policy_total, policy_nonzero = count_module_weights(policy_module)
    planes, rows, cols = game.plane_shape
    assert (rows, cols) == (8, 8), f"expected 8x8 chess board, got {(rows, cols)}"

    net_cfg = settings.network
    canonical_rules = _canonical_rule_features(net_cfg.rule_features)

    metadata: dict[str, Any] = {
        "file": output_path.name,
        "game": settings.game,
        "rule_features": canonical_rules,
        "has_marks": settings.game == "chess-marks",
        "planes": planes,
        "scalars": game.scalar_count,
        "relation_size": getattr(game, "relation_size", 0),
        "input_size": in_features,
        "policy_size": game.policy_size,
        "dtype": dtype,
        "dynamic_batch": dynamic_batch,
        "opset_version": opset_version,
        "iteration": iteration,
        "weights_total": weights_total,
        "weights_nonzero": weights_nonzero,
        "policy_weights_total": policy_total,
        "policy_weights_nonzero": policy_nonzero,
        "onnx_bytes": output_path.stat().st_size,
        "architecture": {
            "body": net_cfg.body,
            "d_model": net_cfg.d_model,
            "heads": net_cfg.heads,
            "blocks": net_cfg.blocks,
            "loops": net_cfg.loops,
            "loop_signal": net_cfg.loop_signal,
            "loop_dynamics": net_cfg.loop_dynamics,
            "input_injection": net_cfg.input_injection,
            "policy_head": net_cfg.policy_head,
            "policy_key_size": net_cfg.policy_key_size,
            "relative_keys": net_cfg.relative_keys,
            "ffn_mult": net_cfg.ffn_mult,
            "ffn_hidden": net_cfg.ffn_hidden,
            "norm_type": net_cfg.norm_type,
            "attention": net_cfg.attention,
            "attention_bias": net_cfg.attention_bias,
            "value_hidden": net_cfg.value_hidden,
            "policy_temperature": net_cfg.policy_temperature,
        },
        "network_settings": asdict(net_cfg),
    }

    meta_out = metadata_path if metadata_path is not None else output_path.with_suffix(".json")
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def _build_verify_positions(settings: Settings) -> list[Any]:
    game = make_game(settings.game, settings.network.rule_features)
    positions = []
    for fen in VERIFY_FENS:
        base = make_game("chess").initial_position().from_fen(fen)
        positions.append(game.adopt(base))
    pos = game.initial_position()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
        pos = pos.play(chess.Move.from_uci(uci))
    positions.append(pos)
    return positions


def verify_onnx_parity(
    network: Network,
    settings: Settings,
    onnx_path: Path,
    *,
    dtype: str = "fp32",
    fp32_atol: float = 1e-4,
) -> dict[str, Any]:
    import onnxruntime as ort

    positions = _build_verify_positions(settings)
    inputs_np, masks_np = encode(positions)

    network.eval()
    with torch.no_grad():
        pt_logits_masked, _ = network.forward_arrays(inputs_np, masks_np)
        pt_masked = pt_logits_masked.numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    is_dynamic = isinstance(in_shape[0], str) or in_shape[0] is None

    if is_dynamic:
        ort_raw = sess.run([OUTPUT_NAME], {INPUT_NAME: inputs_np})[0]
    else:
        rows = [
            sess.run([OUTPUT_NAME], {INPUT_NAME: inputs_np[i : i + 1]})[0]
            for i in range(len(positions))
        ]
        ort_raw = np.concatenate(rows, axis=0)

    ort_masked = np.where(masks_np, ort_raw, ILLEGAL_LOGIT)

    legal_diffs = np.abs(pt_masked[masks_np] - ort_masked[masks_np])
    max_abs_diff = float(legal_diffs.max()) if legal_diffs.size else 0.0
    mean_abs_diff = float(legal_diffs.mean()) if legal_diffs.size else 0.0

    pt_top1 = pt_masked.argmax(axis=1)
    ort_top1 = ort_masked.argmax(axis=1)
    top1_matches = int(np.sum(pt_top1 == ort_top1))
    total = len(positions)

    if dtype == "fp32" and max_abs_diff >= fp32_atol:
        raise AssertionError(
            f"fp32 ONNX parity failed: max_abs_diff={max_abs_diff:.6g} >= {fp32_atol}"
        )
    if top1_matches != total:
        raise AssertionError(f"ONNX top-1 legal move mismatch: {top1_matches}/{total} matched")

    return {
        "positions": total,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "top1_matches": top1_matches,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a tiny_chess checkpoint or config to standalone ONNX."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("checkpoint", nargs="?", type=Path, help="Path to a .pt checkpoint file")
    source.add_argument(
        "--config",
        type=Path,
        help="Build a fresh network from a TOML config (for test/fixture export)",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .onnx path")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Output metadata JSON path (defaults to <output>.json)",
    )
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true", help="Export float32 weights (default)")
    precision.add_argument("--fp16", action="store_true", help="Store weights in float16")
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Export with a dynamic batch dimension instead of fixed batch size 1",
    )
    parser.add_argument(
        "--opset", type=int, default=18, help="ONNX opset version to target (default: 18)"
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed when exporting from --config")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify PyTorch vs ONNX Runtime numerical and top-1 move parity after export",
    )
    args = parser.parse_args(argv)

    dtype = "fp16" if args.fp16 else "fp32"

    if args.checkpoint is not None:
        ckpt = load_checkpoint(args.checkpoint)
        network, settings, iteration = ckpt.network, ckpt.settings, ckpt.iteration
    else:
        settings = Settings.from_file(args.config)
        torch.manual_seed(args.seed)
        network = build_network(settings)
        iteration = 0

    meta = export_network_to_onnx(
        network,
        settings,
        args.output,
        dtype=dtype,
        dynamic_batch=args.dynamic_batch,
        iteration=iteration,
        opset_version=args.opset,
        metadata_path=args.metadata,
    )
    print(
        f"Exported {args.output} ({meta['onnx_bytes']:,} bytes, {dtype}) | "
        f"weights: {meta['weights_nonzero']:,} nonzero / {meta['weights_total']:,} total "
        f"(policy-only: {meta['policy_weights_nonzero']:,} nonzero / "
        f"{meta['policy_weights_total']:,} total) | "
        f"input: {meta['planes']}x8x8 + {meta['scalars']} scalars"
    )

    if args.verify:
        report = verify_onnx_parity(network, settings, args.output, dtype=dtype)
        print(
            f"Verified parity on {report['positions']} positions: "
            f"max_abs_diff={report['max_abs_diff']:.3e}, "
            f"mean_abs_diff={report['mean_abs_diff']:.3e}, "
            f"top1={report['top1_matches']}/{report['positions']}"
        )


if __name__ == "__main__":
    main()
