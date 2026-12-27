"""Export an 11.4k-weight ONNX fixture and PyTorch reference outputs for `public-demo/`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chess
import torch

from tiny_chess.games import make_game
from tiny_chess.network import encode
from tiny_chess.training.checkpoints import build_network
from tiny_chess.training.settings import NetworkSettings, Settings

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import export_onnx  # noqa: E402

FIXTURES_DIR = REPO / "public-demo" / "tests" / "fixtures"
ONNX_OUT = FIXTURES_DIR / "demo-fixture-16k.onnx"
E2E_OUT = FIXTURES_DIR / "onnx_e2e_parity.json"
RULES_5 = ["attacks", "pins", "moves", "counts", "material"]
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

E2E_CASES: list[tuple[str, str, list[str]]] = [
    ("start", START_FEN, []),
    ("after_e4", START_FEN, ["e2e4"]),
    ("italian_black", START_FEN, ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("kiwipete_white", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", []),
    ("kiwipete_black", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", []),
    ("ep_white", START_FEN, ["e2e4", "a7a6", "e4e5", "d7d5"]),
    ("ep_pinned_white", "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1", []),
    ("ep_pinned_black", "7K/8/8/8/k2Pp2R/8/8/8 b - d3 0 1", []),
    ("promo_white", "1n1r4/2P5/8/8/8/8/8/4K2k w - - 0 1", []),
    ("promo_black", "4k2K/8/8/8/8/8/2p5/1N1R4 b - - 0 1", []),
    ("double_check_white", "4k3/8/8/8/4r3/8/5n2/4K3 w - - 0 1", []),
    (
        "pins_both",
        "r2qk2r/pb1n1ppp/1p2pn2/2bp4/2BP4/1P2PN2/PB1N1PPP/R2QK2R w KQkq - 0 1",
        ["c4b5", "c5b4"],
    ),
    ("rep_mark_half_black", START_FEN, ["g1f3", "g8f6", "f3g1"]),
    ("rep_mark_one_black", START_FEN, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]),
    (
        "rep_mark_one_white",
        START_FEN,
        ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8"],
    ),
    ("halfmove_85", "4k3/8/8/8/8/8/3R4/4K3 w - - 85 60", []),
]


def main() -> None:
    settings = Settings(
        game="chess-marks",
        seed=42,
        device="cpu",
        network=NetworkSettings(
            body="square_transformer",
            d_model=24,
            heads=6,
            blocks=1,
            loops=4,
            loop_signal="later_passes",
            loop_dynamics="momentum",
            relative_keys="shared",
            ffn_mult=4,
            value_hidden=0,
            policy_head="attention",
            policy_key_size=16,
            rule_features=RULES_5,
        ),
    )
    torch.manual_seed(42)
    net = build_network(settings)
    with torch.no_grad():
        net.body.loop_step_log_scale.copy_(torch.tensor([0.08, -0.05, 0.12, -0.04]))
        net.body.loop_momentum.copy_(torch.tensor([0.22, -0.15, 0.18]))
    net.eval()

    meta = export_onnx.export_network_to_onnx(
        net,
        settings,
        ONNX_OUT,
        dtype="fp16",
        dynamic_batch=False,
        iteration=0,
    )
    verify = export_onnx.verify_onnx_parity(net, settings, ONNX_OUT, dtype="fp16")
    print(
        f"Fixture model: {ONNX_OUT.name} ({meta['onnx_bytes']:,} bytes, "
        f"{meta['policy_weights_nonzero']:,} weights) | "
        f"PyTorch vs ORT-Py top1={verify['top1_matches']}/{verify['positions']} "
        f"max_diff={verify['max_abs_diff']:.3e}"
    )

    rm_game = make_game("chess-marks", RULES_5)
    positions = []
    for _, fen, moves in E2E_CASES:
        pos = rm_game.adopt(make_game("chess").initial_position().from_fen(fen))
        for uci in moves:
            pos = pos.play(chess.Move.from_uci(uci))
        positions.append(pos)

    inputs_np, masks_np = encode(positions)
    with torch.no_grad():
        logits_t, _ = net.forward_arrays(inputs_np, masks_np)
    logits_np = logits_t.numpy()

    cases_out = []
    for i, ((case_id, fen, moves), pos) in enumerate(zip(E2E_CASES, positions, strict=True)):
        best_idx = int(logits_np[i].argmax())
        best_uci = pos.index_to_move(best_idx).uci()
        best_logit = float(logits_np[i, best_idx])
        cases_out.append(
            {
                "id": case_id,
                "fen": fen,
                "moves": moves,
                "expected_index": best_idx,
                "expected_uci": best_uci,
                "expected_logit": best_logit,
            }
        )

    E2E_OUT.parent.mkdir(parents=True, exist_ok=True)
    E2E_OUT.write_text(
        json.dumps(
            {
                "model_file": ONNX_OUT.name,
                "game": meta["game"],
                "rule_features": meta["rule_features"],
                "has_marks": meta["has_marks"],
                "weights_nonzero": meta["policy_weights_nonzero"],
                "cases": cases_out,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {E2E_OUT} ({len(cases_out)} positions)")


if __name__ == "__main__":
    main()
