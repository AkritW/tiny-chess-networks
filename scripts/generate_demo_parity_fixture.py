"""Generate the gzipped `tiny_chess_rust` parity fixture for `public-demo/`.

Encodes planes and scalars as base64 little-endian IEEE-754 float32 bytes for bit-exact checks.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import random
from pathlib import Path

import chess
import numpy as np
from tiny_chess_rust import move_list as rust_move_list

from tiny_chess.games import make_game

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "public-demo" / "tests" / "fixtures" / "rust_parity.json.gz"
RULES_5 = ("attacks", "pins", "moves", "counts", "material")
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _f32_b64(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return base64.b64encode(raw).decode("ascii")


def _curated_cases() -> list[tuple[str, str, list[str]]]:
    cases: list[tuple[str, str, list[str]]] = [
        ("start_pos", START_FEN, []),
        ("after_1e4", START_FEN, ["e2e4"]),
        ("after_1e4_e5", START_FEN, ["e2e4", "e7e5"]),
        ("italian_black_turn", START_FEN, ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
        (
            "kiwipete_white",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            [],
        ),
        (
            "kiwipete_black",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            [],
        ),
        ("castle_KQkq", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", []),
        ("castle_KQkq_black", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", []),
        ("castle_K", "r3k2r/8/8/8/8/8/8/R3K2R w K - 0 1", []),
        ("castle_Q", "r3k2r/8/8/8/8/8/8/R3K2R w Q - 0 1", []),
        ("castle_k", "r3k2r/8/8/8/8/8/8/R3K2R w k - 0 1", []),
        ("castle_q", "r3k2r/8/8/8/8/8/8/R3K2R w q - 0 1", []),
        ("castle_Kq", "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", []),
        ("castle_Qk", "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1", []),
        ("castle_none", "r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1", []),
        ("castle_white_played_oo", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1g1"]),
        ("castle_white_played_ooo", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1c1"]),
        ("castle_black_played_oo", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ["e8g8"]),
        ("castle_black_played_ooo", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ["e8c8"]),
        ("castle_blocked_attacked_sq", "r3k2r/8/8/8/2b5/8/8/R3K2R w KQkq - 0 1", []),
        ("castle_in_check", "r3k2r/8/8/8/4r3/8/8/R3K2R w KQkq - 0 1", []),
        ("ep_white_legal_right", START_FEN, ["e2e4", "a7a6", "e4e5", "d7d5"]),
        (
            "ep_white_legal_both",
            "rnbqkbnr/ppp1pppp/8/2PpP3/8/8/PP1P1PPP/RNBQKBNR w KQkq d6 0 1",
            [],
        ),
        ("ep_black_legal_left", START_FEN, ["a2a3", "e7e5", "a3a4", "e5e4", "d2d4"]),
        (
            "ep_black_legal_both",
            "rnbqkbnr/pp1p1ppp/8/8/2pPp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1",
            [],
        ),
        ("ep_no_capturer_white", START_FEN, ["e2e4", "d7d5"]),
        ("ep_no_capturer_black", START_FEN, ["d2d4"]),
        ("ep_pinned_horizontal_white", "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1", []),
        ("ep_pinned_horizontal_black", "7K/8/8/8/k2Pp2R/8/8/8 b - d3 0 1", []),
        ("ep_pinned_horizontal_played", "8/3p4/8/K3P2r/8/8/8/7k b - - 0 1", ["d7d5"]),
        ("ep_pinned_diagonal_white", "8/6b1/8/3pP3/8/2K5/8/7k w - d6 0 1", []),
        ("ep_pinned_diagonal_black", "7K/8/2k5/8/3Pp3/8/6B1/8 b - d3 0 1", []),
        ("ep_resolves_check_white", "8/2p5/8/3PK3/8/8/8/7k b - - 0 1", ["c7c5"]),
        ("ep_resolves_check_black", "7K/8/8/8/3pk3/8/2P5/8 w - - 0 1", ["c2c4"]),
        ("ep_in_check_from_rook_white", "4r3/3p4/8/4P3/8/8/8/4K2k b - - 0 1", ["d7d5"]),
        ("ep_in_check_from_rook_black", "4k2K/8/8/8/4p3/8/3P4/4R3 w - - 0 1", ["d2d4"]),
        ("check_single_knight_white", "4k3/8/8/8/8/5n2/8/4K3 w - - 0 1", []),
        ("check_single_queen_black", "4k3/8/8/1Q6/8/8/8/4K3 b - - 0 1", []),
        ("check_single_pawn_white", "4k3/8/8/8/8/8/3p4/4K3 w - - 0 1", []),
        ("check_double_white", "4k3/8/8/8/4r3/8/5n2/4K3 w - - 0 1", []),
        ("check_double_black", "4k3/5N2/8/4R3/8/8/8/4K3 b - - 0 1", []),
        ("check_discovered_played", "4k3/8/8/4B3/4R3/8/8/4K3 w - - 0 1", ["e5b8"]),
        (
            "pins_both_sides",
            "r2qk2r/pb1n1ppp/1p2pn2/2bp4/2BP4/1P2PN2/PB1N1PPP/R2QK2R w KQkq - 0 1",
            ["c4b5", "c5b4"],
        ),
        ("pins_multi_white", "4k3/4r3/8/8/1b6/2N1R3/8/4K3 w - - 0 1", []),
        ("pins_multi_black", "4k3/8/2n1r3/1B6/8/8/4R3/4K3 b - - 0 1", []),
        ("pins_two_blockers_not_pinned", "4k3/4r3/8/4N3/4B3/8/8/4K3 w - - 0 1", []),
        ("pins_enemy_blocker_not_pinned", "4k3/4r3/8/4n3/8/8/8/4K3 w - - 0 1", []),
        ("pins_cross_pin", "4k3/8/2b5/8/4r3/8/4R3/4K3 w - - 0 1", []),
        ("promo_white_straight_and_captures", "1n1r4/2P5/8/8/8/8/8/4K2k w - - 0 1", []),
        ("promo_black_straight_and_captures", "4k2K/8/8/8/8/8/2p5/1N1R4 b - - 0 1", []),
        ("promo_white_a_h_files", "1n4n1/P6P/8/8/8/8/8/4K2k w - - 0 1", []),
        ("promo_black_a_h_files", "4k2K/8/8/8/8/8/p6p/1N4N1 b - - 0 1", []),
        ("promo_played_queen", "1n1r4/2P5/8/8/8/8/8/4K2k w - - 0 1", ["c7c8q"]),
        ("promo_played_knight", "1n1r4/2P5/8/8/8/8/8/4K2k w - - 0 1", ["c7d8n"]),
        ("promo_played_bishop_black", "4k2K/8/8/8/8/8/2p5/1N1R4 b - - 0 1", ["c2b1b"]),
        ("promo_played_rook_black", "4k2K/8/8/8/8/8/2p5/1N1R4 b - - 0 1", ["c2c1r"]),
        ("promo_pinned_pawn", "3r4/2P5/8/8/8/8/8/K6k w - - 0 1", []),
        ("halfmove_1", "4k3/8/8/8/8/8/3R4/4K3 w - - 1 20", []),
        ("halfmove_27", "4k3/8/8/8/8/8/3R4/4K3 b - - 27 35", []),
        ("halfmove_50", "4k3/8/8/8/8/8/3R4/4K3 w - - 50 50", []),
        ("halfmove_99", "4k3/8/8/8/8/8/3R4/4K3 w - - 99 70", []),
        ("halfmove_100_draw", "4k3/8/8/8/8/8/3R4/4K3 w - - 100 71", []),
        ("halfmove_99_to_100_draw", "4k3/8/8/8/8/8/3R4/4K3 w - - 99 70", ["d2d3"]),
        ("halfmove_99_to_100_checkmate_wins", "7k/5Q2/6K1/8/8/8/8/8 w - - 99 70", ["f7g7"]),
        ("ending_checkmate_fools", START_FEN, ["f2f3", "e7e5", "g2g4", "d8h4"]),
        ("ending_checkmate_white_wins", "6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1", ["e1e8"]),
        ("ending_stalemate_black", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", ["f7f6"]),
        ("ending_stalemate_white", "8/8/8/8/8/1k6/2q5/K7 b - - 0 1", ["c2c3"]),
        ("ending_insuff_kk", "4k3/8/8/8/8/8/8/4K3 w - - 0 1", []),
        ("ending_insuff_knk", "4k3/8/8/8/8/8/4N3/4K3 w - - 0 1", []),
        ("ending_insuff_kbk", "4k3/8/8/8/8/8/4B3/4K3 b - - 0 1", []),
        ("ending_insuff_kbkb_same_color", "4k3/5b2/8/8/8/8/4B3/4K3 w - - 0 1", []),
        ("ending_insuff_kbbk_same_color", "4k3/8/8/8/8/2B5/4B3/4K3 w - - 0 1", []),
        ("not_insuff_kbkb_opp_color", "4k3/4b3/8/8/8/8/4B3/4K3 w - - 0 1", []),
        ("not_insuff_knnk", "4k3/8/8/8/8/2N5/4N3/4K3 w - - 0 1", []),
        ("not_insuff_kpk", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", []),
        ("rep_cycle_ply3_mark_half_black", START_FEN, ["g1f3", "g8f6", "f3g1"]),
        ("rep_cycle_ply4_seen_once", START_FEN, ["g1f3", "g8f6", "f3g1", "f6g8"]),
        ("rep_cycle_ply5_white_marks", START_FEN, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]),
        ("rep_cycle_ply6_black_marks", START_FEN, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"]),
        (
            "rep_cycle_ply7_draw_now_black",
            START_FEN,
            ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
        ),
        (
            "rep_cycle_ply8_threefold_draw",
            START_FEN,
            ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"],
        ),
        (
            "rep_white_draw_now",
            START_FEN,
            ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8"],
        ),
        (
            "rep_white_threefold_draw",
            START_FEN,
            ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1"],
        ),
        (
            "rep_broken_by_pawn",
            START_FEN,
            ["g1f3", "g8f6", "f3g1", "f6g8", "a2a3", "a7a6", "g1f3", "g8f6", "f3g1"],
        ),
        (
            "rep_castling_lost_not_same",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            ["h1g1", "h8g8", "g1h1", "g8h8"],
        ),
        (
            "rep_ep_first_not_same",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
            ["g1f3", "g8f6", "f3g1", "f6g8"],
        ),
        (
            "rep_pinned_ep_is_same",
            "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",
            ["a5b5", "h1g1", "b5a5", "g1h1"],
        ),
        (
            "rep_multi_marks_max",
            "4k3/8/8/8/8/8/8/4K2R w - - 0 1",
            ["h1g1", "e8d8", "g1h1", "d8e8", "h1f1", "e8d8", "f1h1"],
        ),
        ("heavy_attackers_clamp", "6k1/8/8/3q4/2Q1Q3/3R4/2B1B3/3RK3 w - - 0 1", []),
        ("heavy_attackers_black", "6k1/8/8/3q4/2Q1Q3/3R4/2B1B3/3RK3 b - - 0 1", []),
        ("material_imbalance_many_queens", "6k1/8/8/QQ6/QQ6/8/8/6K1 w - - 0 1", []),
        ("material_imbalance_black_ahead", "6k1/8/8/qq6/qq6/8/8/6K1 b - - 0 1", []),
    ]
    return cases


def _random_rollout_cases(
    seed: int = 20261213, games: int = 6, plies_per_game: int = 60
) -> list[tuple[str, str, list[str]]]:
    rng = random.Random(seed)
    game = make_game("chess")
    sampled: list[tuple[str, str, list[str]]] = []
    sample_plies = {4, 11, 19, 28, 37, 46, 55}
    for g in range(games):
        pos = game.initial_position()
        history: list[str] = []
        for ply in range(1, plies_per_game + 1):
            legal = pos.legal_moves()
            if not legal:
                break
            move = rng.choice(legal)
            history.append(move.uci())
            pos = pos.play(move)
            if ply in sample_plies or pos.is_over():
                sampled.append((f"rollout_g{g}_p{ply}", START_FEN, list(history)))
            if pos.is_over():
                break
    return sampled


def build_fixture() -> dict:
    rm_game = make_game("chess-marks", RULES_5)
    all_cases = _curated_cases() + _random_rollout_cases()
    records = []

    for case_id, fen, moves in all_cases:
        base = make_game("chess").initial_position().from_fen(fen)
        pos = rm_game.adopt(base)
        for uci in moves:
            pos = pos.play(chess.Move.from_uci(uci))

        inp = pos.input_planes()
        assert inp.planes.shape == (25, 8, 8)
        assert inp.scalars.shape == (12,)

        legal_pairs = [[m.uci(), pos.move_to_index(m)] for m in pos.legal_moves()]
        legal_pairs.sort(key=lambda pair: pair[1])

        mask = pos.legal_mask()
        assert int(mask.sum()) == len(legal_pairs)

        ending = pos.ending()
        records.append(
            {
                "id": case_id,
                "fen": fen,
                "moves": moves,
                "expected_fen": pos.fen,
                "ending": ending.value if ending is not None else None,
                "legal_moves": legal_pairs,
                "planes_f32_b64": _f32_b64(inp.planes),
                "scalars_f32_b64": _f32_b64(inp.scalars),
            }
        )

    return {
        "rule_groups": list(RULES_5),
        "move_list": [list(entry) for entry in rust_move_list()],
        "positions": records,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate Rust parity fixture for public-demo.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    fixture = build_fixture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fixture, separators=(",", ":")).encode("utf-8")
    with gzip.open(args.output, "wb", compresslevel=9) as fh:
        fh.write(payload)

    print(
        f"Wrote {args.output} ({args.output.stat().st_size:,} bytes gz, "
        f"{len(payload):,} bytes json, {len(fixture['positions'])} positions)"
    )


if __name__ == "__main__":
    main()
