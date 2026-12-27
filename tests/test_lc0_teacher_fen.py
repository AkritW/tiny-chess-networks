import importlib.util
from pathlib import Path

import chess

spec = importlib.util.spec_from_file_location(
    "lc0_teacher_label", Path(__file__).parent.parent / "scripts" / "lc0_teacher_label.py"
)
label = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label)


def history(rows: dict, i: int) -> list[int]:
    return rows["masks"][0][13 * i : 13 * i + 13]


def test_the_missing_history_repeats_the_position():
    rows = label.encode_fen(
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "f1b5"
    )
    assert all(history(rows, i) == history(rows, 0) for i in range(1, 8))
    assert rows["rule50"] == [2]
    assert rows["played"] == [label.our_move(chess.Move.from_uci("f1b5"))]


def test_an_en_passant_pawn_is_put_back_in_the_history_seen_from_the_side_to_move():
    # Black to move after e2e4: seen from Black, White's pawn went from rank 7 to rank 5.
    rows = label.encode_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3", "d4e3")
    now, before = history(rows, 0), history(rows, 1)
    e5, e7 = chess.BB_SQUARES[chess.E5], chess.BB_SQUARES[chess.E7]
    assert now[6] & e5 and not now[6] & e7
    assert before[6] & e7 and not before[6] & e5
    assert before[:6] == now[:6] and before[7:] == now[7:]
    assert all(history(rows, i) == before for i in range(2, 8))


def test_the_start_position_keeps_its_history_empty():
    rows = label.encode_fen(chess.STARTING_FEN, "e2e4")
    assert all(x == 0 for i in range(1, 8) for x in history(rows, i))
