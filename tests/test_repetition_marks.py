import chess
import numpy as np

from tiny_chess.games import GAMES
from tiny_chess.games.chess import Chess, ChessEnding, ChessMarks, ChessPosition

SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]


def shuffle(game, plies: int):
    position = game.initial_position()
    for ply in range(plies):
        position = position.play(chess.Move.from_uci(SHUFFLE[ply % 4]))
    return position


def marked(position: ChessPosition) -> dict[tuple[int, int], float]:
    marks = position.repetition_marks().reshape(2, 64)
    return {(int(p), int(s)): float(marks[p, s]) for p, s in zip(*np.nonzero(marks), strict=True)}


def test_no_history_means_no_marks():
    assert marked(Chess().initial_position()) == {}
    assert marked(ChessPosition.from_fen("7k/8/8/8/8/8/R7/K7 w - - 40 60")) == {}


def test_a_move_back_to_a_position_seen_once_is_marked_a_half():
    # Nf3 Nf6 Ng1: Black's Ng8 returns to start; ranks flip for Black (f6->f3=21, g8->g1=6).
    assert marked(shuffle(Chess(), 3)) == {(0, 21): 0.5, (1, 6): 0.5}
    assert marked(shuffle(Chess(), 2)) == {}


def test_a_move_that_draws_now_is_marked_one():
    position = shuffle(Chess(), 7)
    assert marked(position) == {(0, 21): 1.0, (1, 6): 1.0}
    assert position.play(chess.Move.from_uci("f6g8")).ending() is ChessEnding.REPETITION


def test_captures_and_pawn_moves_are_never_marked():
    position = ChessPosition.from_fen("4k3/8/8/8/8/r7/R6P/4K3 w - - 0 1")
    for uci in ["e1d1", "e8d8", "d1e1", "d8e8", "e1d1", "e8d8", "d1e1"]:
        position = position.play(chess.Move.from_uci(uci))
    marks = position.repetition_marks().reshape(2, 64)
    assert marks[0, 59 ^ 56] == 1.0 and marks[1, 60 ^ 56] == 1.0
    assert marks[1, 1 * 8 + 0 ^ 56] == 0.0


def test_chess_marks_adds_the_two_planes_after_the_fourteen():
    plain, marks = shuffle(Chess(), 7), shuffle(ChessMarks(), 7)
    assert GAMES["chess-marks"] is ChessMarks and ChessMarks().plane_shape == (16, 8, 8)
    assert plain.input_planes().planes.shape == (14, 8, 8)
    planes = marks.input_planes().planes
    np.testing.assert_array_equal(planes[:14], plain.input_planes().planes)
    np.testing.assert_array_equal(planes[14:], plain.repetition_marks())
    assert ChessMarks().adopt(plain).input_planes().planes.shape == (16, 8, 8)
