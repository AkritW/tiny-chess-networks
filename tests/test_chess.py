import random

import chess
import numpy as np
import pytest
import tiny_chess_rust

from tiny_chess.games import Position
from tiny_chess.games.chess import MOVE_LIST, ChessPosition, build_move_list

type Backend = type[ChessPosition]


@pytest.fixture(params=[ChessPosition], ids=["chess"])
def backend(request: pytest.FixtureRequest) -> Backend:
    return request.param


def uci(index: int) -> str:
    from_square, to_square, promotion = MOVE_LIST[index]
    letter = chess.piece_symbol(promotion) if promotion else ""
    return chess.square_name(from_square) + chess.square_name(to_square) + letter


def index_of(entry: str) -> int:
    return [uci(i) for i in range(len(MOVE_LIST))].index(entry)


def test_the_move_list_has_1858_distinct_entries() -> None:
    assert len(MOVE_LIST) == 1858
    assert len(set(MOVE_LIST)) == 1858


def test_rebuilding_the_move_list_gives_the_same_order() -> None:
    assert build_move_list() == MOVE_LIST


def test_rust_builds_the_same_move_list() -> None:
    assert [(f, t, p or None) for f, t, p in tiny_chess_rust.move_list()] == list(MOVE_LIST)


def test_the_move_list_is_ordered_by_from_square_then_to_square() -> None:
    assert [uci(i) for i in range(12)] == [
        "a1b1", "a1c1", "a1d1", "a1e1", "a1f1", "a1g1", "a1h1",
        "a1a2", "a1b2", "a1c2", "a1a3", "a1b3",
    ]  # fmt: skip
    assert uci(1857) == "h8g8"
    keys = [(from_square, to_square) for from_square, to_square, _ in MOVE_LIST]
    assert keys == sorted(keys)


def test_underpromotions_follow_their_plain_move_as_knight_bishop_rook() -> None:
    plain = [uci(i) for i in range(1858)].index("b7c8")
    assert [uci(plain + k) for k in range(5)] == ["b7c8", "b7c8n", "b7c8b", "b7c8r", "b7d8"]
    assert sum(1 for *_, promotion in MOVE_LIST if promotion) == 66
    assert all(promotion != chess.QUEEN for *_, promotion in MOVE_LIST)


@pytest.mark.parametrize(
    ("fen", "move", "entry"),
    [
        pytest.param(chess.STARTING_FEN.replace(" w ", " b "), "g8f6", "g1f3", id="quiet"),
        pytest.param(
            "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
            "d5e4",
            "d4e5",
            id="capture",
        ),
        pytest.param(
            "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
            "d4e3",
            "d5e6",
            id="en-passant",
        ),
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", "e1g1", id="kingside"),
        pytest.param("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", "e1c1", id="queenside"),
        pytest.param("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2b1q", "b7b8", id="queen-promotion"),
        pytest.param("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2a1q", "b7a8", id="queen-capture"),
        pytest.param("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2b1n", "b7b8n", id="knight"),
        pytest.param("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2b1b", "b7b8b", id="bishop"),
        pytest.param("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2a1r", "b7a8r", id="rook"),
    ],
)
def test_black_moves_flip_ranks_and_round_trip(
    backend: Backend, fen: str, move: str, entry: str
) -> None:
    position = backend.from_fen(fen)
    played = chess.Move.from_uci(move)
    assert played in position.legal_moves()
    assert position.move_to_index(played) == index_of(entry)
    assert position.index_to_move(index_of(entry)) == played


def mirrored(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion
    )


def test_a_position_and_its_colour_mirrored_twin_look_the_same(backend: Backend) -> None:
    rng = random.Random(1)
    for _ in range(10):
        position = backend()
        twin = backend.from_fen(chess.Board().mirror().fen())
        while True:
            ours, theirs = position.input_planes(), twin.input_planes()
            np.testing.assert_array_equal(ours.planes, theirs.planes)
            np.testing.assert_array_equal(ours.scalars, theirs.scalars)
            assert twin.result() == position.result()
            assert [position.move_to_index(m) for m in position.legal_moves()] == [
                twin.move_to_index(mirrored(m)) for m in position.legal_moves()
            ]
            if position.is_over():
                break
            move = rng.choice(position.legal_moves())
            position, twin = position.play(move), twin.play(mirrored(move))


def after(backend: Backend, *moves: str, fen: str = chess.STARTING_FEN) -> Position:
    position = backend.from_fen(fen)
    for move in moves:
        position = position.play(chess.Move.from_uci(move))
    return position


def cells(plane: np.ndarray) -> set[str]:
    return {chess.square_name(rank * 8 + file) for rank, file in zip(*plane.nonzero(), strict=True)}


def test_planes_follow_the_documented_order_from_white(backend: Backend) -> None:
    planes = after(backend).input_planes().planes
    assert [cells(planes[i]) for i in range(1, 12) if i != 6] == [
        {"b1", "g1"}, {"c1", "f1"}, {"a1", "h1"}, {"d1"}, {"e1"},
        {"b8", "g8"}, {"c8", "f8"}, {"a8", "h8"}, {"d8"}, {"e8"},
    ]  # fmt: skip
    assert cells(planes[0]) == {f"{file}2" for file in "abcdefgh"}
    assert cells(planes[6]) == {f"{file}7" for file in "abcdefgh"}
    assert not planes[12].any()
    assert planes[13].all()


def test_black_to_move_sees_its_own_pieces_first_with_ranks_flipped(backend: Backend) -> None:
    planes = after(backend, "e2e4").input_planes().planes
    assert cells(planes[0]) == {f"{file}2" for file in "abcdefgh"}
    assert cells(planes[5]) == {"e1"}
    assert cells(planes[6]) == {f"{file}7" for file in "abcdfgh"} | {"e5"}
    assert cells(planes[10]) == {"d8"}
    assert not planes[12].any()


def test_scalars_follow_the_documented_order_with_castling_rights_swapped(backend: Backend) -> None:
    assert after(backend).input_planes().scalars.tolist() == [1, 1, 1, 1, 0, 0]
    black_to_move = after(backend, fen="r3k2r/8/8/8/8/8/8/R3K2R b Kq - 37 60")
    assert black_to_move.input_planes().scalars.tolist() == pytest.approx([0, 1, 1, 0, 0, 0.37])


@pytest.mark.parametrize(
    ("fen", "square"),
    [
        ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "d8"),
        ("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3", "e8"),
    ],
    ids=["white", "black"],
)
def test_en_passant_marks_the_back_rank_in_the_pushed_pawns_file(
    backend: Backend, fen: str, square: str
) -> None:
    assert cells(after(backend, fen=fen).input_planes().planes[12]) == {square}


def test_en_passant_is_unset_when_no_pawn_can_capture(backend: Backend) -> None:
    fen = "rnbqkbnr/ppp1pppp/8/3p4/8/8/PPPPPPPP/RNBQKBNR w KQkq d6 0 2"
    assert not after(backend, fen=fen).input_planes().planes[12].any()


def test_the_repetition_flag_is_set_once_a_position_recurs(backend: Backend) -> None:
    assert after(backend, "g1f3", "g8f6", "f3g1").input_planes().scalars[4] == 0
    assert after(backend, "g1f3", "g8f6", "f3g1", "f6g8").input_planes().scalars[4] == 1


def test_the_50_move_counter_is_plies_over_100(backend: Backend) -> None:
    position = after(backend, fen="4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    assert position.input_planes().scalars[5] == 0
    position = after(backend, "a1a2", "e8d8", "a2a1", fen="4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    assert position.input_planes().scalars[5] == pytest.approx(0.03)
    assert after(backend, fen="4k3/8/8/8/8/8/8/R3K3 w - - 99 80").input_planes().scalars[5] == (
        pytest.approx(0.99)
    )


def assert_over(position: Position, result: float, ending: str) -> None:
    assert position.is_over()
    assert position.result() == result
    assert position.ending() == ending
    assert position.legal_moves() == []
    assert not position.legal_mask().any()


def test_checkmate_is_a_loss_for_the_side_to_move(backend: Backend) -> None:
    assert_over(after(backend, "f2f3", "e7e5", "g2g4", "d8h4"), -1.0, "checkmate")


def test_stalemate_is_a_draw(backend: Backend) -> None:
    assert_over(after(backend, fen="7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 0.0, "stalemate")


def test_insufficient_material_is_a_draw(backend: Backend) -> None:
    assert_over(
        after(backend, "e2d1", fen="4k3/8/8/8/8/8/4K3/3r4 w - - 0 1"), 0.0, "insufficient_material"
    )


def test_the_third_repetition_is_an_automatic_draw(backend: Backend) -> None:
    shuffle = ("g1f3", "g8f6", "f3g1", "f6g8")
    assert not after(backend, *shuffle).is_over()
    assert not after(backend, *shuffle, *shuffle[:3]).is_over()
    assert_over(after(backend, *shuffle, *shuffle), 0.0, "repetition")


def test_50_moves_without_capture_or_pawn_move_is_an_automatic_draw(backend: Backend) -> None:
    fen = "6k1/5ppp/8/8/8/8/P7/R5K1 w - - 99 80"
    assert not after(backend, fen=fen).is_over()
    assert_over(after(backend, "g1h1", fen=fen), 0.0, "fifty_moves")
    assert not after(backend, "a2a3", fen=fen).is_over()


def test_checkmate_on_the_100th_ply_is_still_a_win(backend: Backend) -> None:
    assert_over(
        after(backend, "b1b8", fen="6k1/5ppp/8/8/8/8/P7/1R4K1 w - - 99 80"), -1.0, "checkmate"
    )


def test_a_long_game_does_not_end_on_length_alone(backend: Backend) -> None:
    position = after(backend, fen="6k1/5ppp/8/8/8/8/P7/R5K1 w - - 0 5000")
    for move in ("g1h1", "g8h8", "h1g1", "h8g8"):
        position = position.play(chess.Move.from_uci(move))
        assert not position.is_over()
    assert position.result() is None
    assert position.ending() is None


def test_an_illegal_move_is_refused(backend: Backend) -> None:
    with pytest.raises(ValueError):
        after(backend, "e2e5")


def test_the_board_for_uci_engines_holds_the_moves_since_the_last_capture_or_pawn_move(
    backend: Backend,
) -> None:
    moves = ("e2e4", "e7e5", "g1f3", "b8c6", "f3g1", "c6b8", "g1f3")
    board = after(backend, *moves).board
    expected = chess.Board()
    for move in moves:
        expected.push_uci(move)
    assert board.fen() == expected.fen()
    assert [m.uci() for m in board.move_stack] == list(moves[2:])
    assert board.is_repetition(2) == expected.is_repetition(2)
