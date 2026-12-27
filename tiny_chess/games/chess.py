from collections.abc import Sequence
from enum import StrEnum

import chess
import numpy as np
from tiny_chess_rust import RustPosition

from tiny_chess.games.interface import Game, InputPlanes, Position

type MoveEntry = tuple[int, int, int | None]

UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


class ChessEnding(StrEnum):
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    FIFTY_MOVES = "fifty_moves"
    REPETITION = "repetition"


def _is_queen_move(file_step: int, rank_step: int) -> bool:
    return (file_step, rank_step) != (0, 0) and (
        file_step == 0 or rank_step == 0 or abs(file_step) == abs(rank_step)
    )


def _is_knight_move(file_step: int, rank_step: int) -> bool:
    return {abs(file_step), abs(rank_step)} == {1, 2}


def build_move_list() -> tuple[MoveEntry, ...]:
    entries: list[MoveEntry] = []
    for from_square in chess.SQUARES:
        for to_square in chess.SQUARES:
            file_step = chess.square_file(to_square) - chess.square_file(from_square)
            rank_step = chess.square_rank(to_square) - chess.square_rank(from_square)
            if not (_is_queen_move(file_step, rank_step) or _is_knight_move(file_step, rank_step)):
                continue
            entries.append((from_square, to_square, None))
            if chess.square_rank(from_square) == 6 and rank_step == 1 and abs(file_step) <= 1:
                entries.extend((from_square, to_square, piece) for piece in UNDERPROMOTIONS)
    return tuple(entries)


MOVE_LIST = build_move_list()

QUEEN_DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
MOVE_TYPES = 73


def move_type(entry: MoveEntry) -> int:
    from_square, to_square, promotion = entry
    file_step = chess.square_file(to_square) - chess.square_file(from_square)
    rank_step = chess.square_rank(to_square) - chess.square_rank(from_square)
    if promotion is not None:
        return 64 + (file_step + 1) * 3 + UNDERPROMOTIONS.index(promotion)
    if _is_knight_move(file_step, rank_step):
        return 56 + KNIGHT_STEPS.index((file_step, rank_step))
    distance = max(abs(file_step), abs(rank_step))
    direction = QUEEN_DIRECTIONS.index((file_step // distance, rank_step // distance))
    return direction * 7 + distance - 1


SQUARE_POLICY_INDEX = tuple(entry[0] * MOVE_TYPES + move_type(entry) for entry in MOVE_LIST)


def _attention_policy_index() -> tuple[tuple[int, ...], tuple[int, ...]]:
    pieces = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
    squares = tuple(f * 64 + t for f, t, _ in MOVE_LIST)
    offsets = tuple(0 if p is None else 1 + t * 3 + pieces[p] for _, t, p in MOVE_LIST)
    return squares, offsets


ATTENTION_POLICY_INDEX = _attention_policy_index()
ENDINGS = tuple(ChessEnding)


def _key(move: chess.Move) -> int:
    return (move.promotion or 0) << 12 | move.from_square << 6 | move.to_square


def _move(key: int) -> chess.Move:
    return chess.Move(key >> 6 & 63, key & 63, key >> 12 or None)


class ChessPosition(Position[chess.Move]):
    __slots__ = ("_rust",)

    def __init__(self, rust: RustPosition | None = None) -> None:
        self._rust = RustPosition() if rust is None else rust

    @classmethod
    def from_fen(cls, fen: str) -> "ChessPosition":
        return cls(RustPosition(fen))

    @property
    def fen(self) -> str:
        return self._rust.fen

    @property
    def board(self) -> chess.Board:
        fen, keys = self._rust.history()
        board = chess.Board(fen)
        for key in keys:
            board.push(_move(key))
        return board

    def legal_moves(self) -> list[chess.Move]:
        return [_move(key) for key in self._rust.legal_keys()]

    def play(self, move: chess.Move) -> "ChessPosition":
        try:
            return type(self)(self._rust.play(_key(move)))
        except (ValueError, OverflowError):
            raise ValueError(f"illegal move {move}") from None

    def legal_mask(self) -> np.ndarray:
        return self._rust.legal_mask()

    def is_over(self) -> bool:
        return self._rust.ending() is not None

    def result(self) -> float | None:
        code = self._rust.ending()
        if code is None:
            return None
        return -1.0 if ENDINGS[code] is ChessEnding.CHECKMATE else 0.0

    def ending(self) -> ChessEnding | None:
        code = self._rust.ending()
        return None if code is None else ENDINGS[code]

    def input_planes(self) -> InputPlanes:
        return InputPlanes(*self._rust.input_planes())

    def repetition_marks(self) -> np.ndarray:
        return self._rust.repetition_marks()

    def move_to_index(self, move: chess.Move) -> int:
        try:
            return self._rust.move_to_index(_key(move))
        except KeyError:
            raise KeyError(move) from None

    def index_to_move(self, index: int) -> chess.Move:
        return _move(self._rust.index_to_move(index))


class Chess(Game[chess.Move]):
    name = "chess"
    policy_size = len(MOVE_LIST)
    plane_shape = (14, 8, 8)
    scalar_count = 6
    endings = tuple(ChessEnding)
    square_move_types = MOVE_TYPES
    square_policy_index = SQUARE_POLICY_INDEX
    attention_policy_index = ATTENTION_POLICY_INDEX

    def initial_position(self) -> ChessPosition:
        return ChessPosition()


RULE_GROUPS = ("attacks", "pins", "moves", "counts", "material")
RULE_PLANES = {
    "attacks": 2,
    "pins": 3,
    "moves": 2,
    "counts": 2,
    "material": 0,
}
RULE_SCALARS = {group: 6 if group == "material" else 0 for group in RULE_GROUPS}


def rule_mask(groups: Sequence[str]) -> int:
    unknown = sorted(set(groups) - set(RULE_GROUPS))
    if unknown:
        raise ValueError(f"unknown rule features {unknown}; known: {', '.join(RULE_GROUPS)}")
    return sum(1 << RULE_GROUPS.index(group) for group in set(groups))


class RuleChessPosition(ChessPosition):
    __slots__ = ("_features",)

    def __init__(self, rust: RustPosition | None = None, features: int = 0) -> None:
        super().__init__(rust)
        self._features = features

    @classmethod
    def from_fen(cls, fen: str, features: int = 0) -> "RuleChessPosition":
        return cls(RustPosition(fen), features)

    def play(self, move: chess.Move) -> "RuleChessPosition":
        try:
            return type(self)(self._rust.play(_key(move)), self._features)
        except (ValueError, OverflowError):
            raise ValueError(f"illegal move {move}") from None

    def input_planes(self) -> InputPlanes:
        return InputPlanes(*self._rust.input_planes(self._features))


class RuleChess(Chess):
    def __init__(self, groups: Sequence[str]) -> None:
        self.features = rule_mask(groups)
        on = [g for g in RULE_GROUPS if self.features >> RULE_GROUPS.index(g) & 1]
        self.groups = tuple(on)
        self.plane_shape = (14 + sum(RULE_PLANES[g] for g in on), 8, 8)
        self.scalar_count = 6 + sum(RULE_SCALARS[g] for g in on)

    def initial_position(self) -> RuleChessPosition:
        return RuleChessPosition(None, self.features)

    def adopt(self, position: ChessPosition) -> RuleChessPosition:
        if isinstance(position, RuleChessPosition) and position._features == self.features:
            return position
        return RuleChessPosition(position._rust, self.features)


class MarkedChessPosition(ChessPosition):
    __slots__ = ()

    def input_planes(self) -> InputPlanes:
        planes, scalars = self._rust.input_planes()
        return InputPlanes(np.concatenate((planes, self._rust.repetition_marks())), scalars)


class ChessMarks(Chess):
    name = "chess-marks"
    plane_shape = (16, 8, 8)

    def initial_position(self) -> MarkedChessPosition:
        return MarkedChessPosition()

    def adopt(self, position: ChessPosition) -> MarkedChessPosition:
        if isinstance(position, MarkedChessPosition):
            return position
        return MarkedChessPosition(position._rust)


class RuleMarkedChessPosition(RuleChessPosition):
    __slots__ = ()

    def input_planes(self) -> InputPlanes:
        planes, scalars = self._rust.input_planes(self._features)
        planes = np.concatenate((planes, self._rust.repetition_marks()))
        return InputPlanes(planes, scalars)


class RuleChessMarks(RuleChess):
    name = "chess-marks"

    def __init__(self, groups: Sequence[str]) -> None:
        super().__init__(groups)
        self.plane_shape = (self.plane_shape[0] + 2, 8, 8)

    def initial_position(self) -> RuleMarkedChessPosition:
        return RuleMarkedChessPosition(None, self.features)

    def adopt(self, position: ChessPosition) -> RuleMarkedChessPosition:
        if isinstance(position, RuleMarkedChessPosition) and position._features == self.features:
            return position
        return RuleMarkedChessPosition(position._rust, self.features)
