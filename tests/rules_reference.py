"""The frozen chess rules reference: recording it, replaying it and what it must cover.

Shared by `scripts/make_rules_reference.py`, which writes the file, and
`tests/test_rules_reference.py`, which checks today's `ChessPosition` against it. The
file was recorded with the python-chess backend (since removed); the hybrid backend passes it
unchanged.

The file is gzipped JSON: `{"format_version": 1, "games": [game, ...]}`, where a game is

- `seed`: the `play-random --game chess` seed that played it;
- `moves`: its moves in UCI, one fewer than its positions;
- `fens`, `legal`, `hashes`: for each position from the start, its FEN, its sorted legal
  move indices (empty once the game is over) and `planes_hash` of its input planes;
- `ending`: how the last position ended (every earlier position has no ending).
"""

import hashlib
import random
from collections.abc import Iterator
from pathlib import Path

import chess
import numpy as np

from tiny_chess.games import Game, InputPlanes, Position
from tiny_chess.games.chess import Chess, ChessEnding

REFERENCE_PATH = Path(__file__).resolve().parent / "data" / "chess-rules-reference.json.gz"

CASTLING = {
    "e1g1": "castling/white_kingside",
    "e1c1": "castling/white_queenside",
    "e8g8": "castling/black_kingside",
    "e8c8": "castling/black_queenside",
}

REQUIRED_COVERAGE = (
    *(f"ending/{ending}" for ending in ChessEnding),
    "en_passant",
    *CASTLING.values(),
    "underpromotion",
    "repetition_flag",
)
"""What the reference must hold at least once each. `en_passant` is an en-passant capture
played from a position whose en-passant plane shows it; `repetition_flag` is a position
whose repetition scalar is 1."""


def planes_hash(encoded: InputPlanes) -> str:
    """A short hash of the input planes and scalars, as little-endian float32 bytes."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(encoded.planes, dtype="<f4").tobytes())
    digest.update(np.ascontiguousarray(encoded.scalars, dtype="<f4").tobytes())
    return digest.hexdigest()[:16]


def legal_indices(position: Position) -> list[int]:
    return [int(i) for i in np.flatnonzero(position.legal_mask())]


def position_facts(position: Position, encoded: InputPlanes, move: chess.Move | None) -> set[str]:
    """The coverage items one position (and the move played from it, if any) shows."""
    facts = set()
    ending = position.ending()
    if ending is not None:
        facts.add(f"ending/{ending}")
    if encoded.scalars[4] == 1.0:
        facts.add("repetition_flag")
    if move is None:
        return facts
    if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        facts.add("underpromotion")
    uci = move.uci()
    if uci in CASTLING and chess.Board(position.fen).is_castling(move):
        facts.add(CASTLING[uci])
    if encoded.planes[12].any() and chess.Board(position.fen).is_en_passant(move):
        facts.add("en_passant")
    return facts


def missing_coverage(covered: set[str]) -> list[str]:
    return [item for item in REQUIRED_COVERAGE if item not in covered]


def replay(
    moves: list[str], game: Game | None = None
) -> Iterator[tuple[Position, chess.Move | None]]:
    """Each position of a game from the start, through the game interface of `game`
    (`Chess` by default), with the move played from it
    (None for the last)."""
    position = (game or Chess()).initial_position()
    for uci in moves:
        move = chess.Move.from_uci(uci)
        yield position, move
        position = position.play(move)
    yield position, None


def record_game(seed: int) -> tuple[dict, set[str]]:
    """The reference record of the random game played from `seed`, and what it covers."""
    rng = random.Random(seed)
    pos = Chess().initial_position()
    moves: list[str] = []
    while not pos.is_over():
        move = rng.choice(pos.legal_moves())
        moves.append(move.uci())
        pos = pos.play(move)
    record: dict = {"seed": seed, "moves": moves, "fens": [], "legal": [], "hashes": []}
    covered: set[str] = set()
    last = None
    for position, move in replay(moves):
        encoded = position.input_planes()
        record["fens"].append(position.fen)
        record["legal"].append(legal_indices(position))
        record["hashes"].append(planes_hash(encoded))
        covered |= position_facts(position, encoded, move)
        last = position
    assert last is not None
    record["ending"] = last.ending()
    return record, covered
