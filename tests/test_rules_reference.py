"""Chess rules and encoding verified against the frozen rules reference.

The reference (`tests/data/chess-rules-reference.json.gz`, written by
`scripts/make_rules_reference.py`) holds random-play games and, for every position, the
FEN, the sorted legal move indices, the ending and a hash of the input planes. Replaying
each game through the game interface must give the same answers position by position, so
a faster rules or encoding implementation can show it changed nothing. If this fails after
a speed-up, the speed-up is wrong; regenerate the file only for a deliberate rules change.
"""

import gzip
import json

import pytest
from rules_reference import (
    REFERENCE_PATH,
    REQUIRED_COVERAGE,
    legal_indices,
    missing_coverage,
    planes_hash,
    position_facts,
    replay,
)

from tiny_chess.games import Game
from tiny_chess.games.chess import Chess, ChessEnding


@pytest.fixture(scope="module")
def reference() -> list[dict]:
    with gzip.open(REFERENCE_PATH, "rt") as file:
        data = json.load(file)
    assert data["format_version"] == 1
    return data["games"]


def test_the_reference_file_stays_small() -> None:
    assert REFERENCE_PATH.stat().st_size < 3_000_000


@pytest.mark.parametrize("backend", [Chess()], ids=lambda game: game.name)
def test_every_position_matches_the_reference(reference: list[dict], backend: Game) -> None:
    covered: set[str] = set()
    for game in reference:
        seed = game["seed"]
        positions = list(replay(game["moves"], backend))
        assert len(positions) == len(game["fens"]), f"seed {seed}"
        last = len(positions) - 1
        for ply, (position, move) in enumerate(positions):
            where = f"seed {seed}, ply {ply}"
            assert position.fen == game["fens"][ply], where
            legal = legal_indices(position)
            assert legal == game["legal"][ply], where
            from_moves = sorted(position.move_to_index(m) for m in position.legal_moves())
            assert from_moves == legal, where
            if move is not None:
                assert position.index_to_move(position.move_to_index(move)) == move, where
            encoded = position.input_planes()
            assert planes_hash(encoded) == game["hashes"][ply], where

            ending = position.ending()
            assert ending == (game["ending"] if ply == last else None), where
            assert position.is_over() == (ply == last), where
            if ending is not None:
                assert position.result() == (-1.0 if ending is ChessEnding.CHECKMATE else 0.0)
            covered |= position_facts(position, encoded, move)

    missing = missing_coverage(covered)
    assert not missing, f"the reference no longer covers {missing} (needs {REQUIRED_COVERAGE})"
