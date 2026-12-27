"""Interface-level tests that every game must pass.

Each game in GAMES is checked over the positions of many seeded random games.
"""

import random
from collections.abc import Iterator

import numpy as np
import pytest

from tiny_chess.games import Game, Position
from tiny_chess.games.chess import Chess, ChessMarks

GAMES: list[Game] = [Chess(), ChessMarks()]
RANDOM_GAMES = {"chess": 30, "chess-marks": 10}
"""Seeded random games per game: a chess game has a few hundred positions."""


def random_positions(game: Game, seed: int = 0) -> Iterator[Position]:
    """Yield every position, terminal ones included, of seeded random games."""
    rng = random.Random(seed)
    for _ in range(RANDOM_GAMES[game.name]):
        position = game.initial_position()
        yield position
        while not position.is_over():
            position = position.play(rng.choice(position.legal_moves()))
            yield position


@pytest.fixture(params=GAMES, ids=lambda game: game.name)
def game(request: pytest.FixtureRequest) -> Game:
    return request.param


def test_every_legal_move_round_trips_through_its_index(game: Game) -> None:
    for position in random_positions(game):
        for move in position.legal_moves():
            index = position.move_to_index(move)
            assert 0 <= index < game.policy_size
            assert position.index_to_move(index) == move


def test_legal_mask_is_one_exactly_at_the_legal_moves(game: Game) -> None:
    for position in random_positions(game):
        legal = {position.move_to_index(move) for move in position.legal_moves()}
        mask = position.legal_mask()
        assert mask.shape == (game.policy_size,)
        assert mask.dtype == bool
        assert set(mask.nonzero()[0].tolist()) == legal


def test_input_planes_have_the_shapes_the_game_declares(game: Game) -> None:
    for position in random_positions(game):
        encoded = position.input_planes()
        assert encoded.planes.shape == game.plane_shape
        assert encoded.scalars.shape == (game.scalar_count,)
        assert encoded.planes.dtype == encoded.scalars.dtype == np.float32


def test_a_game_names_how_it_ended_exactly_when_it_is_over(game: Game) -> None:
    endings = set()
    for position in random_positions(game):
        ending = position.ending()
        assert (ending is not None) == position.is_over()
        if ending is not None:
            assert ending in game.endings
            endings.add(ending)
    assert endings
