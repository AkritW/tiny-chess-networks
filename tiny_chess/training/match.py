"""Head-to-head raw-play matches between two networks."""

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from tiny_chess.games import GAMES, Game, Outcome, Position, outcome
from tiny_chess.games.chess import Chess, ChessMarks
from tiny_chess.network import Network, encode
from tiny_chess.training.checkpoints import load_checkpoint
from tiny_chess.training.settings import given_or_setting


@dataclass(frozen=True)
class GameRecord:
    opening: tuple[object, ...]
    first: Literal["a", "b"]
    result: float | None


@dataclass(frozen=True)
class MatchResult:
    records: tuple[GameRecord, ...]

    @property
    def games(self) -> int:
        return len(self.records)

    def _count(self, wanted: Outcome) -> int:
        return sum(
            record.result is not None and outcome(record.result) is wanted
            for record in self.records
        )

    @property
    def wins(self) -> int:
        return self._count(Outcome.WIN)

    @property
    def draws(self) -> int:
        return self._count(Outcome.DRAW)

    @property
    def losses(self) -> int:
        return self._count(Outcome.LOSS)

    @property
    def unfinished(self) -> int:
        return sum(record.result is None for record in self.records)

    @property
    def score(self) -> float:
        finished = self.games - self.unfinished
        return (self.wins + 0.5 * self.draws) / finished if finished else math.nan


def random_start(game: Game, opening_moves: int, rng: random.Random) -> tuple[object, ...]:
    while True:
        position, moves = game.initial_position(), []
        for _ in range(opening_moves):
            move = rng.choice(position.legal_moves())
            position = position.play(move)
            moves.append(move)
            if position.is_over():
                break
        else:
            return tuple(moves)


@torch.no_grad()
def play_match(
    a: Network,
    b: Network,
    game: Game,
    games: int,
    opening_moves: int,
    seed: int,
    compute_cap: int = 0,
) -> MatchResult:
    if games < 2 or games % 2:
        raise ValueError(f"a match needs an even number of games, not {games}")
    rng = random.Random(seed)
    openings = [random_start(game, opening_moves, rng) for _ in range(games // 2)]

    positions: list[Position] = []
    starts: list[tuple[tuple[object, ...], Literal["a", "b"]]] = []
    for opening in openings:
        for first in ("a", "b"):
            position = game.initial_position()
            for move in opening:
                position = position.play(move)
            positions.append(position)
            starts.append((opening, first))
    a_to_move = [first == "a" for _, first in starts]
    lengths = [len(opening) for opening, _ in starts]

    def going(g: int) -> bool:
        return not positions[g].is_over() and not (compute_cap and lengths[g] >= compute_cap)

    active = [g for g in range(games) if going(g)]
    while active:
        for network, side in ((a, True), (b, False)):
            rows = [g for g in active if a_to_move[g] == side and going(g)]
            if not rows:
                continue
            inputs, masks = encode([network.adopt(positions[g]) for g in rows])
            logits, _ = network.forward_arrays(inputs, masks)
            for g, index in zip(rows, logits.argmax(dim=-1).tolist(), strict=True):
                positions[g] = positions[g].play(positions[g].index_to_move(index))
                a_to_move[g] = not a_to_move[g]
                lengths[g] += 1
        active = [g for g in active if going(g)]

    records = []
    for g, (opening, first) in enumerate(starts):
        result = positions[g].result()
        if result is not None and not a_to_move[g]:
            # The result is from the side to move's point of view.
            result = -result
        records.append(GameRecord(opening, first, result))
    return MatchResult(tuple(records))


def match_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Play two checkpoints against each other in raw play and print A's score."
    )
    parser.add_argument("a", type=Path, help="checkpoint file of network A")
    parser.add_argument("b", type=Path, help="checkpoint file of network B")
    parser.add_argument("--games", type=int, help="even number of games (default: A's setting)")
    parser.add_argument(
        "--opening-moves", type=int, help="random moves per start (default: A's setting)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the starts")
    args = parser.parse_args(argv)

    a, b = load_checkpoint(args.a), load_checkpoint(args.b)
    chess_games = {Chess.name, ChessMarks.name}
    if a.settings.game != b.settings.game and not (
        a.settings.game in chess_games and b.settings.game in chess_games
    ):
        raise SystemExit(f"{args.a} plays {a.settings.game} but {args.b} plays {b.settings.game}")
    evaluation = a.settings.evaluation
    games = given_or_setting(args.games, evaluation.games)
    opening_moves = given_or_setting(args.opening_moves, evaluation.opening_moves)
    game = Chess() if a.settings.game in chess_games else GAMES[a.settings.game]()
    result = play_match(
        a.network,
        b.network,
        game,
        games,
        opening_moves,
        args.seed,
        evaluation.compute_cap,
    )
    print(f"A: {args.a.stem} ({args.a})")
    print(f"B: {args.b.stem} ({args.b})")
    print(
        f"{result.games} games, {opening_moves} random opening moves each: "
        f"A won {result.wins}, drew {result.draws}, lost {result.losses}, "
        f"{result.unfinished} cut off unfinished; "
        f"A's score {result.score:.3f}"
    )
