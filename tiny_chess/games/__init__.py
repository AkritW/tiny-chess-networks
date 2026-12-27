from collections.abc import Sequence

from tiny_chess.games.chess import Chess, ChessMarks, RuleChess, RuleChessMarks
from tiny_chess.games.interface import CUT_OFF, Game, InputPlanes, Outcome, Position, outcome

GAMES: dict[str, type[Game]] = {
    Chess.name: Chess,
    ChessMarks.name: ChessMarks,
}


def make_game(name: str, rule_features: Sequence[str] = ()) -> Game:
    if not rule_features:
        return GAMES[name]()
    if name == Chess.name:
        return RuleChess(rule_features)
    if name == ChessMarks.name:
        return RuleChessMarks(rule_features)
    raise ValueError(f"rule features need the chess game, not {name}")


__all__ = [
    "CUT_OFF",
    "GAMES",
    "Game",
    "InputPlanes",
    "Outcome",
    "Position",
    "make_game",
    "outcome",
]
