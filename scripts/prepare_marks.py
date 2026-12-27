"""Split rated Lichess PGNs and select pre-move repetition examples for labeling."""

import argparse
import hashlib
import re
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from tiny_chess.games.chess import ChessPosition


def is_heldout(game_id: str) -> bool:
    digest = hashlib.sha256(f"heldout:{game_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % 100 < 2


def read_games(path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        while game := chess.pgn.read_game(stream):
            yield game


def eligible_id(game):
    headers = game.headers
    site = re.search(r"lichess\.org/(?:game/)?([A-Za-z0-9]{8})", headers.get("Site", ""))
    if not site or game.errors or "Rated" not in headers.get("Event", ""):
        return None
    if (
        "FEN" in headers
        or headers.get("Variant", "Standard") != "Standard"
        or headers.get("SetUp") == "1"
    ):
        return None
    try:
        base, _inc = headers.get("TimeControl", "").split("+")
        if int(base) < 180 or any(
            not 1400 <= int(headers[color + "Elo"]) <= 2200 for color in ("White", "Black")
        ):
            return None
    except (ValueError, KeyError):
        return None
    return site[1]


def history_keys(game_id, moves, excluded):
    if len(moves) < 8:
        return {}
    position = ChessPosition()
    history = hashlib.sha256()
    selected = {}
    for ply, move in enumerate(moves):
        if position.is_over():
            break
        if excluded and tuple(position.fen.split()[:4]) in excluded:
            return {}
        if position.repetition_marks().any():
            selected[ply] = history.digest()
        history.update(move.uci().encode() + b" ")
        position = position.play(move)
    if len(selected) > 12:
        seed = int.from_bytes(hashlib.blake2b(game_id.encode(), digest_size=8).digest(), "little")
        sample = np.random.default_rng(seed).choice(list(selected), 12, replace=False)
        return {int(p): selected[p] for p in sorted(sample)}
    return selected


def prepare(inputs: list[Path], out: Path, openings: Path | None):
    excluded = set()
    if openings:
        for opening in read_games(openings):
            if opening.errors:
                raise ValueError(f"invalid opening in {openings}")
            excluded.add(tuple(opening.end().board().fen().split()[:4]))
    out.mkdir(parents=True)
    seen = set()
    train_keys = set()
    held = []
    with (out / "train.pgn").open("w") as train:
        for path in inputs:
            for game in read_games(path):
                game_id = eligible_id(game)
                if not game_id or game_id in seen:
                    continue
                moves = list(game.mainline_moves())
                keys = history_keys(game_id, moves, excluded)
                if not keys:
                    continue
                seen.add(game_id)
                if is_heldout(game_id):
                    held.append((moves, keys))
                else:
                    train_keys.update(keys.values())
                    write_game(train, moves, keys)
    # A validation game may precede a training game sharing the same move sequence.
    with (out / "heldout.pgn").open("w") as stream:
        for moves, keys in held:
            plies = [p for p, digest in keys.items() if digest not in train_keys]
            if plies:
                write_game(stream, moves, plies)


def write_game(stream, moves, plies):
    game = chess.pgn.Game()
    game.headers["MarkPlies"] = " ".join(map(str, plies))
    game.add_line(moves)
    print(game, file=stream, end="\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-openings", type=Path, help="PGN of reserved opening lines")
    args = parser.parse_args()
    prepare(args.pgn, args.out, args.exclude_openings)
