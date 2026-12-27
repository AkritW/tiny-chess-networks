"""Puzzle evaluation against ChessBench's Lichess puzzle set."""

import argparse
import csv
import io
import json
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import torch
from torch.utils.tensorboard import SummaryWriter

from tiny_chess.games.chess import Chess, ChessEnding, ChessMarks, ChessPosition
from tiny_chess.network import raw_play_move
from tiny_chess.training.checkpoints import best_iteration, checkpoint_path, load_checkpoint

DEFAULT_PUZZLES = Path("data/chessbench/puzzles.csv")
# python-chess defaults to 10s; neural-network wrappers need longer to load weights.
UCI_START_SECONDS = 600
UCI_MOVE_SECONDS = 300

type Player = Callable[[ChessPosition], chess.Move]


@dataclass(frozen=True)
class Puzzle:
    id: str
    rating: int
    start: ChessPosition
    moves: tuple[chess.Move, ...]


def _start(pgn: str, fen: str) -> ChessPosition | None:
    """Build start position from PGN, or None if automatic repetition/50-move rules end it first."""
    if not pgn.strip():
        return ChessPosition.from_fen(fen)
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        raise ValueError(f"unreadable PGN {pgn!r}")
    position = ChessPosition()
    for move in game.mainline_moves():
        if position.is_over():
            return None
        position = position.play(move)
    if position.is_over():
        return None
    if position.fen.split()[:4] != fen.split()[:4]:
        raise ValueError(f"the PGN ends at {position.fen}, not the FEN {fen}")
    return position


def read_puzzles(path: Path, limit: int | None = None) -> list[Puzzle]:
    return read_puzzle_file(path, limit)[0]


def read_puzzle_file(path: Path, limit: int | None = None) -> tuple[list[Puzzle], list[str]]:
    """Read puzzles from CSV, returning (puzzles, skipped_ids)."""
    puzzles: list[Puzzle] = []
    left_out: list[str] = []
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if limit is not None and len(puzzles) >= limit:
                break
            start = _start(row["PGN"], row["FEN"])
            if start is None:
                left_out.append(row["PuzzleId"])
                continue
            puzzles.append(
                Puzzle(
                    id=row["PuzzleId"],
                    rating=int(row["Rating"]),
                    start=start,
                    moves=tuple(chess.Move.from_uci(m) for m in row["Moves"].split()),
                )
            )
    return puzzles, left_out


def solves(puzzle: Puzzle, player: Player) -> bool:
    """True if player finds every solver move (any checkmating move also counts)."""
    position = puzzle.start
    for number, move in enumerate(puzzle.moves):
        if number % 2 == 1:
            chosen = player(position)
            if chosen != move:
                return position.play(chosen).ending() is ChessEnding.CHECKMATE
        position = position.play(move)
    return True


def rating_band(rating: int, width: int) -> str:
    low = rating // width * width
    return f"{low}-{low + width - 1}"


def puzzles_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a run's network or UCI engine on ChessBench puzzles."
    )
    parser.add_argument(
        "run", type=Path, nargs="?", help="run folder, e.g. runs/chess-... (not with --uci)"
    )
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=DEFAULT_PUZZLES,
        help=f"ChessBench puzzles.csv (default: {DEFAULT_PUZZLES})",
    )
    parser.add_argument("--limit", type=int, help="only score the first n puzzles")
    parser.add_argument(
        "--band-width", type=int, default=400, help="rating points per band (default: 400)"
    )
    parser.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="score this checkpoint instead of the run's best network",
    )
    parser.add_argument(
        "--uci",
        help="evaluate a UCI engine command (`go nodes 1` per move; no TensorBoard output)",
    )
    parser.add_argument(
        "--subset",
        type=Path,
        help="with --uci: file listing puzzle IDs to score, one per line ('#' comments allowed)",
    )
    parser.add_argument(
        "--shard",
        help="with --uci: K/N scores every N-th puzzle starting at K (0-indexed)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="with --uci: JSONL file to append results to and resume from",
    )
    args = parser.parse_args(argv)
    if (args.run is None) == (args.uci is None):
        parser.error("give either a run folder or --uci, not both")
    if args.uci is None and (args.subset or args.shard or args.out):
        parser.error("--subset, --shard and --out go with --uci")

    if not args.puzzles.is_file():
        raise SystemExit(
            f"no puzzles at {args.puzzles}: download them with\n  curl -o {args.puzzles} "
            "--create-dirs https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
        )
    if args.uci is not None:
        uci_main(args)
        return
    if args.checkpoint is None:
        checkpoint = load_checkpoint(checkpoint_path(args.run, best_iteration(args.run)))
        scored = "best network"
    else:
        checkpoint = load_checkpoint(args.checkpoint)
        scored = "checkpoint"
    step = checkpoint.iteration
    if checkpoint.settings.game not in (Chess.name, ChessMarks.name):
        raise SystemExit(f"{args.run} plays {checkpoint.settings.game}, not chess or chess-marks")
    network = checkpoint.network.to(torch.device(args.device))
    puzzles, left_out = read_puzzle_file(args.puzzles, args.limit)

    with torch.no_grad():
        bands = score(puzzles, lambda position: raw_play_move(network, position), args.band_width)
    print(f"{scored}: iteration {step} of {args.run}")
    share, order = report(bands, len(puzzles), left_out)
    with SummaryWriter(log_dir=str(args.run / "puzzles")) as writer:
        writer.add_scalar("puzzles/solved", share, step)
        for band in order:
            solved, count = bands[band]
            writer.add_scalar(f"puzzles/solved/{band}", solved / count, step)
            writer.add_scalar(f"puzzles/count/{band}", count, step)


def score(puzzles: list[Puzzle], player: Player, band_width: int) -> dict[str, list[int]]:
    bands: dict[str, list[int]] = {}
    for puzzle in puzzles:
        tally = bands.setdefault(rating_band(puzzle.rating, band_width), [0, 0])
        tally[0] += solves(puzzle, player)
        tally[1] += 1
    return bands


def report(bands: dict[str, list[int]], total: int, left_out: list[str]) -> tuple[float, list[str]]:
    order = sorted(bands, key=lambda band: int(band.split("-")[0]))
    for band in order:
        solved, count = bands[band]
        print(f"  rating {band:>9}: {solved} of {count} ({solved / count:.1%})")
    total_solved = sum(solved for solved, _ in bands.values())
    share = total_solved / total if total else 0.0
    print(f"solved {total_solved} of {total} puzzles ({share:.1%}, display only)")
    if left_out:
        plural = "" if len(left_out) == 1 else "s"
        print(f"left out {len(left_out)} puzzle{plural} whose game our rules already ended")
    return share, order


def read_subset(path: Path) -> list[str]:
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def uci_main(args: argparse.Namespace) -> None:
    puzzles, left_out = read_puzzle_file(args.puzzles, args.limit)
    if args.subset is not None:
        ids = read_subset(args.subset)
        have = {p.id for p in puzzles}
        if unknown := [i for i in ids if i not in have]:
            raise SystemExit(f"{args.subset}: {len(unknown)} ids not among the puzzles scored")
        wanted = set(ids)
        puzzles, left_out = [p for p in puzzles if p.id in wanted], []
    shard = ""
    if args.shard is not None:
        k, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {args.shard}: K must be 0 to N-1")
        puzzles, shard = puzzles[k::n], args.shard
    done: dict[str, bool] = {}
    if args.out is not None and args.out.is_file():
        for line in args.out.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = bool(record["solved"])
    todo = [p for p in puzzles if p.id not in done]
    if todo:
        engine = chess.engine.SimpleEngine.popen_uci(
            shlex.split(args.uci), timeout=UCI_START_SECONDS, stderr=subprocess.DEVNULL
        )
        engine.timeout = UCI_MOVE_SECONDS
        out = args.out.open("a") if args.out is not None else None
        try:
            for puzzle in todo:
                done[puzzle.id] = solves(
                    puzzle,
                    lambda position: engine.play(position.board, chess.engine.Limit(nodes=1)).move,
                )
                if out is not None:
                    record = {"id": puzzle.id, "rating": puzzle.rating, "solved": done[puzzle.id]}
                    out.write(json.dumps(record) + "\n")
                    out.flush()
        finally:
            engine.quit()
            if out is not None:
                out.close()
    bands: dict[str, list[int]] = {}
    for puzzle in puzzles:
        tally = bands.setdefault(rating_band(puzzle.rating, args.band_width), [0, 0])
        tally[0] += done[puzzle.id]
        tally[1] += 1
    print(f"uci engine: {args.uci}")
    if args.subset is not None:
        print(f"subset: {args.subset} ({len(ids)} puzzles)")
    if shard:
        print(f"shard: {shard}")
    report(bands, len(puzzles), left_out)
