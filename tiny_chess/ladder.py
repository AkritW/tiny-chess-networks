"""Elo ladder: play a network or UCI engine against fixed-rating opponents."""

import argparse
import faulthandler
import multiprocessing
import queue
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from tiny_chess.games.chess import Chess, ChessMarks, ChessPosition
from tiny_chess.gpu_eval import BatchedInferenceServer, BatchedNetworkMover
from tiny_chess.network import Network, raw_play_move
from tiny_chess.training.checkpoints import best_iteration, checkpoint_path, load_checkpoint
from tiny_chess.training.match import random_start
from tiny_chess.training.settings import EvaluationSettings, given_or_setting

DEFAULT_ELOS = [1320, 1600, 2000]  # 1320 is Stockfish's minimum UCI_Elo
DEFAULT_MOVE_TIME = 0.1

PROTOCOLS = ("uci", "xboard")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Opponent:
    name: str
    elo: float
    command: str
    protocol: str = "uci"
    options: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def __str__(self) -> str:
        return self.label or self.name


def stockfish_level(command: str, elo: int) -> Opponent:
    return Opponent(
        name=str(elo),
        elo=elo,
        command=command,
        options={"UCI_LimitStrength": True, "UCI_Elo": elo},
        label=f"Stockfish {elo}",
    )


def load_opponents(path: Path) -> list[Opponent]:
    """Load `[[opponents]]` tables from a TOML file."""
    with path.open("rb") as file:
        tables = tomllib.load(file).get("opponents", [])
    allowed = {"name", "elo", "command", "protocol", "options"}
    opponents = []
    for number, table in enumerate(tables, start=1):
        where = f"{path}, opponent {number}"
        if unknown := set(table) - allowed:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        for key in ("name", "elo", "command"):
            if key not in table:
                raise ValueError(f"{where}: missing {key!r}")
        name, elo, protocol = table["name"], table["elo"], table.get("protocol", "uci")
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError(f"{where}: name {name!r} must be letters, digits, '.', '_', '-'")
        if isinstance(elo, bool) or not isinstance(elo, int | float):
            raise ValueError(f"{where}: elo must be a number, not {elo!r}")
        if protocol not in PROTOCOLS:
            raise ValueError(f"{where}: protocol must be one of {PROTOCOLS}, not {protocol!r}")
        options = table.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{where}: options must be a table")
        command = str(Path(table["command"]).expanduser())
        opponents.append(Opponent(name, float(elo), command, protocol, dict(options)))
    if not opponents:
        raise ValueError(f"{path}: no [[opponents]]")
    return opponents


def plan_games(
    opponents: list[Opponent], total: int, centre: float | None, near: int = 3, few: int = 6
) -> list[int]:
    """Allocate even game counts per opponent, focusing on the `near` closest to `centre`."""
    count = len(opponents)
    if centre is None or count <= near:
        return [max(2, total // count // 2 * 2)] * count
    nearest = sorted(range(count), key=lambda i: (abs(opponents[i].elo - centre), i))[:near]
    each = max(few, (total - few * (count - near)) // near // 2 * 2)
    return [each if i in nearest else few for i in range(count)]


def last_estimate(run: Path) -> float | None:
    folder = run / "ladder"
    if not folder.is_dir():
        return None
    logs = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    logs.Reload()
    if "ladder/elo" not in logs.Tags()["scalars"]:
        return None
    return max(logs.Scalars("ladder/elo"), key=lambda event: event.wall_time).value


@dataclass(frozen=True)
class OpponentResult:
    name: str
    elo: float
    games: int
    score: float


def expected_score(rating: float, opponent: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))


def estimate_elo(results: list[OpponentResult]) -> float | None:
    """MLE Elo rating against fixed-rating opponents; None on 0% or 100% score."""
    played = [r for r in results if r.games > 0]
    total_games = sum(r.games for r in played)
    total_score = sum(r.score for r in played)
    if not 0.0 < total_score < total_games:
        return None
    low = min(r.elo for r in played) - 4000.0
    high = max(r.elo for r in played) + 4000.0
    for _ in range(100):
        middle = (low + high) / 2.0
        expected = sum(r.games * expected_score(middle, r.elo) for r in played)
        low, high = (middle, high) if expected < total_score else (low, middle)
    return (low + high) / 2.0


CUT_OFF, FAILED = "cut off", "failed"
ILLEGAL = "illegal move"
TIME_LOSS, TIME_DRAW = "engine lost on time", "engine flagged, draw"
SUBJECT_TIME_LOSS, SUBJECT_TIME_DRAW = "rated engine lost on time", "rated engine flagged, draw"
SUBJECT_FAILED = "rated engine failed"
TIME_SCORE = {TIME_LOSS: 1.0, TIME_DRAW: 0.0, SUBJECT_TIME_LOSS: -1.0, SUBJECT_TIME_DRAW: 0.0}


@dataclass(frozen=True)
class UciSubject:
    command: tuple[str, ...]
    timed: bool = True
    whole_game: bool = False


type Subject = Path | UciSubject


class SubjectError(RuntimeError):
    pass


class Mover(ABC):
    timed = False

    @abstractmethod
    def move(
        self,
        position: ChessPosition,
        limit: chess.engine.Limit,
        game: object = None,
        played: list[chess.Move] = (),
    ) -> chess.Move: ...

    @abstractmethod
    def close(self) -> None: ...


class NetworkMover(Mover):
    def __init__(self, network: Network) -> None:
        self.network = network

    def move(
        self,
        position: ChessPosition,
        limit: chess.engine.Limit,
        game: object = None,
        played: list[chess.Move] = (),
    ) -> chess.Move:
        return raw_play_move(self.network, position)

    def close(self) -> None:
        pass


# python-chess defaults to 10s; heavy neural-network wrappers need more under concurrent startup.
UCI_START_SECONDS = 600


class UciMover(Mover):
    timed = True

    def __init__(
        self, command: tuple[str, ...], timed: bool = True, whole_game: bool = False
    ) -> None:
        self.command, self.timed, self.whole_game = command, timed, whole_game
        self.engine = chess.engine.SimpleEngine.popen_uci(list(command), timeout=UCI_START_SECONDS,
                                                          stderr=subprocess.DEVNULL)  # fmt: skip

    def move(
        self,
        position: ChessPosition,
        limit: chess.engine.Limit,
        game: object = None,
        played: list[chess.Move] = (),
    ) -> chess.Move:
        board = position.board
        if self.whole_game:
            board = chess.Board()
            for earlier in played:
                board.push(earlier)
        try:
            move = self.engine.play(board, limit, game=game).move
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as error:
            raise SubjectError(f"{shlex.join(self.command)} failed: {error!r}") from None
        if move is None or not board.is_legal(move):
            raise SubjectError(f"{shlex.join(self.command)}: bad move {move} in {board.fen()}")
        return move

    def close(self) -> None:
        try:
            self.engine.quit()
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError):
            self.engine.close()


def open_subject(subject: Subject | BatchedNetworkMover) -> Mover:
    if isinstance(subject, BatchedNetworkMover):
        return subject  # type: ignore[return-value]
    if isinstance(subject, UciSubject):
        return UciMover(subject.command, subject.timed, subject.whole_game)
    return NetworkMover(load_checkpoint(subject).network)


@dataclass(frozen=True)
class LadderGame:
    opponent: int
    opening: int
    subject_is_white: bool


@dataclass(frozen=True)
class Clock:
    base: float
    increment: float


def clock_limit(engine_left: float, network_left: float, engine_is_white: bool,
                clock: Clock) -> chess.engine.Limit:  # fmt: skip
    white, black = (engine_left, network_left) if engine_is_white else (network_left, engine_left)
    return chess.engine.Limit(white_clock=white, black_clock=black,
                              white_inc=clock.increment, black_inc=clock.increment)  # fmt: skip


def engine_limit(move_time: float, move_nodes: int | None) -> chess.engine.Limit:
    if move_nodes is not None:
        return chess.engine.Limit(nodes=move_nodes)
    return chess.engine.Limit(time=move_time)


class Player:
    def __init__(
        self,
        subject: Mover,
        opponents: list[Opponent],
        openings: list[tuple[chess.Move, ...]],
        move_time: float,
        compute_cap: int,
        move_nodes: int | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.subject, self.opponents, self.openings = subject, opponents, openings
        self.move_time, self.compute_cap, self.clock = move_time, compute_cap, clock
        self.limit = engine_limit(move_time, move_nodes)
        self._open: tuple[int, chess.engine.SimpleEngine] | None = None
        self.last_moves: list[chess.Move] = []

    def play(self, game: LadderGame) -> float | str:
        self.last_moves = []
        try:
            engine = self._engine(game.opponent)
            return _play_game(
                self.subject,
                engine,
                self.openings[game.opening],
                game.subject_is_white,
                self.limit,
                self.compute_cap,
                self.clock,
                self.last_moves,
            )
        except SubjectError as error:
            if self.clock is None:
                raise
            print(f"rated engine against {self.opponents[game.opponent]}: {error}", flush=True)
            self.close()
            return SUBJECT_FAILED
        except EngineMoveError as error:
            print(f"{self.opponents[game.opponent]}: {error}", flush=True)
            self.close()
            return ILLEGAL
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError) as error:
            print(f"{self.opponents[game.opponent]}: game failed ({error!r})", flush=True)
            self.close()
            return FAILED

    def _engine(self, index: int) -> chess.engine.SimpleEngine:
        if self._open is not None and self._open[0] == index:
            return self._open[1]
        self.close()
        opponent = self.opponents[index]
        popen = (
            chess.engine.SimpleEngine.popen_uci
            if opponent.protocol == "uci"
            else chess.engine.SimpleEngine.popen_xboard
        )
        engine = popen(
            opponent.command, cwd=Path(opponent.command).parent, stderr=subprocess.DEVNULL
        )
        if opponent.options:
            engine.configure(opponent.options)
        self._open = (index, engine)
        return engine

    def close(self) -> None:
        if self._open is not None:
            engine, self._open = self._open[1], None
            try:
                engine.quit()
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError):
                engine.close()


class EngineMoveError(chess.engine.EngineError):
    pass


def _play_game(
    subject: Mover,
    engine: chess.engine.SimpleEngine,
    opening: tuple[chess.Move, ...],
    subject_is_white: bool,
    limit: chess.engine.Limit,
    compute_cap: int,
    clock: Clock | None = None,
    played: list[chess.Move] | None = None,
) -> float | str:
    played = [] if played is None else played
    # Fresh game object triggers ucinewgame in python-chess so Stockfish clears its hash.
    game = object()
    position = ChessPosition()
    for move in opening:
        position = position.play(move)
        played.append(move)
    moves = len(opening)
    subject_to_move = subject_is_white
    engine_left = network_left = clock.base if clock is not None else 0.0
    while not position.is_over():
        if compute_cap and moves >= compute_cap:
            return CUT_OFF
        if clock is not None:
            limit = clock_limit(engine_left, network_left, not subject_is_white, clock)
        started = time.monotonic()
        if subject_to_move:
            move = subject.move(position, limit, game, played)
            if clock is not None and subject.timed:
                network_left -= time.monotonic() - started
                if network_left < 0.0:
                    engine_side = chess.BLACK if subject_is_white else chess.WHITE
                    if position.board.has_insufficient_material(engine_side):
                        return SUBJECT_TIME_DRAW
                    return SUBJECT_TIME_LOSS
            else:
                # A network's clock is shown to the engine; it never runs out.
                network_left = max(0.0, network_left - (time.monotonic() - started))
            if clock is not None:
                network_left += clock.increment
        else:
            board = position.board
            try:
                move = engine.play(board, limit, game=game).move
            except chess.engine.EngineTerminatedError:
                raise
            except chess.engine.EngineError as error:
                # python-chess wraps illegal bestmove ValueError in EngineError.
                if isinstance(error.__context__, ValueError):
                    raise EngineMoveError(f"illegal move ({error}) in {board.fen()}") from error
                raise
            if clock is not None:
                engine_left -= time.monotonic() - started
                if engine_left < 0.0:
                    network = chess.WHITE if subject_is_white else chess.BLACK
                    if board.has_insufficient_material(network):
                        return TIME_DRAW
                    return TIME_LOSS
                engine_left += clock.increment
            if move is None or not board.is_legal(move):
                raise EngineMoveError(f"bad move {move} in {board.fen()}")
        position = position.play(move)
        played.append(move)
        moves += 1
        subject_to_move = not subject_to_move
    result = position.result()
    assert result is not None
    # The result is from the side to move's point of view.
    return result if subject_to_move else -result


def write_pgn_game(file: Any, subject: str, opponent: str, game: LadderGame,
                   outcome: float | str, moves: list[str]) -> None:  # fmt: skip
    flagged = isinstance(outcome, str)
    score = TIME_SCORE[outcome] if flagged else float(outcome)  # type: ignore[index]
    white_score = score if game.subject_is_white else -score
    result = {1.0: "1-0", 0.0: "1/2-1/2", -1.0: "0-1"}[white_score]
    pgn_game = chess.pgn.Game()
    white, black = (subject, opponent) if game.subject_is_white else (opponent, subject)
    pgn_game.headers.update({"Event": "ladder", "Site": "?", "Date": "????.??.??",
                             "Round": str(game.opening), "White": white, "Black": black,
                             "Result": result,
                             "Termination": "time forfeit" if flagged else "normal"})  # fmt: skip
    node: chess.pgn.GameNode = pgn_game
    for move in moves:
        node = node.add_variation(chess.Move.from_uci(move))
    print(pgn_game, file=file, end="\n\n", flush=True)


def install_stack_dump() -> None:
    """Dump all thread stacks to stderr on SIGUSR1 (uses __stderr__ for a real fd)."""
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__ or sys.stderr, all_threads=True)


def _worker(
    subject: Subject | BatchedNetworkMover,
    opponents: list[Opponent],
    openings: list[tuple[chess.Move, ...]],
    move_time: float,
    compute_cap: int,
    move_nodes: int | None,
    clock: Clock | None,
    tasks: multiprocessing.Queue,
    outcomes: multiprocessing.Queue,
) -> None:
    install_stack_dump()
    try:
        torch.set_num_threads(1)
        mover = open_subject(subject)
        player = Player(mover, opponents, openings, move_time, compute_cap, move_nodes, clock)
        try:
            with torch.no_grad():
                while (task := tasks.get()) is not None:
                    number, game = task
                    outcome = player.play(game)
                    outcomes.put((number, outcome, [move.uci() for move in player.last_moves]))
        finally:
            player.close()
            mover.close()
    except BaseException:
        outcomes.put((None, traceback.format_exc(), []))


def play_games(
    subject: Subject,
    opponents: list[Opponent],
    openings: list[tuple[chess.Move, ...]],
    games: list[LadderGame],
    move_time: float,
    compute_cap: int,
    jobs: int,
    move_nodes: int | None = None,
    clock: Clock | None = None,
    device: str = "cpu",
    gpu_batch_size: int = 32,
    gpu_coalesce_ms: float = 3.0,
    batched: bool = False,
) -> Iterator[tuple[int, float | str, list[str]]]:
    use_batched = device != "cpu" or batched
    if use_batched and isinstance(subject, UciSubject):
        raise ValueError(
            "batched inference (--device) only applies to network checkpoints, not --uci"
        )
    server = (
        BatchedInferenceServer(
            {"subject": subject},
            device=device,
            max_batch=gpu_batch_size,
            coalesce_ms=gpu_coalesce_ms,
        ).start()
        if use_batched
        else None
    )
    try:
        if jobs <= 1:
            mover = (
                BatchedNetworkMover(server.make_client(), "subject")
                if server is not None
                else open_subject(subject)
            )
            player = Player(mover, opponents, openings, move_time, compute_cap, move_nodes, clock)  # type: ignore[arg-type]
            try:
                with torch.no_grad():
                    for number, game in enumerate(games):
                        outcome = player.play(game)
                        yield number, outcome, [move.uci() for move in player.last_moves]
            finally:
                player.close()
                mover.close()
            return
        context = multiprocessing.get_context("spawn")
        tasks, outcomes = context.Queue(), context.Queue()
        for task in enumerate(games):
            tasks.put(task)
        for _ in range(jobs):
            tasks.put(None)
        workers = []
        for _ in range(jobs):
            worker_subject: Subject | BatchedNetworkMover = (
                BatchedNetworkMover(server.make_client(), "subject")
                if server is not None
                else subject
            )
            args = (worker_subject, opponents, openings, move_time, compute_cap, move_nodes, clock,
                    tasks, outcomes)  # fmt: skip
            workers.append(context.Process(target=_worker, args=args, daemon=True))
        for worker in workers:
            worker.start()
        completed = False
        try:
            for _ in games:
                while True:
                    try:
                        number, outcome, moves = outcomes.get(timeout=10.0)
                        break
                    except queue.Empty:
                        if not any(worker.is_alive() for worker in workers):
                            raise RuntimeError("every ladder worker stopped") from None
                if number is None:
                    raise RuntimeError(f"a ladder worker failed:\n{outcome}")
                yield number, outcome, moves
            completed = True
        finally:
            if not completed:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                deadline = time.monotonic() + 5.0
                for worker in workers:
                    worker.join(timeout=max(0.0, deadline - time.monotonic()))
            else:
                deadline = time.monotonic() + 30.0
                for worker in workers:
                    worker.join(timeout=max(0.0, deadline - time.monotonic()))
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=5.0)
            for q in (tasks, outcomes):
                q.close()
                q.cancel_join_thread()
    finally:
        if server is not None:
            server.close()


def ladder_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Rate a run's network or UCI engine against fixed-rating opponents."
    )
    parser.add_argument(
        "run",
        type=Path,
        help="run folder (with --uci, where results are written)",
    )
    parser.add_argument(
        "--uci",
        metavar="COMMAND",
        help='rate an outside UCI engine instead of a checkpoint, e.g. "python engine.py"',
    )
    parser.add_argument(
        "--stockfish", default="stockfish", help="Stockfish executable (default: on PATH)"
    )
    parser.add_argument(
        "--elos",
        type=int,
        nargs="*",
        default=DEFAULT_ELOS,
        help="Stockfish UCI_Elo levels; omit values for none "
        f"(default: {' '.join(map(str, DEFAULT_ELOS))})",
    )
    parser.add_argument("--opponents", type=Path, help="TOML file of additional opponents")
    parser.add_argument(
        "--games", type=int, help="even number of games per opponent (default: --total-games)"
    )
    parser.add_argument(
        "--total-games",
        type=int,
        default=200,
        help="total games, focused near --centre (default: 200)",
    )
    parser.add_argument(
        "--centre",
        type=float,
        help="Elo to focus games around (default: last ladder estimate)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="worker processes (default: 1)")
    parser.add_argument(
        "--move-time",
        type=float,
        help=f"engine seconds per move (default: {DEFAULT_MOVE_TIME:g})",
    )
    parser.add_argument(
        "--move-nodes",
        type=int,
        help="engine nodes per move instead of --move-time",
    )
    parser.add_argument(
        "--clock",
        type=float,
        nargs=2,
        metavar=("BASE", "INCREMENT"),
        help="game clock in seconds (BASE INCREMENT, e.g. 120 1 for CCRL Blitz)",
    )
    parser.add_argument(
        "--untimed-uci",
        action="store_true",
        help="with --clock, do not flag the --uci engine on time",
    )
    parser.add_argument(
        "--uci-whole-game",
        action="store_true",
        help="send --uci every move from startpos instead of a FEN root",
    )
    parser.add_argument(
        "--pgn",
        type=Path,
        help="append finished games to this PGN file",
    )
    parser.add_argument(
        "--name",
        help="rated side's name in --pgn (default: run folder name)",
    )
    parser.add_argument(
        "--opening-moves", type=int, help="random moves per start (default: run's setting)"
    )
    parser.add_argument(
        "--compute-cap",
        type=int,
        help="cut off games after this many moves; 0 for none (default: run's setting)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for random openings")
    parser.add_argument(
        "--progress",
        type=Path,
        default=None,
        help="append a line to this file as each game finishes",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="rate this checkpoint instead of the run's best network",
    )
    parser.add_argument(
        "--tensorboard",
        default="ladder",
        metavar="NAME",
        help="TensorBoard subfolder under run (default: ladder)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="device for network inference (default: cpu; e.g. cuda for fp32 GPU-batched eval)",
    )
    parser.add_argument(
        "--gpu-batch-size",
        type=int,
        default=32,
        help="max batch size for batched inference when --device != cpu (default: 32)",
    )
    parser.add_argument(
        "--gpu-coalesce-ms",
        type=float,
        default=3.0,
        help="coalescing window in milliseconds for batched inference (default: 3.0)",
    )
    args = parser.parse_args(argv)
    install_stack_dump()
    if not NAME.fullmatch(args.tensorboard):
        raise SystemExit(f"--tensorboard must be a plain folder name, not {args.tensorboard}")
    if args.gpu_batch_size < 1:
        raise SystemExit(f"--gpu-batch-size must be at least 1, not {args.gpu_batch_size}")
    if args.gpu_coalesce_ms < 0.0:
        raise SystemExit(f"--gpu-coalesce-ms must be at least 0, not {args.gpu_coalesce_ms}")
    if args.device != "cpu" and args.uci is not None:
        raise SystemExit("--device other than cpu cannot be used with --uci")
    if args.checkpoint is not None and args.uci is not None:
        raise SystemExit("give --checkpoint or --uci, not both")
    if args.move_time is not None and args.move_nodes is not None:
        raise SystemExit("give --move-time or --move-nodes, not both")
    if args.uci_whole_game and args.uci is None:
        raise SystemExit("--uci-whole-game needs --uci")
    if args.untimed_uci and (args.uci is None or args.clock is None):
        raise SystemExit("--untimed-uci needs --uci and --clock")
    if args.clock is not None and (args.move_time is not None or args.move_nodes is not None):
        raise SystemExit("give --clock or a per-move limit (--move-time, --move-nodes), not both")
    clock = None
    if args.clock is not None:
        base, increment = args.clock
        if base <= 0 or increment < 0:
            raise SystemExit(f"--clock needs BASE > 0 and INCREMENT >= 0, not {args.clock}")
        clock = Clock(base, increment)
    if args.move_nodes is not None and args.move_nodes < 1:
        raise SystemExit(f"--move-nodes must be at least 1, not {args.move_nodes}")
    move_time = DEFAULT_MOVE_TIME if args.move_time is None else args.move_time

    if args.uci is not None:
        command = tuple(shlex.split(args.uci))
        if not command or shutil.which(command[0]) is None:
            raise SystemExit(f"no engine at {command[0] if command else args.uci} for --uci")
    opponents = []
    if args.elos:
        stockfish = shutil.which(args.stockfish)
        if stockfish is None:
            raise SystemExit(
                f"no Stockfish at {args.stockfish}: install it (brew install stockfish) "
                "or pass --stockfish <path>"
            )
        opponents += [stockfish_level(stockfish, elo) for elo in args.elos]
    if args.opponents is not None:
        try:
            opponents += load_opponents(args.opponents)
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from None
    if not opponents:
        raise SystemExit("no opponents: give --elos levels or --opponents <file>")
    names = [opponent.name for opponent in opponents]
    if duplicated := sorted({name for name in names if names.count(name) > 1}):
        raise SystemExit(f"opponent names must differ: {', '.join(duplicated)}")
    for opponent in opponents:
        if shutil.which(opponent.command) is None:
            raise SystemExit(f"no engine at {opponent.command} for {opponent}")
    if args.games is not None and (args.games < 2 or args.games % 2):
        raise SystemExit(f"--games must be a positive even number, not {args.games}")
    if args.total_games < 2:
        raise SystemExit(f"--total-games must be at least 2, not {args.total_games}")

    subject: Subject
    if args.uci is not None:
        subject = UciSubject(command, timed=not args.untimed_uci, whole_game=args.uci_whole_game)
        step, evaluation = 0, EvaluationSettings()
        rated = f"{args.uci} (results in {args.run})"
    else:
        if args.checkpoint is None:
            subject = checkpoint_path(args.run, best_iteration(args.run))
            scored = "best network"
        else:
            subject = args.checkpoint
            scored = "checkpoint"
        checkpoint = load_checkpoint(subject)
        settings, step = checkpoint.settings, checkpoint.iteration
        if settings.game not in (Chess.name, ChessMarks.name):
            raise SystemExit(f"{args.run} plays {settings.game}, not chess")
        evaluation = settings.evaluation
        rated = f"{scored}: iteration {step} of {args.run}"
    opening_moves = given_or_setting(args.opening_moves, evaluation.opening_moves)
    compute_cap = given_or_setting(args.compute_cap, evaluation.compute_cap)
    if args.games is not None:
        counts = [args.games] * len(opponents)
        centre = None
    else:
        centre = args.centre if args.centre is not None else last_estimate(args.run)
        counts = plan_games(opponents, args.total_games, centre)
    rng = random.Random(args.seed)
    openings = [random_start(Chess(), opening_moves, rng) for _ in range(max(counts) // 2)]
    games = [
        LadderGame(index, opening, subject_is_white)
        for index, count in enumerate(counts)
        for opening in range(count // 2)
        for subject_is_white in (True, False)
    ]

    print(rated)
    if centre is not None:
        print(f"games focused around Elo {centre:.0f}")
    tallies = [{"games": 0, "score": 0.0, CUT_OFF: 0, FAILED: 0, ILLEGAL: 0, TIME_LOSS: 0,
                TIME_DRAW: 0, SUBJECT_TIME_LOSS: 0, SUBJECT_TIME_DRAW: 0, SUBJECT_FAILED: 0}
               for _ in opponents]  # fmt: skip
    subject_name = args.name or args.run.name
    pgn = None if args.pgn is None else open(args.pgn, "a")  # noqa: SIM115
    left = list(counts)
    outcomes = play_games(subject, opponents, openings, games, move_time, compute_cap,
                          args.jobs, args.move_nodes, clock, device=args.device,
                          gpu_batch_size=args.gpu_batch_size,
                          gpu_coalesce_ms=args.gpu_coalesce_ms)  # fmt: skip
    progress = None if args.progress is None else open(args.progress, "a")  # noqa: SIM115
    for number, outcome, moves in outcomes:
        if progress is not None:
            progress.write(f"{number}\n")
            progress.flush()
        game = games[number]
        tally = tallies[game.opponent]
        if pgn is not None and (outcome in TIME_SCORE or not isinstance(outcome, str)):
            write_pgn_game(pgn, subject_name, opponents[game.opponent].name, game, outcome, moves)
        if outcome in TIME_SCORE:
            tally[outcome] += 1
            tally["games"] += 1
            tally["score"] += (TIME_SCORE[outcome] + 1.0) / 2.0
        elif isinstance(outcome, str):
            tally[outcome] += 1
        else:
            tally["games"] += 1
            tally["score"] += (outcome + 1.0) / 2.0
        left[game.opponent] -= 1
        if left[game.opponent] == 0:
            opponent = opponents[game.opponent]
            if clock is None:  # kept stable for downstream log parsers
                failed = f"{tally[FAILED] + tally[ILLEGAL]} failed"
            else:
                flagged = tally[TIME_LOSS] + tally[TIME_DRAW]
                failed = (f"{tally[FAILED]} failed, {flagged} engine time losses, "
                          f"{tally[ILLEGAL]} illegal engine moves")  # fmt: skip
                if args.uci is not None and not args.untimed_uci:
                    own = tally[SUBJECT_TIME_LOSS] + tally[SUBJECT_TIME_DRAW]
                    failed += (f", {own} rated engine time losses, "
                               f"{tally[SUBJECT_FAILED]} rated engine failures")  # fmt: skip
            print(
                f"{opponent} (Elo {opponent.elo:g}): {tally['score']:g} of {tally['games']} "
                f"finished games ({tally[CUT_OFF]} cut off, {failed})",
                flush=True,
            )
    if progress is not None:
        progress.close()
    if pgn is not None:
        pgn.close()
    results = [
        OpponentResult(opponent.name, opponent.elo, int(tally["games"]), tally["score"])
        for opponent, tally in zip(opponents, tallies, strict=True)
    ]
    estimate = estimate_elo(results)
    with SummaryWriter(log_dir=str(args.run / args.tensorboard)) as writer:
        for result in results:
            writer.add_scalar(f"ladder/games/{result.name}", result.games, step)
            if result.games:
                writer.add_scalar(f"ladder/score/{result.name}", result.score / result.games, step)
        if estimate is not None:
            writer.add_scalar("ladder/elo", estimate, step)
            # Mirror under elo/ alongside elo-curve's relative curves.
            writer.add_scalar("elo/ladder", estimate, step)
    if estimate is not None:
        print(f"Elo estimate: {estimate:.0f} (display only)")
    elif not any(result.games for result in results):
        print("Elo estimate: none (no game finished)")
    elif any(result.score for result in results):
        top = max(opponents, key=lambda o: o.elo)
        print(f"Elo estimate: none (won every game; the strongest opponent was {top})")
    else:
        bottom = min(opponents, key=lambda o: o.elo)
        print(f"Elo estimate: none (lost every game; the weakest opponent was {bottom})")
