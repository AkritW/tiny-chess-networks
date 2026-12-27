"""Round-robin tournament among networks without explicit search (rated by BayesElo)."""

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import queue
import shlex
import subprocess
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

UCI_START_SECONDS = 600
MOVE_SECONDS = 300
UCI_NODES = 1
ATTEMPTS = 3
OPEN_ENGINES = 4
IDENTITY_VERSION = 1


@dataclass(frozen=True)
class GameSpec:
    white: str
    black: str
    opening: int
    half: int

    @property
    def key(self) -> str:
        return f"{self.white}|{self.black}|{self.opening}"


def read_openings(path: Path) -> list[list[chess.Move]]:
    out = []
    with open(path) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            out.append(list(game.mainline_moves()))
    return out


def choose_openings(count: int, used: int) -> list[int]:
    rng = np.random.default_rng(seed=1)
    return [int(i) for i in rng.choice(np.arange(count), size=used, replace=False)]


def schedule(
    players: list[str],
    openings: int,
    halves: int,
    opponents: dict[str, set[str]] | None = None,
    limited_openings: int | None = None,
) -> list[GameSpec]:
    """Order games half by half, pair by pair, both colours per opening."""
    opponents = opponents or {}

    def meets(a: str, b: str) -> bool:
        return all(x not in opponents or y in opponents[x] for x, y in ((a, b), (b, a)))

    bounds = [round(h * openings / halves) for h in range(halves + 1)]
    games = []
    for h in range(halves):
        for a, b in filter(lambda pair: meets(*pair), itertools.combinations(players, 2)):
            limited = limited_openings is not None and (a in opponents or b in opponents)
            for k in range(bounds[h], bounds[h + 1]):
                if limited and k >= limited_openings:
                    continue
                for white, black in ((a, b), (b, a)):
                    games.append(GameSpec(white, black, k, h))
    return games


class UciPlayer:
    def __init__(self, command: str) -> None:
        self.command = command
        self.engine = chess.engine.SimpleEngine.popen_uci(
            shlex.split(command), timeout=UCI_START_SECONDS, stderr=subprocess.DEVNULL
        )
        self.engine.timeout = MOVE_SECONDS

    def move(self, board: chess.Board, position, game: object) -> chess.Move:
        return self.engine.play(board, chess.engine.Limit(nodes=UCI_NODES), game=game).move

    def close(self) -> None:
        try:
            self.engine.quit()
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError):
            self.engine.close()


class NetworkPlayer:
    def __init__(self, checkpoint: str) -> None:
        from tiny_chess.training.checkpoints import load_checkpoint

        self.network = load_checkpoint(Path(checkpoint)).network.eval()

    def move(self, board: chess.Board, position, game: object) -> chess.Move:
        from tiny_chess.network import raw_play_move

        return raw_play_move(self.network, position)

    def close(self) -> None:
        pass


class BatchedPlayer:
    def __init__(self, client, model_key: str) -> None:
        self.client = client
        self.model_key = model_key

    def move(self, board: chess.Board, position, game: object) -> chess.Move:
        return self.client.choose_move(self.model_key, position)

    def close(self) -> None:
        pass


def open_player(spec: dict):
    if set(spec) == {"uci"}:
        return UciPlayer(spec["uci"])
    if set(spec) == {"checkpoint"}:
        return NetworkPlayer(spec["checkpoint"])
    raise ValueError(f"a player is {{'uci': ...}} or {{'checkpoint': ...}}, not {spec}")


class GameError(RuntimeError):
    pass


class ResumeError(ValueError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def player_identity(spec: dict) -> dict:
    if set(spec) == {"uci"}:
        return {"kind": "uci", "argv": shlex.split(spec["uci"]), "nodes": UCI_NODES}
    if set(spec) == {"checkpoint"}:
        path = Path(spec["checkpoint"])
        if not path.is_file():
            raise ResumeError(f"checkpoint file not found: {path}")
        return {"kind": "checkpoint", "sha256": _sha256_file(path)}
    raise ValueError(f"a player is {{'uci': ...}} or {{'checkpoint': ...}}, not {spec}")


def opening_sequences(openings: list[list[chess.Move]], chosen: list[int]) -> list[list[str]]:
    return [[m.uci() for m in openings[index]] for index in chosen]


def game_settings(halves: int) -> dict:
    return {"halves": halves, "uci_nodes": UCI_NODES}


def _describe_player_mismatch(name: str, prev_id: dict, curr_id: dict) -> str:
    if prev_id.get("kind") != curr_id.get("kind"):
        return f"player {name!r} type changed ({prev_id.get('kind')} -> {curr_id.get('kind')})"
    if curr_id.get("kind") == "checkpoint":
        return (
            f"player {name!r} checkpoint content changed "
            f"({str(prev_id.get('sha256', ''))[:12]} -> {str(curr_id.get('sha256', ''))[:12]})"
        )
    if curr_id.get("kind") == "uci":
        return f"player {name!r} UCI command/settings changed ({prev_id} -> {curr_id})"
    return f"player {name!r} identity changed ({prev_id} -> {curr_id})"


def validate_and_load_resume(
    out: Path,
    current_identities: dict[str, dict],
    current_openings: list[list[str]],
    current_settings: dict,
) -> tuple[set[str], dict[str, dict]]:
    run_path = out / "run.json"
    done_path = out / "done.jsonl"
    pgn_path = out / "games.pgn"
    has_run = run_path.exists()
    has_done = done_path.exists()
    has_pgn = pgn_path.exists() and pgn_path.stat().st_size > 0
    if not (has_run or has_done or has_pgn):
        return set(), dict(current_identities)
    if not has_run:
        raise ResumeError(
            f"cannot resume legacy or incomplete run in {out}: missing run.json identity "
            "metadata; use a fresh --out directory to avoid mixing stale PGNs"
        )
    try:
        prev_run = json.loads(run_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ResumeError(f"cannot read existing {run_path}: {e}") from None
    if not isinstance(prev_run, dict):
        raise ResumeError(f"cannot resume {out}: {run_path} is not a JSON object")
    required = ("identity_version", "player_identities", "opening_sequences", "game_settings")
    missing = [k for k in required if k not in prev_run]
    if missing:
        raise ResumeError(
            f"cannot resume legacy run in {out}: run.json is missing identity metadata "
            f"({', '.join(missing)}); use a fresh --out directory to avoid mixing stale PGNs"
        )
    if prev_run["identity_version"] != IDENTITY_VERSION:
        raise ResumeError(
            f"cannot resume {out}: unsupported identity_version {prev_run['identity_version']!r}"
        )
    if prev_run["game_settings"] != current_settings:
        raise ResumeError(
            f"cannot resume {out}: game settings changed "
            f"({prev_run['game_settings']} -> {current_settings})"
        )
    prev_openings = prev_run["opening_sequences"]
    if prev_openings != current_openings:
        pairs = zip(prev_openings, current_openings, strict=False)
        for idx, (old_seq, new_seq) in enumerate(pairs):
            if old_seq != new_seq:
                raise ResumeError(
                    f"cannot resume {out}: opening {idx} changed from {old_seq} to {new_seq}"
                )
        raise ResumeError(
            f"cannot resume {out}: opening count changed "
            f"({len(prev_openings)} -> {len(current_openings)})"
        )
    prev_identities = prev_run["player_identities"]
    if not isinstance(prev_identities, dict):
        raise ResumeError(f"cannot resume {out}: invalid player_identities in run.json")
    for name, curr_id in current_identities.items():
        if name in prev_identities and prev_identities[name] != curr_id:
            reason = _describe_player_mismatch(name, prev_identities[name], curr_id)
            raise ResumeError(f"cannot resume {out}: {reason}")
    done: set[str] = set()
    if has_done:
        for lineno, raw in enumerate(done_path.read_text().splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ResumeError(f"cannot read {done_path}:{lineno}: {e}") from None
            if not isinstance(entry, dict) or "key" not in entry:
                raise ResumeError(f"cannot resume {out}: invalid entry at {done_path}:{lineno}")
            for field in ("opening_moves", "white_identity", "black_identity", "game_settings"):
                if field not in entry:
                    raise ResumeError(
                        f"cannot resume legacy run in {out}: {done_path}:{lineno} is missing "
                        f"identity metadata ({field}); use a fresh --out directory to avoid "
                        "mixing stale PGNs"
                    )
            parts = entry["key"].split("|")
            if len(parts) != 3 or not parts[2].isdigit():
                raise ResumeError(
                    f"cannot resume {out}: malformed key {entry['key']!r} at {done_path}:{lineno}"
                )
            white, black, opening_ord = parts[0], parts[1], int(parts[2])
            if entry["game_settings"] != current_settings:
                raise ResumeError(
                    f"cannot resume {out}: {done_path}:{lineno} game settings mismatch "
                    f"({entry['game_settings']} != {current_settings})"
                )
            if (
                opening_ord >= len(current_openings)
                or entry["opening_moves"] != current_openings[opening_ord]
            ):
                expected = (
                    current_openings[opening_ord] if opening_ord < len(current_openings) else None
                )
                raise ResumeError(
                    f"cannot resume {out}: {done_path}:{lineno} opening {opening_ord} mismatch "
                    f"({entry['opening_moves']} != {expected})"
                )
            if white in current_identities and entry["white_identity"] != current_identities[white]:
                reason = _describe_player_mismatch(
                    white, entry["white_identity"], current_identities[white]
                )
                raise ResumeError(f"cannot resume {out}: {done_path}:{lineno} {reason}")
            if black in current_identities and entry["black_identity"] != current_identities[black]:
                reason = _describe_player_mismatch(
                    black, entry["black_identity"], current_identities[black]
                )
                raise ResumeError(f"cannot resume {out}: {done_path}:{lineno} {reason}")
            done.add(entry["key"])
    elif has_pgn:
        raise ResumeError(
            f"cannot resume {out}: games.pgn is non-empty without done.jsonl; "
            "use a fresh --out directory to avoid mixing stale PGNs"
        )
    return done, {**prev_identities, **current_identities}


def play_game(white, black, opening: list[chess.Move], game_id: object):
    from tiny_chess.games.chess import ChessPosition

    board, position = chess.Board(), ChessPosition()
    for move in opening:
        board.push(move)
        position = position.play(move)
    while not position.is_over():
        player = white if board.turn == chess.WHITE else black
        try:
            move = player.move(board.copy(), position, game_id)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError) as e:
            raise GameError(f"{e!r}") from None
        if move is None or not board.is_legal(move):
            raise GameError(f"bad move {move} in {board.fen()}")
        board.push(move)
        position = position.play(move)
    return board, position


def result_of(board: chess.Board, position) -> str:
    if position.result() == -1.0:  # the side to move is mated
        return "0-1" if board.turn == chess.WHITE else "1-0"
    return "1/2-1/2"


def pgn_text(spec: GameSpec, opening_index: int, board: chess.Board, position) -> str:
    game = chess.pgn.Game.from_board(board)
    game.headers.clear()
    game.headers["Event"] = "round robin"
    game.headers["Site"] = "local"
    game.headers["Round"] = str(spec.opening)
    game.headers["White"] = spec.white
    game.headers["Black"] = spec.black
    game.headers["Result"] = result_of(board, position)
    game.headers["Opening"] = str(opening_index)
    game.headers["Half"] = str(spec.half)
    game.headers["Termination"] = str(position.ending())
    return str(game) + "\n\n"


_W: dict = {}


def _init(players: dict, openings: list, chosen: list, pause: str | None) -> None:
    import torch

    torch.set_num_threads(1)
    _W.update(players=players, openings=openings, chosen=chosen, pause=pause,
              open=OrderedDict())  # fmt: skip


def _player(name: str):
    if "client" in _W and set(_W["players"][name]) == {"checkpoint"}:
        return BatchedPlayer(_W["client"], name)
    cache = _W["open"]
    if name in cache:
        cache.move_to_end(name)
        return cache[name]
    while len(cache) >= OPEN_ENGINES:
        cache.popitem(last=False)[1].close()
    cache[name] = open_player(_W["players"][name])
    return cache[name]


def _batched_worker(
    players: dict,
    openings: list,
    chosen: list,
    pause: str | None,
    client,
    tasks,
    results,
) -> None:
    _init(players, openings, chosen, pause)
    _W["client"] = client
    try:
        while (spec := tasks.get()) is not None:
            results.put(run_one(spec))
    finally:
        for player in _W["open"].values():
            with contextlib.suppress(Exception):
                player.close()
        _W["open"].clear()
        client.close()


class _BatchedPool:
    def __init__(
        self,
        ctx,
        jobs: int,
        server,
        players: dict,
        openings: list,
        chosen: list,
        pause: str | None,
    ) -> None:
        self._tasks = ctx.Queue()
        self._results = ctx.Queue()
        self._workers = [
            ctx.Process(
                target=_batched_worker,
                args=(
                    players,
                    openings,
                    chosen,
                    pause,
                    server.make_client(),
                    self._tasks,
                    self._results,
                ),
                daemon=True,
            )
            for _ in range(jobs)
        ]

    def __enter__(self) -> "_BatchedPool":
        for worker in self._workers:
            worker.start()
        return self

    def imap(self, _fn, todo: list[GameSpec], chunksize: int = 1):
        for spec in todo:
            self._tasks.put(spec)
        for _ in todo:
            while True:
                try:
                    yield self._results.get(timeout=10.0)
                    break
                except queue.Empty:
                    if not any(w.is_alive() for w in self._workers):
                        raise RuntimeError("every round_robin worker stopped") from None

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            for worker in self._workers:
                if worker.is_alive():
                    worker.terminate()
            deadline = time.monotonic() + 5.0
            for worker in self._workers:
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            for _ in self._workers:
                with contextlib.suppress(OSError, ValueError):
                    self._tasks.put(None)
            deadline = time.monotonic() + 15.0
            for worker in self._workers:
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
            for worker in self._workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5.0)
        for q in (self._tasks, self._results):
            with contextlib.suppress(OSError, ValueError):
                q.close()
                q.cancel_join_thread()


def _drop(name: str) -> None:
    player = _W["open"].pop(name, None)
    if player is not None:
        with contextlib.suppress(Exception):
            player.close()


def run_one(spec: GameSpec) -> dict:
    while _W["pause"] and os.path.exists(_W["pause"]):
        time.sleep(30)
    index = _W["chosen"][spec.opening]
    start = time.time()
    try:
        white, black = _player(spec.white), _player(spec.black)
        board, position = play_game(white, black, _W["openings"][index], object())
    except Exception as e:
        _drop(spec.white)
        _drop(spec.black)
        return {"spec": asdict(spec), "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-2000:]}  # fmt: skip
    return {"spec": asdict(spec), "pgn": pgn_text(spec, index, board, position),
            "result": result_of(board, position), "ending": str(position.ending()),
            "plies": board.ply(), "seconds": round(time.time() - start, 2)}  # fmt: skip


def main(argv: list[str] | None = None, *, _batched: bool = False) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--players", type=Path, required=True)
    p.add_argument("--openings", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--openings-used", type=int, default=200)
    p.add_argument("--halves", type=int, default=2)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--chunk", type=int, default=20)
    p.add_argument("--pause-file", default=None)
    p.add_argument(
        "--device",
        default="cpu",
        help="device for checkpoint inference (default: cpu; e.g. cuda for fp32 GPU-batched eval)",
    )
    p.add_argument(
        "--gpu-batch-size",
        type=int,
        default=32,
        help="max batch size for batched inference when --device != cpu (default: 32)",
    )
    p.add_argument(
        "--gpu-coalesce-ms",
        type=float,
        default=3.0,
        help="coalescing window in milliseconds for batched inference (default: 3.0)",
    )
    p.add_argument(
        "--opponents",
        action="append",
        default=[],
        metavar="NAME=A,B,...",
        help="NAME plays only these players (repeatable); every other pair as before",
    )
    p.add_argument(
        "--limited-openings",
        type=int,
        default=None,
        metavar="N",
        help="an --opponents player plays only the first N openings (both colours each)",
    )
    p.add_argument(
        "--play-halves",
        type=int,
        default=None,
        help="stop after this many halves (the schedule stays --halves'; default all)",
    )
    args = p.parse_args(argv)
    if args.gpu_batch_size < 1:
        p.error(f"--gpu-batch-size must be at least 1, not {args.gpu_batch_size}")
    if args.gpu_coalesce_ms < 0.0:
        p.error(f"--gpu-coalesce-ms must be at least 0, not {args.gpu_coalesce_ms}")
    play = args.halves if args.play_halves is None else args.play_halves
    if not 1 <= play <= args.halves:
        p.error(f"--play-halves {play} not in 1..{args.halves}")
    players = json.loads(args.players.read_text())
    for name in players:
        if not name or any(c.isspace() or c in '|"' for c in name):  # BayesElo reads one word
            p.error(f"player name {name!r}")
    opponents = {}
    for spec in args.opponents:
        name, _, listed = spec.partition("=")
        opponents[name] = set(listed.split(","))
        unknown = ({name} | opponents[name]) - set(players)
        if unknown or not listed:
            p.error(f"--opponents {spec!r}: not players: {sorted(unknown)}")
    openings = read_openings(args.openings)
    chosen = choose_openings(len(openings), args.openings_used)
    if args.limited_openings is not None and not opponents:
        p.error("--limited-openings needs --opponents")
    try:
        current_identities = {name: player_identity(spec) for name, spec in players.items()}
        current_openings = opening_sequences(openings, chosen)
        current_settings = game_settings(args.halves)
        done, merged_identities = validate_and_load_resume(
            args.out, current_identities, current_openings, current_settings
        )
    except ResumeError as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 1
    games = schedule(
        list(players), args.openings_used, args.halves, opponents, args.limited_openings
    )
    args.out.mkdir(parents=True, exist_ok=True)
    done_path = args.out / "done.jsonl"
    run = {
        "identity_version": IDENTITY_VERSION,
        "players": players,
        "player_identities": merged_identities,
        "openings_file": str(args.openings),
        "openings_in_file": len(openings),
        "chosen": chosen,
        "opening_sequences": current_openings,
        "game_settings": current_settings,
        "games": len(games),
        "halves": args.halves,
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"{len(games)} games, {len(done)} done", flush=True)
    failed = 0
    ctx = get_context("spawn")
    active_names = {
        name for g in games if g.half < play and g.key not in done for name in (g.white, g.black)
    }
    checkpoints = {
        name: Path(spec["checkpoint"])
        for name, spec in players.items()
        if set(spec) == {"checkpoint"} and name in active_names
    }
    use_batched = (args.device != "cpu" or _batched) and bool(checkpoints)
    with contextlib.ExitStack() as stack:
        if use_batched:
            from tiny_chess.gpu_eval import BatchedInferenceServer

            server = stack.enter_context(
                BatchedInferenceServer(
                    checkpoints,
                    device=args.device,
                    max_batch=args.gpu_batch_size,
                    coalesce_ms=args.gpu_coalesce_ms,
                )
            )
            pool = stack.enter_context(
                _BatchedPool(ctx, args.jobs, server, players, openings, chosen, args.pause_file)
            )
        else:
            pool = stack.enter_context(
                ctx.Pool(args.jobs, _init, (players, openings, chosen, args.pause_file))
            )
        pgn = stack.enter_context(open(args.out / "games.pgn", "a"))
        dj = stack.enter_context(open(done_path, "a"))
        fj = stack.enter_context(open(args.out / "failures.jsonl", "a"))
        for half in range(play):
            for attempt in range(1, ATTEMPTS + 1):
                todo = [g for g in games if g.half == half and g.key not in done]
                if not todo:
                    break
                print(f"half {half + 1}, attempt {attempt}: {len(todo)} games", flush=True)
                failed = 0
                for r in pool.imap(run_one, todo, chunksize=args.chunk):
                    spec = GameSpec(**r["spec"])
                    if "error" in r:
                        failed += 1
                        fj.write(json.dumps({"key": spec.key, "time": time.time(), **r}) + "\n")
                        fj.flush()
                        print(f"FAILED {spec.key}: {r['error']}", file=sys.stderr, flush=True)
                        continue
                    pgn.write(r["pgn"])
                    pgn.flush()
                    dj.write(
                        json.dumps(
                            {
                                "key": spec.key,
                                "half": spec.half,
                                "result": r["result"],
                                "ending": r["ending"],
                                "plies": r["plies"],
                                "seconds": r["seconds"],
                                "opening_moves": current_openings[spec.opening],
                                "white_identity": current_identities[spec.white],
                                "black_identity": current_identities[spec.black],
                                "game_settings": current_settings,
                            }
                        )
                        + "\n"
                    )
                    dj.flush()
                    done.add(spec.key)
                    if len(done) % 500 == 0:
                        print(f"{len(done)} of {len(games)} games", flush=True)
            if failed:
                print(f"half {half + 1}: {failed} games still fail; stops", flush=True)
                return 1
            (args.out / f"half-{half + 1}.done").touch()
    print("finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
