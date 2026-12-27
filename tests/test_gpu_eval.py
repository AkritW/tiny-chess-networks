"""Tests for opt-in fp32 GPU-batched evaluation (`tiny_chess.gpu_eval`, `ladder`, `round_robin`)."""

import importlib.util
import json
import multiprocessing
import sys
import time
from pathlib import Path

import chess
import pytest
import torch

from tiny_chess.games.chess import ChessPosition
from tiny_chess.gpu_eval import BatchedInferenceClient, BatchedInferenceServer, BatchedNetworkMover
from tiny_chess.ladder import LadderGame, Opponent, ladder_main, play_games
from tiny_chess.network import raw_play_move
from tiny_chess.training.checkpoints import build_network, load_checkpoint, save_checkpoint
from tiny_chess.training.settings import NetworkSettings, Settings

SCRIPTS = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _rr():
    if "round_robin" not in sys.modules:
        spec = importlib.util.spec_from_file_location("round_robin", SCRIPTS / "round_robin.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["round_robin"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["round_robin"]


FIRST_LEGAL = """
import sys, chess
board = chess.Board()
for line in sys.stdin:
    line = line.strip()
    if line == "uci":
        print("id name first\\nuciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position"):
        w = line.split()
        if "fen" in w:
            idx = w.index("fen")
            end = w.index("moves") if "moves" in w else len(w)
            board = chess.Board(" ".join(w[idx + 1:end]))
        else:
            board = chess.Board()
        if "moves" in w:
            for m in w[w.index("moves") + 1:]:
                board.push_uci(m)
    elif line.startswith("go"):
        print("bestmove " + sorted(m.uci() for m in board.legal_moves)[0], flush=True)
    elif line == "quit":
        break
"""

OPENINGS = """[Event "?"]
[Result "*"]

1. e4 e5 *

[Event "?"]
[Result "*"]

1. d4 d5 2. c4 *
"""


def _save_tiny_checkpoint(
    run_dir: Path,
    *,
    game: str = "chess",
    rule_features: tuple[str, ...] = (),
    seed: int = 0,
    iteration: int = 1,
) -> Path:
    torch.manual_seed(seed)
    settings = Settings(
        game=game,
        network=NetworkSettings(
            body="square_transformer",
            d_model=16,
            heads=2,
            blocks=1,
            ffn_mult=2,
            value_hidden=8,
            rule_features=list(rule_features),
        ),
    )
    net = build_network(settings)
    return save_checkpoint(run_dir, iteration, settings, net)


def _sample_move_histories() -> list[list[str]]:
    return [
        [],
        ["g1f3"],
        ["g1f3", "g8f6"],
        ["g1f3", "g8f6", "f3g1"],
        ["g1f3", "g8f6", "f3g1", "f6g8"],
        ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"],
        ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"],
        ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
        ["e2e4"],
        ["e2e4", "e7e5"],
        ["e2e4", "e7e5", "g1f3"],
        ["e2e4", "e7e5", "g1f3", "b8c6"],
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
        ["e2e4", "c7c5"],
        ["e2e4", "c7c5", "g1f3", "d7d6"],
        ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],
        ["d2d4"],
        ["d2d4", "d7d5"],
        ["d2d4", "d7d5", "c2c4"],
        ["d2d4", "d7d5", "c2c4", "e7e6"],
        ["d2d4", "g8f6", "c2c4", "g7g6"],
        ["c2c4", "e7e5", "b1c3", "g8f6"],
        ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"],
    ]


def _position_from_history(moves: list[str]) -> ChessPosition:
    pos = ChessPosition()
    for uci in moves:
        pos = pos.play(chess.Move.from_uci(uci))
    return pos


def _worker_eval(
    client: BatchedInferenceClient,
    items: list[tuple[int, str, list[str]]],
    out_queue: multiprocessing.Queue,
    barrier: object | None,
) -> None:
    try:
        for idx, model_key, history in items:
            pos = _position_from_history(history)
            if barrier is not None:
                barrier.wait(timeout=10.0)
            move = client.choose_move(model_key, pos)
            out_queue.put((idx, move.uci()))
    finally:
        client.close()


def _worker_crash_after_one(
    client: BatchedInferenceClient,
    model_key: str,
    started_queue: multiprocessing.Queue,
) -> None:
    pos = ChessPosition()
    move = client.choose_move(model_key, pos)
    started_queue.put(move.uci())
    raise RuntimeError("intentional worker crash")


@pytest.mark.parametrize(
    ("game", "rule_features"),
    [
        ("chess", ("attacks", "pins")),
        ("chess-marks", ("attacks",)),
    ],
)
def test_batched_parity_chess_and_chess_marks_with_rule_features(
    tmp_path: Path, game: str, rule_features: tuple[str, ...]
) -> None:
    ckpt_path = _save_tiny_checkpoint(
        tmp_path / f"run-{game}", game=game, rule_features=rule_features, seed=7
    )
    net = load_checkpoint(ckpt_path).network.float().eval()
    histories = _sample_move_histories()
    expected = [raw_play_move(net, _position_from_history(h)).uci() for h in histories]

    ctx = multiprocessing.get_context("spawn")
    jobs = 4
    for max_batch, coalesce_ms in ((4, 25.0), (1, 0.0)):
        out_queue = ctx.Queue()
        barrier = ctx.Barrier(jobs) if max_batch > 1 else None
        with BatchedInferenceServer(
            {"subject": ckpt_path},
            device="cpu",
            max_batch=max_batch,
            coalesce_ms=coalesce_ms,
        ) as server:
            workers = []
            for w in range(jobs):
                client = server.make_client()
                worker_items = [
                    (i, "subject", histories[i]) for i in range(w, len(histories), jobs)
                ]
                proc = ctx.Process(
                    target=_worker_eval, args=(client, worker_items, out_queue, barrier)
                )
                proc.start()
                workers.append(proc)

            got: dict[int, str] = {}
            for _ in range(len(histories)):
                idx, uci = out_queue.get(timeout=30.0)
                got[idx] = uci
            for proc in workers:
                proc.join(timeout=15.0)
                assert proc.exitcode == 0
            stats = server.stats

        out_queue.close()
        out_queue.cancel_join_thread()
        assert [got[i] for i in range(len(histories))] == expected
        assert stats["requests"] == len(histories)
        if max_batch > 1:
            assert stats["max_batch_seen"] > 1
            assert stats["batches"] < len(histories)
        else:
            assert stats["max_batch_seen"] == 1
            assert stats["batches"] == len(histories)


def test_multi_model_parity_concurrent_workers(tmp_path: Path) -> None:
    ckpt_a = _save_tiny_checkpoint(tmp_path / "run-a", game="chess", seed=11)
    ckpt_b = _save_tiny_checkpoint(
        tmp_path / "run-b", game="chess-marks", rule_features=("attacks",), seed=23
    )
    net_a = load_checkpoint(ckpt_a).network.float().eval()
    net_b = load_checkpoint(ckpt_b).network.float().eval()
    histories = _sample_move_histories()
    expected = {}
    all_items: list[tuple[int, str, list[str]]] = []
    for i, h in enumerate(histories):
        pos = _position_from_history(h)
        model_key = "a" if i % 2 == 0 else "b"
        expected[i] = raw_play_move(net_a if model_key == "a" else net_b, pos).uci()
        all_items.append((i, model_key, h))

    ctx = multiprocessing.get_context("spawn")
    jobs = 4
    out_queue = ctx.Queue()
    barrier = ctx.Barrier(jobs)
    with BatchedInferenceServer(
        {"a": ckpt_a, "b": ckpt_b}, device="cpu", max_batch=4, coalesce_ms=25.0
    ) as server:
        workers = []
        for w in range(jobs):
            client = server.make_client()
            worker_items = [all_items[i] for i in range(w, len(all_items), jobs)]
            proc = ctx.Process(target=_worker_eval, args=(client, worker_items, out_queue, barrier))
            proc.start()
            workers.append(proc)

        got: dict[int, str] = {}
        for _ in range(len(all_items)):
            idx, uci = out_queue.get(timeout=30.0)
            got[idx] = uci
        for proc in workers:
            proc.join(timeout=15.0)
            assert proc.exitcode == 0
        stats = server.stats

    out_queue.close()
    out_queue.cancel_join_thread()
    assert [got[i] for i in range(len(all_items))] == [expected[i] for i in range(len(all_items))]
    assert stats["requests"] == len(all_items)


def test_clean_shutdown_normal_and_on_worker_exception(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "run", game="chess", seed=5)

    with BatchedInferenceServer({"subject": ckpt}, device="cpu", max_batch=4) as server:
        assert server.is_alive
        client = server.make_client()
        mover = BatchedNetworkMover(client, "subject")
        move = mover.move(ChessPosition(), None)
        assert isinstance(move, chess.Move)
        with pytest.raises(RuntimeError, match="batched inference failed"):
            client.choose_move("nonexistent", ChessPosition())
        client._request_queue.put((client._worker_id, "missing_on_server", None, None))
        status, payload = client._reply_conn.recv()
        assert status == "error" and "missing_on_server" in payload
        mover.close()
    assert not server.is_alive
    server.close()

    ctx = multiprocessing.get_context("spawn")
    started_queue = ctx.Queue()
    with BatchedInferenceServer({"subject": ckpt}, device="cpu", max_batch=4) as server:
        client = server.make_client()
        proc = ctx.Process(target=_worker_crash_after_one, args=(client, "subject", started_queue))
        proc.start()
        assert isinstance(started_queue.get(timeout=15.0), str)
        proc.join(timeout=15.0)
        assert proc.exitcode != 0
    assert not server.is_alive
    started_queue.close()
    started_queue.cancel_join_thread()


def test_cli_defaults_and_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        ladder_main(["--help"])
    assert exc_info.value.code == 0
    ladder_help = capsys.readouterr().out
    assert "--device" in ladder_help and "default: cpu" in ladder_help
    assert "--gpu-batch-size" in ladder_help and "--gpu-coalesce-ms" in ladder_help

    rr = _rr()
    with pytest.raises(SystemExit) as exc_info:
        rr.main(["--help"])
    assert exc_info.value.code == 0
    rr_help = capsys.readouterr().out
    assert "--device" in rr_help and "default: cpu" in rr_help
    assert "--gpu-batch-size" in rr_help and "--gpu-coalesce-ms" in rr_help

    with pytest.raises(SystemExit, match=r"cpu|--uci|device"):
        ladder_main([str(tmp_path), "--uci", sys.executable, "--device", "cuda"])

    with pytest.raises(SystemExit, match="gpu-batch-size"):
        ladder_main([str(tmp_path), "--gpu-batch-size", "0"])
    with pytest.raises(SystemExit, match="gpu-coalesce-ms"):
        ladder_main([str(tmp_path), "--gpu-coalesce-ms", "-1"])

    roster = tmp_path / "players.json"
    roster.write_text(json.dumps({"a": {"uci": "x"}, "b": {"uci": "x"}}))
    with pytest.raises(SystemExit):
        rr.main(
            [
                "--players",
                str(roster),
                "--openings",
                str(tmp_path / "none.pgn"),
                "--out",
                str(tmp_path / "out"),
                "--gpu-batch-size",
                "0",
            ]
        )
    with pytest.raises(SystemExit):
        rr.main(
            [
                "--players",
                str(roster),
                "--openings",
                str(tmp_path / "none.pgn"),
                "--out",
                str(tmp_path / "out"),
                "--gpu-coalesce-ms",
                "-0.5",
            ]
        )


def test_integration_ladder_and_round_robin_batched_parity(tmp_path: Path) -> None:
    engine_script = tmp_path / "first_legal.py"
    engine_script.write_text(FIRST_LEGAL)
    engine_wrapper = tmp_path / "first_legal.sh"
    engine_wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} -I {engine_script}\n")
    engine_wrapper.chmod(0o755)

    ckpt_a = _save_tiny_checkpoint(
        tmp_path / "run-a", game="chess-marks", rule_features=("attacks",), seed=31
    )
    ckpt_b = _save_tiny_checkpoint(tmp_path / "run-b", game="chess", seed=37)

    opponents = [Opponent("first", 500.0, str(engine_wrapper))]
    openings = [(chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")), ()]
    games = [
        LadderGame(0, 0, True),
        LadderGame(0, 0, False),
        LadderGame(0, 1, True),
        LadderGame(0, 1, False),
    ]
    cpu_results = dict(
        (n, (outcome, moves))
        for n, outcome, moves in play_games(
            ckpt_a, opponents, openings, games, 0.05, compute_cap=16, jobs=2, device="cpu"
        )
    )
    batched_results = dict(
        (n, (outcome, moves))
        for n, outcome, moves in play_games(
            ckpt_a,
            opponents,
            openings,
            games,
            0.05,
            compute_cap=16,
            jobs=2,
            device="cpu",
            gpu_batch_size=4,
            gpu_coalesce_ms=5.0,
            batched=True,
        )
    )
    assert batched_results == cpu_results

    batched_single = dict(
        (n, (outcome, moves))
        for n, outcome, moves in play_games(
            ckpt_a,
            opponents,
            openings,
            games[:2],
            0.05,
            compute_cap=16,
            jobs=1,
            device="cpu",
            gpu_batch_size=4,
            gpu_coalesce_ms=0.0,
            batched=True,
        )
    )
    assert batched_single == {0: cpu_results[0], 1: cpu_results[1]}

    rr = _rr()
    openings_pgn = tmp_path / "eco.pgn"
    openings_pgn.write_text(OPENINGS)
    players = {
        "netA": {"checkpoint": str(ckpt_a)},
        "netB": {"checkpoint": str(ckpt_b)},
        "uci1": {"uci": f"{sys.executable} -I {engine_script}"},
    }
    roster = tmp_path / "players.json"
    roster.write_text(json.dumps(players))

    out_cpu = tmp_path / "rr_cpu"
    out_batched = tmp_path / "rr_batched"
    common = [
        "--players",
        str(roster),
        "--openings",
        str(openings_pgn),
        "--openings-used",
        "2",
        "--halves",
        "2",
        "--jobs",
        "2",
        "--chunk",
        "1",
    ]
    assert rr.main([*common, "--out", str(out_cpu)]) == 0
    assert (
        rr.main(
            [
                *common,
                "--out",
                str(out_batched),
                "--gpu-batch-size",
                "4",
                "--gpu-coalesce-ms",
                "5.0",
            ],
            _batched=True,
        )
        == 0
    )

    cpu_done = {
        d["key"]: (d["result"], d["ending"], d["plies"])
        for d in (json.loads(line) for line in (out_cpu / "done.jsonl").open())
    }
    batched_done = {
        d["key"]: (d["result"], d["ending"], d["plies"])
        for d in (json.loads(line) for line in (out_batched / "done.jsonl").open())
    }
    assert len(cpu_done) == 3 * 2 * 2
    assert batched_done == cpu_done


def test_round_robin_batched_ignores_unused_checkpoints(tmp_path: Path) -> None:
    """Only checkpoints with unfinished games in active halves are loaded onto the server."""
    engine_script = tmp_path / "first_legal.py"
    engine_script.write_text(FIRST_LEGAL)
    ckpt_a = _save_tiny_checkpoint(tmp_path / "run-a", game="chess", seed=41)
    # Valid files on disk for identity hashing, but not valid checkpoints so loading would fail.
    unused_done = tmp_path / "unused_done.pt"
    unused_done.write_bytes(b"not a checkpoint")
    unused_excluded = tmp_path / "unused_excluded.pt"
    unused_excluded.write_bytes(b"also not a checkpoint")

    rr = _rr()
    openings_pgn = tmp_path / "eco.pgn"
    openings_pgn.write_text(OPENINGS)
    players = {
        "netA": {"checkpoint": str(ckpt_a)},
        "uci1": {"uci": f"{sys.executable} -I {engine_script}"},
        "done_archived": {"checkpoint": str(unused_done)},
        "excluded_archived": {"checkpoint": str(unused_excluded)},
    }
    roster = tmp_path / "players.json"
    roster.write_text(json.dumps(players))

    out_dir = tmp_path / "rr_filtered"
    out_dir.mkdir(parents=True)
    opponents_map = {"excluded_archived": {"uci1"}}
    parsed_openings = rr.read_openings(openings_pgn)
    chosen = rr.choose_openings(len(parsed_openings), 1)
    opening_seqs = rr.opening_sequences(parsed_openings, chosen)
    identities = {name: rr.player_identity(spec) for name, spec in players.items()}
    settings = rr.game_settings(2)
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "identity_version": rr.IDENTITY_VERSION,
                "player_identities": identities,
                "opening_sequences": opening_seqs,
                "game_settings": settings,
            }
        )
    )
    all_games = rr.schedule(list(players), 1, 2, opponents_map, None)
    with (out_dir / "done.jsonl").open("w") as f:
        for g in all_games:
            if "done_archived" in (g.white, g.black) or "excluded_archived" in (g.white, g.black):
                f.write(
                    json.dumps(
                        {
                            "key": g.key,
                            "half": g.half,
                            "result": "1/2-1/2",
                            "opening_moves": opening_seqs[g.opening],
                            "white_identity": identities[g.white],
                            "black_identity": identities[g.black],
                            "game_settings": settings,
                        }
                    )
                    + "\n"
                )

    rc = rr.main(
        [
            "--players",
            str(roster),
            "--openings",
            str(openings_pgn),
            "--openings-used",
            "1",
            "--halves",
            "2",
            "--play-halves",
            "1",
            "--opponents",
            "excluded_archived=uci1",
            "--jobs",
            "2",
            "--chunk",
            "1",
            "--out",
            str(out_dir),
        ],
        _batched=True,
    )
    assert rc == 0
    done_keys = {json.loads(line)["key"] for line in (out_dir / "done.jsonl").open()}
    active_keys = {g.key for g in all_games if g.half == 0}
    assert active_keys <= done_keys


SLOW_ENGINE = FIRST_LEGAL.replace(
    'print("bestmove "', 'import time; time.sleep(0.25); print("bestmove "'
)


def test_fast_teardown_on_early_abort(tmp_path: Path) -> None:
    slow_script = tmp_path / "slow_uci.py"
    slow_script.write_text(SLOW_ENGINE)
    slow_wrapper = tmp_path / "slow_uci.sh"
    slow_wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} -I {slow_script}\n")
    slow_wrapper.chmod(0o755)

    ckpt = _save_tiny_checkpoint(tmp_path / "run-abort", game="chess", seed=43)

    opponents = [Opponent("slow", 500.0, str(slow_wrapper))]
    openings = [()]
    games = [LadderGame(0, 0, True) for _ in range(30)]
    gen = play_games(
        ckpt,
        opponents,
        openings,
        games,
        0.05,
        compute_cap=6,
        jobs=2,
        device="cpu",
        gpu_batch_size=4,
        gpu_coalesce_ms=2.0,
        batched=True,
    )
    first = next(gen)
    assert isinstance(first[0], int)
    t0 = time.monotonic()
    gen.close()
    elapsed_ladder = time.monotonic() - t0
    assert elapsed_ladder < 3.0, f"ladder early close took {elapsed_ladder:.2f}s (expected < 3s)"

    rr = _rr()
    openings_pgn = tmp_path / "eco.pgn"
    openings_pgn.write_text(OPENINGS)
    parsed_openings = rr.read_openings(openings_pgn)
    players = {
        "netA": {"checkpoint": str(ckpt)},
        "slow": {"uci": f"{sys.executable} -I {slow_script}"},
    }
    specs = [rr.GameSpec("netA", "slow", 0, 0) for _ in range(30)]
    ctx = multiprocessing.get_context("spawn")
    with BatchedInferenceServer({"netA": ckpt}, device="cpu", max_batch=4) as server:
        pool = rr._BatchedPool(ctx, 2, server, players, parsed_openings, [0], None)
        with pytest.raises(RuntimeError, match="abort mid-run"), pool:
            for _ in pool.imap(rr.run_one, specs, chunksize=1):
                t_abort = time.monotonic()
                raise RuntimeError("abort mid-run")
        elapsed_rr = time.monotonic() - t_abort
        assert elapsed_rr < 3.0, f"_BatchedPool abort took {elapsed_rr:.2f}s (expected < 3s)"
        assert not any(w.is_alive() for w in pool._workers)
    assert not server.is_alive


def _hold_queue_wlock(req_queue: object, ready: object) -> None:
    req_queue._wlock.acquire()  # type: ignore[attr-defined]
    ready.set()  # type: ignore[attr-defined]
    time.sleep(60.0)


def test_close_does_not_hang_when_killed_worker_held_queue_write_lock(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "run-wlock", game="chess", seed=44)
    server = BatchedInferenceServer({"netA": ckpt}, device="cpu", max_batch=4).start()
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    holder = ctx.Process(target=_hold_queue_wlock, args=(server._request_queue, ready))
    holder.start()
    try:
        assert ready.wait(timeout=5.0)
        holder.kill()
        holder.join(timeout=5.0)
        t0 = time.monotonic()
        server.close()
        elapsed = time.monotonic() - t0
    finally:
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=5.0)
    assert elapsed < 2.0, f"server.close() hung for {elapsed:.2f}s with poisoned queue wlock"
    assert not server.is_alive
