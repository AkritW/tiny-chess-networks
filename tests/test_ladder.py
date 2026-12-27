import stat
import sys
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from tiny_chess.ladder import LadderGame, Opponent, ladder_main, play_games
from tiny_chess.training.checkpoints import build_network, checkpoint_path, save_checkpoint
from tiny_chess.training.settings import Settings

RULES_5 = ["attacks", "pins", "moves", "counts", "material"]

FIRST_LEGAL_UCI = f"""\
#!{sys.executable}
import sys
import chess

board = chess.Board()
for line in sys.stdin:
    words = line.split()
    if not words:
        continue
    if words[0] == "uci":
        print("id name first-legal")
        print("uciok", flush=True)
    elif words[0] == "isready":
        print("readyok", flush=True)
    elif words[0] == "ucinewgame":
        board = chess.Board()
    elif words[0] == "position":
        if words[1] == "startpos":
            board = chess.Board()
            moves_at = words.index("moves") + 1 if "moves" in words else len(words)
        else:
            board = chess.Board(" ".join(words[2:8]))
            moves_at = words.index("moves") + 1 if "moves" in words else len(words)
        for move in words[moves_at:]:
            board.push_uci(move)
    elif words[0] == "go":
        print("bestmove", min(m.uci() for m in board.legal_moves), flush=True)
    elif words[0] == "quit":
        break
"""


def _write_dummy_opponents(tmp_path: Path) -> Path:
    engine = tmp_path / "dummy_uci.py"
    engine.write_text(FIRST_LEGAL_UCI)
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
    opponents = tmp_path / "opponents.toml"
    opponents.write_text(f'[[opponents]]\nname = "dummy"\nelo = 1000\ncommand = "{engine}"\n')
    return opponents


def _save_marked_run(run: Path, iterations: tuple[int, ...]) -> None:
    settings = Settings.from_dict(
        {
            "game": "chess-marks",
            "seed": 0,
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
                "rule_features": RULES_5,
            },
            "evaluation": {"games": 2, "opening_moves": 2, "compute_cap": 6},
        }
    )
    torch.manual_seed(0)
    net = build_network(settings)
    for iteration in iterations:
        save_checkpoint(run, iteration, settings, net)


def test_ladder_cli_accepts_chess_marks_rule_rich_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opponents = _write_dummy_opponents(tmp_path)
    run = tmp_path / "marked-run"
    _save_marked_run(run, (10,))

    ladder_main(
        [
            str(run),
            "--checkpoint",
            str(checkpoint_path(run, 10)),
            "--elos",
            "--opponents",
            str(opponents),
            "--games",
            "2",
            "--opening-moves",
            "2",
            "--compute-cap",
            "6",
            "--seed",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert f"checkpoint: iteration 10 of {run}" in out
    assert "dummy (Elo 1000):" in out
    logs = EventAccumulator(str(run / "ladder"))
    logs.Reload()
    assert [e.step for e in logs.Scalars("ladder/games/dummy")] == [10]


def test_ladder_cli_defaults_distilled_run_to_latest_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opponents = _write_dummy_opponents(tmp_path)
    run = tmp_path / "distilled-run"
    _save_marked_run(run, (5, 12))

    ladder_main(
        [
            str(run),
            "--elos",
            "--opponents",
            str(opponents),
            "--games",
            "2",
            "--opening-moves",
            "2",
            "--compute-cap",
            "6",
            "--seed",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert f"best network: iteration 12 of {run}" in out
    logs = EventAccumulator(str(run / "ladder"))
    logs.Reload()
    assert [e.step for e in logs.Scalars("ladder/games/dummy")] == [12]


def test_a_worker_exception_surfaces_as_runtime_error_with_traceback(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pt"
    with pytest.raises(RuntimeError, match="a ladder worker failed") as raised:
        list(
            play_games(
                subject=missing,
                opponents=[Opponent("Fake", elo=1000, command="/nowhere/engine")],
                openings=[()],
                games=[LadderGame(opponent=0, opening=0, subject_is_white=True)],
                move_time=0.1,
                compute_cap=10,
                jobs=2,
            )
        )
    assert "FileNotFoundError" in str(raised.value)
    assert str(missing) in str(raised.value)
