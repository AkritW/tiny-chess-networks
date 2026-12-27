import json
import sys
from pathlib import Path

import chess
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from tiny_chess.games.chess import ChessPosition
from tiny_chess.puzzles import Puzzle, puzzles_main, rating_band, read_puzzles, solves
from tiny_chess.training.checkpoints import (
    best_iteration,
    build_network,
    checkpoint_path,
    save_checkpoint,
)
from tiny_chess.training.settings import Settings

SAMPLE = Path(__file__).parent / "data" / "chessbench-puzzles-sample.csv"


def first_puzzle() -> Puzzle:
    return read_puzzles(SAMPLE)[0]


def scripted(moves: list[str]):
    replies = iter(moves)
    return lambda position: chess.Move.from_uci(next(replies))


def test_the_sample_file_reads_as_twelve_puzzles_with_their_ratings_and_solutions() -> None:
    puzzles = read_puzzles(SAMPLE)
    assert len(puzzles) == 12
    assert puzzles[0].id == "00MTG"
    assert puzzles[0].rating == 669
    assert [m.uci() for m in puzzles[0].moves] == ["h4f2", "f1f2", "e2f2", "g1f2"]


def test_the_puzzle_starts_from_its_game_so_the_position_matches_the_fen() -> None:
    puzzle = first_puzzle()
    assert puzzle.start.fen == "4r1k1/2p1qpp1/3p4/1p1P2PQ/1P5b/3R3P/2PBr3/5RK1 b - - 6 26"


def test_playing_the_solution_solves_the_puzzle() -> None:
    assert solves(first_puzzle(), scripted(["f1f2", "g1f2"]))


def test_one_wrong_move_fails_the_puzzle() -> None:
    assert not solves(first_puzzle(), scripted(["g1h1"]))
    assert not solves(first_puzzle(), scripted(["f1f2", "g1h1"]))


def test_any_mate_in_one_counts_even_if_the_solution_names_another(tmp_path: Path) -> None:
    csv = tmp_path / "mate.csv"
    csv.write_text(
        "PuzzleId,Rating,PGN,Solution,FEN,Moves\n"
        "mate,800,,Ra8#,7k/2p3pp/8/8/8/8/5PPP/RR4K1 b - - 0 1,c7c6 a1a8\n"
    )
    [puzzle] = read_puzzles(csv)
    assert solves(puzzle, scripted(["a1a8"]))
    assert solves(puzzle, scripted(["b1b8"]))
    assert not solves(puzzle, scripted(["b1b7"]))


def test_the_solver_sees_the_position_after_the_opponents_move() -> None:
    seen: list[str] = []

    def player(position: ChessPosition) -> chess.Move:
        seen.append(position.fen)
        return chess.Move.from_uci("g1h1")

    solves(first_puzzle(), player)
    assert seen == ["4r1k1/2p1qpp1/3p4/1p1P2PQ/1P6/3R3P/2PBrb2/5RK1 w - - 7 27"]


@pytest.mark.parametrize(
    ("rating", "band"),
    [(669, "400-799"), (800, "800-1199"), (1199, "800-1199"), (2425, "2400-2799")],
)
def test_ratings_fall_into_400_wide_bands(rating: int, band: str) -> None:
    assert rating_band(rating, 400) == band


def tiny_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    run = tmp_path / "tiny"
    settings = Settings.from_dict(
        {
            "game": "chess",
            "seed": 3,
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
            },
        }
    )
    torch.manual_seed(3)
    net = build_network(settings)
    save_checkpoint(run, 0, settings, net)
    save_checkpoint(run, 1, settings, net)
    capsys.readouterr()
    return run


def test_the_command_writes_the_solved_share_to_tensorboard_at_the_best_networks_iteration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tiny_run(tmp_path, capsys)

    puzzles_main([str(run), "--puzzles", str(SAMPLE)])

    output = capsys.readouterr().out
    assert "of 12 puzzles" in output
    logs = EventAccumulator(str(run / "puzzles"))
    logs.Reload()
    tags = logs.Tags()["scalars"]
    assert "puzzles/solved" in tags
    [event] = logs.Scalars("puzzles/solved")
    assert 0.0 <= event.value <= 1.0
    assert {"puzzles/solved/400-799", "puzzles/solved/2400-2799"} <= set(tags)
    assert {"puzzles/count/400-799", "puzzles/count/2400-2799"} <= set(tags)
    counts = sum(logs.Scalars(t)[0].value for t in tags if t.startswith("puzzles/count/"))
    assert counts == 12


def test_a_named_checkpoint_is_scored_instead_of_the_best_network_at_its_own_iteration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tiny_run(tmp_path, capsys)
    other = next(i for i in (0, 1) if i != best_iteration(run))
    capsys.readouterr()

    puzzles_main([str(run), "--puzzles", str(SAMPLE), "--checkpoint",
                  str(checkpoint_path(run, other))])  # fmt: skip

    assert f"checkpoint: iteration {other} of {run}" in capsys.readouterr().out
    logs = EventAccumulator(str(run / "puzzles"))
    logs.Reload()
    assert [event.step for event in logs.Scalars("puzzles/solved")] == [other]


def test_a_puzzle_whose_game_our_rules_already_ended_is_left_out_and_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "ended.csv"
    start = chess.STARTING_FEN
    csv.write_text(
        "PuzzleId,Rating,PGN,Solution,FEN,Moves\n"
        f"ended,900,1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8,e5,{start},e2e4 e7e5\n"
        "mate,800,,Ra8#,7k/2p3pp/8/8/8/8/5PPP/RR4K1 b - - 0 1,c7c6 a1a8\n"
    )
    assert [puzzle.id for puzzle in read_puzzles(csv)] == ["mate"]

    run = tiny_run(tmp_path, capsys)
    puzzles_main([str(run), "--puzzles", str(csv)])
    assert "of 1 puzzles" in (output := capsys.readouterr().out)
    assert "left out 1 puzzle whose game our rules already ended" in output


FIRST_LEGAL_ENGINE = """\
import json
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
    elif words[0] == "position":
        board = chess.Board(" ".join(words[2:8]))
        for move in words[9:]:
            board.push_uci(move)
    elif words[0] == "go":
        print("bestmove", min(m.uci() for m in board.legal_moves), flush=True)
    elif words[0] == "quit":
        break
"""


def test_an_outside_uci_engine_plays_the_puzzles_and_nothing_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = tmp_path / "engine.py"
    engine.write_text(FIRST_LEGAL_ENGINE)
    puzzles_main(["--uci", f"{sys.executable} -I {engine}", "--puzzles", str(SAMPLE)])
    expected = sum(
        solves(p, lambda position: min(position.board.legal_moves, key=lambda m: m.uci()))
        for p in read_puzzles(SAMPLE)
    )
    out = capsys.readouterr().out
    assert f"solved {expected} of 12 puzzles" in out
    assert list(tmp_path.iterdir()) == [engine]


def test_the_command_takes_a_run_or_an_engine_but_not_both(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        puzzles_main([str(tmp_path), "--uci", "engine"])
    with pytest.raises(SystemExit):
        puzzles_main([])


@pytest.mark.slow
def test_an_engine_that_takes_longer_than_ten_seconds_to_start_still_plays(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = tmp_path / "engine.py"
    engine.write_text("import time\ntime.sleep(11)\n" + FIRST_LEGAL_ENGINE)
    puzzles_main(
        ["--uci", f"{sys.executable} -I {engine}", "--puzzles", str(SAMPLE), "--limit", "1"]
    )
    assert "of 1 puzzles" in capsys.readouterr().out


def first_legal(position: ChessPosition) -> chess.Move:
    return min(position.board.legal_moves, key=lambda m: m.uci())


def test_an_engine_scored_on_a_subset_plays_only_those_puzzles_and_says_which(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = tmp_path / "engine.py"
    engine.write_text(FIRST_LEGAL_ENGINE)
    sample = read_puzzles(SAMPLE)
    subset = tmp_path / "subset.txt"
    subset.write_text(f"# three\n{sample[1].id}\n\n{sample[4].id}\n{sample[9].id}  # last\n")
    command = f"{sys.executable} -I {engine}"
    puzzles_main(["--uci", command, "--puzzles", str(SAMPLE), "--subset", str(subset)])
    out = capsys.readouterr().out
    expected = sum(solves(sample[i], first_legal) for i in (1, 4, 9))
    assert f"subset: {subset} (3 puzzles)" in out
    assert f"solved {expected} of 3 puzzles" in out


def test_a_subset_naming_a_puzzle_not_in_the_file_stops(tmp_path: Path) -> None:
    subset = tmp_path / "subset.txt"
    subset.write_text("noSuchId\n")
    with pytest.raises(SystemExit, match="1 ids not among"):
        puzzles_main(["--uci", "engine", "--puzzles", str(SAMPLE), "--subset", str(subset)])


def test_two_shards_with_a_results_file_cover_every_puzzle_once_and_a_rerun_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = tmp_path / "engine.py"
    engine.write_text(FIRST_LEGAL_ENGINE)
    command = f"{sys.executable} -I {engine}"
    results = tmp_path / "results.jsonl"
    for k in (0, 1):
        puzzles_main(
            ["--uci", command, "--puzzles", str(SAMPLE), "--shard", f"{k}/2", "--out", str(results)]
        )
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    sample = read_puzzles(SAMPLE)
    assert sorted(r["id"] for r in lines) == sorted(p.id for p in sample)
    assert {r["id"]: r["solved"] for r in lines} == {p.id: solves(p, first_legal) for p in sample}
    capsys.readouterr()
    rerun = ["--uci", "no-such-engine", "--puzzles", str(SAMPLE), "--shard", "1/2"]
    puzzles_main([*rerun, "--out", str(results)])
    out = capsys.readouterr().out
    expected = sum(solves(p, first_legal) for p in sample[1::2])
    assert "shard: 1/2" in out
    assert f"solved {expected} of 6 puzzles" in out


def test_subset_shard_and_out_go_with_an_engine_only(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        puzzles_main([str(tmp_path), "--shard", "0/2"])


def test_puzzles_cli_scores_chess_marks_rule_rich_distilled_run_on_sample(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "marked-distilled"
    settings = Settings.from_dict(
        {
            "game": "chess-marks",
            "seed": 3,
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
                "rule_features": ["attacks", "pins", "moves", "counts", "material"],
            },
        }
    )
    torch.manual_seed(3)
    net = build_network(settings)
    save_checkpoint(run, 5, settings, net)
    save_checkpoint(run, 15, settings, net)

    # Explicit checkpoint on chess-marks must succeed.
    puzzles_main([str(run), "--puzzles", str(SAMPLE), "--checkpoint", str(checkpoint_path(run, 5))])
    out_ckpt = capsys.readouterr().out
    assert f"checkpoint: iteration 5 of {run}" in out_ckpt
    assert "of 12 puzzles" in out_ckpt

    # Without --checkpoint, defaults to the latest saved iteration (15).
    puzzles_main([str(run), "--puzzles", str(SAMPLE)])
    out_latest = capsys.readouterr().out
    assert f"best network: iteration 15 of {run}" in out_latest
    assert "of 12 puzzles" in out_latest

    logs = EventAccumulator(str(run / "puzzles"))
    logs.Reload()
    assert [event.step for event in logs.Scalars("puzzles/solved")] == [5, 15]


def test_puzzles_preserve_pgn_history_for_marked_network_adoption(tmp_path: Path) -> None:
    # A PGN with one full repetition cycle before the puzzle's opponent move.
    csv_path = tmp_path / "rep-puzzle.csv"
    pgn = "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6"
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"):
        board.push_uci(uci)
    fen = board.fen()
    csv_path.write_text(
        f"PuzzleId,Rating,PGN,Solution,FEN,Moves\nrep1,1000,{pgn},Ng8,{fen},f3g1 f6g8\n"
    )
    [puzzle] = read_puzzles(csv_path)

    settings = Settings.from_dict(
        {
            "game": "chess-marks",
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
                "rule_features": ["attacks", "pins", "moves", "counts", "material"],
            },
        }
    )
    torch.manual_seed(0)
    net = build_network(settings).eval()
    seen_marks: list[float] = []
    seen_rep_scalar: list[float] = []

    def inspecting_player(position: ChessPosition) -> chess.Move:
        adopted = net.adopt(position)
        planes = adopted.input_planes()
        seen_marks.append(float(planes.planes[23:25].max()))
        seen_rep_scalar.append(float(planes.scalars[4]))
        return chess.Move.from_uci("f6g8")

    assert solves(puzzle, inspecting_player)
    assert seen_marks == [1.0]
    assert seen_rep_scalar == [1.0]
