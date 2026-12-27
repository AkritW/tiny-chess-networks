import importlib.util
import io
import json
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))  # the run's spawned workers import the module by name
spec = importlib.util.spec_from_file_location("round_robin", SCRIPTS / "round_robin.py")
rr = importlib.util.module_from_spec(spec)
sys.modules["round_robin"] = rr
spec.loader.exec_module(rr)

OPENINGS = """[Event "?"]
[Result "*"]

1. e4 e5 *

[Event "?"]
[Result "*"]

1. d4 d5 2. c4 *

[Event "?"]
[Result "*"]

1. Nf3 *

[Event "?"]
[Result "*"]

1. c4 e5 2. Nc3 *
"""

FIRST_LEGAL = """
import sys, chess
board = chess.Board()
log = open(sys.argv[1], "a") if len(sys.argv) > 1 else None
for line in sys.stdin:
    line = line.strip()
    if log:
        log.write(line + "\\n"); log.flush()
    if line == "uci":
        print("id name first\\nuciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position"):
        w = line.split()
        board = chess.Board()
        for m in w[w.index("moves") + 1:] if "moves" in w else []:
            board.push_uci(m)
    elif line.startswith("go"):
        print("bestmove " + sorted(m.uci() for m in board.legal_moves)[0], flush=True)
    elif line == "quit":
        break
"""


class Scripted:
    def __init__(self, moves: list[str]) -> None:
        self.moves = iter(moves)

    def move(self, board, position, game):
        return chess.Move.from_uci(next(self.moves))


def test_the_openings_are_the_scripts_choice_with_no_repeats():
    chosen = rr.choose_openings(3234, 200)
    expected = np.random.default_rng(seed=1).choice(np.arange(3234), size=200, replace=False)
    assert chosen == [int(i) for i in expected]
    assert len(set(chosen)) == 200


def test_an_openings_file_gives_each_games_main_line(tmp_path):
    path = tmp_path / "eco.pgn"
    path.write_text(OPENINGS)
    lines = rr.read_openings(path)
    assert [[m.uci() for m in line] for line in lines] == [
        ["e2e4", "e7e5"],
        ["d2d4", "d7d5", "c2c4"],
        ["g1f3"],
        ["c2c4", "e7e5", "b1c3"],
    ]


def test_every_pair_plays_its_first_half_before_any_pair_starts_its_second():
    games = rr.schedule(["a", "b", "c"], openings=4, halves=2)
    assert len(games) == 3 * 4 * 2
    halves = [g.half for g in games]
    assert halves == sorted(halves)
    first = [g for g in games if g.half == 0]
    assert {g.opening for g in first} == {0, 1}
    for a, b in [("a", "b"), ("a", "c"), ("b", "c")]:
        pair = [(g.white, g.opening) for g in games if {g.white, g.black} == {a, b}]
        assert sorted(pair) == sorted((w, k) for k in range(4) for w in (a, b))
    assert len({g.key for g in games}) == len(games)


def test_a_player_given_opponents_plays_only_them_and_every_other_pair_is_unchanged():
    players = ["a", "b", "c", "d"]
    games = rr.schedule(players, openings=4, halves=2, opponents={"d": {"a", "c"}})
    pairs = {frozenset((g.white, g.black)) for g in games}
    assert pairs == {
        frozenset(p) for p in [("a", "b"), ("a", "c"), ("b", "c"), ("a", "d"), ("c", "d")]
    }
    unlimited = rr.schedule(players[:3], openings=4, halves=2)
    assert [g for g in games if "d" not in (g.white, g.black)] == unlimited
    assert len(games) == 5 * 4 * 2


def test_limited_openings_cut_only_the_limited_players_pairs_and_keep_every_key():
    players = ["a", "b", "c", "d"]
    full = rr.schedule(players, openings=8, halves=2, opponents={"d": {"a", "c"}})
    cut = rr.schedule(
        players, openings=8, halves=2, opponents={"d": {"a", "c"}}, limited_openings=2
    )
    assert [g for g in cut if "d" not in (g.white, g.black)] == [
        g for g in full if "d" not in (g.white, g.black)
    ]
    limited = [g for g in cut if "d" in (g.white, g.black)]
    assert {g.opening for g in limited} == {0, 1}
    assert len(limited) == 2 * 2 * 2
    assert {g.key for g in limited} <= {g.key for g in full}
    assert sum(g.white == "d" for g in limited) == sum(g.black == "d" for g in limited)


def test_opponents_naming_an_unknown_player_is_refused(tmp_path):
    roster = tmp_path / "players.json"
    roster.write_text(json.dumps({"a": {"uci": "x"}, "b": {"uci": "x"}}))
    with pytest.raises(SystemExit):
        rr.main(["--players", str(roster), "--openings", str(tmp_path / "none.pgn"),
                 "--out", str(tmp_path / "out"), "--opponents", "a=z"])  # fmt: skip


def test_a_game_ends_at_mate_with_the_winner_scored():
    white = Scripted(["f1c4", "d1h5", "h5f7"])
    black = Scripted(["b8c6", "g8f6"])
    opening = [chess.Move.from_uci(m) for m in ["e2e4", "e7e5"]]
    board, position = rr.play_game(white, black, opening, object())
    assert rr.result_of(board, position) == "1-0"
    assert str(position.ending()) == "checkmate"
    assert [m.uci() for m in board.move_stack[:2]] == ["e2e4", "e7e5"]


def test_a_game_ends_at_the_third_repetition_as_a_draw_with_no_other_cut_off():
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    white = Scripted(shuffle[0::2])
    black = Scripted(shuffle[1::2])
    board, position = rr.play_game(white, black, [], object())
    assert board.ply() == 8
    assert rr.result_of(board, position) == "1/2-1/2"
    assert str(position.ending()) == "repetition"


def test_an_illegal_move_fails_the_game():
    with pytest.raises(rr.GameError):
        rr.play_game(Scripted(["e2e5"]), Scripted([]), [], object())


def run_main(tmp_path, players, *extra):
    openings = tmp_path / "eco.pgn"
    openings.write_text(OPENINGS)
    roster = tmp_path / "players.json"
    roster.write_text(json.dumps(players))
    out = tmp_path / "out"
    code = rr.main(["--players", str(roster), "--openings", str(openings), "--out", str(out),
                    "--openings-used", "4", "--jobs", "2", "--chunk", "3", *extra])  # fmt: skip
    return code, out


def engine(tmp_path, name: str) -> str:
    script = tmp_path / "first_legal.py"
    script.write_text(FIRST_LEGAL)
    return f"{sys.executable} -I {script} {tmp_path / (name + '.log')}"


@pytest.mark.slow
def test_a_run_plays_every_game_once_to_its_end_sends_the_whole_game_and_resumes(tmp_path):
    players = {n: {"uci": engine(tmp_path, n)} for n in ("p", "q", "r")}
    code, out = run_main(tmp_path, players)
    assert code == 0
    assert (out / "half-1.done").exists() and (out / "half-2.done").exists()
    done = [json.loads(line) for line in (out / "done.jsonl").open()]
    assert len(done) == 3 * 4 * 2 == len({d["key"] for d in done})
    assert [d["half"] for d in done] == sorted(d["half"] for d in done)
    pgn = io.StringIO((out / "games.pgn").read_text())
    chosen = json.loads((out / "run.json").read_text())["chosen"]
    lines = rr.read_openings(tmp_path / "eco.pgn")
    n = 0
    while (game := chess.pgn.read_game(pgn)) is not None:
        n += 1
        board = game.end().board()
        assert board.is_game_over(claim_draw=True) or board.halfmove_clock >= 100
        assert game.headers["Result"] == rr.result_of(board, _ours(game))
        opening = lines[chosen[int(game.headers["Round"])]]
        assert list(game.mainline_moves())[: len(opening)] == opening
    assert n == 24
    sent = (tmp_path / "p.log").read_text().splitlines()
    assert any(s.startswith("position startpos moves ") for s in sent)
    assert "ucinewgame" in sent
    assert not any(s.startswith("position fen") for s in sent)
    code, out = run_main(tmp_path, players)
    assert code == 0
    assert sum(1 for _ in (out / "done.jsonl").open()) == 24


@pytest.mark.slow
def test_play_halves_stops_after_the_first_half_and_a_later_start_plays_the_second(tmp_path):
    players = {n: {"uci": engine(tmp_path, n)} for n in ("p", "q")}
    code, out = run_main(tmp_path, players, "--play-halves", "1")
    assert code == 0
    assert (out / "half-1.done").exists() and not (out / "half-2.done").exists()
    done = [json.loads(line) for line in (out / "done.jsonl").open()]
    assert len(done) == 4 and {d["half"] for d in done} == {0}
    assert json.loads((out / "run.json").read_text())["halves"] == 2
    code, out = run_main(tmp_path, players)
    assert code == 0 and (out / "half-2.done").exists()
    assert sum(1 for _ in (out / "done.jsonl").open()) == 8


def _ours(game):
    from tiny_chess.games.chess import ChessPosition

    position = ChessPosition()
    for move in game.mainline_moves():
        position = position.play(move)
    return position


@pytest.mark.slow
def test_a_player_that_crashes_is_recorded_as_failed_games_and_the_run_stops(tmp_path):
    players = {"p": {"uci": engine(tmp_path, "p")}, "broken": {"uci": "false"}}
    code, out = run_main(tmp_path, players)
    assert code == 1
    failures = [json.loads(line) for line in (out / "failures.jsonl").open()]
    assert failures and all("broken" in f["key"] for f in failures)
    assert not (out / "half-1.done").exists()


elo_spec = importlib.util.spec_from_file_location("round_robin_elo", SCRIPTS / "round_robin_elo.py")
rr_elo = importlib.util.module_from_spec(elo_spec)
elo_spec.loader.exec_module(rr_elo)

BAYESELO_SESSION = """ResultSet>ResultSet>ResultSet-EloRating>00:00:00,00
ResultSet-EloRating>ResultSet-EloRating>Rank Name   Elo    +    - games score oppo. draws
   1 A     2457   35   32   200   80%  2212   15%
   2 B     2292   30   30   200   50%  2295   17%
   3 C     2132   32   35   200   21%  2375   14%
ResultSet-EloRating>ResultSet>300 game(s) loaded, 0 game(s) with unknown result ignored.
"""


def test_the_ratings_are_read_from_bayeselos_table_after_its_prompts():
    ratings = rr_elo.parse_ratings(BAYESELO_SESSION)
    assert list(ratings) == ["A", "B", "C"]
    assert ratings["B"] == {"elo": 2292, "plus": 30, "minus": 30, "games": 200,
                            "score": "50%", "draws": "17%"}  # fmt: skip


def test_bayeselo_is_given_the_papers_commands_then_the_anchor_shift():
    text = rr_elo.commands(Path("g.pgn"), "T82", 2292)
    assert text.splitlines()[:6] == ["readpgn g.pgn", "elo", "mm", "exactdist",
                                     "offset 2292 T82", "ratings"]  # fmt: skip


def bayeselo() -> str:
    import shutil

    found = shutil.which("bayeselo") or str(Path.home() / "bayeselo/src/BayesElo/bayeselo")
    if not Path(found).exists():
        pytest.skip("no BayesElo built")
    return found


def test_bayeselo_rates_a_round_robin_with_the_anchor_at_its_rating(tmp_path):
    games = []
    for white, black, result, n in [("A", "B", "1-0", 30), ("B", "A", "0-1", 30),
                                    ("A", "B", "1/2-1/2", 20), ("B", "C", "1-0", 40),
                                    ("C", "B", "1/2-1/2", 40), ("A", "C", "1-0", 40)]:  # fmt: skip
        games += [
            f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n\n1. e4 {result}\n'
        ] * n
    pgn = tmp_path / "games.pgn"
    pgn.write_text("\n".join(games))
    out = tmp_path / "elo"
    assert rr_elo.main(["--bayeselo", bayeselo(), "--pgn", str(pgn), "--anchor", "B",
                        "--anchor-elo", "2292", "--out", str(out)]) == 0  # fmt: skip
    ratings = json.loads(out.with_suffix(".json").read_text())
    assert ratings["B"]["elo"] == 2292
    assert ratings["A"]["elo"] > ratings["B"]["elo"] > ratings["C"]["elo"]
    assert ratings["A"]["games"] == 120


def _write_tiny_checkpoint(path: Path, seed: int) -> Path:
    import torch

    from tiny_chess.training.checkpoints import FORMAT_VERSION, build_network
    from tiny_chess.training.settings import NetworkSettings, Settings

    torch.manual_seed(seed)
    settings = Settings(
        game="chess",
        network=NetworkSettings(d_model=8, heads=2, blocks=1, ffn_mult=2, value_hidden=0),
    )
    network = build_network(settings)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "iteration": seed,
            "settings": settings.to_dict(),
            "network": {k: v.cpu() for k, v in network.state_dict().items()},
        },
        path,
    )
    return path


def _run_small(tmp_path: Path, players: dict, openings_text: str, *extra: str):
    openings = tmp_path / "small.pgn"
    openings.write_text(openings_text)
    roster = tmp_path / "players.json"
    roster.write_text(json.dumps(players))
    out = tmp_path / "out"
    code = rr.main([
        "--players", str(roster),
        "--openings", str(openings),
        "--out", str(out),
        "--openings-used", "1",
        "--halves", "1",
        "--jobs", "1",
        "--chunk", "1",
        *extra,
    ])  # fmt: skip
    return code, out


def _snapshot_logs(out: Path) -> dict[str, bytes]:
    return {
        name: (out / name).read_bytes()
        for name in ("run.json", "done.jsonl", "games.pgn")
        if (out / name).exists()
    }


def test_resume_rejects_modified_opening_at_same_index_without_overwriting_logs(tmp_path, capsys):
    players = {n: {"uci": engine(tmp_path, n)} for n in ("p", "q")}
    code, out = _run_small(tmp_path, players, '[Event "?"]\n[Result "*"]\n\n1. e4 e5 *\n')
    assert code == 0
    before = _snapshot_logs(out)
    capsys.readouterr()

    code, _ = _run_small(tmp_path, players, '[Event "?"]\n[Result "*"]\n\n1. d4 d5 *\n')
    err = capsys.readouterr().err.lower()
    assert code != 0
    assert "opening" in err
    assert _snapshot_logs(out) == before


def test_resume_rejects_changed_checkpoint_contents_at_same_path(tmp_path, capsys):
    ckpt = _write_tiny_checkpoint(tmp_path / "net.pt", seed=1)
    players = {"net": {"checkpoint": str(ckpt)}, "u": {"uci": engine(tmp_path, "u")}}
    opening = '[Event "?"]\n[Result "*"]\n\n1. e4 e5 *\n'
    code, out = _run_small(tmp_path, players, opening)
    assert code == 0
    before = _snapshot_logs(out)
    capsys.readouterr()

    _write_tiny_checkpoint(ckpt, seed=2)
    code, _ = _run_small(tmp_path, players, opening)
    err = capsys.readouterr().err.lower()
    assert code != 0
    assert "net" in err
    assert _snapshot_logs(out) == before


def test_resume_rejects_changed_uci_command_settings(tmp_path, capsys):
    players = {n: {"uci": engine(tmp_path, n)} for n in ("p", "q")}
    opening = '[Event "?"]\n[Result "*"]\n\n1. e4 e5 *\n'
    code, out = _run_small(tmp_path, players, opening)
    assert code == 0
    before = _snapshot_logs(out)
    capsys.readouterr()

    changed = {"p": players["p"], "q": {"uci": engine(tmp_path, "q_v2")}}
    code, _ = _run_small(tmp_path, changed, opening)
    err = capsys.readouterr().err.lower()
    assert code != 0
    assert "q" in err
    assert _snapshot_logs(out) == before


def test_resume_rejects_legacy_run_missing_identity_metadata(tmp_path, capsys):
    players = {n: {"uci": engine(tmp_path, n)} for n in ("p", "q")}
    opening = '[Event "?"]\n[Result "*"]\n\n1. e4 e5 *\n'
    openings = tmp_path / "small.pgn"
    openings.write_text(opening)
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.json").write_text(
        json.dumps(
            {
                "players": players,
                "openings_file": str(openings),
                "openings_in_file": 1,
                "chosen": [0],
                "games": 2,
                "halves": 1,
            },
            indent=1,
        )
        + "\n"
    )
    (out / "done.jsonl").write_text(
        json.dumps(
            {
                "key": "p|q|0",
                "half": 0,
                "result": "1/2-1/2",
                "ending": "repetition",
                "plies": 10,
                "seconds": 0.1,
            }
        )
        + "\n"
    )
    (out / "games.pgn").write_text(
        '[White "p"]\n[Black "q"]\n[Result "1/2-1/2"]\n\n1. e4 e5 1/2-1/2\n\n'
    )
    before = _snapshot_logs(out)

    code, _ = _run_small(tmp_path, players, opening)
    err = capsys.readouterr().err.lower()
    assert code != 0
    assert "legacy" in err or "identity" in err
    assert _snapshot_logs(out) == before


def test_resume_allows_unchanged_inputs_and_extending_roster(tmp_path):
    ckpt = _write_tiny_checkpoint(tmp_path / "net.pt", seed=1)
    players = {"net": {"checkpoint": str(ckpt)}, "u": {"uci": engine(tmp_path, "u")}}
    opening = '[Event "?"]\n[Result "*"]\n\n1. e4 e5 *\n'
    code, out = _run_small(tmp_path, players, opening)
    assert code == 0
    assert sum(1 for _ in (out / "done.jsonl").open()) == 2

    # Safe unchanged resume: no extra games played.
    code, _ = _run_small(tmp_path, players, opening)
    assert code == 0
    assert sum(1 for _ in (out / "done.jsonl").open()) == 2

    # Extending roster with an unrelated new player reuses existing games and plays new pairs.
    extended = {**players, "v": {"uci": engine(tmp_path, "v")}}
    code, _ = _run_small(tmp_path, extended, opening)
    assert code == 0
    done = [json.loads(line) for line in (out / "done.jsonl").open()]
    assert len(done) == 6
    assert len({d["key"] for d in done}) == 6
    pgn = io.StringIO((out / "games.pgn").read_text())
    games = []
    while (game := chess.pgn.read_game(pgn)) is not None:
        games.append(game)
    assert len(games) == 6
