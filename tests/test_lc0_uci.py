import importlib.util
import io
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

spec = importlib.util.spec_from_file_location(
    "lc0_uci", Path(__file__).parent.parent / "scripts" / "lc0_uci.py"
)
lc0_uci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc0_uci)
label = lc0_uci.lc0

MOVES = [
    "e2e4",
    "c7c5",
    "g1f3",
    "d7d6",
    "d2d4",
    "c5d4",
    "f3d4",
    "g8f6",
    "b1c3",
    "a7a6",
    "f1e2",
    "e7e5",
]


def test_the_move_is_the_top_legal_move_of_the_policy_whatever_illegal_moves_score():
    board = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 0 8")
    policy = np.zeros(1858)
    policy[label.lc0_index(board, chess.Move.from_uci("e8g8"))] = 5.0
    illegal = label.LC0_INDEX["a1a8"]
    assert illegal not in {label.lc0_index(board, m) for m in board.legal_moves}
    policy[illegal] = 9.0
    assert lc0_uci.top_move(board, policy) == chess.Move.from_uci("e8g8")


def test_from_the_start_the_input_is_the_labellers_with_the_games_history():
    game = chess.pgn.Game()
    node = game
    for uci in MOVES:
        node = node.add_variation(chess.Move.from_uci(uci))
    rows = label.encode_game(str(game))
    moves = [chess.Move.from_uci(u) for u in MOVES]
    for ply in range(len(MOVES) + 1):
        masks, rule50, board = lc0_uci.encode(chess.Board(), moves[:ply])
        assert masks == rows["masks"][ply] and rule50 == rows["rule50"][ply]
        assert board.fen().encode() == rows["fens"][ply]


def test_a_fen_root_with_no_moves_is_the_labellers_fen_input():
    fen = "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"
    masks, rule50, _ = lc0_uci.encode(chess.Board(fen), [])
    rows = label.encode_fen(fen, "")
    assert masks == rows["masks"][0] and rule50 == rows["rule50"][0]


def test_after_moves_from_a_fen_root_the_older_planes_are_copies_of_the_root():
    root = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    moves = [chess.Move.from_uci(u) for u in ("f1b5", "g8f6")]
    masks, _, _ = lc0_uci.encode(root, moves)
    oldest = masks[2 * 13 : 3 * 13]
    assert all(masks[i * 13 : i * 13 + 13] == oldest for i in range(3, 8))


class FakeNetwork:
    def __init__(self, model, device):
        pass

    def policy(self, root, moves):
        _, _, board = lc0_uci.encode(root, moves)
        policy = np.zeros(1858)
        for i, move in enumerate(sorted(board.legal_moves, key=lambda m: m.uci())):
            policy[label.lc0_index(board, move)] = i
        return policy, board


def test_the_uci_engine_answers_go_with_the_policys_top_move(monkeypatch, capsys):
    monkeypatch.setattr(lc0_uci, "Network", FakeNetwork)
    commands = "uci\nisready\nposition startpos moves e2e4 e7e5\ngo nodes 40000\nquit\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(commands))
    lc0_uci.uci(lc0_uci.argparse.Namespace(model="net.onnx", device="cpu"))
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    best = max(board.legal_moves, key=lambda m: m.uci())
    assert capsys.readouterr().out.splitlines()[-1] == f"bestmove {best.uci()}"


class _Out:
    def __init__(self, name):
        self.name = name


class _ValueHeadSession:
    def __init__(self, policy):
        self._policy = policy

    def get_inputs(self):
        return [_Out("/input/planes")]

    def get_outputs(self):
        return [_Out("/output/policy"), _Out("/output/value")]

    def run(self, names, feeds):
        outputs = {"/output/policy": self._policy[None], "/output/value": np.zeros((1, 1))}
        return [outputs[n] for n in (names or outputs)]


def test_a_network_with_a_single_value_output_and_no_wdl_still_plays_its_top_move():
    board = chess.Board()
    policy = np.zeros(1858, np.float32)
    policy[label.lc0_index(board, chess.Move.from_uci("g1f3"))] = 3.0
    net = lc0_uci.Network.__new__(lc0_uci.Network)
    net.session = _ValueHeadSession(policy)
    logits, played_from = net.policy(board, [])
    assert lc0_uci.top_move(played_from, logits) == chess.Move.from_uci("g1f3")
