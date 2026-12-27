import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

from tiny_chess.games import make_game
from tiny_chess.games.chess import (
    Chess,
    RuleChess,
    RuleChessMarks,
    RuleMarkedChessPosition,
    rule_mask,
)
from tiny_chess.network import encode, raw_play_move
from tiny_chess.training.checkpoints import build_network, load_checkpoint, save_checkpoint
from tiny_chess.training.settings import NetworkSettings, Settings

RULES_5 = ("attacks", "pins", "moves", "counts", "material")


def _play_moves(pos, ucis: list[str]):
    for u in ucis:
        pos = pos.play(chess.Move.from_uci(u))
    return pos


def test_make_game_rule_chess_marks_shapes():
    g = make_game("chess-marks", RULES_5)
    assert isinstance(g, RuleChessMarks)
    assert g.name == "chess-marks"
    assert g.plane_shape == (25, 8, 8)
    assert g.scalar_count == 12

    with pytest.raises(ValueError, match="chess game"):
        make_game("unknown", RULES_5)


def test_rule_marked_planes_and_adopt_match_history():
    plain_game = Chess()
    rule_game = RuleChess(RULES_5)
    rm_game = make_game("chess-marks", RULES_5)

    cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]
    seq = [*cycle, "g1f3", "g8f6", "f3g1"]

    p_plain = _play_moves(plain_game.initial_position(), seq)
    p_rule = _play_moves(rule_game.initial_position(), seq)
    p_rm = _play_moves(rm_game.initial_position(), seq)

    assert isinstance(p_rm, RuleMarkedChessPosition)
    inp_rule = p_rule.input_planes()
    inp_rm = p_rm.input_planes()

    assert inp_rm.planes.shape == (25, 8, 8)
    np.testing.assert_array_equal(inp_rm.planes[:23], inp_rule.planes)
    np.testing.assert_array_equal(inp_rm.planes[23:25], p_plain.repetition_marks())
    np.testing.assert_array_equal(inp_rm.scalars, inp_rule.scalars)
    assert inp_rm.scalars[4] == 1.0
    assert float(inp_rm.planes[23:25].max()) == 1.0

    adopted = rm_game.adopt(p_plain)
    assert isinstance(adopted, RuleMarkedChessPosition)
    inp_adopted = adopted.input_planes()
    np.testing.assert_array_equal(inp_adopted.planes, inp_rm.planes)
    np.testing.assert_array_equal(inp_adopted.scalars, inp_rm.scalars)


def test_distill_encode_rows_overlays_last_two_planes_and_rep_scalar(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "distill_teacher", Path(__file__).resolve().parents[1] / "scripts" / "distill_teacher.py"
    )
    assert spec is not None and spec.loader is not None
    dt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dt)

    shard_dir = tmp_path / "shard-0000"
    shard_dir.mkdir()
    pos = Chess().initial_position()
    fen = pos.fen
    legal = pos.legal_moves()
    inv = {int(v): k for k, v in enumerate(dt.TABLES[0]) if v >= 0}
    codes = np.array([inv[pos.move_to_index(m)] for m in legal], dtype=np.int16)
    logits = np.zeros(len(codes), dtype=np.float32)

    fens = np.array([fen.encode(), fen.encode()])
    starts = np.array([0, len(codes), 2 * len(codes)], dtype=np.int64)
    moves = np.concatenate([codes, codes])
    all_logits = np.concatenate([logits, logits])
    wdl = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], dtype=np.float32)
    marks_arr = np.zeros((2, 2, 8, 8), dtype=np.uint8)
    marks_arr[0, 0, 0, 6] = 1
    marks_arr[1, 1, 2, 5] = 2
    rep_arr = np.array([0, 1], dtype=np.uint8)

    np.save(shard_dir / "fens.npy", fens)
    np.save(shard_dir / "starts.npy", starts)
    np.save(shard_dir / "moves.npy", moves)
    np.save(shard_dir / "logits.npy", all_logits)
    np.save(shard_dir / "wdl.npy", wdl)
    np.save(shard_dir / "marks.npy", marks_arr)
    np.save(shard_dir / "rep.npy", rep_arr)
    (shard_dir / "info.json").write_text('{"positions": 2}\n')

    loaded = dt.shards(tmp_path, with_marks=True)
    assert "marks" in loaded[0] and "rep" in loaded[0]

    feat = rule_mask(RULES_5)
    inputs, _masks, _targets, _values, _tops = dt.encode_rows(
        loaded, [(0, 0), (0, 1)], temperature=2.0, features=feat, marks=True
    )
    arr = inputs.numpy()
    assert arr.shape == (2, 25 * 64 + 12)

    ref_inputs, _ = encode([RuleMarkedChessPosition.from_fen(fen, feat)])
    np.testing.assert_array_equal(arr[0, : 23 * 64], ref_inputs[0, : 23 * 64])
    np.testing.assert_array_equal(arr[1, : 23 * 64], ref_inputs[0, : 23 * 64])

    m0 = arr[0, 23 * 64 : 25 * 64].reshape(2, 8, 8)
    m1 = arr[1, 23 * 64 : 25 * 64].reshape(2, 8, 8)
    assert m0[0, 0, 6] == pytest.approx(0.5)
    assert m1[1, 2, 5] == pytest.approx(1.0)

    assert arr[0, 25 * 64 + 4] == pytest.approx(0.0)
    assert arr[1, 25 * 64 + 4] == pytest.approx(1.0)


def test_distill_teacher_end_to_end_rule_chess_marks(tmp_path: Path):
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "distill_teacher", root / "scripts" / "distill_teacher.py"
    )
    assert spec is not None and spec.loader is not None
    dt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dt)

    teacher = tmp_path / "teacher"
    shard = teacher / "shard-0000"
    shard.mkdir(parents=True)
    pos = Chess().initial_position()
    fen = pos.fen
    legal = pos.legal_moves()
    inv = {int(v): k for k, v in enumerate(dt.TABLES[0]) if v >= 0}
    codes = np.array([inv[pos.move_to_index(m)] for m in legal], dtype=np.int16)
    n = 16
    np.save(shard / "fens.npy", np.array([fen.encode()] * n))
    np.save(shard / "starts.npy", np.arange(0, (n + 1) * len(codes), len(codes), dtype=np.int64))
    np.save(shard / "moves.npy", np.tile(codes, n))
    np.save(shard / "logits.npy", np.zeros(n * len(codes), dtype=np.float32))
    np.save(shard / "wdl.npy", np.tile(np.array([0.4, 0.3, 0.3], dtype=np.float32), (n, 1)))
    marks_arr = np.zeros((n, 2, 8, 8), dtype=np.uint8)
    marks_arr[:, 0, 0, 1] = 2
    np.save(shard / "marks.npy", marks_arr)
    np.save(shard / "rep.npy", np.ones(n, dtype=np.uint8))
    (shard / "info.json").write_text(f'{{"positions": {n}}}\n')

    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        'game = "chess-marks"\n'
        "seed = 0\n"
        'device = "cpu"\n\n'
        "[network]\n"
        'body = "square_transformer"\n'
        "d_model = 12\n"
        "heads = 2\n"
        "blocks = 1\n"
        "loops = 2\n"
        'loop_signal = "later_passes"\n'
        "ffn_hidden = 16\n"
        "value_hidden = 8\n"
        'relative_keys = "shared"\n'
        'policy_head = "attention"\n'
        'rule_features = ["attacks", "pins", "moves", "counts", "material"]\n'
    )

    like_s = Settings(
        game="chess-marks",
        network=NetworkSettings(
            body="square_transformer",
            d_model=12,
            heads=2,
            blocks=1,
            loops=2,
            loop_signal="later_passes",
            ffn_hidden=16,
            value_hidden=8,
            relative_keys="shared",
            policy_head="attention",
            rule_features=RULES_5,
        ),
    )
    like_net = build_network(like_s)
    like_ckpt = save_checkpoint(tmp_path / "like", 0, like_s, like_net)

    out = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "distill_teacher.py"),
            "--teacher",
            str(teacher),
            "--heldout",
            "4",
            "--like",
            str(like_ckpt),
            "--network-from",
            str(cfg),
            "--out",
            str(out),
            "--steps",
            "2",
            "--batch",
            "4",
            "--eval-interval",
            "2",
            "--warmup",
            "1",
            "--workers",
            "1",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout

    ckpt = load_checkpoint(out / "checkpoints" / "iteration-000002.pt")
    assert ckpt.settings.game == "chess-marks"
    assert tuple(ckpt.settings.network.rule_features) == RULES_5
    plain = _play_moves(Chess().initial_position(), ["g1f3", "g8f6", "f3g1", "f6g8"])
    move = raw_play_move(ckpt.network, plain)
    assert move in plain.legal_moves()
