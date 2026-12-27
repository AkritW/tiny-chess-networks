"""Small CPU exercises of the release training path, including a mid-prune resume."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_chess.games import make_game
from tiny_chess.network import encode
from tiny_chess.training.checkpoints import build_network, load_checkpoint
from tiny_chess.training.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("distill_teacher")


@pytest.fixture
def labeler(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("lc0_teacher_label")


def shard(labeler, path, marks=False):
    game = '[Event "test"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 1/2-1/2\n'
    rows = labeler.encode_game(game, with_marks=True) if marks else labeler.encode_game(game)
    n = len(rows["fens"])
    logits = np.random.default_rng(19).normal(size=(n, 1858))
    data = labeler.Shard()
    data.add(rows, np.zeros(n, np.int32), logits, np.zeros((n, 3)), None)
    data.write(path / "shard-0000", {"positions": n})
    return rows


def test_mark_shards_use_pre_move_history_and_include_rep_for_controls(trainer, labeler, tmp_path):
    rows = shard(labeler, tmp_path, True)
    assert rows["ply"] == [3, 4, 5, 6, 7]
    data = trainer.shards(tmp_path, with_marks=True)
    marks = data[0]["marks"]
    assert marks.shape == (5, 2, 8, 8)
    assert marks.max(axis=(1, 2, 3)).tolist() == [1, 1, 1, 1, 2]
    np.testing.assert_array_equal(data[0]["rep"], [0, 1, 1, 1, 1])
    x, *_ = trainer.encode_rows(trainer.shards(tmp_path), [(0, 4)], 2.0)
    assert x[0, 14 * 64 + 4] == 1


@pytest.mark.parametrize(
    ("tier", "width", "heads", "cap"),
    [
        ("5k", 24, 12, 5000),
        ("8k", 40, 20, 8499),
        ("16k", 72, 36, 16498),
        ("123k", 216, 12, 123204),
        ("979k", 640, 80, 978570),
    ],
)
def test_pruned_release_recipe(trainer, tier, width, heads, cap):
    args = trainer.parse_args(
        ["--teacher", "teacher", "--out", "run", "--recipe", tier + "-pruned"]
    )
    s = Settings.from_file(args.network_from).network
    assert (s.d_model, s.heads, s.value_hidden, s.loop_dynamics) == (width, heads, 0, "momentum")
    assert args.prune_to == cap and args.optimizer == "muon" and args.value_weight == 0
    assert args.prune_rule == "global-rms" and args.prune_regrow
    assert args.prune_offset_bias and args.prune_mask_grad
    large = tier in ("123k", "979k")
    assert (args.steps, args.prune_start, args.prune_end, args.prune_every) == (
        (468000, 8000, 300000, 4000) if large else (234000, 4000, 150000, 2000)
    )
    assert args.compile == large
    assert args.precision == ("bf16" if large else "fp32")
    mark = trainer.parse_args(
        [
            "--teacher",
            "teacher",
            "--out",
            "run",
            "--recipe",
            tier + "-marks",
            "--init-from",
            "base.pt",
            "--mix",
            "train",
            "--mix-heldout",
            "heldout",
        ]
    )
    assert mark.prune_to == cap and mark.add_marks and not mark.prune_regrow
    assert (mark.steps, mark.mix_share, mark.lr, mark.warmup, mark.seed) == (
        15000,
        0.15,
        0.002,
        500,
        0,
    )
    assert (mark.prune_start, mark.prune_end, mark.prune_every) == (500, 6000, 500)
    assert (
        mark.min_active_per_reopened_col
        == {
            "5k": 8,
            "8k": 12,
            "16k": 16,
            "123k": 16,
            "979k": 16,
        }[tier]
    )
    assert mark.split_batch == (8 if tier == "123k" else 1)
    assert mark.precision == ("bf16" if tier == "979k" else "fp32")
    assert mark.compile == (tier == "979k")


def test_config_only_bootstrap_and_resume(trainer, labeler, tmp_path):
    teacher = tmp_path / "teacher"
    shard(labeler, teacher)
    common = [
        "--teacher",
        str(teacher),
        "--device",
        "cpu",
        "--workers",
        "0",
        "--batch",
        "4",
        "--steps",
        "6",
        "--heldout",
        "2",
        "--warmup",
        "1",
        "--resume-every",
        "1",
        "--prune-start",
        "1",
        "--prune-every",
        "1",
        "--prune-end",
        "5",
    ]
    opts = [*common, "--recipe", "5k-pruned"]
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    # Multi-threaded CPU backward for offset_bias[:, offsets] uses nondeterministic
    # scatter-add reduction order (~1 ULP), which flips borderline RigL topk ties.
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        trainer.main([*opts, "--out", str(full)])
        trainer.main([*opts, "--out", str(resumed), "--stop-after", "3"])
        trainer.main([*opts, "--out", str(resumed), "--resume"])
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)
    a, b = (torch.load(p / "resume.pt", weights_only=True) for p in (full, resumed))
    assert a["step"] == b["step"] == 6
    for key, value in a["network"].items():
        assert torch.equal(value, b["network"][key]), key
    for x, y in zip(a["masks"], b["masks"], strict=True):
        assert torch.equal(x, y)
    assert sum(t.count_nonzero().item() for t in a["network"].values()) <= 5000
    ckpt = full / "checkpoints/iteration-000006.pt"
    base = load_checkpoint(ckpt)
    marked_settings, marked = trainer.add_marks(base)
    pos = make_game("chess").initial_position()
    with torch.no_grad():
        before = base.network.forward_arrays(*encode([base.network.adopt(pos)]))[0]
        after = marked.forward_arrays(*encode([marked.adopt(pos)]))[0]
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)
    assert marked_settings.game == "chess-marks"
    assert marked.body.input_layer.weight[:, 23:25].count_nonzero() == 0
    mix, held = tmp_path / "mix", tmp_path / "held"
    shard(labeler, mix, True)
    shard(labeler, held, True)
    out = tmp_path / "marks"
    trainer.main(
        [
            *common,
            "--recipe",
            "5k-marks",
            "--init-from",
            str(ckpt),
            "--mix",
            str(mix),
            "--mix-heldout",
            str(held),
            "--out",
            str(out),
        ]
    )
    trained = load_checkpoint(out / "checkpoints/iteration-000006.pt")
    assert trained.settings.game == "chess-marks"
    assert json.loads((out / "log.jsonl").read_text().splitlines()[-1])["mix_heldout_top1"] >= 0
    saved = torch.load(out / "resume.pt", weights_only=True)
    assert sum(t.count_nonzero().item() for t in saved["network"].values()) <= 5000
    assert (
        min(
            saved["masks"][next(i for i, m in enumerate(saved["masks"]) if m.shape == (24, 37))][
                :, [23, 24, 29]
            ].sum(0)
        )
        >= 8
    )


def test_config_only_does_not_require_template(trainer, labeler, tmp_path):
    shard(labeler, tmp_path)
    out = tmp_path / "fresh"
    trainer.main(
        [
            "--teacher",
            str(tmp_path),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--network-from",
            str(ROOT / "configs/release/16k-pruned.toml"),
            "--value-weight",
            "0",
            "--steps",
            "1",
            "--batch",
            "2",
            "--heldout",
            "2",
            "--workers",
            "0",
        ]
    )
    assert (out / "checkpoints/iteration-000001.pt").exists()


def test_gradient_regrowth_swaps_dead_weights_before_final_mask(trainer):
    net = torch.nn.Linear(20, 10, bias=False)
    p = trainer.Pruner(net, 100, 0, 10, 1, False, rule="global-rms", regrow=True)
    p.prune_globally(100)
    before = p.masks[0].clone()
    net.weight.grad = (~before).float()
    p.capture_grads()
    p.mask_grads()
    assert net.weight.grad.count_nonzero() == 0
    p.after_step(1)
    assert p.masks[0].sum() == 100
    assert (p.masks[0] & ~before).any()
    assert not p.will_regrow(10)


def test_all_release_configs_keep_two_ply_openings():
    expected_rule_features = ["attacks", "pins", "moves", "counts", "material"]
    expected = {
        "5k-dense.toml": (4_982, 0, "none", "later_passes", "momentum"),
        "5k-pruned.toml": (14_150, 0, "none", "later_passes", "momentum"),
        "8k-plain.toml": (8_482, 0, "none", "every_pass", "none"),
        "8k-dense.toml": (8_482, 0, "none", "later_passes", "momentum"),
        "8k-pruned.toml": (31_150, 0, "none", "later_passes", "momentum"),
        "16k-pruned.toml": (83_582, 0, "none", "later_passes", "momentum"),
        "123k-pruned.toml": (608_720, 0, "shared", "later_passes", "momentum"),
        "979k-dense.toml": (960_234, 64, "shared", "later_passes", "momentum"),
        "979k-pruned.toml": (5_064_490, 0, "shared", "later_passes", "momentum"),
    }
    paths = sorted((ROOT / "configs/release").glob("*.toml"))
    assert [p.name for p in paths] == sorted(expected)
    for path in paths:
        settings = Settings.from_file(path)
        evaluation = settings.evaluation
        assert (evaluation.games, evaluation.opening_moves, evaluation.compute_cap) == (200, 2, 0)
        assert settings.network.rule_features == expected_rule_features
        params = sum(p.numel() for p in build_network(settings).parameters())
        assert (
            params,
            settings.network.value_hidden,
            settings.network.relative_keys,
            settings.network.loop_signal,
            settings.network.loop_dynamics,
        ) == expected[path.name], path.name


def test_mark_training_uses_only_selected_premove_positions(labeler):
    pgn = '[Event "sample"]\n[MarkPlies "4 6"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 *\n'
    assert labeler.encode_game(pgn, with_marks=True)["ply"] == [4, 6]
    assert labeler.encode_game(pgn.replace('[MarkPlies "4 6"]\n', ""), with_marks=True)["ply"] == [
        3,
        4,
        5,
        6,
    ]


def test_marks_split_excludes_pre_move_histories_and_openings(labeler, tmp_path):
    prep = importlib.import_module("prepare_marks")

    def game(gid, line):
        return (
            f'[Event "Rated Blitz game"]\n[Site "https://lichess.org/{gid}"]\n'
            '[WhiteElo "1750"]\n[BlackElo "1530"]\n[TimeControl "180+0"]\n\n' + line + " *\n\n"
        )

    train = next(f"{i:08}" for i in range(500) if not prep.is_heldout(f"{i:08}"))
    held = next(f"{i:08}" for i in range(500) if prep.is_heldout(f"{i:08}"))
    shared = "1. Nf3 Nf6 2. Ng1 Ng8"
    pgn = tmp_path / "games.pgn"
    pgn.write_text(
        game(held, shared + " 3. Nc3 Nc6 4. Nb1 Nb8")
        + game(train, shared + " 3. Nf3 Nf6 4. Ng1 Ng8")
    )
    output = tmp_path / "source"
    prep.prepare([pgn], output, None)

    def plies(split):
        return labeler.encode_game((output / f"{split}.pgn").read_text(), with_marks=True)["ply"]

    assert plies("train") == [3, 4, 5, 6, 7]
    assert plies("heldout") == [7]
    exclude = tmp_path / "exclude.pgn"
    exclude.write_text('[Event "opening"]\n\n1. Nf3 Nf6 *\n')
    prep.prepare([pgn], tmp_path / "excluded", exclude)
    assert (tmp_path / "excluded/train.pgn").read_text() == ""
