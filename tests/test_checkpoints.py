from pathlib import Path

import torch

from tiny_chess.training.checkpoints import (
    best_iteration,
    build_network,
    checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from tiny_chess.training.settings import Settings


def _save_dummy_checkpoints(run: Path, iterations: tuple[int, ...]) -> None:
    settings = Settings.from_dict(
        {
            "game": "chess",
            "network": {"d_model": 8, "heads": 2, "blocks": 1, "ffn_mult": 2, "value_hidden": 0},
        }
    )
    torch.manual_seed(0)
    net = build_network(settings)
    for iteration in iterations:
        save_checkpoint(run, iteration, settings, net)


def test_best_iteration_defaults_to_latest_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "distilled"
    _save_dummy_checkpoints(run, (500, 15000))
    assert best_iteration(run) == 15000


def test_best_iteration_returns_zero_for_empty_run(tmp_path: Path) -> None:
    assert best_iteration(tmp_path / "missing") == 0


def test_saved_checkpoint_loads_with_weights_only(tmp_path: Path) -> None:
    run = tmp_path / "weights-only"
    _save_dummy_checkpoints(run, (10,))
    ckpt = load_checkpoint(checkpoint_path(run, 10))
    assert ckpt.iteration == 10
    assert ckpt.settings.game == "chess"
