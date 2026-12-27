from dataclasses import dataclass
from pathlib import Path

import torch

from tiny_chess.games import make_game
from tiny_chess.network import Network
from tiny_chess.training.settings import Settings

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Checkpoint:
    iteration: int
    settings: Settings
    network: Network


def checkpoint_dir(run: Path) -> Path:
    return run / "checkpoints"


def checkpoint_path(run: Path, iteration: int) -> Path:
    return checkpoint_dir(run) / f"iteration-{iteration:06d}.pt"


def latest_checkpoint(run: Path) -> Path:
    paths = sorted(checkpoint_dir(run).glob("iteration-*.pt"))
    if not paths:
        raise FileNotFoundError(f"no checkpoints in {run}")
    return paths[-1]


def _checkpoint_iteration(path: Path) -> int | None:
    suffix = path.stem.removeprefix("iteration-")
    return int(suffix) if suffix.isdigit() else None


def best_iteration(run: Path) -> int:
    iterations = [
        it
        for candidate in checkpoint_dir(run).glob("iteration-*.pt")
        if (it := _checkpoint_iteration(candidate)) is not None
    ]
    return max(iterations) if iterations else 0


def build_network(settings: Settings) -> Network:
    network = settings.network
    game = make_game(settings.game, network.rule_features)
    built = Network.square_transformer(
        game,
        d_model=network.d_model,
        heads=network.heads,
        blocks=network.blocks,
        ffn_mult=network.ffn_mult,
        value_hidden=network.value_hidden,
        policy_head=network.policy_head,
        key_size=network.policy_key_size,
        loops=network.loops,
        loop_signal=network.loop_signal,
        relative_keys=network.relative_keys,
        ffn_hidden=network.ffn_hidden,
        attention=network.attention,
        attention_bias=network.attention_bias,
        split_qkv=network.split_qkv,
        input_injection=network.input_injection,
        norm_type=network.norm_type,
        qk_norm=network.qk_norm,
        linear_bias=network.linear_bias,
        input_activation=network.input_activation,
        loop_dynamics=network.loop_dynamics,
    )
    built.temperature = network.policy_temperature
    return built


def save_checkpoint(
    run: Path,
    iteration: int,
    settings: Settings,
    network: Network,
) -> Path:
    path = checkpoint_path(run, iteration)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "iteration": iteration,
            "settings": settings.to_dict(),
            "network": {k: v.cpu() for k, v in network.state_dict().items()},
        },
        path,
    )
    return path


def load_checkpoint(path: Path) -> Checkpoint:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format_version"] != FORMAT_VERSION:
        raise ValueError(f"{path} has checkpoint format {data['format_version']}")
    settings = Settings.from_dict(data["settings"])
    network = build_network(settings)
    network.load_state_dict(data["network"])
    network.eval()
    return Checkpoint(
        iteration=data["iteration"],
        settings=settings,
        network=network,
    )
