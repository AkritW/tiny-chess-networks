import gzip
import json
from pathlib import Path

import chess
import pytest
import torch
from rules_reference import REFERENCE_PATH, replay

from tiny_chess.games.chess import Chess, ChessPosition
from tiny_chess.network import encode, raw_play_move
from tiny_chess.training.checkpoints import (
    build_network,
    checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from tiny_chess.training.settings import Settings

CONFIGS = Path(__file__).parent.parent / "configs" / "release"

RELEASE_CONFIGS = {
    "5k-dense.toml": 4_982,
    "5k-pruned.toml": 14_150,
    "8k-plain.toml": 8_482,
    "8k-dense.toml": 8_482,
    "8k-pruned.toml": 31_150,
    "16k-pruned.toml": 83_582,
    "123k-pruned.toml": 608_720,
    "979k-dense.toml": 960_234,
    "979k-pruned.toml": 5_064_490,
}


def weights(network) -> int:
    return sum(p.numel() for p in network.parameters())


@pytest.mark.parametrize("config", RELEASE_CONFIGS)
def test_each_release_config_matches_its_exact_weight_count(config: str) -> None:
    network = build_network(Settings.from_file(CONFIGS / config))
    assert weights(network) == RELEASE_CONFIGS[config]


def square_transformer(**network) -> Settings:
    return Settings.from_dict(
        {"game": "chess", "network": {"body": "square_transformer"} | network}
    )


def test_square_transformer_32x8_weight_count() -> None:
    settings = square_transformer(d_model=32, heads=4, blocks=8, ffn_mult=4, value_hidden=64)
    assert weights(build_network(settings)) == 116_202


@pytest.fixture(scope="module")
def reference_positions() -> list[ChessPosition]:
    with gzip.open(REFERENCE_PATH, "rt") as file:
        games = json.load(file)["games"]
    return [position for game in games for position, _ in replay(game["moves"], Chess())]


def test_each_legal_move_of_the_reference_positions_has_its_own_logit_from_its_from_square(
    reference_positions: list[ChessPosition],
) -> None:
    game = Chess()
    for position in reference_positions:
        planes = position.input_planes().planes
        outputs = []
        for move in position.legal_moves():
            output = game.square_policy_index[position.move_to_index(move)]
            square = output // game.square_move_types
            assert planes[0:6, square // 8, square % 8].sum() == 1, (position.fen, move)
            outputs.append(output)
        assert len(set(outputs)) == len(outputs), position.fen


@pytest.mark.parametrize(
    ("fen", "uci", "output"),
    [
        (chess.STARTING_FEN, "e2e4", 12 * 73 + 1),
        (chess.STARTING_FEN, "g1f3", 6 * 73 + 63),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", 12 * 73 + 1),
        ("1n5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8n", 48 * 73 + 64 + 2 * 3 + 0),
        ("1n5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8r", 48 * 73 + 64 + 1 * 3 + 2),
        ("1n5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8q", 48 * 73 + 1 * 7 + 0),
        ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", 4 * 73 + 2 * 7 + 1),
    ],
)
def test_a_move_is_scored_by_its_from_squares_output_for_its_move_type(
    fen: str, uci: str, output: int
) -> None:
    position = ChessPosition.from_fen(fen)
    index = position.move_to_index(chess.Move.from_uci(uci))
    assert Chess().square_policy_index[index] == output


def test_the_masked_policy_is_spread_over_exactly_the_legal_moves(
    reference_positions: list[ChessPosition],
) -> None:
    network = build_network(
        square_transformer(d_model=24, heads=6, blocks=1, loops=4, ffn_mult=4, value_hidden=8)
    )
    positions = [p for p in reference_positions if not p.is_over()][::7]
    policy, values = network.policy_and_value(positions)
    for row, position in enumerate(positions):
        legal = torch.from_numpy(position.legal_mask())
        assert torch.equal(policy[row] > 0, legal), position.fen
        assert policy[row].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert values.abs().max() <= 1


def test_square_transformer_checkpoint_roundtrip_and_raw_play(
    tmp_path: Path, reference_positions: list[ChessPosition]
) -> None:
    settings = square_transformer(d_model=16, heads=2, blocks=2, ffn_mult=2, value_hidden=8)
    torch.manual_seed(0)
    net = build_network(settings)
    save_checkpoint(tmp_path, 3, settings, net)
    checkpoint = load_checkpoint(checkpoint_path(tmp_path, 3))
    assert checkpoint.iteration == 3
    assert checkpoint.settings.network.body == "square_transformer"
    for position in [p for p in reference_positions if not p.is_over()][::97]:
        assert raw_play_move(checkpoint.network, position) in position.legal_moves()


def test_settings_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown"):
        Settings.from_dict({"game": "chess", "nonexistent_key": 1})


def test_the_attention_policy_head_scores_a_move_from_its_two_squares() -> None:
    settings = square_transformer(policy_head="attention", policy_key_size=16)
    network = build_network(settings).eval()
    position = Chess().initial_position()
    inputs, _ = encode([position])
    with torch.no_grad():
        tokens = network.body(torch.from_numpy(inputs))
        logits = network.policy_head(tokens)[0]
        head = network.policy_head
        query, key = head.query(tokens)[0], head.key(tokens)[0]
    e2e4 = position.move_to_index(chess.Move.from_uci("e2e4"))
    expected = (query[chess.E2] @ key[chess.E4]) / 16**0.5
    assert torch.isclose(logits[e2e4], expected, atol=1e-6)


def test_an_underpromotion_adds_its_pieces_offset_and_a_queen_promotion_none() -> None:
    network = build_network(square_transformer(policy_head="attention")).eval()
    position = ChessPosition.from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    inputs, _ = encode([position])
    with torch.no_grad():
        tokens = network.body(torch.from_numpy(inputs))
        logits = network.policy_head(tokens)[0]
        offsets = network.policy_head.promotion(network.policy_head.key(tokens))[0]
    queen = logits[position.move_to_index(chess.Move.from_uci("a7a8q"))]
    for piece, column in ((chess.KNIGHT, 0), (chess.BISHOP, 1), (chess.ROOK, 2)):
        move = chess.Move(chess.A7, chess.A8, piece)
        under = logits[position.move_to_index(move)]
        assert torch.isclose(under - queen, offsets[chess.A8, column], atol=1e-6)


def test_the_attention_policy_head_is_about_the_size_of_the_square_head() -> None:
    square = build_network(square_transformer())
    attention = build_network(square_transformer(policy_head="attention"))
    assert abs(weights(attention) - weights(square)) < 1_000


def test_an_unknown_policy_head_is_refused() -> None:
    with pytest.raises(ValueError, match="policy_head"):
        square_transformer(policy_head="flat")
