import math
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from tiny_chess.games import make_game
from tiny_chess.games.chess import Chess, ChessMarks
from tiny_chess.network import Network
from tiny_chess.training.checkpoints import build_network, checkpoint_path, save_checkpoint
from tiny_chess.training.match import match_main, play_match
from tiny_chess.training.settings import Settings

RULES_5 = ("attacks", "pins", "moves", "counts", "material")


def network(seed: int, game_name: str = "chess", rule_features: tuple[str, ...] = ()) -> Network:
    torch.manual_seed(seed)
    return Network.square_transformer(
        make_game(game_name, rule_features),
        d_model=8,
        heads=2,
        blocks=1,
        ffn_mult=2,
        value_hidden=0,
    ).eval()


def test_colours_alternate_and_each_start_is_played_with_both_sides() -> None:
    result = play_match(
        network(0), network(1), Chess(), games=12, opening_moves=2, seed=0, compute_cap=6
    )
    assert result.games == 12
    firsts = [record.first for record in result.records]
    assert firsts.count("a") == firsts.count("b") == 6
    for pair in range(6):
        a_first, b_first = result.records[2 * pair : 2 * pair + 2]
        assert a_first.opening == b_first.opening
        assert {a_first.first, b_first.first} == {"a", "b"}


def test_starts_are_varied_random_legal_opening_moves() -> None:
    result = play_match(
        network(0), network(1), Chess(), games=12, opening_moves=2, seed=0, compute_cap=4
    )
    openings = {record.opening for record in result.records}
    assert all(len(opening) == 2 for opening in openings)
    assert len(openings) >= 4


def test_the_same_seed_replays_the_same_match() -> None:
    first = play_match(
        network(0), network(1), Chess(), games=6, opening_moves=2, seed=3, compute_cap=6
    )
    again = play_match(
        network(0), network(1), Chess(), games=6, opening_moves=2, seed=3, compute_cap=6
    )
    assert first == again


def test_a_match_plays_chess_to_completion() -> None:
    result = play_match(network(0), network(1), Chess(), games=2, opening_moves=4, seed=0)
    assert result.games == 2
    assert result.wins + result.draws + result.losses == 2


def test_a_match_with_every_game_cut_off_has_no_score() -> None:
    result = play_match(
        network(0), network(1), Chess(), games=4, opening_moves=2, seed=0, compute_cap=4
    )
    assert result.unfinished == 4
    assert result.draws == 0
    assert math.isnan(result.score)


def test_the_match_command_plays_two_checkpoints_and_prints_the_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings.from_dict(
        {
            "game": "chess",
            "network": {"d_model": 8, "heads": 2, "blocks": 1, "ffn_mult": 2, "value_hidden": 0},
            "evaluation": {"games": 4, "opening_moves": 2, "compute_cap": 6},
        }
    )
    run = tmp_path / "run"
    for iteration, seed in ((1, 0), (2, 1)):
        torch.manual_seed(seed)
        net = build_network(settings)
        save_checkpoint(run, iteration, settings, net)

    a, b = checkpoint_path(run, 2), checkpoint_path(run, 1)
    match_main([str(a), str(b), "--games", "4", "--opening-moves", "2", "--seed", "1"])
    out = capsys.readouterr().out

    assert "iteration-000002" in out
    assert "iteration-000001" in out
    assert "score" in out
    assert "4 games" in out


def test_play_match_adopts_distinct_rule_rich_and_marked_encodings_on_both_colors() -> None:
    marked_rules = network(0, ChessMarks.name, RULES_5)
    base_rules = network(1, Chess.name, RULES_5)
    plain = network(2, Chess.name)

    mixed_rules = play_match(
        marked_rules, base_rules, Chess(), games=4, opening_moves=2, seed=0, compute_cap=6
    )
    assert mixed_rules.games == 4
    assert [r.first for r in mixed_rules.records] == ["a", "b", "a", "b"]

    plain_vs_marked = play_match(
        plain, marked_rules, Chess(), games=4, opening_moves=2, seed=1, compute_cap=6
    )
    assert plain_vs_marked.games == 4


def test_play_match_preserves_history_for_threefold_repetition_and_active_marks() -> None:
    class ScriptedCycleNetwork(Network):
        def __init__(self, inner: Network, moves: tuple[str, ...]) -> None:
            super().__init__(inner.body, inner.policy_head, inner.value_head, inner.game)
            self.moves = moves
            self.seen_inputs: list[np.ndarray] = []

        def forward_arrays(
            self, inputs: np.ndarray, masks: np.ndarray
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Run the real forward pass to prove the adopted input shape matches the network.
            logits, values = super().forward_arrays(inputs, masks)
            self.seen_inputs.append(inputs.copy())
            chosen = torch.full_like(logits, -1e9)
            pos = Chess().initial_position()
            for row in range(inputs.shape[0]):
                for uci in self.moves:
                    idx = pos.move_to_index(chess.Move.from_uci(uci))
                    if masks[row, idx]:
                        chosen[row, idx] = 10.0
                        break
            return chosen, values

    # Side-to-move indices: g1f3/f3g1 map to g1f3/f3g1 for White and g8f6/f6g8 for Black.
    cycle_moves = ("g1f3", "f3g1")
    marked = ScriptedCycleNetwork(network(0, ChessMarks.name, RULES_5), cycle_moves)
    base = ScriptedCycleNetwork(network(1, Chess.name, RULES_5), cycle_moves)

    result = play_match(marked, base, Chess(), games=2, opening_moves=0, seed=0)

    assert result.draws == 2
    assert result.unfinished == 0
    assert all(arr.shape[1] == 25 * 64 + 12 for arr in marked.seen_inputs)
    assert all(arr.shape[1] == 23 * 64 + 12 for arr in base.seen_inputs)
    # After the first full knight cycle, the marked network must see active repetition marks.
    mark_peaks = [float(arr[:, 23 * 64 : 25 * 64].max()) for arr in marked.seen_inputs]
    rep_scalars = [float(arr[:, 25 * 64 + 4].max()) for arr in marked.seen_inputs]
    assert max(mark_peaks) == 1.0
    assert max(rep_scalars) == 1.0


def test_match_cli_allows_mixed_chess_marks_and_base_checkpoints_in_both_orders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    marked_settings = Settings.from_dict(
        {
            "game": "chess-marks",
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
                "rule_features": list(RULES_5),
            },
            "evaluation": {"games": 2, "opening_moves": 2, "compute_cap": 6},
        }
    )
    base_settings = Settings.from_dict(
        {
            "game": "chess",
            "network": {
                "d_model": 8,
                "heads": 2,
                "blocks": 1,
                "ffn_mult": 2,
                "value_hidden": 0,
                "rule_features": list(RULES_5),
            },
            "evaluation": {"games": 2, "opening_moves": 2, "compute_cap": 6},
        }
    )
    run_marked = tmp_path / "marked"
    run_base = tmp_path / "base"
    torch.manual_seed(0)
    net_m = build_network(marked_settings)
    save_checkpoint(run_marked, 15, marked_settings, net_m)
    torch.manual_seed(1)
    net_b = build_network(base_settings)
    save_checkpoint(run_base, 10, base_settings, net_b)

    ckpt_m = checkpoint_path(run_marked, 15)
    ckpt_b = checkpoint_path(run_base, 10)
    for first, second in ((ckpt_m, ckpt_b), (ckpt_b, ckpt_m)):
        match_main([str(first), str(second), "--games", "2", "--opening-moves", "2", "--seed", "0"])
        out = capsys.readouterr().out
        assert "2 games" in out
        assert "score" in out
