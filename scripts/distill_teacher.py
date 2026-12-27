"""Distill a small chess network from a teacher's soft policy and value shards.

Example:
    uv run python scripts/distill_teacher.py --recipe 5k-pruned --teacher data/base --out runs/5k
"""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import resource
import time
import tomllib
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from tiny_chess.games import make_game
from tiny_chess.games.chess import (
    RULE_GROUPS,
    RULE_PLANES,
    ChessPosition,
    MarkedChessPosition,
    RuleChessPosition,
    RuleMarkedChessPosition,
    rule_mask,
)
from tiny_chess.network import encode
from tiny_chess.training.checkpoints import build_network, load_checkpoint, save_checkpoint
from tiny_chess.training.settings import NetworkSettings, Settings

MOVES = 1858


def _move_tables() -> np.ndarray:
    """Map teacher move codes to move-list indices for White (row 0) and Black (row 1), or -1."""
    table = np.full((2, 64 * 64 * 6), -1, np.int64)
    for side, fen in enumerate([chess.STARTING_FEN, chess.Board().fen().replace(" w ", " b ")]):
        position = ChessPosition.from_fen(fen)
        for code in range(64 * 64 * 6):
            move = chess.Move(code % 64, code // 64 % 64, code // 4096 or None)
            with contextlib.suppress(KeyError):
                table[side, code] = position.move_to_index(move)
    return table


TABLES = _move_tables()


def shards(folder: Path, with_marks: bool = False) -> list[dict[str, np.ndarray]]:
    """Memory-map all finished teacher shards in `folder`."""
    found = sorted(p for p in folder.glob("shard-*") if (p / "info.json").exists())
    if not found:
        raise SystemExit(f"no finished shards in {folder}")
    names = ("fens", "starts", "moves", "logits", "wdl")
    # Large shard sets can exceed the default 1,024 open-file soft limit.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard == resource.RLIM_INFINITY or soft < hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    data = []
    for s in found:
        shard = {n: np.load(s / f"{n}.npy", mmap_mode="r") for n in names}
        if with_marks and (s / "marks.npy").exists():
            shard["marks"] = np.load(s / "marks.npy", mmap_mode="r")
        if (s / "rep.npy").exists():
            shard["rep"] = np.load(s / "rep.npy", mmap_mode="r")
        data.append(shard)
    return data


def encode_rows(
    data,
    rows,
    temperature: float,
    features: int = 0,
    marks: bool = False,
):
    """Encode `(shard, position)` rows into `(inputs, masks, targets, values, tops)`."""
    positions, targets, values = [], np.zeros((len(rows), MOVES), np.float32), []
    mark_overlays: list[tuple[int, np.ndarray]] = []
    rep_overlays: list[tuple[int, float]] = []
    tops = np.zeros(len(rows), np.int64)
    row = 0
    for s, i in rows:
        shard = data[s]
        fen = shard["fens"][i].decode()
        try:
            if marks and features:
                position = RuleMarkedChessPosition.from_fen(fen, features)
            elif marks:
                position = MarkedChessPosition.from_fen(fen)
            elif features:
                position = RuleChessPosition.from_fen(fen, features)
            else:
                position = ChessPosition.from_fen(fen)
        except ValueError:
            continue
        side = int(fen.split()[1] == "b")
        lo, hi = int(shard["starts"][i]), int(shard["starts"][i + 1])
        codes = np.asarray(shard["moves"][lo:hi]).astype(np.int64)
        entries = TABLES[side, codes]
        logits = np.asarray(shard["logits"][lo:hi], dtype=np.float64) / temperature
        weights = np.exp(logits - logits.max())
        targets[row, entries] = weights / weights.sum()
        tops[row] = int(np.argmax(targets[row]))
        wdl = np.asarray(shard["wdl"][i], dtype=np.float32)
        values.append(wdl[0] - wdl[2])
        if marks and "marks" in shard:
            m = np.asarray(shard["marks"][i])
            m_f = (
                m.astype(np.float32) * 0.5
                if np.issubdtype(m.dtype, np.integer)
                else m.astype(np.float32)
            )
            mark_overlays.append((row, m_f.reshape(-1)))
        if "rep" in shard:
            rep_overlays.append((row, float(shard["rep"][i])))
        positions.append(position)
        row += 1
    inputs, masks = encode(positions)
    if mark_overlays or rep_overlays:
        plane_count = (
            14
            + sum(RULE_PLANES[g] for g in RULE_GROUPS if features >> RULE_GROUPS.index(g) & 1)
            + (2 if marks else 0)
        )
        for r, m_flat in mark_overlays:
            inputs[r, (plane_count - 2) * 64 : plane_count * 64] = m_flat
        for r, rep_val in rep_overlays:
            inputs[r, plane_count * 64 + 4] = rep_val
    return (
        torch.from_numpy(inputs),
        torch.from_numpy(masks),
        torch.from_numpy(targets[:row]),
        torch.tensor(values),
        torch.from_numpy(tops[:row]),
    )


class Positions(IterableDataset):
    """Endless batches drawn uniformly with replacement from training positions."""

    def __init__(
        self,
        folder: Path,
        heldout: int,
        batch: int,
        temperature: float,
        seed: int,
        exclude: np.ndarray | None = None,
        skip: int = 0,
        features: int = 0,
        marks: bool = False,
        mix: Path | None = None,
        mix_share: float = 0.0,
    ):
        self.mix = mix
        self.mix_rows = round(batch * mix_share)

        self.folder, self.heldout, self.batch, self.skip = folder, heldout, batch, skip
        self.temperature, self.seed = temperature, seed
        self.features, self.marks = features, marks
        self.exclude = np.zeros(0, np.int64) if exclude is None else exclude

    def __iter__(self):
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        # DataLoader restarts at worker 0. Rotate the logical streams on a partial round.
        wid = (worker.id + self.skip) % workers if worker else 0
        rng = np.random.default_rng([self.seed, wid])
        data = shards(self.folder, with_marks=self.marks)
        sizes = np.array([len(d["fens"]) for d in data])
        sizes[-1] -= self.heldout
        ends = np.cumsum(sizes)
        main_shards = len(data)
        if self.mix:
            mixed = shards(self.mix, with_marks=self.marks)
            mix_ends = np.cumsum([len(d["fens"]) for d in mixed])
            empty = np.empty(0, np.int64)
            data.extend(mixed)

        def sample():
            s, i = draw(rng, ends, self.exclude, self.batch - self.mix_rows)
            if self.mix:
                ms, mi = draw(rng, mix_ends, empty, self.mix_rows)
                return np.concatenate([s, ms + main_shards]), np.concatenate([i, mi])
            return s, i

        for _ in range((self.skip - wid + workers - 1) // workers):
            sample()
        while True:
            s, i = sample()
            yield encode_rows(
                data,
                list(zip(s.tolist(), i.tolist(), strict=True)),
                self.temperature,
                self.features,
                self.marks,
            )


def draw(rng, ends: np.ndarray, exclude: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw `batch` `(shard, index)` pairs uniformly from `[0, ends[-1])` excluding `exclude`."""
    rank = rng.integers(0, ends[-1] - len(exclude), batch)
    flat = rank + np.searchsorted(exclude - np.arange(len(exclude)), rank, side="right")
    s = np.searchsorted(ends, flat, side="right")
    return s, flat - np.concatenate([[0], ends[:-1]])[s]


def heldout_duplicates(data, heldout: int) -> np.ndarray:
    """Sorted flat indices of training positions whose FEN appears in the held-out set."""
    held = np.asarray(data[-1]["fens"][len(data[-1]["fens"]) - heldout :])
    found, offset = [], 0
    for k, shard in enumerate(data):
        fens = np.asarray(shard["fens"])
        if k == len(data) - 1:
            fens = fens[: len(fens) - heldout]
        found.append(offset + np.flatnonzero(np.isin(fens, held)))
        offset += len(fens)
    return np.concatenate(found).astype(np.int64)


def heldout_moves(network, batches, device) -> torch.Tensor:
    """Return the network's top move index for each held-out position."""
    was_training = network.training
    network.eval()
    with torch.no_grad():
        moves = [
            network(inputs.to(device), masks.to(device))[0].argmax(1).cpu()
            for inputs, masks, *_ in batches
        ]
    network.train(was_training)
    return torch.cat(moves)


def policy_loss(logits, targets, masks, temperature):
    log_probs = F.log_softmax(logits.masked_fill(~masks, -1e9) / temperature, dim=1)
    return -(targets * log_probs.masked_fill(targets == 0, 0)).sum(1).mean() * temperature**2


class Optimizers:
    """Wrapper to step multiple optimizers together."""

    def __init__(self, *optimizers: torch.optim.Optimizer) -> None:
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for o in self.optimizers:
            o.step()

    def state_dict(self) -> list[dict]:
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, states: list[dict]) -> None:
        for o, state in zip(self.optimizers, states, strict=True):
            o.load_state_dict(state)


def muon_split(network: torch.nn.Module) -> tuple[list, list]:
    """Split block linear weight matrices (for Muon) from all remaining parameters (for AdamW)."""
    prefixes = ("body.blocks.", "body.prelude.", "body.coda.")
    matrices = {
        id(m.weight)
        for name, m in network.named_modules()
        if isinstance(m, torch.nn.Linear) and name.startswith(prefixes)
    }
    muon = [p for p in network.parameters() if id(p) in matrices]
    rest = [p for p in network.parameters() if id(p) not in matrices]
    return muon, rest


def make_distill_optimizer(network: torch.nn.Module, args: argparse.Namespace):
    if args.optimizer == "adamw":
        return torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    muon, rest = muon_split(network)
    print(
        f"Muon on {sum(p.numel() for p in muon):,} weights, "
        f"AdamW on {sum(p.numel() for p in rest):,}",
        flush=True,
    )
    return Optimizers(
        torch.optim.Muon(
            muon,
            lr=args.lr,
            weight_decay=args.weight_decay,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(rest, lr=args.lr, weight_decay=args.weight_decay),
    )


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def schedule_lr(step: int, args: argparse.Namespace) -> float:
    """Linear warmup followed by cosine decay to `args.final_lr`."""
    if step <= args.warmup:
        return args.lr * step / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.final_lr + 0.5 * (args.lr - args.final_lr) * (1 + math.cos(math.pi * t))


def student_settings(
    like: Settings,
    network_from: Path | None,
    policy_head: str | None,
) -> Settings:
    settings = like
    if network_from is not None:
        raw = tomllib.loads(network_from.read_text())
        config = Settings.from_dict(raw)
        settings = dataclasses.replace(
            settings, network=config.network, game=raw.get("game", like.game)
        )
    if policy_head:
        network = dataclasses.replace(settings.network, policy_head=policy_head)
        settings = dataclasses.replace(settings, network=network)
    return settings


def add_marks(checkpoint):
    """Widen only the input projection. Fine-tuning starts with a fresh optimizer."""
    if checkpoint.settings.game != "chess":
        raise ValueError("--add-marks needs an unmarked chess checkpoint")
    settings = dataclasses.replace(checkpoint.settings, game="chess-marks")
    network = build_network(settings)
    state = checkpoint.network.state_dict()
    name = "body.input_layer.weight"
    at = make_game("chess", settings.network.rule_features).plane_shape[0]
    w = state[name]
    state[name] = torch.cat((w[:, :at], w.new_zeros(w.shape[0], 2), w[:, at:]), dim=1)
    network.load_state_dict(state)
    return settings, network


def starting_network(args, device) -> tuple[Settings, torch.nn.Module]:
    if args.init_from is not None:
        checkpoint = load_checkpoint(args.init_from)
        settings, network = (
            add_marks(checkpoint) if args.add_marks else (checkpoint.settings, checkpoint.network)
        )
    else:
        if args.recipe and not args.like:
            # The original --like loaded an 8-block template before initializing the student.
            # Consume the same RNG draws without requiring the original checkpoint.
            build_network(Settings(network=NetworkSettings(policy_head="attention")))
        if args.like:
            settings = student_settings(
                load_checkpoint(args.like).settings, args.network_from, args.policy_head
            )
        else:
            settings = student_settings(
                Settings.from_file(args.network_from), None, args.policy_head
            )
        network = build_network(settings)
    settings = dataclasses.replace(settings, seed=args.seed, device=str(device))
    return settings, network.to(device).train()


def reopened_input_columns(settings: Settings, rep: bool, marks: bool) -> tuple[str, list[int]]:
    planes = make_game(settings.game, settings.network.rule_features).plane_shape[0]
    cols = [planes - 2, planes - 1] if marks else []
    if rep:
        cols.append(planes + 4)
    return "body.input_layer.weight", cols


class Pruner:
    """Cubic magnitude pruning with optional global RMS scoring and gradient regrowth."""

    def __init__(self, network: torch.nn.Module, target: int, start: int, end: int, every: int,
                 from_zeros: bool, rule: str = "same-share",
                 offset_bias: bool = False, regrow: bool = False,
                 reopen_cols: tuple[str, list[int]] | None = None,
                 min_active_per_reopened_col: int = 0) -> None:  # fmt: skip
        self.network, self.start, self.end, self.every = network, start, end, every
        self.rule, self.regrow = rule, regrow
        self._last_grads: list[torch.Tensor | None] = []

        def prunable(name: str, p: torch.nn.Parameter) -> bool:
            if name.endswith(("offset_bias", "geo_bias", "relative_keys")):
                return offset_bias
            return p.ndim >= 2 and not name.endswith("bias")

        named = [(name, p) for name, p in network.named_parameters() if prunable(name, p)]
        self.names = [name for name, _ in named]
        self.tensors = [p for _, p in named]
        matrices = sum(p.numel() for p in self.tensors)
        dense = sum(p.numel() for p in network.parameters()) - matrices
        self.dense, self.matrices = dense, matrices
        if not 0 <= target - dense <= matrices:
            raise ValueError(f"--prune-to {target}: the dense weights alone are {dense:,}")
        self.keep = [p.numel() * (target - dense) // matrices for p in self.tensors]
        self.global_keep = target - dense
        self.protected_cols: list[tuple[int, int, int]] = []
        with torch.no_grad():  # a checkpoint's zeros (--init-from) start out pruned
            self.masks = [p != 0 if from_zeros else torch.ones_like(p, dtype=torch.bool)
                          for p in self.tensors]  # fmt: skip
            if reopen_cols is not None:
                weight_name, cols = reopen_cols
                if cols:
                    if weight_name not in self.names:
                        raise ValueError(f"reopen target {weight_name!r} is not a prunable matrix")
                    t_idx = self.names.index(weight_name)
                    rows = self.tensors[t_idx].shape[0]
                    min_k = min(max(0, int(min_active_per_reopened_col)), rows)
                    for col in cols:
                        self.masks[t_idx][:, col] = True
                        if min_k > 0:
                            self.protected_cols.append((t_idx, col, min_k))
                    total_protected = sum(k for _, _, k in self.protected_cols)
                    if total_protected > self.global_keep:
                        raise ValueError(
                            f"protected reopened floor ({total_protected:,}) exceeds "
                            f"prunable budget ({self.global_keep:,})"
                        )
            self.start_counts = [int(m.sum()) for m in self.masks]
            self.start_total = sum(self.start_counts)
            self.apply()

    def fraction(self, step: int) -> float:
        return 1 - (1 - min(1.0, (step - self.start) / (self.end - self.start))) ** 3

    def scheduled(self, step: int) -> list[int]:
        f = self.fraction(step)
        return [
            s - math.floor((s - k) * f) if s > k else s
            for s, k in zip(self.start_counts, self.keep, strict=True)
        ]

    def scheduled_total(self, step: int) -> int:
        """global-rms: how many matrix weights stay at `step`, over all the matrices."""
        if self.start_total <= self.global_keep:
            return self.global_keep
        return self.start_total - math.floor(
            (self.start_total - self.global_keep) * self.fraction(step)
        )

    def will_regrow(self, step: int) -> bool:
        """True on the exact steps where `after_step(step)` will call `_regrow`."""
        return (
            self.regrow and self.start <= step < self.end and (step - self.start) % self.every == 0
        )

    @torch.no_grad()
    def capture_grads(self) -> None:
        """--prune-regrow: snapshot |grad| before masking/stepping so pruned weights can regrow."""
        self._last_grads = [
            p.grad.detach().abs().clone() if p.grad is not None else None for p in self.tensors
        ]

    @torch.no_grad()
    def after_step(self, step: int) -> None:
        if self.start <= step <= self.end and (
            (step - self.start) % self.every == 0 or step == self.end
        ):
            if self.rule == "global-rms":
                self.prune_globally(self.scheduled_total(step))
            else:
                self.prune_each(step)
            if self.regrow and step < self.end and self._last_grads:
                self._regrow(step)
        self._last_grads = []
        self.apply()

    @torch.no_grad()
    def _regrow(self, step: int) -> None:
        """RigL-style drop+regrow: swap a cosine-decaying fraction of smallest kept weights
        with the largest |grad| pruned positions, preserving each tensor's kept count."""
        progress = min(1.0, (step - self.start) / max(1, self.end - self.start))
        frac = 0.3 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for p, mask, grad_abs in zip(self.tensors, self.masks, self._last_grads, strict=True):
            if grad_abs is None:
                continue
            kept_n = int(mask.sum())
            dead_n = mask.numel() - kept_n
            k = min(int(kept_n * frac), dead_n)
            if k <= 0:
                continue
            keep_scores = torch.where(mask, p.abs(), torch.full_like(p, float("inf"))).flatten()
            drop_idx = torch.topk(keep_scores, k, largest=False).indices
            regrow_scores = torch.where(~mask, grad_abs, torch.full_like(grad_abs, -1.0)).flatten()
            grow_idx = torch.topk(regrow_scores, k).indices
            flat = mask.flatten()
            flat[drop_idx] = False
            flat[grow_idx] = True
            mask.copy_(flat.view_as(mask))
            p_flat = p.flatten()
            p_flat[grow_idx] = 0.0

    def prune_each(self, step: int) -> None:
        for t_idx, (p, mask, keep) in enumerate(
            zip(self.tensors, self.masks, self.scheduled(step), strict=True)
        ):
            if int(mask.sum()) > keep:  # the largest kept weights stay; the pruned never return
                score_2d = torch.where(mask, p.abs(), torch.full_like(p, -1.0))
                forced = torch.zeros_like(mask)
                for p_idx, col, min_k in self.protected_cols:
                    if p_idx == t_idx:
                        k = min(min_k, int(mask[:, col].sum()))
                        if k > 0:
                            top_r = torch.topk(score_2d[:, col], k).indices
                            forced[top_r, col] = True
                n_forced = int(forced.sum())
                rem = max(0, keep - n_forced)
                score = score_2d.masked_fill(forced, -1.0).flatten()
                new = forced.flatten().clone()
                if rem > 0:
                    new[torch.topk(score, rem).indices] = True
                mask.copy_(new.view_as(mask))

    def prune_globally(self, keep: int) -> None:
        """Keep the `keep` largest of |w| / RMS(matrix) over every matrix's kept weights, the RMS
        over the matrix's current entries (its pruned zeros included); the pruned never return."""
        if sum(int(mask.sum()) for mask in self.masks) <= keep:
            return
        scores_2d = []
        for p, mask in zip(self.tensors, self.masks, strict=True):
            rms = p.float().pow(2).mean().sqrt().clamp_min(1e-12)
            scores_2d.append(torch.where(mask, p.abs() / rms, torch.full_like(p, -1.0)))
        if self.protected_cols:
            forced = [torch.zeros_like(m) for m in self.masks]
            for t_idx, col, min_k in self.protected_cols:
                k = min(min_k, int(self.masks[t_idx][:, col].sum()))
                if k > 0:
                    top_r = torch.topk(scores_2d[t_idx][:, col], k).indices
                    forced[t_idx][top_r, col] = True
            flat_forced = torch.cat([f.flatten() for f in forced])
            n_forced = int(flat_forced.sum())
            rem = max(0, keep - n_forced)
            flat_scores = torch.cat(
                [s.masked_fill(f, -1.0).flatten() for s, f in zip(scores_2d, forced, strict=True)]
            )
            new = flat_forced.clone()
            if rem > 0:
                new[torch.topk(flat_scores, rem).indices] = True
        else:
            scores = [s.flatten() for s in scores_2d]
            new = torch.zeros(
                sum(len(s) for s in scores), dtype=torch.bool, device=scores[0].device
            )
            new[torch.topk(torch.cat(scores), keep).indices] = True
        sizes = [m.numel() for m in self.masks]
        for mask, part in zip(self.masks, new.split(sizes), strict=True):
            mask.copy_(part.view_as(mask))

    @torch.no_grad()
    def apply(self) -> None:
        for p, mask in zip(self.tensors, self.masks, strict=True):
            p.mul_(mask)

    @torch.no_grad()
    def mask_grads(self, optimizer=None) -> None:
        """--prune-mask-grad: zero gradients (and Muon momentum buffers) on pruned entries
        before gradient clipping and the optimizer step."""
        for p, mask in zip(self.tensors, self.masks, strict=True):
            if p.grad is not None:
                p.grad.mul_(mask)
        if optimizer is not None:
            opts = optimizer.optimizers if isinstance(optimizer, Optimizers) else (optimizer,)
            mask_by_id = {id(p): mask for p, mask in zip(self.tensors, self.masks, strict=True)}
            for opt in opts:
                if isinstance(opt, torch.optim.Muon):
                    for p, state in opt.state.items():
                        mask = mask_by_id.get(id(p))
                        if mask is not None and "momentum_buffer" in state:
                            state["momentum_buffer"].mul_(mask)

    def nonzero(self) -> int:
        return sum(int(torch.count_nonzero(p)) for p in self.network.parameters())

    def report(self) -> str:
        """Each prunable matrix's name, size and share kept, then the dense and prunable totals
        and the non-zero count."""
        lines = [f"  {name}: {mask.numel():,} entries, {int(mask.sum()) / mask.numel():.4f} kept"
                 for name, mask in zip(self.names, self.masks, strict=True)]  # fmt: skip
        kept = sum(int(mask.sum()) for mask in self.masks)
        lines.append(f"  dense (never pruned) {self.dense:,}, prunable {self.matrices:,} "
                     f"({kept:,} kept), non-zero {self.nonzero():,}")  # fmt: skip
        if self.protected_cols:
            col_summary = ", ".join(
                f"col {col}: {int(self.masks[t_idx][:, col].sum())}/{self.tensors[t_idx].shape[0]}"
                f" (min {min_k})"
                for t_idx, col, min_k in self.protected_cols
            )
            lines.append(f"  reopened cols: {col_summary}")
        return "pruning (" + self.rule + "):\n" + "\n".join(lines)


CAPS = {"5k": 5000, "8k": 8499, "16k": 16498, "123k": 123204, "979k": 978570}
MARK_FLOORS = {"5k": 8, "8k": 12, "16k": 16, "123k": 16, "979k": 16}
RECIPES = [
    *(f"{tier}-pruned" for tier in CAPS),
    *(f"{tier}-marks" for tier in MARK_FLOORS),
    "5k-dense",
    "8k-plain",
    "8k-dense",
    "979k-dense",
]


def recipe_defaults(name: str) -> dict:
    tier, variant = name.split("-")
    large = tier in ("123k", "979k")
    options = dict(optimizer="muon", workers=2, value_weight=0.0)
    if variant in ("marks", "pruned"):
        options.update(
            prune_to=CAPS[tier],
            prune_rule="global-rms",
            prune_mask_grad=True,
            prune_offset_bias=True,
        )
    if variant == "marks":
        extra: dict = {}
        if tier == "123k":
            extra["split_batch"] = 8
        elif tier == "979k":
            extra.update(precision="bf16", compile=True)
        return (
            options
            | dict(
                add_marks=True,
                reopen_rep_flag=True,
                reopen_marks=True,
                min_active_per_reopened_col=MARK_FLOORS[tier],
                steps=15000,
                lr=0.002,
                warmup=500,
                mix_share=0.15,
                eval_interval=5000,
                prune_start=500,
                prune_end=6000,
                prune_every=500,
            )
            | extra
        )
    options.update(
        network_from=Path(__file__).resolve().parents[1] / "configs" / "release" / f"{name}.toml",
        seed=1 if name == "16k-pruned" else 0,
        lr={"979k": 0.008, "123k": 0.016}.get(tier, 0.032),
        steps=468000 if large else 234000,
        eval_interval=10000 if large else 30000,
        precision="bf16" if large else "fp32",
        compile=large,
    )
    if variant == "pruned":
        options.update(
            prune_regrow=True,
            prune_start=8000 if large else 4000,
            prune_end=300000 if large else 150000,
            prune_every=4000 if large else 2000,
        )
    return options


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--recipe", choices=RECIPES, help="Release defaults, overridable by explicit flags"
    )
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mix", type=Path, help="Second set of teacher shards")
    parser.add_argument("--mix-share", type=float, default=0.0)
    parser.add_argument(
        "--mix-heldout", type=Path, help="Separate validation shards for the mixture"
    )
    parser.add_argument(
        "--add-marks", action="store_true", help="Insert zeroed mark columns into --init-from"
    )
    parser.add_argument("--reopen-rep-flag", action="store_true")
    parser.add_argument("--reopen-marks", action="store_true")
    parser.add_argument("--min-active-per-reopened-col", type=int, default=16)
    parser.add_argument("--prune-rule", choices=("same-share", "global-rms"), default="same-share")
    parser.add_argument("--prune-offset-bias", action="store_true")
    parser.add_argument("--prune-mask-grad", action="store_true")
    parser.add_argument("--prune-regrow", action="store_true")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument(
        "--like",
        type=Path,
        help="checkpoint whose settings build a fresh network (weights unused)",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="checkpoint whose network and settings the run starts from (instead of --like)",
    )
    parser.add_argument(
        "--network-from",
        type=Path,
        help="start from this TOML, optionally replacing the network in --like",
    )
    parser.add_argument("--policy-head", choices=["attention", "square"])
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=117_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--final-lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "muon"],
        default="adamw",
        help="muon: Muon on block weight matrices, AdamW on the rest",
    )
    parser.add_argument("--heldout", type=int, default=50_000)
    parser.add_argument(
        "--exclude-heldout-fens",
        action="store_true",
        help="exclude training positions whose FEN appears in the held-out set",
    )
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument(
        "--prune-to",
        type=int,
        help="gradually prune to at most this many non-zero parameters",
    )
    parser.add_argument("--prune-start", type=int, default=2_000, help="with --prune-to")
    parser.add_argument("--prune-end", type=int, default=75_000, help="with --prune-to")
    parser.add_argument("--prune-every", type=int, default=1_000, help="with --prune-to")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from <out>/resume.pt if present",
    )
    parser.add_argument(
        "--resume-every",
        type=int,
        metavar="N",
        help="write <out>/resume.pt every N steps between evaluations",
    )
    parser.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--split-batch",
        type=int,
        default=1,
        metavar="N",
        help="accumulate gradients over N equal micro-batches per step",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
        help="autocast precision for forward pass and loss",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser


def log_line(line: str) -> str | None:
    """Return `line` if it is valid JSON with a `step` key, else None (drops truncated lines)."""
    line = line.strip("\x00 \t\r")
    try:
        return line if "step" in json.loads(line) else None
    except ValueError:
        return None


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--recipe", choices=RECIPES)
    recipe = selector.parse_known_args(argv)[0].recipe
    parser = make_parser()
    if recipe:
        parser.set_defaults(**recipe_defaults(recipe))
    args = parser.parse_args(argv)
    if not (args.like or args.network_from or args.init_from) or (args.like and args.init_from):
        parser.error("give --network-from or --like for a fresh start, or --init-from to fine-tune")
    if args.add_marks and not args.init_from:
        parser.error("--add-marks needs --init-from")
    if recipe and recipe.endswith("-marks") and not (args.mix and args.mix_heldout):
        parser.error("marks recipes need --mix and --mix-heldout")
    if args.mix is not None:
        if not 0 < round(args.mix_share * args.batch) < args.batch:
            parser.error("--mix-share must leave rows from both datasets in each batch")
        if args.mix_heldout and args.mix.resolve() == args.mix_heldout.resolve():
            parser.error("--mix-heldout needs separate validation data")
    elif args.mix_share or args.mix_heldout:
        parser.error("--mix-share and --mix-heldout require --mix")
    if args.prune_to is None and (
        args.prune_regrow
        or args.prune_mask_grad
        or args.prune_offset_bias
        or args.prune_rule != "same-share"
    ):
        parser.error("pruning options need --prune-to")
    if args.reopen_marks or args.reopen_rep_flag:
        if (
            not args.init_from
            or not args.prune_to
            or args.prune_rule != "global-rms"
            or args.prune_regrow
        ):
            parser.error(
                "reopening columns needs --init-from with global-rms pruning and no regrowth"
            )
        if args.min_active_per_reopened_col < 0:
            parser.error("negative reopened column floor")
    if (
        args.prune_every < 1
        or args.heldout < 1
        or args.steps < 1
        or args.batch < 1
        or args.eval_interval < 1
        or args.workers < 0
    ):
        parser.error("steps, batch, heldout and intervals must be positive and workers nonnegative")
    if args.init_from is not None and (args.network_from or args.policy_head):
        parser.error("--network-from and --policy-head build a fresh network, not --init-from's")
    if args.prune_to is not None and not 0 <= args.prune_start < args.prune_end <= args.steps:
        parser.error("--prune-to needs 0 <= --prune-start < --prune-end <= --steps")
    if args.resume_every is not None and args.resume_every < 1:
        parser.error("--resume-every needs N >= 1")
    if args.split_batch < 1 or args.batch % args.split_batch:
        parser.error("--split-batch must be at least 1 and divide --batch")

    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    parser = make_parser()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    recorded = dict(vars(args))
    if args.prune_to is None:
        recorded = {k: v for k, v in recorded.items() if not k.startswith("prune_")}
    if args.precision == "fp32":
        recorded = {k: v for k, v in recorded.items() if k != "precision"}
    recorded = {
        k: v
        for k, v in recorded.items()
        if k not in ("resume", "resume_every", "stop_after", "split_batch")
    }
    recorded_text = json.dumps(recorded, default=str, indent=2) + "\n"
    saved = None
    if args.resume and (args.out / "resume.pt").exists():
        if (args.out / "args.json").read_text() != recorded_text:
            parser.error(f"--resume: the arguments differ from {args.out / 'args.json'}")
        saved = torch.load(args.out / "resume.pt", map_location=device, weights_only=True)
    else:
        args.out.mkdir(parents=True, exist_ok=args.resume)
        (args.out / "args.json").write_text(recorded_text)

    try:
        settings, network = starting_network(args, device)
    except ValueError as error:
        parser.error(str(error))
    if args.reopen_marks and settings.game != "chess-marks":
        parser.error("--reopen-marks needs a chess-marks checkpoint or --add-marks")
    if settings.network.value_hidden == 0 and args.value_weight != 0:
        parser.error("--value-weight must be 0 when [network] value_hidden is 0")

    features = rule_mask(settings.network.rule_features)
    marks = settings.game == "chess-marks"
    if settings.network.rule_features:
        print(f"rule features: {', '.join(settings.network.rule_features)}", flush=True)
    weights = sum(p.numel() for p in network.parameters())
    print(f"network: {weights:,} weights, policy head {settings.network.policy_head}", flush=True)
    optimizer = make_distill_optimizer(network, args)
    if saved is not None:
        network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])

    pruner = None
    if args.prune_to is not None:
        pruner = Pruner(
            network,
            args.prune_to,
            args.prune_start,
            args.prune_end,
            args.prune_every,
            from_zeros=args.init_from is not None,
            rule=args.prune_rule,
            offset_bias=args.prune_offset_bias,
            regrow=args.prune_regrow,
            reopen_cols=reopened_input_columns(settings, args.reopen_rep_flag, args.reopen_marks),
            min_active_per_reopened_col=args.min_active_per_reopened_col,
        )
        keep = pruner.global_keep if args.prune_rule == "global-rms" else sum(pruner.keep)
        print(
            f"pruning to {args.prune_to:,}: {pruner.nonzero():,} non-zero now; keeps "
            f"{keep:,} of {pruner.matrices:,} matrix weights, "
            f"steps {args.prune_start}-{args.prune_end} every {args.prune_every}",
            flush=True,
        )
        if saved is not None:
            for mask, kept in zip(pruner.masks, saved["masks"], strict=True):
                mask.copy_(kept)
            pruner.start_counts = saved["pruner_start_counts"]
            pruner.start_total = sum(pruner.start_counts)
    train_network = torch.compile(network) if args.compile else network

    data = shards(args.teacher, with_marks=marks)
    last = len(data) - 1
    if args.heldout > len(data[last]["fens"]) or args.heldout >= sum(len(d["fens"]) for d in data):
        parser.error("--heldout must fit in the final shard and leave training data")
    first_heldout = len(data[last]["fens"]) - args.heldout
    heldout = [(last, i) for i in range(first_heldout, first_heldout + args.heldout)]
    heldout_batches = [
        encode_rows(data, heldout[k : k + 2048], args.temperature, features=features, marks=marks)
        for k in range(0, len(heldout), 2048)
    ]
    mix_batches = []
    if args.mix:
        for folder in (args.mix, args.mix_heldout):
            if folder is None:
                continue
            mixed = shards(folder, with_marks=marks)
            if args.reopen_marks and any("marks" not in d or "rep" not in d for d in mixed):
                parser.error(f"{folder} needs marks.npy and rep.npy for every shard")
            if folder == args.mix_heldout:
                rows = [(k, i) for k, d in enumerate(mixed) for i in range(len(d["fens"]))]
                mix_batches = [
                    encode_rows(
                        mixed, rows[k : k + 2048], args.temperature, features=features, marks=marks
                    )
                    for k in range(0, len(rows), 2048)
                ]
    start_moves = mix_start = None
    if args.init_from is not None:
        start_net = starting_network(args, device)[1].eval()
        start_moves = heldout_moves(start_net, heldout_batches, device)
        if mix_batches:
            mix_start = heldout_moves(start_net, mix_batches, device)
    exclude = heldout_duplicates(data, args.heldout) if args.exclude_heldout_fens else None
    if exclude is not None:
        print(f"left out of training: {len(exclude):,} positions with a held-out FEN", flush=True)

    positions = Positions(
        args.teacher,
        args.heldout,
        args.batch,
        args.temperature,
        args.seed,
        exclude=exclude,
        skip=saved["step"] if saved else 0,
        mix=args.mix,
        mix_share=args.mix_share,
        features=features,
        marks=marks,
    )
    loader = DataLoader(
        positions,
        batch_size=None,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers else None,
        persistent_workers=bool(args.workers),
    )

    def measure(batches, start, prefix):
        network.eval()
        sums = np.zeros(4)
        with torch.no_grad():
            for inputs, masks, targets, values, _tops in batches:
                inputs, masks = inputs.to(device), masks.to(device)
                targets, values = targets.to(device), values.to(device)
                logits, predicted = network(inputs, masks)[:2]
                n = len(values)
                sums += n * np.array(
                    [
                        policy_loss(logits.float(), targets, masks, args.temperature).item(),
                        F.mse_loss(predicted.float(), values).item(),
                        (logits.argmax(1) == targets.argmax(1)).float().mean().item(),
                        0.0,
                    ]
                )
                sums[3] += n
        network.train()
        line = {
            f"{prefix}_policy_loss": sums[0] / sums[3],
            f"{prefix}_value_mse": sums[1] / sums[3],
            f"{prefix}_top1": sums[2] / sums[3],
        }
        if start is not None:
            same = heldout_moves(network, batches, device) == start
            line[f"{prefix}_same_as_start"] = same.float().mean().item()
        return line

    def evaluate(step, log):
        line = {"step": step} | measure(heldout_batches, start_moves, "heldout")
        if mix_batches:
            line |= measure(mix_batches, mix_start, "mix_heldout")
        if pruner is not None:
            line["nonzero"] = pruner.nonzero()
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(json.dumps(line), flush=True)
        if pruner is not None:
            print(pruner.report(), flush=True)

    def keep_state(step):
        part = args.out / "resume.pt.part"
        with open(part, "wb") as f:
            torch.save(
                {
                    "step": step,
                    "network": network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "pruner_start_counts": pruner.start_counts if pruner else [],
                    "masks": pruner.masks if pruner is not None else [],
                    "totals": torch.tensor(totals),
                    **({"loss_scale": scaler} if args.precision == "fp16" else {}),
                },
                f,
            )
            f.flush()
            os.fsync(f.fileno())
        part.replace(args.out / "resume.pt")
        folder = os.open(args.out, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)

    autocast = torch.autocast(
        device.type,
        dtype=torch.bfloat16 if args.precision == "bf16" else torch.float16,
        enabled=args.precision != "fp32",
    )
    scaler = {"scale": 2.0**16, "clean": 0, "skipped": 0}
    if saved is not None and "loss_scale" in saved:
        scaler = dict(saved["loss_scale"])

    def forward_backward(inputs, masks, targets, values):
        n = args.split_batch
        with autocast:
            logits, predicted = train_network(inputs, masks)[:2]
            p_loss = policy_loss(logits.float(), targets, masks, args.temperature)
            v_loss = F.mse_loss(predicted.float(), values)
            loss = p_loss + args.value_weight * v_loss
        if args.precision == "fp16":
            (loss * (scaler["scale"] / n)).backward()
        elif n == 1:
            loss.backward()
            return logits, p_loss, v_loss
        else:
            (loss / n).backward()
        return logits.detach(), p_loss.detach() / n, v_loss.detach() / n

    def unscale() -> bool:
        grads = [p.grad for p in network.parameters() if p.grad is not None]
        torch._foreach_div_(grads, scaler["scale"])
        if all(bool(torch.isfinite(g).all()) for g in grads):
            scaler["clean"] += 1
            if scaler["clean"] >= 2000:
                scaler["scale"], scaler["clean"] = scaler["scale"] * 2, 0
            return True
        scaler["scale"], scaler["clean"] = scaler["scale"] / 2, 0
        scaler["skipped"] += 1
        return False

    first = 1
    if saved is not None:
        first = saved["step"] + 1
        if first > args.steps:
            print("Training already complete")
            return
        text = (args.out / "log.jsonl").read_text(errors="replace")
        kept = [
            line
            for line in map(log_line, text.splitlines())
            if line is not None and json.loads(line)["step"] <= saved["step"]
        ]
        (args.out / "log.jsonl").write_text("".join(line + "\n" for line in kept))
        print(f"resumed after step {saved['step']}", flush=True)

    with open(args.out / "log.jsonl", "a") as log:
        if saved is None:
            evaluate(0, log)
        started, totals = time.time(), np.zeros(3)
        if saved is not None and "totals" in saved:
            totals[:] = saved["totals"].cpu().numpy()
        for step, (inputs, masks, targets, values, _tops) in enumerate(loader, start=first):
            lr = schedule_lr(step, args)
            set_lr(optimizer, lr)
            inputs, masks = inputs.to(device), masks.to(device)
            targets, values = targets.to(device), values.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.split_batch == 1:
                logits, p_loss, v_loss = forward_backward(inputs, masks, targets, values)
            else:
                chunks = [t.chunk(args.split_batch) for t in (inputs, masks, targets, values)]
                parts = [forward_backward(*part) for part in zip(*chunks, strict=True)]
                logits = torch.cat([part[0] for part in parts])
                p_loss = sum(part[1] for part in parts)
                v_loss = sum(part[2] for part in parts)
            if args.precision != "fp16" or unscale():
                if pruner and pruner.will_regrow(step):
                    pruner.capture_grads()
                if pruner and args.prune_mask_grad:
                    pruner.mask_grads(optimizer)
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
            if pruner is not None:
                pruner.after_step(step)
            totals += [
                p_loss.item(),
                v_loss.item(),
                (logits.argmax(1) == targets.argmax(1)).float().mean().item(),
            ]
            if step % 100 == 0:
                line = {
                    "step": step,
                    "policy_loss": totals[0] / 100,
                    "value_mse": totals[1] / 100,
                    "train_top1": totals[2] / 100,
                    "lr": lr,
                    "seconds": round(time.time() - started, 1),
                }
                if pruner is not None:
                    line["nonzero"] = pruner.nonzero()
                if args.precision == "fp16":
                    line["loss_scale"], line["overflow_skips"] = scaler["scale"], scaler["skipped"]
                log.write(json.dumps(line) + "\n")
                log.flush()
                totals[:] = 0
            if step % args.eval_interval == 0 or step == args.steps:
                save_checkpoint(args.out, step, settings, network)
                evaluate(step, log)
                keep_state(step)
            elif args.resume_every and step % args.resume_every == 0:
                keep_state(step)
            if step == args.steps or step == args.stop_after:
                break


if __name__ == "__main__":
    main()
