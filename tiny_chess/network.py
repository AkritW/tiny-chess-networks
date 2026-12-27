from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from tiny_chess.games import Game, Position

ILLEGAL_LOGIT = -1e9

LOOP_SIGNALS = ("every_pass", "later_passes")
LOOP_DYNAMICS = ("none", "momentum")
INPUT_INJECTIONS = ("add", "gated", "none")
ATTENTION_BIASES = ("offset", "geometric", "none")
ATTENTIONS = ("full", "no_value")
NORM_TYPES = ("layernorm", "rmsnorm")
INPUT_ACTIVATIONS = ("relu", "none", "gelu")


def _same_position(position: Position) -> Position:
    return position


def input_size(game: Game) -> int:
    planes, rows, columns = game.plane_shape
    return planes * rows * columns + game.scalar_count


def encode(positions: Sequence[Position]) -> tuple[np.ndarray, np.ndarray]:
    inputs: np.ndarray | None = None
    masks: np.ndarray | None = None
    for row, position in enumerate(positions):
        encoded = position.input_planes()
        mask = position.legal_mask()
        if inputs is None or masks is None:
            split = encoded.planes.size
            size = split + encoded.scalars.size
            inputs = np.empty((len(positions), size), dtype=np.float32)
            masks = np.empty((len(positions), mask.size), dtype=bool)
        inputs[row, :split] = encoded.planes.reshape(-1)
        inputs[row, split:] = encoded.scalars
        masks[row] = mask
    assert inputs is not None and masks is not None, "no positions to encode"
    return inputs, masks


def _square_offsets(rows: int, columns: int) -> torch.Tensor:
    square = torch.arange(rows * columns)
    row, column = square // columns, square % columns
    row_offset = row[:, None] - row[None, :] + rows - 1
    column_offset = column[:, None] - column[None, :] + columns - 1
    return row_offset * (2 * columns - 1) + column_offset


def _geometric_templates(rows: int, columns: int) -> torch.Tensor:
    square = torch.arange(rows * columns)
    row, col = square // columns, square % columns
    dr = row[:, None] - row[None, :]
    dc = col[:, None] - col[None, :]
    adr, adc = dr.abs(), dc.abs()
    cheb = torch.maximum(adr, adc)
    manh = adr + adc
    same_color = ((row[:, None] + col[:, None]) % 2) == ((row[None, :] + col[None, :]) % 2)
    templates = [
        (dr == 0) & (dc == 0),
        (dr == 0) & (dc > 0),
        (dr == 0) & (dc < 0),
        (dc == 0) & (dr > 0),
        (dc == 0) & (dr < 0),
        (dr == dc) & (dr > 0),
        (dr == dc) & (dr < 0),
        (dr == -dc) & (dr > 0),
        (dr == -dc) & (dr < 0),
        ((adr == 2) & (adc == 1)) | ((adr == 1) & (adc == 2)),
        cheb == 1,
        1.0 / (1.0 + cheb.float()),
        1.0 / (1.0 + manh.float()),
        dr.float() / max(rows - 1, 1),
        dc.float() / max(columns - 1, 1),
        same_color,
    ]
    return torch.stack([t.float() for t in templates], dim=0)


def _relative_key_table(offsets: torch.Tensor, width: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(int(offsets.max()) + 1, width) * 0.02)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        ffn_mult: int,
        offsets: torch.Tensor,
        board: tuple[int, int] = (8, 8),
        per_block_keys: bool = False,
        ffn_hidden: int = 0,
        attention: str = "full",
        attention_bias: str = "offset",
        split_qkv: bool = False,
        norm_type: str = "layernorm",
        qk_norm: bool = False,
        linear_bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError(f"d_model {d_model} is not a multiple of heads {heads}")
        if attention not in ATTENTIONS:
            raise ValueError(f"attention must be one of {', '.join(ATTENTIONS)}, not {attention!r}")
        if attention_bias not in ATTENTION_BIASES:
            raise ValueError(
                f"attention_bias must be one of {', '.join(ATTENTION_BIASES)}, "
                f"not {attention_bias!r}"
            )
        if norm_type not in NORM_TYPES:
            raise ValueError(f"norm_type must be one of {', '.join(NORM_TYPES)}, not {norm_type!r}")
        self.heads = heads
        self.values = attention == "full"
        self.split_qkv = split_qkv
        self.attention_bias = attention_bias
        norm_cls = nn.RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
        self.norm1: nn.Module = norm_cls(d_model)
        if split_qkv:
            self.q_proj = nn.Linear(d_model, d_model, bias=linear_bias)
            self.k_proj = nn.Linear(d_model, d_model, bias=linear_bias)
            if self.values:
                self.v_proj = nn.Linear(d_model, d_model, bias=linear_bias)
                self.proj = nn.Linear(d_model, d_model, bias=linear_bias)
        elif self.values:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=linear_bias)
            self.proj = nn.Linear(d_model, d_model, bias=linear_bias)
        else:
            self.qk = nn.Linear(d_model, 2 * d_model, bias=linear_bias)
        if qk_norm:
            self.q_norm: nn.Module | None = nn.RMSNorm(d_model // heads)
            self.k_norm: nn.Module | None = nn.RMSNorm(d_model // heads)
        else:
            self.q_norm = None
            self.k_norm = None
        if attention_bias == "offset":
            self.offset_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(heads, int(offsets.max()) + 1)
            )
            self.geo_bias: nn.Parameter | None = None
        elif attention_bias == "geometric":
            self.offset_bias = None
            self.geo_bias = nn.Parameter(torch.zeros(heads, 16))
            self.register_buffer("geo_templates", _geometric_templates(*board), persistent=False)
        else:
            self.offset_bias = None
            self.geo_bias = None
        self.register_buffer("offsets", offsets, persistent=False)
        self.norm2: nn.Module = norm_cls(d_model)
        hidden = ffn_hidden or ffn_mult * d_model
        self.ffn: nn.Module = nn.Sequential(
            nn.Linear(d_model, hidden, bias=linear_bias),
            nn.GELU(),
            nn.Linear(hidden, d_model, bias=linear_bias),
        )
        self.d_model, self.ffn_hidden = d_model, hidden
        self.relative_keys = (
            _relative_key_table(offsets, d_model // heads) if per_block_keys else None
        )

    def forward(
        self,
        tokens: torch.Tensor,
        shared_keys: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, squares, _ = tokens.shape
        normed = self.norm1(tokens)
        if self.split_qkv:
            query = self.q_proj(normed).reshape(batch, squares, self.heads, -1).transpose(1, 2)
            key = self.k_proj(normed).reshape(batch, squares, self.heads, -1).transpose(1, 2)
            raw_v = self.v_proj(normed) if self.values else normed
            value = raw_v.reshape(batch, squares, self.heads, -1).transpose(1, 2)
        elif self.values:
            qkv = self.qkv(normed).reshape(batch, squares, 3, self.heads, -1)
            query, key, value = qkv.permute(2, 0, 3, 1, 4)
        else:
            qk = self.qk(normed).reshape(batch, squares, 2, self.heads, -1)
            query, key = qk.permute(2, 0, 3, 1, 4)
            value = normed.reshape(batch, squares, self.heads, -1).transpose(1, 2)
        attended = self._attend(query, key, value, normed, shared_keys)
        tokens = tokens + (self.proj(attended) if self.values else attended)
        return tokens + self.ffn(self.norm2(tokens))

    def _attend(self, query, key, value, normed, shared_keys):
        batch, squares, width = normed.shape
        if self.q_norm is not None and self.k_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        bias: torch.Tensor | None = None
        if self.offset_bias is not None:
            bias = self.offset_bias[:, self.offsets].to(query.dtype)
        elif self.geo_bias is not None:
            bias = torch.einsum(
                "ht,tij->hij", self.geo_bias.to(query.dtype), self.geo_templates.to(query.dtype)
            )
        table = self.relative_keys if self.relative_keys is not None else shared_keys
        if table is not None:
            pairs = table[self.offsets].to(query.dtype)
            scale = query.shape[-1] ** -0.5
            term = torch.einsum("bhid,ijd->bhij", query, pairs) * scale
            bias = term if bias is None else bias + term
        attended = functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        return attended.transpose(1, 2).reshape(batch, squares, width)


class SquareTransformerBody(nn.Module):
    def __init__(
        self,
        game: Game,
        d_model: int,
        heads: int,
        blocks: int,
        ffn_mult: int,
        loops: int = 1,
        loop_signal: str = "every_pass",
        relative_keys: str = "none",
        ffn_hidden: int = 0,
        attention: str = "full",
        attention_bias: str = "offset",
        split_qkv: bool = False,
        input_injection: str = "add",
        norm_type: str = "layernorm",
        qk_norm: bool = False,
        linear_bias: bool = True,
        input_activation: str = "relu",
        loop_dynamics: str = "none",
    ) -> None:
        super().__init__()
        if loops < 1:
            raise ValueError(f"loops must be at least 1, not {loops}")
        if loop_signal not in LOOP_SIGNALS:
            raise ValueError(
                f"loop_signal must be one of {', '.join(LOOP_SIGNALS)}, not {loop_signal!r}"
            )
        if loop_dynamics not in LOOP_DYNAMICS:
            raise ValueError(
                f"loop_dynamics must be one of {', '.join(LOOP_DYNAMICS)}, not {loop_dynamics!r}"
            )
        if loop_dynamics != "none" and loops < 2:
            raise ValueError(f"loop_dynamics {loop_dynamics!r} needs loops above 1, not {loops}")
        if input_injection not in INPUT_INJECTIONS:
            raise ValueError(
                f"input_injection must be one of {', '.join(INPUT_INJECTIONS)}, "
                f"not {input_injection!r}"
            )
        if input_activation not in INPUT_ACTIVATIONS:
            raise ValueError(
                f"input_activation must be one of {', '.join(INPUT_ACTIVATIONS)}, "
                f"not {input_activation!r}"
            )
        planes, rows, columns = game.plane_shape
        self.planes, self.squares = planes, rows * columns
        self.scalar_count = game.scalar_count
        self.input_layer = nn.Linear(planes + game.scalar_count, d_model)
        self.square_embedding = nn.Parameter(torch.randn(self.squares, d_model) * 0.02)
        offsets = _square_offsets(rows, columns)
        shape = dict(
            board=(rows, columns),
            per_block_keys=relative_keys == "per_block",
            ffn_hidden=ffn_hidden,
            attention=attention,
            attention_bias=attention_bias,
            split_qkv=split_qkv,
            norm_type=norm_type,
            qk_norm=qk_norm,
            linear_bias=linear_bias,
        )
        self.input_activation = input_activation
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, heads, ffn_mult, offsets, **shape) for _ in range(blocks)
        )
        self.final_norm: nn.Module = (
            nn.RMSNorm(d_model) if norm_type == "rmsnorm" else nn.LayerNorm(d_model)
        )
        self.loops, self.later_passes = loops, loop_signal == "later_passes"
        self.loop_dynamics = loop_dynamics
        self.input_injection = input_injection
        if loops > 1 and self.later_passes:
            self.loop_embedding = nn.Parameter(torch.zeros(loops - 1, d_model))
        elif loops > 1:
            self.loop_embedding = nn.Parameter(torch.randn(loops, d_model) * 0.02)
        if loops > 1 and input_injection == "gated":
            self.input_gate: nn.Parameter | None = nn.Parameter(torch.zeros(loops - 1))
        else:
            self.input_gate = None
        if loop_dynamics == "momentum":
            self.loop_step_log_scale: nn.Parameter | None = nn.Parameter(torch.zeros(loops))
            self.loop_momentum: nn.Parameter | None = nn.Parameter(torch.zeros(loops - 1))
        else:
            self.loop_step_log_scale = None
            self.loop_momentum = None
        self.relative_keys: nn.Parameter | None = None
        if relative_keys == "shared":
            self.relative_keys = _relative_key_table(offsets, d_model // heads)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        split = self.planes * self.squares
        planes = inputs[:, :split].reshape(-1, self.planes, self.squares).transpose(1, 2)
        scalars = inputs[:, split:].unsqueeze(1).expand(-1, self.squares, -1)
        tokens = self.input_layer(torch.cat((planes, scalars), dim=-1))
        if self.input_activation == "relu":
            tokens = functional.relu(tokens)
        elif self.input_activation == "gelu":
            tokens = functional.gelu(tokens)
        tokens = tokens + self.square_embedding
        if self.loops == 1:
            for block in self.blocks:
                tokens = block(tokens, self.relative_keys)
            return self.final_norm(tokens)
        embedded = tokens
        prev_delta: torch.Tensor | None = None
        for loop in range(self.loops):
            tokens_before = tokens
            x_in = tokens
            if self.later_passes:
                if loop:
                    x_in = x_in + self.loop_embedding[loop - 1]
            else:
                x_in = x_in + self.loop_embedding[loop]
            if loop:
                if self.input_injection == "add":
                    x_in = x_in + embedded
                elif self.input_injection == "gated":
                    assert self.input_gate is not None
                    gate = torch.sigmoid(self.input_gate[loop - 1]).to(x_in.dtype)
                    x_in = x_in + gate * embedded
            y = x_in
            for block in self.blocks:
                y = block(y, self.relative_keys)
            if self.loop_dynamics == "momentum":
                assert self.loop_step_log_scale is not None and self.loop_momentum is not None
                block_delta = y - x_in
                alpha = torch.exp(self.loop_step_log_scale[loop]).to(tokens.dtype)
                new_tokens = x_in + alpha * block_delta
                if loop > 0:
                    assert prev_delta is not None
                    beta = torch.tanh(self.loop_momentum[loop - 1]).to(tokens.dtype)
                    new_tokens = new_tokens + beta * prev_delta
                prev_delta = new_tokens - tokens_before
                tokens = new_tokens
            else:
                tokens = y
        return self.final_norm(tokens)


class SquarePolicyHead(nn.Module):
    def __init__(self, game: Game, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, game.square_move_types)
        index = torch.tensor(game.square_policy_index, dtype=torch.long)
        self.register_buffer("index", index, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.linear(tokens).flatten(1).index_select(1, self.index)


class AttentionPolicyHead(nn.Module):
    def __init__(self, game: Game, d_model: int, key_size: int) -> None:
        super().__init__()
        self.query = nn.Linear(d_model, key_size)
        self.key = nn.Linear(d_model, key_size)
        self.promotion = nn.Linear(key_size, 3)
        self.scale = key_size**-0.5
        squares, offsets = game.attention_policy_index
        self.register_buffer("squares", torch.tensor(squares), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        keys = self.key(tokens)
        pairs = torch.einsum("bfk,btk->bft", self.query(tokens), keys) * self.scale
        promotions = self.promotion(keys).flatten(1)
        padded = torch.cat([promotions.new_zeros(len(tokens), 1), promotions], dim=1)
        return pairs.flatten(1).index_select(1, self.squares) + padded.index_select(1, self.offsets)


class PooledValueHead(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d_model, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.layers(tokens.mean(dim=1))


class Network(nn.Module):
    def __init__(
        self,
        body: nn.Module,
        policy_head: nn.Module,
        value_head: nn.Module | None,
        game: Game | None = None,
    ) -> None:
        super().__init__()
        self.body = body
        self.game = game
        self.adopt = game.adopt if game is not None else _same_position
        self.policy_head = policy_head
        self.value_head = value_head
        self.temperature = 1.0

    @classmethod
    def square_transformer(
        cls,
        game: Game,
        d_model: int,
        heads: int,
        blocks: int,
        ffn_mult: int,
        value_hidden: int,
        policy_head: str = "square",
        key_size: int = 32,
        loops: int = 1,
        **variants: object,
    ) -> "Network":
        if policy_head == "attention":
            policy: nn.Module = AttentionPolicyHead(game, d_model, key_size)
        else:
            policy = SquarePolicyHead(game, d_model)
        body = SquareTransformerBody(game, d_model, heads, blocks, ffn_mult, loops, **variants)
        value_head: nn.Module | None = (
            PooledValueHead(d_model, value_hidden) if value_hidden > 0 else None
        )
        return cls(body, policy, value_head, game)

    def weights(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self, inputs: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = self.heads(inputs)
        if self.temperature != 1.0:
            logits = logits / self.temperature
        if logits.dtype == torch.float16:  # -1e9 overflows fp16
            logits = logits.float()
        return logits.masked_fill(~masks, ILLEGAL_LOGIT), values

    def heads(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.body(inputs)
        if self.value_head is None:
            values = features.new_zeros(features.shape[0])
        else:
            values = torch.tanh(self.value_head(features)).squeeze(-1)
        return self.policy_head(features), values

    def forward_arrays(
        self, inputs: np.ndarray, masks: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = self(
            torch.from_numpy(inputs).to(self.device), torch.from_numpy(masks).to(self.device)
        )
        return logits.float().cpu(), values.float().cpu()

    @torch.no_grad()
    def policy_and_value(self, positions: Sequence[Position]) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = self.forward_arrays(*encode([self.adopt(p) for p in positions]))
        return torch.softmax(logits, dim=-1), values


def raw_play_move(network: Network, position: Position) -> object:
    policy, _ = network.policy_and_value([position])
    return position.index_to_move(int(policy[0].argmax()))
