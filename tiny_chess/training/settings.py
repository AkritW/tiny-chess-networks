import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Self

BODIES = ("square_transformer",)
RULE_GROUPS = ("attacks", "pins", "moves", "counts", "material")
POLICY_HEADS = ("square", "attention")
RELATIVE_KEYS = ("none", "shared", "per_block")
ATTENTIONS = ("full", "no_value")
ATTENTION_BIASES = ("offset", "geometric", "none")
LOOP_SIGNALS = ("every_pass", "later_passes")
LOOP_DYNAMICS = ("none", "momentum")
INPUT_INJECTIONS = ("add", "gated", "none")
NORM_TYPES = ("layernorm", "rmsnorm")
INPUT_ACTIVATIONS = ("relu", "none", "gelu")


@dataclass(frozen=True)
class NetworkSettings:
    body: str = "square_transformer"
    d_model: int = 32
    heads: int = 4
    blocks: int = 8
    loops: int = 1
    loop_signal: str = "every_pass"
    loop_dynamics: str = "none"
    input_injection: str = "add"
    ffn_mult: int = 4
    ffn_hidden: int = 0
    relative_keys: str = "none"
    attention: str = "full"
    attention_bias: str = "offset"
    split_qkv: bool = False
    norm_type: str = "layernorm"
    qk_norm: bool = False
    linear_bias: bool = True
    input_activation: str = "relu"
    value_hidden: int = 64
    policy_head: str = "square"
    policy_key_size: int = 32
    policy_temperature: float = 1.0
    rule_features: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        unknown = sorted(set(self.rule_features) - set(RULE_GROUPS))
        if unknown or len(set(self.rule_features)) != len(self.rule_features):
            raise ValueError(
                f"network rule_features must be distinct names among {', '.join(RULE_GROUPS)}, "
                f"not {self.rule_features}"
            )
        if self.policy_temperature <= 0:
            raise ValueError(
                f"network policy_temperature must be above 0, not {self.policy_temperature}"
            )
        if self.policy_head not in POLICY_HEADS:
            raise ValueError(
                f"network policy_head must be one of {', '.join(POLICY_HEADS)}, "
                f"not {self.policy_head!r}"
            )
        if self.loops < 1:
            raise ValueError(f"network loops must be at least 1, not {self.loops}")
        if self.loop_signal not in LOOP_SIGNALS:
            raise ValueError(
                f"network loop_signal must be one of {', '.join(LOOP_SIGNALS)}, "
                f"not {self.loop_signal!r}"
            )
        if self.loop_dynamics not in LOOP_DYNAMICS:
            raise ValueError(
                f"network loop_dynamics must be one of {', '.join(LOOP_DYNAMICS)}, "
                f"not {self.loop_dynamics!r}"
            )
        if self.loop_dynamics != "none" and self.loops < 2:
            raise ValueError("network loop_dynamics needs loops above 1")
        if self.input_injection not in INPUT_INJECTIONS:
            raise ValueError(
                f"network input_injection must be one of {', '.join(INPUT_INJECTIONS)}, "
                f"not {self.input_injection!r}"
            )
        if self.relative_keys not in RELATIVE_KEYS:
            raise ValueError(
                f"network relative_keys must be one of {', '.join(RELATIVE_KEYS)}, "
                f"not {self.relative_keys!r}"
            )
        if self.attention not in ATTENTIONS:
            raise ValueError(
                f"network attention must be one of {', '.join(ATTENTIONS)}, not {self.attention!r}"
            )
        if self.attention_bias not in ATTENTION_BIASES:
            raise ValueError(
                f"network attention_bias must be one of {', '.join(ATTENTION_BIASES)}, "
                f"not {self.attention_bias!r}"
            )
        if self.norm_type not in NORM_TYPES:
            raise ValueError(
                f"network norm_type must be one of {', '.join(NORM_TYPES)}, not {self.norm_type!r}"
            )
        if self.input_activation not in INPUT_ACTIVATIONS:
            raise ValueError(
                f"network input_activation must be one of {', '.join(INPUT_ACTIVATIONS)}, "
                f"not {self.input_activation!r}"
            )
        if self.value_hidden < 0:
            raise ValueError(f"network value_hidden must not be negative, not {self.value_hidden}")
        if self.policy_key_size < 1:
            raise ValueError(
                f"network policy_key_size must be at least 1, not {self.policy_key_size}"
            )
        if self.ffn_hidden < 0:
            raise ValueError(f"network ffn_hidden must not be negative, not {self.ffn_hidden}")
        if self.body not in BODIES:
            raise ValueError(f"network body must be one of {', '.join(BODIES)}, not {self.body!r}")
        if self.d_model % self.heads:
            raise ValueError(
                f"network d_model ({self.d_model}) must be a multiple of heads ({self.heads})"
            )


@dataclass(frozen=True)
class EvaluationSettings:
    games: int = 40
    opening_moves: int = 4
    compute_cap: int = 0


@dataclass(frozen=True)
class Settings:
    game: str = "chess"
    seed: int = 0
    device: str = "cpu"
    network: NetworkSettings = field(default_factory=NetworkSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Self:
        return _from_dict(cls, values)

    @classmethod
    def from_file(cls, path: Path, **overrides: Any) -> Self:
        with path.open("rb") as file:
            values = tomllib.load(file)
        return cls.from_dict(values | overrides)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _from_dict[T](cls: type[T], values: dict[str, Any]) -> T:
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {', '.join(sorted(unknown))}")
    kwargs = {}
    for name, value in values.items():
        kind = known[name].type
        kwargs[name] = _from_dict(kind, value) if is_dataclass(kind) else value
    return cls(**kwargs)


def given_or_setting[T](given: T | None, setting: T) -> T:
    return setting if given is None else given
