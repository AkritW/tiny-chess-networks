from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np

CUT_OFF = "cut_off"


class Outcome(Enum):
    WIN = 1
    DRAW = 0
    LOSS = -1


def outcome(result: float) -> Outcome:
    if result > 0:
        return Outcome.WIN
    if result < 0:
        return Outcome.LOSS
    return Outcome.DRAW


@dataclass(frozen=True)
class InputPlanes:
    planes: np.ndarray
    scalars: np.ndarray


class Position[Move](ABC):
    @abstractmethod
    def legal_moves(self) -> list[Move]: ...

    @abstractmethod
    def play(self, move: Move) -> "Position[Move]": ...

    @abstractmethod
    def legal_mask(self) -> np.ndarray: ...

    @abstractmethod
    def is_over(self) -> bool: ...

    @abstractmethod
    def result(self) -> float | None: ...

    @abstractmethod
    def ending(self) -> str | None: ...

    @abstractmethod
    def input_planes(self) -> InputPlanes: ...

    @abstractmethod
    def move_to_index(self, move: Move) -> int: ...

    @abstractmethod
    def index_to_move(self, index: int) -> Move: ...


class Game[Move](ABC):
    name: str
    policy_size: int
    plane_shape: tuple[int, int, int]
    scalar_count: int
    endings: tuple[str, ...]
    square_move_types: int
    square_policy_index: tuple[int, ...]
    attention_policy_index: tuple[tuple[int, ...], tuple[int, ...]]

    @abstractmethod
    def initial_position(self) -> Position[Move]: ...

    def adopt(self, position: Position[Move]) -> Position[Move]:
        return position
