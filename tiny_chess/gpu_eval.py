"""Opt-in fp32 GPU-batched inference server for parallel CPU evaluation workers."""

import contextlib
import multiprocessing
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tiny_chess.games import Game, Position, make_game
from tiny_chess.network import Network, encode
from tiny_chess.training.checkpoints import load_checkpoint


@dataclass(frozen=True)
class ModelMeta:
    game: str
    rule_features: tuple[str, ...] = ()


class BatchedInferenceClient:
    def __init__(
        self,
        worker_id: int,
        request_queue: multiprocessing.Queue,
        reply_conn: Connection,
        metas: dict[str, ModelMeta],
    ) -> None:
        self._worker_id = worker_id
        self._request_queue = request_queue
        self._reply_conn = reply_conn
        self._metas = metas
        self._games: dict[str, Game] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_worker_id": self._worker_id,
            "_request_queue": self._request_queue,
            "_reply_conn": self._reply_conn,
            "_metas": self._metas,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._games = {}

    def _game(self, model_key: str) -> Game:
        game = self._games.get(model_key)
        if game is None:
            meta = self._metas.get(model_key)
            if meta is None:
                raise RuntimeError(f"batched inference failed: unknown model {model_key!r}")
            game = make_game(meta.game, meta.rule_features)
            self._games[model_key] = game
        return game

    def choose_move(self, model_key: str, position: Position) -> Any:
        inputs, masks = encode([self._game(model_key).adopt(position)])
        self._request_queue.put((self._worker_id, model_key, inputs[0], masks[0]))
        status, payload = self._reply_conn.recv()
        if status != "ok":
            raise RuntimeError(f"batched inference failed for {model_key!r}: {payload}")
        return position.index_to_move(payload)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._reply_conn.close()


class BatchedNetworkMover:
    timed = False

    def __init__(self, client: BatchedInferenceClient, model_key: str = "subject") -> None:
        self.client = client
        self.model_key = model_key

    def move(
        self,
        position: Position,
        limit: Any = None,
        game: object = None,
        played: Any = (),
    ) -> Any:
        return self.client.choose_move(self.model_key, position)

    def close(self) -> None:
        self.client.close()


class BatchedInferenceServer:
    def __init__(
        self,
        checkpoints: dict[str, Path],
        device: str,
        max_batch: int = 32,
        coalesce_ms: float = 3.0,
    ) -> None:
        if not checkpoints:
            raise ValueError("checkpoints must not be empty")
        if max_batch < 1:
            raise ValueError(f"max_batch must be at least 1, not {max_batch}")
        if coalesce_ms < 0.0:
            raise ValueError(f"coalesce_ms must be at least 0, not {coalesce_ms}")
        self.device = device
        self.max_batch = max_batch
        self.coalesce_ms = coalesce_ms
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self._networks: dict[str, Network] = {}
        self.metas: dict[str, ModelMeta] = {}
        for key, path in checkpoints.items():
            ckpt = load_checkpoint(Path(path))
            self._networks[key] = ckpt.network.float().eval().to(device)
            self.metas[key] = ModelMeta(
                game=ckpt.settings.game,
                rule_features=tuple(ckpt.settings.network.rule_features),
            )

        self._ctx = multiprocessing.get_context("spawn")
        self._request_queue: multiprocessing.Queue = self._ctx.Queue()
        self._lock = threading.Lock()
        self._next_worker_id = 0
        self._reply_sends: dict[int, Connection] = {}
        self._reply_recvs: list[Connection] = []
        self._stats = {"batches": 0, "requests": 0, "max_batch_seen": 0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def make_client(self) -> BatchedInferenceClient:
        recv_conn, send_conn = self._ctx.Pipe(duplex=False)
        with self._lock:
            worker_id = self._next_worker_id
            self._next_worker_id += 1
            self._reply_sends[worker_id] = send_conn
            self._reply_recvs.append(recv_conn)
        return BatchedInferenceClient(worker_id, self._request_queue, recv_conn, dict(self.metas))

    def start(self) -> "BatchedInferenceServer":
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._serve, name="batched-inference", daemon=True
            )
            self._thread.start()
        return self

    def __enter__(self) -> "BatchedInferenceServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _send_reply(self, worker_id: int, message: tuple[str, Any]) -> None:
        with self._lock:
            conn = self._reply_sends.get(worker_id)
        if conn is not None:
            with contextlib.suppress(BrokenPipeError, EOFError, OSError):
                conn.send(message)

    def _run_batch(self, batch: list[tuple[int, str, np.ndarray, np.ndarray]]) -> None:
        grouped: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
        for worker_id, model_key, inputs, mask in batch:
            grouped[model_key].append((worker_id, inputs, mask))
        for model_key, items in grouped.items():
            size = len(items)
            with self._lock:
                self._stats["requests"] += size
                self._stats["batches"] += 1
                if size > self._stats["max_batch_seen"]:
                    self._stats["max_batch_seen"] = size
            try:
                net = self._networks[model_key]
                batch_inputs = np.stack([item[1] for item in items])
                batch_masks = np.stack([item[2] for item in items])
                with torch.inference_mode():
                    logits, _ = net.forward_arrays(batch_inputs, batch_masks)
                    indices = torch.softmax(logits, dim=-1).argmax(dim=-1).tolist()
            except Exception as exc:
                err = ("error", f"{type(exc).__name__}: {exc}")
                for worker_id, _, _ in items:
                    self._send_reply(worker_id, err)
            else:
                for (worker_id, _, _), idx in zip(items, indices, strict=True):
                    self._send_reply(worker_id, ("ok", int(idx)))

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._request_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except (EOFError, OSError, ValueError):
                break
            if first is None:
                break
            batch = [first]
            stop = False
            if self.max_batch > 1:
                deadline = time.monotonic() + self.coalesce_ms / 1000.0
                while len(batch) < self.max_batch and not self._stop.is_set():
                    remaining = deadline - time.monotonic()
                    try:
                        item = (
                            self._request_queue.get(timeout=remaining)
                            if remaining > 0.0
                            else self._request_queue.get_nowait()
                        )
                    except queue.Empty:
                        break
                    except (EOFError, OSError, ValueError):
                        stop = True
                        break
                    if item is None:
                        stop = True
                        break
                    batch.append(item)
            self._run_batch(batch)
            if stop:
                break

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10.0)
        with self._lock:
            conns = list(self._reply_sends.values()) + self._reply_recvs
            self._reply_sends.clear()
            self._reply_recvs.clear()
        for conn in conns:
            with contextlib.suppress(OSError):
                conn.close()
        with contextlib.suppress(OSError, ValueError):
            self._request_queue.close()
            self._request_queue.cancel_join_thread()
        self._networks.clear()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
