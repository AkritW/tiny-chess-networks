"""Label chess positions with an Lc0 ONNX network as a distillation teacher."""

import argparse
import io
import itertools
import json
import mmap
import os
import random
import re
import struct
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.pgn
import numpy as np

HISTORY, PLANES = 8, 112
ALL = (1 << 64) - 1
PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def lc0_move_list() -> list[str]:
    """Lc0's 1,858 policy moves (queen/knight moves, then q/r/b promotions)."""
    moves, promotions = [], []
    for f in chess.SQUARES:
        for t in chess.SQUARES:
            df = chess.square_file(t) - chess.square_file(f)
            dr = chess.square_rank(t) - chess.square_rank(f)
            queen = (df, dr) != (0, 0) and (df == 0 or dr == 0 or abs(df) == abs(dr))
            knight = {abs(df), abs(dr)} == {1, 2}
            if not (queen or knight):
                continue
            name = chess.square_name(f) + chess.square_name(t)
            moves.append(name)
            if chess.square_rank(f) == 6 and dr == 1 and abs(df) <= 1:
                promotions.extend(name + p for p in "qrb")
    return moves + promotions


LC0_INDEX = {name: i for i, name in enumerate(lc0_move_list())}


def lc0_index(board: chess.Board, move: chess.Move) -> int:
    to = move.to_square
    if board.is_castling(move):  # Lc0 encodes castling as king onto rook
        rank = chess.square_rank(move.from_square)
        to = chess.square(7 if board.is_kingside_castling(move) else 0, rank)
    f, t = move.from_square, to
    if board.turn == chess.BLACK:
        f, t = chess.square_mirror(f), chess.square_mirror(t)
    name = chess.square_name(f) + chess.square_name(t)
    if move.promotion and move.promotion != chess.KNIGHT:
        name += chess.piece_symbol(move.promotion)
    return LC0_INDEX[name]


def our_move(move: chess.Move) -> int:
    return move.from_square + 64 * move.to_square + 4096 * (move.promotion or 0)


def flip(bb: int) -> int:
    return chess.flip_vertical(bb)


def encode_game(text: str, *, with_marks: bool = False) -> dict | None:
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.headers.get("SetUp") == "1" or "FEN" in game.headers:
        return None
    if game.headers.get("Variant", "Standard") not in ("Standard", "From Position"):
        return None
    board = game.board()
    played = list(game.mainline_moves())
    seen: dict = {}
    snaps = []  # per ply: white bitboards, black bitboards, repetition
    out = {"masks": [], "rule50": [], "fens": [], "ply": [], "played": [], "moves": [],
           "lc0": []}  # fmt: skip
    if with_marks:
        from tiny_chess.games.chess import ChessPosition

        position = ChessPosition()
        selected = (
            set(map(int, game.headers["MarkPlies"].split()))
            if "MarkPlies" in game.headers
            else None
        )
        out.update(marks=[], rep=[])
    for ply in range(len(played) + 1):
        if with_marks and (position.is_over() or ply == len(played)):
            break
        key = board._transposition_key()
        repeated = seen.get(key, 0) >= 1
        seen[key] = seen.get(key, 0) + 1
        white = [board.pieces_mask(p, chess.WHITE) for p in PIECES]
        black = [board.pieces_mask(p, chess.BLACK) for p in PIECES]
        snaps.append((white, black, repeated))
        legal = list(board.legal_moves)
        use = bool(legal)
        if with_marks:
            marks = position.repetition_marks()
            use = marks.any() and (selected is None or ply in selected)
            if use:
                out["marks"].append((2 * marks).astype(np.uint8))
                out["rep"].append(int(repeated))
        if use:
            us = board.turn
            masks = []
            for i in range(HISTORY):
                if ply - i < 0:
                    masks.extend([0] * 13)
                    continue
                w, b, rep = snaps[ply - i]
                if us == chess.WHITE:
                    masks.extend(w + b)
                else:
                    masks.extend([flip(x) for x in b] + [flip(x) for x in w])
                masks.append(ALL if rep else 0)
            masks += [ALL if board.has_queenside_castling_rights(us) else 0,
                      ALL if board.has_kingside_castling_rights(us) else 0,
                      ALL if board.has_queenside_castling_rights(not us) else 0,
                      ALL if board.has_kingside_castling_rights(not us) else 0,
                      ALL if us == chess.BLACK else 0, 0, 0, ALL]  # fmt: skip
            out["masks"].append(masks)
            out["rule50"].append(board.halfmove_clock)
            out["fens"].append(board.fen().encode())
            out["ply"].append(ply)
            out["played"].append(our_move(played[ply]) if ply < len(played) else -1)
            out["moves"].append([our_move(m) for m in legal])
            out["lc0"].append([lc0_index(board, m) for m in legal])
        if ply < len(played):
            if with_marks:
                position = position.play(played[ply])
            board.push(played[ply])
    return out if out["fens"] else None


def encode_fen(fen: str, best: str) -> dict | None:
    """Encode a single FEN using Lc0's HistoryFill=fen_only (empty history for startpos)."""
    board = chess.Board(fen)
    legal = list(board.legal_moves)
    if not legal:
        return None
    us = board.turn
    white = [board.pieces_mask(p, chess.WHITE) for p in PIECES]
    black = [board.pieces_mask(p, chess.BLACK) for p in PIECES]
    if us == chess.WHITE:
        now = white + black
    else:
        now = [flip(x) for x in black] + [flip(x) for x in white]
    before = list(now)
    if board.ep_square is not None:  # their pawn went from rank 7 to rank 5, seen from us
        file = chess.square_file(board.ep_square)
        before[6] = (
            before[6] & ~chess.BB_SQUARES[chess.square(file, 4)]
            | chess.BB_SQUARES[chess.square(file, 6)]
        )
    start = board.board_fen() == chess.STARTING_BOARD_FEN and us == chess.WHITE
    masks = [*now, 0]
    for _ in range(HISTORY - 1):
        masks += [0] * 13 if start else [*before, 0]
    masks += [ALL if board.has_queenside_castling_rights(us) else 0,
              ALL if board.has_kingside_castling_rights(us) else 0,
              ALL if board.has_queenside_castling_rights(not us) else 0,
              ALL if board.has_kingside_castling_rights(not us) else 0,
              ALL if us == chess.BLACK else 0, 0, 0, ALL]  # fmt: skip
    move = board.parse_uci(best) if best else None
    return {"masks": [masks], "rule50": [board.halfmove_clock], "fens": [board.fen().encode()],
            "ply": [0], "played": [our_move(move) if move else -1],
            "moves": [[our_move(m) for m in legal]],
            "lc0": [[lc0_index(board, m) for m in legal]]}  # fmt: skip


def read_bag(path: Path):
    file = open(path, "rb")  # noqa: SIM115 (kept open for the mmap)
    data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    (index_start,) = struct.unpack("<Q", data[-8:])
    count = (len(data) - index_start) // 8
    ends = np.frombuffer(data, dtype="<i8", count=count, offset=index_start)

    def record(k: int) -> tuple[str, str]:
        raw = data[(int(ends[k - 1]) if k else 0) : int(ends[k])]
        length, at, shift = 0, 0, 0
        while True:
            byte = raw[at]
            at += 1
            length |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                break
        return raw[at : at + length].decode(), raw[at + length :].decode()

    return count, record


def planes(masks: np.ndarray, rule50: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(masks.astype("<u8").view(np.uint8), bitorder="little")
    x = bits.reshape(len(masks), PLANES, 8, 8).astype(np.float32)
    x[:, 109] = rule50[:, None, None]
    return x


def games(path: Path):
    lines: list[str] = []
    with open(path, errors="replace") as file:
        for line in file:
            if line.startswith("[Event ") and any(not x.startswith("[") and x.strip()
                                                    for x in lines):  # fmt: skip
                yield "".join(lines)
                lines = []
            lines.append(line)
    if lines:
        yield "".join(lines)


def session(model: str, cpu: bool = False):
    import onnxruntime as ort

    if cpu:
        # Match taskset affinity so onnxruntime doesn't pin threads outside it.
        options = ort.SessionOptions()
        options.intra_op_num_threads = len(os.sched_getaffinity(0))
        options.inter_op_num_threads = 1
        return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    s = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
    if "CUDAExecutionProvider" not in s.get_providers():
        sys.exit("onnxruntime could not use the GPU (are the CUDA libraries on LD_LIBRARY_PATH?)")
    return s


def evaluate(s, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = [o.name for o in s.get_outputs()]
    out = dict(zip(names, s.run(None, {s.get_inputs()[0].name: x}), strict=True))
    return out["/output/policy"], out["/output/wdl"], out.get("/output/mlh")


class Shard:
    def __init__(self):
        self.parts: dict[str, list] = {k: [] for k in
                                       ("fens", "game", "ply", "played", "moves", "logits",
                                        "wdl", "mlh", "counts")}  # fmt: skip

    def add(self, rows: dict, game: np.ndarray, logits, wdl, mlh):
        n = len(rows["fens"])
        self.parts["fens"] += rows["fens"]
        self.parts["game"].append(game)
        for key in ("marks", "rep"):
            if key in rows:
                self.parts.setdefault(key, []).append(np.asarray(rows[key], dtype=np.uint8))
        self.parts["ply"].append(np.array(rows["ply"], np.int16))
        self.parts["played"].append(np.array(rows["played"], np.int16))
        self.parts["counts"].append(np.array([len(m) for m in rows["moves"]], np.int64))
        self.parts["moves"].append(np.concatenate([np.array(m, np.int16) for m in rows["moves"]]))
        idx = np.concatenate([np.array(m, np.int64) for m in rows["lc0"]])
        pos = np.repeat(np.arange(n), self.parts["counts"][-1])
        self.parts["logits"].append(logits[pos, idx].astype(np.float16))
        self.parts["wdl"].append(wdl.astype(np.float16))
        self.parts["mlh"].append((mlh if mlh is not None else np.zeros((n, 1))).astype(np.float16))

    def __len__(self):
        return len(self.parts["fens"])

    def write(self, folder: Path, info: dict):
        tmp = folder.with_name(folder.name + ".tmp")
        tmp.mkdir(parents=True)
        p = self.parts
        np.save(tmp / "fens.npy", np.array(p["fens"]))
        for k in ("game", "ply", "played", "moves", "logits", "wdl", "mlh"):
            np.save(tmp / f"{k}.npy", np.concatenate(p[k]))
        for key in ("marks", "rep"):
            if key in p:
                np.save(tmp / f"{key}.npy", np.concatenate(p[key]))
        counts = np.concatenate(p["counts"])
        np.save(tmp / "starts.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
        (tmp / "info.json").write_text(json.dumps(info, indent=1) + "\n")
        tmp.rename(folder)


def items(path: Path):
    if path.suffix == ".bag":
        count, record = read_bag(path)
        return (record(k) for k in range(count))
    return games(path)


def chunks(path: Path, skip: int, size: int):
    batch = []
    for number, text in enumerate(items(path)):
        if number >= skip:
            batch.append((number, text))
            if len(batch) == size:
                yield batch
                batch = []
    if batch:
        yield batch


@contextmanager
def setting(event: threading.Event):
    try:
        yield
    finally:
        event.set()


def bounded(items, slots: threading.Semaphore, stop: threading.Event):
    """Yield items gated by `slots` to bound encoder backlog; exits early if `stop` is set."""
    items = iter(items)
    while True:
        while not slots.acquire(timeout=0.5):
            if stop.is_set():
                return
        try:
            item = next(items)
        except StopIteration:
            return
        yield item


def encode_chunk(batch, *, with_marks=False):
    return [
        (
            number,
            encode_fen(*item)
            if isinstance(item, tuple)
            else encode_game(item, with_marks=with_marks),
        )
        for number, item in batch
    ]


def label(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    for tmp in args.out.glob("shard-*.tmp"):
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    done = sorted(args.out.glob("shard-[0-9][0-9][0-9][0-9]"))
    infos = [json.loads((d / "info.json").read_text()) for d in done]
    if any((folder / "marks.npy").exists() != args.with_marks for folder in done):
        raise SystemExit("Cannot mix marked and ordinary shards in the same output folder")
    next_game = max((i["games_end"] for i in infos), default=0)
    total = sum(i["positions"] for i in infos)
    s = session(args.model, cpu=True) if getattr(args, "cpu", False) else session(args.model)
    shard, start_game, start = Shard(), next_game, time.time()
    pending: dict = {k: [] for k in ("masks", "rule50", "fens", "ply", "played", "moves", "lc0")}
    if args.with_marks:
        pending.update(marks=[], rep=[])
    pending_game: list = []

    def run_pending():
        n = len(pending["fens"])
        if not n:
            return
        x = planes(np.array(pending["masks"], np.uint64), np.array(pending["rule50"], np.float32))
        logits, wdl, mlh = [], [], []
        for i in range(0, n, args.batch):
            p, w, m = evaluate(s, x[i : i + args.batch])
            logits.append(p), wdl.append(w), mlh.append(m)
        shard.add(pending, np.array(pending_game, np.int32), np.concatenate(logits),
                  np.concatenate(wdl), None if mlh[0] is None else np.concatenate(mlh))  # fmt: skip
        for v in pending.values():
            v.clear()
        pending_game.clear()

    slots, stop = threading.Semaphore(32 * args.jobs), threading.Event()
    # Set stop before Pool exits (LIFO) so a blocked reader cannot deadlock shutdown.
    with Pool(args.jobs) as pool, setting(stop):
        reading = bounded(chunks(args.pgn, next_game, 64), slots, stop)
        encoder = partial(encode_chunk, with_marks=args.with_marks)
        for results in pool.imap(encoder, reading):
            slots.release()
            for number, rows in results:
                next_game = number + 1
                if rows is None:
                    continue
                for k in pending:
                    pending[k] += rows[k]
                pending_game += [number] * len(rows["fens"])
            if len(pending["fens"]) >= 16 * args.batch:
                run_pending()
            if len(shard) + len(pending["fens"]) >= args.shard_positions:
                run_pending()
                info = {"pgn": str(args.pgn), "model": str(args.model),
                        "games_start": start_game, "games_end": next_game,
                        "positions": len(shard)}  # fmt: skip
                shard.write(args.out / f"shard-{len(done):04d}", info)
                total += len(shard)
                rate = total / (time.time() - start)
                print(f"shard {len(done)}: games {start_game}-{next_game}, {total:,} positions, "
                      f"{rate:,.0f}/s", flush=True)  # fmt: skip
                done.append(args.out / f"shard-{len(done):04d}")
                shard, start_game = Shard(), next_game
                if args.positions and total >= args.positions:
                    break
    run_pending()
    if len(shard):
        info = {"pgn": str(args.pgn), "model": str(args.model), "games_start": start_game,
                "games_end": next_game, "positions": len(shard)}  # fmt: skip
        shard.write(args.out / f"shard-{len(done):04d}", info)
        total += len(shard)
    print(json.dumps({"positions": total, "shards": len(done) + bool(len(shard))}))


LOOKAHEAD_SHARE, LOOKAHEAD_MOVES = 0.02, 8


def selected_moves(starts: np.ndarray, logits: np.ndarray) -> list[np.ndarray]:
    """Indices of up to LOOKAHEAD_MOVES per position with softmax >= LOOKAHEAD_SHARE."""
    starts = np.asarray(starts, np.int64)
    x = np.asarray(logits, np.float64)
    sizes = np.diff(starts)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    e = np.exp(x - np.maximum.reduceat(x, starts[:-1])[owner])
    p = e / np.add.reduceat(e, starts[:-1])[owner]
    keep = np.flatnonzero(p >= LOOKAHEAD_SHARE)
    keep = keep[np.lexsort((keep, -p[keep], owner[keep]))]
    bounds = np.searchsorted(owner[keep], np.arange(len(sizes) + 1))
    return [keep[a : min(b, a + LOOKAHEAD_MOVES)] for a, b in itertools.pairwise(bounds)]


def seen_from(board: chess.Board, us: chess.Color) -> list[int]:
    white = [board.pieces_mask(p, chess.WHITE) for p in PIECES]
    black = [board.pieces_mask(p, chess.BLACK) for p in PIECES]
    if us == chess.WHITE:
        return white + black
    return [flip(x) for x in black] + [flip(x) for x in white]


def child(root: chess.Board, move: chess.Move) -> tuple[float | None, list[int] | None, int]:
    """Return exact root-side score if terminal, else Lc0 fen_only planes for `root` + `move`."""
    board = root.copy(stack=False)
    board.push(move)
    if board.is_checkmate():  # checkmate first: mate on the 100th ply still wins
        return 1.0, None, 0
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.5, None, 0
    us = board.turn
    before = seen_from(root, us)
    fill = list(before)
    if root.ep_square is not None:  # seen from child's side, root's ep pawn is ours (rank 4 -> 2)
        file = chess.square_file(root.ep_square)
        fill[0] = (fill[0] & ~chess.BB_SQUARES[chess.square(file, 3)]
                   | chess.BB_SQUARES[chess.square(file, 1)])  # fmt: skip
    start = root.board_fen() == chess.STARTING_BOARD_FEN and root.turn == chess.WHITE
    masks = [*seen_from(board, us), 0, *before, 0]
    for _ in range(HISTORY - 2):
        masks += [0] * 13 if start else [*fill, 0]
    masks += [ALL if board.has_queenside_castling_rights(us) else 0,
              ALL if board.has_kingside_castling_rights(us) else 0,
              ALL if board.has_queenside_castling_rights(not us) else 0,
              ALL if board.has_kingside_castling_rights(not us) else 0,
              ALL if us == chess.BLACK else 0, 0, 0, ALL]  # fmt: skip
    return None, masks, board.halfmove_clock


def code_move(code: int) -> chess.Move:
    return chess.Move(code % 64, code // 64 % 64, code // 4096 or None)


def encode_children(items):
    exact_rows, exact, rows, masks, rule50 = [], [], [], [], []
    root_fen, root = None, None
    for row, fen, code in items:
        if fen != root_fen:
            root_fen, root = fen, chess.Board(fen)
        value, m, r50 = child(root, code_move(code))
        if value is not None:
            exact_rows.append(row), exact.append(value)
        else:
            rows.append(row), masks.append(m), rule50.append(r50)
    return (np.array(exact_rows, np.int64), np.array(exact, np.float32),
            np.array(rows, np.int64), np.array(masks, np.uint64).reshape(-1, PLANES),
            np.array(rule50, np.float32))  # fmt: skip


def child_q(wdl: np.ndarray) -> np.ndarray:
    """Convert child-perspective WDL to root-perspective expected score: (L - W + 1) / 2."""
    wdl = np.asarray(wdl, np.float64)
    return (wdl[:, 2] - wdl[:, 0] + 1) / 2


def shard_items(fens, moves, selected, chunk: int):
    batch = []
    for i, rows in enumerate(selected):
        if len(rows):
            fen = fens[i].decode()
            batch += [(int(r), fen, int(moves[r])) for r in rows]
            if len(batch) >= chunk:
                yield batch
                batch = []
    if batch:
        yield batch


def lookahead_shard(folder: Path, wdl_of, jobs: int, batch: int) -> tuple[np.ndarray, dict]:
    starts = np.load(folder / "starts.npy")
    moves = np.load(folder / "moves.npy").astype(np.int64)
    fens = np.load(folder / "fens.npy")
    selected = selected_moves(starts, np.load(folder / "logits.npy"))
    q = np.full(len(moves), np.nan, np.float32)
    counts = {"positions": len(fens), "moves": int(sum(len(s) for s in selected)),
              "evaluations": 0, "game_ends": 0}  # fmt: skip
    slots, stop = threading.Semaphore(4 * max(1, jobs)), threading.Event()
    with Pool(jobs) as pool, setting(stop):
        reading = bounded(shard_items(fens, moves, selected, 1024), slots, stop)
        for exact_rows, exact, rows, masks, rule50 in pool.imap(encode_children, reading):
            slots.release()
            q[exact_rows] = exact
            counts["game_ends"] += len(exact_rows)
            if len(rows):
                x = planes(masks, rule50)
                wdl = np.concatenate([wdl_of(x[k : k + batch]) for k in range(0, len(x), batch)])
                q[rows] = child_q(wdl)
                counts["evaluations"] += len(rows)
    return q.astype(np.float16), counts


def lookahead(args: argparse.Namespace, wdl_of=None) -> None:
    if wdl_of is None:
        s = session(args.model, cpu=True) if getattr(args, "cpu", False) else session(args.model)

        def wdl_of(x):
            return evaluate(s, x)[1]

    shard_folders = sorted(p for p in args.pgn.glob("shard-[0-9][0-9][0-9][0-9]")
                           if (p / "info.json").exists())  # fmt: skip
    if not shard_folders:
        sys.exit(f"no labelled shards in {args.pgn}")
    total, start = 0, time.time()
    for folder in shard_folders:
        out = args.out / folder.name
        if (out / "q.npy").exists():
            continue
        q, counts = lookahead_shard(folder, wdl_of, args.jobs, args.batch)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "q.tmp.npy", q)
        (out / "q.tmp.npy").rename(out / "q.npy")
        info = counts | {"teacher": str(folder), "model": str(args.model)}
        (out / "lookahead.json").write_text(json.dumps(info, indent=1) + "\n")
        total += counts["evaluations"]
        rate = round(total / (time.time() - start))
        print(json.dumps({"shard": folder.name} | counts | {"evaluations per second": rate}),
              flush=True)  # fmt: skip
    print(json.dumps({"evaluations": total}))


def lookahead_count(args: argparse.Namespace) -> None:
    totals = {"positions": 0, "moves": 0}
    for folder in sorted(args.pgn.glob("shard-[0-9][0-9][0-9][0-9]")):
        if not (folder / "info.json").exists():
            continue
        selected = selected_moves(np.load(folder / "starts.npy"), np.load(folder / "logits.npy"))
        totals["positions"] += len(selected)
        totals["moves"] += int(sum(len(s) for s in selected))
        print(json.dumps({"shard": folder.name, "moves": int(sum(len(s) for s in selected))}),
              flush=True)  # fmt: skip
    print(json.dumps(totals))


def lc0_policy(engine, position: str) -> dict[str, tuple[int, float]]:
    engine.stdin.write(f"position {position}\ngo nodes 1\n")
    engine.stdin.flush()
    policy = {}
    for line in engine.stdout:
        m = re.match(r"info string (\S+)\s+\(\s*(\d+)\s*\).*?\(P:\s*([\d.]+)%\)", line)
        if m and m.group(1) != "node":
            policy[m.group(1)] = (int(m.group(2)), float(m.group(3)) / 100)
        if line.startswith("bestmove"):
            return policy
    raise RuntimeError("lc0 stopped")


def verify(args: argparse.Namespace) -> None:
    assert len(LC0_INDEX) == 1858
    s = session(args.model, cpu=True) if getattr(args, "cpu", False) else session(args.model)
    engine = subprocess.Popen([args.lc0, f"--weights={args.weights}", "--backend=eigen",
                               "--verbose-move-stats", "--policy-softmax-temp=1",
                               "--threads=1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)  # fmt: skip
    engine.stdin.write("uci\nisready\n")
    engine.stdin.flush()
    for line in engine.stdout:
        if line.startswith("readyok"):
            break
    rng = random.Random(args.seed)
    worst, checked, indices_checked = 0.0, 0, 0
    bag = args.pgn.suffix == ".bag"
    for item in items(args.pgn):
        if checked >= args.positions:
            break
        if bag and rng.random() > args.sample:
            continue
        rows = encode_fen(*item) if bag else encode_game(item)
        if rows is None:
            continue
        if not bag:
            game = chess.pgn.read_game(io.StringIO(item))
            ucis = [m.uci() for m in game.mainline_moves()]
        for i in rng.sample(range(len(rows["fens"])), min(3, len(rows["fens"]))):
            x = planes(np.array([rows["masks"][i]], np.uint64),
                       np.array([rows["rule50"][i]], np.float32))  # fmt: skip
            logits = evaluate(s, x)[0][0, rows["lc0"][i]].astype(np.float64)
            ours = np.exp(logits - logits.max())
            ours /= ours.sum()
            theirs = lc0_policy(engine, f"fen {item[0]}" if bag else
                                f"startpos moves {' '.join(ucis[: rows['ply'][i]])}")  # fmt: skip
            board = chess.Board(rows["fens"][i].decode())
            for move, index, p in zip(board.legal_moves, rows["lc0"][i], ours, strict=True):
                name = move.uci()
                if board.is_castling(move) and name not in theirs:  # the king onto its rook
                    rank = "1" if board.turn == chess.WHITE else "8"
                    name = name[:2] + ("h" if board.is_kingside_castling(move) else "a") + rank
                if name not in theirs:
                    sys.exit(f"lc0 has no {name} in {board.fen()} (it has {sorted(theirs)})")
                their_index, q = theirs[name]
                if their_index != index:
                    sys.exit(f"{name} in {board.fen()}: index {index}, lc0's {their_index}")
                worst = max(worst, abs(p - q))
                indices_checked += 1
            if len(theirs) != board.legal_moves.count():
                sys.exit(f"lc0 lists {len(theirs)} moves, python-chess {board.legal_moves.count()}")
            checked += 1
    engine.stdin.write("quit\n")
    engine.stdin.flush()
    print(
        json.dumps(
            {
                "positions": checked,
                "moves": indices_checked,
                "largest policy difference": round(worst, 5),
            }
        )
    )
    if worst > args.tolerance:
        sys.exit(f"policy differs by {worst:.4f}, more than {args.tolerance}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["label", "verify", "lookahead", "lookahead-count"])
    parser.add_argument("pgn", type=Path, help="a PGN of games, or a bag of (FEN, move) records "
                        "(lookahead, lookahead-count: a labelled folder)")  # fmt: skip
    parser.add_argument("--model", help="the network as ONNX (leela2onnx)")
    parser.add_argument("--cpu", action="store_true", help="run the network on the CPU")
    parser.add_argument(
        "--with-marks",
        action="store_true",
        help="label PGNs only at positions with a repetition-marked legal move",
    )
    parser.add_argument("--out", type=Path, help="label: the output folder")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--jobs", type=int, default=4, help="label: encoding processes")
    parser.add_argument("--shard-positions", type=int, default=1_000_000)
    parser.add_argument("--positions", type=int, default=0, help="stop after about this many")
    parser.add_argument("--lc0", help="verify: the lc0 executable")
    parser.add_argument("--weights", help="verify: the same network as lc0 weights (.pb.gz)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.002)
    parser.add_argument("--sample", type=float, default=1.0,
                        help="verify, bag input: the share of records checked")  # fmt: skip
    args = parser.parse_args()
    if args.with_marks and (args.step != "label" or args.pgn.suffix == ".bag"):
        parser.error("--with-marks requires label and a PGN with game histories")
    if args.step == "lookahead-count":
        lookahead_count(args)
        return
    if args.model is None:
        parser.error(f"{args.step} needs --model")
    if args.step == "lookahead":
        if args.out is None:
            parser.error("lookahead needs --out")
        lookahead(args)
    elif args.step == "label":
        if args.out is None:
            parser.error("label needs --out")
        label(args)
    else:  # verify
        if args.positions == 0:
            args.positions = 200
        verify(args)


if __name__ == "__main__":
    main()
