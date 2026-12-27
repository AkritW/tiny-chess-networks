"""UCI engine that plays an Lc0 ONNX network's top policy move with no search."""

import argparse
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "lc0_teacher_label", Path(__file__).with_name("lc0_teacher_label.py")
)
lc0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc0)

ALL = lc0.ALL
PIECES = lc0.PIECES


def _side(board: chess.Board, us: chess.Color) -> list[int]:
    white = [board.pieces_mask(p, chess.WHITE) for p in PIECES]
    black = [board.pieces_mask(p, chess.BLACK) for p in PIECES]
    if us == chess.WHITE:
        return white + black
    return [lc0.flip(x) for x in black] + [lc0.flip(x) for x in white]


def encode(root: chess.Board, moves: list[chess.Move]) -> tuple[list[int], int, chess.Board]:
    """Encode `root` + `moves` as Lc0's 112 planes (HistoryFill=fen_only)."""
    board = root.copy(stack=False)
    boards, seen, repeated = [], {}, []
    for i in range(len(moves) + 1):
        key = board._transposition_key()
        repeated.append(seen.get(key, 0) >= 1)
        seen[key] = seen.get(key, 0) + 1
        boards.append(board.copy(stack=False))
        if i < len(moves):
            board.push(moves[i])
    us, now = board.turn, len(boards) - 1
    start = root.board_fen() == chess.STARTING_BOARD_FEN and root.turn == chess.WHITE
    masks: list[int] = []
    for i in range(lc0.HISTORY):
        k = now - i
        if k >= 0:
            masks += [*_side(boards[k], us), ALL if repeated[k] else 0]
            continue
        if start:
            masks += [0] * 13
            continue
        fill = _side(boards[0], us)
        if root.ep_square is not None:  # the pawn that just moved two squares, put back
            pawn_owner = not root.turn
            file = chess.square_file(root.ep_square)
            if pawn_owner == us:  # ours, seen from us: rank 4 back to rank 2
                fill[0] = (
                    fill[0] & ~chess.BB_SQUARES[chess.square(file, 3)]
                    | chess.BB_SQUARES[chess.square(file, 1)]
                )
            else:  # theirs: rank 5 back to rank 7
                fill[6] = (
                    fill[6] & ~chess.BB_SQUARES[chess.square(file, 4)]
                    | chess.BB_SQUARES[chess.square(file, 6)]
                )
        masks += [*fill, 0]
    masks += [ALL if board.has_queenside_castling_rights(us) else 0,
              ALL if board.has_kingside_castling_rights(us) else 0,
              ALL if board.has_queenside_castling_rights(not us) else 0,
              ALL if board.has_kingside_castling_rights(not us) else 0,
              ALL if us == chess.BLACK else 0, 0, 0, ALL]  # fmt: skip
    return masks, board.halfmove_clock, board


def top_move(board: chess.Board, policy: np.ndarray) -> chess.Move:
    legal = list(board.legal_moves)
    logits = [policy[lc0.lc0_index(board, m)] for m in legal]
    return legal[int(np.argmax(logits))]


class Network:
    def __init__(self, model: str, device: str) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        self.session = ort.InferenceSession(model, options, providers=[provider])
        if provider not in self.session.get_providers():
            sys.exit(f"onnxruntime could not use {provider}")

    def policy(self, root: chess.Board, moves: list[chess.Move]) -> tuple[np.ndarray, chess.Board]:
        masks, rule50, board = encode(root, moves)
        x = lc0.planes(np.array([masks], np.uint64), np.array([rule50], np.float32))
        # Request policy only: older networks have a single value head and no WDL.
        s = self.session
        (policy,) = s.run(["/output/policy"], {s.get_inputs()[0].name: x})
        return policy[0].astype(np.float64), board


def parse_position(line: str) -> tuple[chess.Board, list[chess.Move]]:
    words = line.split()[1:]
    if words[0] == "startpos":
        root, rest = chess.Board(), words[1:]
    else:
        end = words.index("moves") if "moves" in words else len(words)
        root, rest = chess.Board(" ".join(words[1:end])), words[end:]
    board, moves = root.copy(), []
    for uci in rest[1:] if rest and rest[0] == "moves" else []:
        move = board.parse_uci(uci)
        moves.append(move)
        board.push(move)
    return root, moves


def uci(args: argparse.Namespace) -> None:
    net = Network(args.model, args.device)
    name = Path(args.model).stem
    root, moves = chess.Board(), []
    for line in sys.stdin:
        line = line.strip()
        if line == "uci":
            print(f"id name lc0-policy {name}\nid author tiny-chess\nuciok", flush=True)
        elif line == "isready":
            print("readyok", flush=True)
        elif line.startswith("position"):
            root, moves = parse_position(line)
        elif line.startswith("go"):
            policy, board = net.policy(root, moves)
            print(f"bestmove {top_move(board, policy).uci()}", flush=True)
        elif line == "quit":
            break


def verify(args: argparse.Namespace) -> None:
    """Compare ONNX policy output against lc0 on sampled random-game positions."""
    net = Network(args.model, args.device)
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
    worst, positions, same_move = 0.0, 0, 0
    for _ in range(args.games):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 160:
            if rng.random() < args.sample:
                # the ladder's board: the root at the last capture or pawn move
                k = len(board.move_stack) - board.halfmove_clock
                rooted = board.copy()
                tail = [rooted.pop() for _ in range(board.halfmove_clock)][::-1]
                root = rooted.copy(stack=False)
                assert len(rooted.move_stack) == k
                position = f"fen {root.fen()}" + (f" moves {' '.join(m.uci() for m in tail)}"
                                                  if tail else "")  # fmt: skip
                if rng.random() < 0.3:  # also as `startpos moves ...`
                    position = "startpos moves " + " ".join(m.uci() for m in board.move_stack)
                    if not board.move_stack:
                        position = "startpos"
                r, ms = parse_position("position " + position)
                logits, now = net.policy(r, ms)
                legal = list(now.legal_moves)
                index = [lc0.lc0_index(now, m) for m in legal]
                ours = np.exp(logits[index] - logits[index].max())
                ours /= ours.sum()
                theirs = lc0.lc0_policy(engine, position)
                for move, i, p in zip(legal, index, ours, strict=True):
                    entry = next((v for v in theirs.values() if v[0] == i), None)
                    if entry is None:
                        sys.exit(f"lc0 has no index {i} ({move.uci()}) in {now.fen()}")
                    worst = max(worst, abs(p - entry[1]))
                best = max(theirs.values(), key=lambda v: v[1])[0]
                same_move += lc0.lc0_index(now, top_move(now, logits)) == best
                positions += 1
            board.push(rng.choice(list(board.legal_moves)))
    engine.stdin.write("quit\n")
    engine.stdin.flush()
    print(json.dumps({"positions": positions, "same top move": same_move,
                      "largest policy difference": round(worst, 5)}))  # fmt: skip
    if worst > args.tolerance:
        sys.exit(f"policy differs by {worst:.4f}, more than {args.tolerance}")


def params(args: argparse.Namespace) -> None:
    import onnx

    model = onnx.load(args.model, load_external_data=False)
    total = sum(int(np.prod(t.dims)) for t in model.graph.initializer)
    print(json.dumps({"model": Path(args.model).name, "params": total}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", default="uci", choices=["uci", "verify", "params"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--lc0", help="verify: the lc0 executable")
    parser.add_argument("--weights", help="verify: the same network as .pb.gz")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--sample", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()
    {"uci": uci, "verify": verify, "params": params}[args.command](args)


if __name__ == "__main__":
    main()
