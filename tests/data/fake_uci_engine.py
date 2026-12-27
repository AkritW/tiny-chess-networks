"""A fake UCI engine for the ladder's tests: it appends every line it is sent to the log file
named by its first argument, as `<pid> <line>`, and answers `go` with the first legal move in
UCI order, so the tests can see what the ladder tells an engine without a real one. A second
argument changes how it answers: `slow=<seconds>` waits that long before each move, and
`illegal` answers with a move that is not legal.

usage: fake_uci_engine.py <log file> [slow=<seconds> | illegal]
"""

import os
import sys
import time

import chess


def main() -> None:
    log = open(sys.argv[1], "a", buffering=1)  # noqa: SIM115 (kept open for the whole session)
    board = chess.Board()
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    for line in sys.stdin:
        line = line.strip()
        log.write(f"{os.getpid()} {line}\n")
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name Fake\nid author tests\nuciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "position":
            if words[1] == "startpos":
                board, rest = chess.Board(), words[2:]
            else:
                board, rest = chess.Board(" ".join(words[2:8])), words[8:]
            for move in rest[1:] if rest[:1] == ["moves"] else []:
                board.push_uci(move)
        elif words[0] == "go":
            if mode.startswith("slow="):
                time.sleep(float(mode.removeprefix("slow=")))
            move = min(move.uci() for move in board.legal_moves)
            if mode == "illegal":
                move = "a1a8" if board.piece_at(chess.A1) is None else "e1e8"
            print(f"bestmove {move}", flush=True)
        elif words[0] == "quit":
            break


if __name__ == "__main__":
    main()
