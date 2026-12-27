"""Convert Lichess evaluation JSONL on stdin into ChessBench bag format."""

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import chess


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def band(pv: dict) -> str:
    if "mate" in pv:
        return "mate"
    cp = abs(pv["cp"])
    return "cp>=500" if cp >= 500 else "cp200-499" if cp >= 200 else "cp<200"


def castling_is_clean(fen: str) -> bool:
    try:
        return chess.Board(fen).fen().split()[2] == fen.split()[2]
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1, help="keep one position in every n")
    parser.add_argument("--limit", type=int, default=0, help="stop after n records (0: all)")
    parser.add_argument(
        "--check-legal",
        action="store_true",
        help="check each move is legal; write castling as the king's move",
    )
    parser.add_argument(
        "--skip-unclean-castling",
        action="store_true",
        help="leave out records whose castling field python-chess's cleaning changes",
    )
    args = parser.parse_args()

    counts, bands, ends, at = Counter(), Counter(), [], 0
    with open(args.out, "wb") as bag:
        for number, line in enumerate(sys.stdin):
            counts["read"] += 1
            if number % args.every:
                continue
            record = json.loads(line)
            evals = [e for e in record.get("evals", []) if e.get("pvs") and e["pvs"][0].get("line")]
            if not evals:
                counts["skipped: no line"] += 1
                continue
            best = max(evals, key=lambda e: (e.get("depth", 0), e.get("knodes", 0)))["pvs"][0]
            fen, move = record["fen"] + " 0 23", best["line"].split()[0]
            if args.skip_unclean_castling and not castling_is_clean(fen):
                counts["skipped: castling field changes"] += 1
                continue
            if args.check_legal:
                # Normalize Lichess castling (e1h1) to standard UCI king move (e1g1).
                try:
                    move = chess.Board(fen).parse_uci(move).uci()
                except ValueError:
                    counts["skipped: illegal"] += 1
                    continue
            data = varint(len(fen)) + fen.encode() + move.encode()
            bag.write(data)
            at += len(data)
            ends.append(at)
            counts["kept"] += 1
            bands[band(best)] += 1
            if args.limit and counts["kept"] >= args.limit:
                break
        bag.write(struct.pack(f"<{len(ends)}q", *ends))
    info = {**counts, "bands": {k: v / counts["kept"] for k, v in bands.items()}}
    Path(f"{args.out}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
