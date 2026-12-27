"""Rate round-robin PGN games with BayesElo, optionally anchored to a player."""

import argparse
import json
import subprocess
from pathlib import Path


def commands(pgn: Path, anchor: str | None, anchor_elo: float) -> str:
    lines = [f"readpgn {pgn}", "elo", "mm", "exactdist"]
    if anchor:
        lines.append(f"offset {anchor_elo:g} {anchor}")
    lines += ["ratings", "x", "x"]
    return "\n".join(lines) + "\n"


def parse_ratings(text: str) -> dict[str, dict]:
    out, table = {}, False
    for line in text.splitlines():
        if "Rank Name" in line:  # after BayesElo's prompts on the same line
            line = line[line.index("Rank Name") :]
        words = line.split()
        if words[:3] == ["Rank", "Name", "Elo"]:
            table, out = True, {}
            continue
        if table and len(words) >= 9 and words[0].isdigit():
            out[words[1]] = {
                "elo": int(words[2]),
                "plus": int(words[3]),
                "minus": int(words[4]),
                "games": int(words[5]),
                "score": words[6],
                "draws": words[8],
            }
        elif table and out and not words:
            table = False
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bayeselo", required=True)
    p.add_argument("--pgn", type=Path, required=True)
    p.add_argument("--anchor", default=None)
    p.add_argument("--anchor-elo", type=float, default=0.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    run = subprocess.run([args.bayeselo], input=commands(args.pgn, args.anchor, args.anchor_elo),
                         capture_output=True, text=True, timeout=3600)  # fmt: skip
    args.out.with_suffix(".txt").write_text(run.stdout + run.stderr)
    if "Error" in run.stdout:
        print(run.stdout)
        return 1
    ratings = parse_ratings(run.stdout)
    args.out.with_suffix(".json").write_text(json.dumps(ratings, indent=1) + "\n")
    for name, r in sorted(ratings.items(), key=lambda kv: -kv[1]["elo"]):
        print(f"{r['elo']:6d} +{r['plus']} -{r['minus']}  {name} ({r['games']} games)")
    return 0 if ratings else 1


if __name__ == "__main__":
    raise SystemExit(main())
