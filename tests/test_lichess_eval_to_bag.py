import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from lc0_teacher_label import read_bag  # noqa: E402
from lichess_eval_to_bag import castling_is_clean  # noqa: E402

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
LEFTOVER = "r3k2r/8/8/8/8/8/8/R3K1R1 w KQkq -"  # White's king-side rook has left h1
CHESS960 = "qrbbkr1n/ppp1pppp/5n2/3p4/8/1P3N2/PBPPPPPP/QR1BKR1N b KQkq -"
NO_RIGHTS = "8/5k2/8/8/8/8/1p3K2/8 b - -"


def record(fen: str, move: str) -> str:
    pvs = [{"cp": 20, "line": move}]
    return json.dumps({"fen": fen, "evals": [{"depth": 30, "knodes": 1, "pvs": pvs}]}) + "\n"


def cut(tmp_path: Path, lines: list[str], *flags: str) -> tuple[list, dict]:
    out = tmp_path / "x.bag"
    subprocess.run([sys.executable, str(ROOT / "scripts/lichess_eval_to_bag.py"), "--out",
                    str(out), "--check-legal", *flags], input="".join(lines), text=True,
                   check=True, capture_output=True)  # fmt: skip
    count, get = read_bag(out)
    return [get(i) for i in range(count)], json.loads(Path(f"{out}.json").read_text())


def test_records_whose_castling_field_changes_are_left_out_and_counted(tmp_path):
    lines = [record(START, "e2e4"), record(LEFTOVER, "e1f1"), record(CHESS960, "b8c8"),
             record(NO_RIGHTS, "b2b1q")]  # fmt: skip
    kept, info = cut(tmp_path, lines, "--skip-unclean-castling")
    assert [fen for fen, _ in kept] == [START + " 0 23", NO_RIGHTS + " 0 23"]
    assert info["kept"] == 2 and info["skipped: castling field changes"] == 2


def test_without_the_option_every_record_is_kept_as_before(tmp_path):
    lines = [record(START, "e2e4"), record(LEFTOVER, "e1f1")]
    kept, info = cut(tmp_path, lines)
    assert len(kept) == 2 and "skipped: castling field changes" not in info


def test_the_clean_check():
    assert castling_is_clean(START + " 0 23")
    assert castling_is_clean(NO_RIGHTS + " 0 23")
    assert not castling_is_clean(LEFTOVER + " 0 23")
    assert not castling_is_clean(CHESS960 + " 0 23")
