# Reproducing the Paper

We run all commands below from the repository root after `uv sync` (adding `--extra export` when running ONNX export or Lc0 teacher labeling).

## Repository Layout

```text
tiny_chess/       Square-transformer architectures (looped blocks, heavy-ball loop momentum,
                  Shaw relative keys, attention/square policy heads), chess game interface,
                  checkpointing, head-to-head matches, Elo ladder, and puzzle evaluation
rust/             Fast Rust chess rules & rule-feature encoder (`cozy-chess` + PyO3)
scripts/          Teacher distillation (`distill_teacher.py`), Lc0 labeling
                  (`lc0_teacher_label.py`, `lc0_uci.py`, `lichess_eval_to_bag.py`),
                  repetition-mark dataset prep (`prepare_marks.py`),
                  round-robin Elo (`round_robin.py`, `round_robin_elo.py`), ONNX export
                  (`export_onnx.py`), and demo fixtures
                  (`generate_demo_fixture_model.py`, `generate_demo_parity_fixture.py`)
configs/release/  9 paper release configs across 5 weight tiers:
                  `5k-dense`, `5k-pruned`, `8k-plain`, `8k-dense`, `8k-pruned`,
                  `16k-pruned`, `123k-pruned`, `979k-dense`, `979k-pruned`
tests/            Chess rules, architecture, distillation, eval, and ONNX parity tests
public-demo/      100% client-side React + Tailwind static web demo (`onnxruntime-web` WASM)
```

---

## 1. Preparing Teacher Shards

Our base data has 103,693,798 positions taken from every 4th record of a decompressed Lichess evaluation JSONL dump and labeled with the BT4 ONNX teacher (policy and WDL).

| Detail | Notes |
|---|---|
| **Subset vs. full dump** | Commands below label a small CPU subset with the `export` extra; drop `--limit 200000` to run over the whole dump at that sampling rate. |
| **Castling cleanup caveat** | This command cleans castling rights on every position, whereas our original run began skipping inconsistent castling records after the first 80 million records; exact replication depends on the snapshot, filtering, and shard boundaries. |
| **Custom dataset** | Pass a PGN instead of a bag. |

```bash
uv run python scripts/lichess_eval_to_bag.py --out data/evals.bag \
  --every 4 --check-legal --skip-unclean-castling --limit 200000 < data/lichess-eval.jsonl

uv run --extra export python scripts/lc0_teacher_label.py label data/evals.bag \
  --model data/lc0/bt4.onnx --cpu --jobs 1 \
  --out data/teacher/base
```

For Stage-2 repetition marks, rated Lichess PGNs are split into `train.pgn` and `heldout.pgn` with no overlap (no reserved openings and no pre-move history overlap) and both are labeled with `--with-marks`:

```bash
uv run python scripts/prepare_marks.py data/lichess-rated.pgn \
  --out data/marks-pgn \
  --exclude-openings data/reserved-openings.pgn

uv run --extra export python scripts/lc0_teacher_label.py label data/marks-pgn/train.pgn \
  --model data/lc0/bt4.onnx \
  --with-marks --cpu \
  --out data/teacher/marks-train \
  --batch 1024 \
  --jobs 8

uv run --extra export python scripts/lc0_teacher_label.py label data/marks-pgn/heldout.pgn \
  --model data/lc0/bt4.onnx \
  --with-marks --cpu \
  --out data/teacher/marks-heldout \
  --batch 1024 \
  --jobs 8
```

## 2. Base Training (`configs/release/*.toml`)

We put the 9 paper release configs in `configs/release/`. `scripts/distill_teacher.py` initializes from `configs/release/*.toml` without a `--like` checkpoint.

| Recipe | Paper model | Config | Total weights | Non-zero cap | Steps | LR | Precision |
|---|---|---|---:|---:|---:|---:|---|
| `5k-dense` | 5k looped dense | `configs/release/5k-dense.toml` | 4,982 | 4,982 | 234,000 | 0.032 | `fp32` |
| `5k-pruned` | 5k looped pruned (weights not released) | `configs/release/5k-pruned.toml` | 14,150 | 5,000 | 234,000 | 0.032 | `fp32` |
| `8k-plain` | 8k plain dense | `configs/release/8k-plain.toml` | 8,482 | 8,482 | 234,000 | 0.032 | `fp32` |
| `8k-dense` | 8k looped dense | `configs/release/8k-dense.toml` | 8,482 | 8,482 | 234,000 | 0.032 | `fp32` |
| `8k-pruned` | 8k looped pruned | `configs/release/8k-pruned.toml` | 31,150 | 8,499 | 234,000 | 0.032 | `fp32` |
| `16k-pruned` | 16k looped pruned | `configs/release/16k-pruned.toml` | 83,582 | 16,498 | 234,000 | 0.032 | `fp32` |
| `123k-pruned` | 123k looped pruned | `configs/release/123k-pruned.toml` | 608,720 | 123,204 | 468,000 | 0.016 | `bf16` + compile |
| `979k-dense` | 979k looped dense | `configs/release/979k-dense.toml` | 960,234 | 960,234 | 468,000 | 0.008 | `bf16` + compile |
| `979k-pruned` | 979k looped pruned | `configs/release/979k-pruned.toml` | 5,064,490 | 978,570 | 468,000 | 0.008 | `bf16` + compile |

We run training on CUDA by default and expect 50,000 held-out rows in the last shard plus training rows.

We also have a small CPU check on generated data (pruning, interruption/resume, marked fine-tuning) via `uv run pytest -q tests/test_release_training.py`.

We put each run in a separate output folder. Rerunning the command with `--resume` picks up from `resume.pt` (and `--resume-every 5000` saves more frequently).

```bash
# Small & medium tiers (234k steps, fp32)
uv run python scripts/distill_teacher.py --recipe 5k-dense    --teacher data/teacher/base --out runs/5k-dense
uv run python scripts/distill_teacher.py --recipe 5k-pruned   --teacher data/teacher/base --out runs/5k-pruned
uv run python scripts/distill_teacher.py --recipe 8k-plain    --teacher data/teacher/base --out runs/8k-plain
uv run python scripts/distill_teacher.py --recipe 8k-dense    --teacher data/teacher/base --out runs/8k-dense
uv run python scripts/distill_teacher.py --recipe 8k-pruned   --teacher data/teacher/base --out runs/8k-pruned
uv run python scripts/distill_teacher.py --recipe 16k-pruned  --teacher data/teacher/base --out runs/16k-pruned

# Large tiers (468k steps, bf16 + torch.compile)
uv run python scripts/distill_teacher.py --recipe 123k-pruned --teacher data/teacher/base --out runs/123k-pruned
uv run python scripts/distill_teacher.py --recipe 979k-dense  --teacher data/teacher/base --out runs/979k-dense
uv run python scripts/distill_teacher.py --recipe 979k-pruned --teacher data/teacher/base --out runs/979k-pruned
```

Equivalent explicit flags (shown for `16k-pruned` and `979k-pruned`):

```bash
# 16k-pruned (seed=1 matches the released 16k run; other recipes use seed=0)
uv run python scripts/distill_teacher.py \
  --network-from configs/release/16k-pruned.toml \
  --teacher data/teacher/base \
  --out runs/16k-pruned \
  --optimizer muon --lr 0.032 --final-lr 1e-5 --warmup 2000 --weight-decay 0.01 \
  --temperature 2.0 --value-weight 0.0 --batch 1024 --steps 234000 \
  --heldout 50000 --eval-interval 30000 --workers 2 --seed 1 \
  --prune-to 16498 --prune-start 4000 --prune-end 150000 --prune-every 2000 \
  --prune-rule global-rms --prune-offset-bias --prune-mask-grad --prune-regrow

# 979k-pruned
uv run python scripts/distill_teacher.py \
  --network-from configs/release/979k-pruned.toml \
  --teacher data/teacher/base \
  --out runs/979k-pruned \
  --optimizer muon --lr 0.008 --final-lr 1e-5 --warmup 2000 --weight-decay 0.01 \
  --temperature 2.0 --value-weight 0.0 --batch 1024 --steps 468000 \
  --heldout 50000 --eval-interval 10000 --workers 2 --seed 0 \
  --precision bf16 --compile \
  --prune-to 978570 --prune-start 8000 --prune-end 300000 --prune-every 4000 \
  --prune-rule global-rms --prune-offset-bias --prune-mask-grad --prune-regrow
```

## 3. Stage-2 Repetition-Marks Fine-Tuning

We start from a trained pruned checkpoint (`5k`, `8k`, `16k`, `123k`, or `979k`) and pass `--add-marks` to add two zero-initialized repetition-mark input planes (leaving initial logits unchanged). We also reopen the repetition-flag and mark columns with a floor of `8` (`5k`), `12` (`8k`), or `16` (`16k`, `123k`, `979k`) active weights per column and train for 15,000 steps on a 15% repetition-marks mix:

Use `fp32` eager with `--split-batch 8` for `123k-marks`, and `--precision bf16 --compile` for `979k-marks`:

```bash
# Shorthand (--recipe 5k-marks | 8k-marks | 16k-marks | 123k-marks | 979k-marks)
uv run python scripts/distill_teacher.py \
  --recipe 16k-marks \
  --init-from runs/16k-pruned/checkpoints/iteration-234000.pt \
  --teacher data/teacher/base \
  --mix data/teacher/marks-train \
  --mix-heldout data/teacher/marks-heldout \
  --out runs/16k-marks

# Equivalent explicit flags (16k-marks)
uv run python scripts/distill_teacher.py \
  --init-from runs/16k-pruned/checkpoints/iteration-234000.pt \
  --add-marks \
  --teacher data/teacher/base \
  --mix data/teacher/marks-train \
  --mix-share 0.15 \
  --mix-heldout data/teacher/marks-heldout \
  --out runs/16k-marks \
  --optimizer muon --lr 0.002 --final-lr 1e-5 --warmup 500 --weight-decay 0.01 \
  --temperature 2.0 --value-weight 0.0 --batch 1024 --steps 15000 \
  --heldout 50000 --eval-interval 5000 --workers 2 --seed 0 \
  --prune-to 16498 --prune-start 500 --prune-end 6000 --prune-every 500 \
  --prune-rule global-rms --prune-offset-bias --prune-mask-grad \
  --reopen-rep-flag --reopen-marks --min-active-per-reopened-col 16
```

## 4. Evaluation

We run the **four-level Stockfish ladder** with `SF16` as the Stockfish 16 binary and `--device cuda` for fp32 GPU-batched inference on large looped checkpoints. For our release runs we play 500 games per level on each of 3 opening seeds and pool points and game counts per level before fitting Elo.

```bash
for seed in 4 5 6; do
  uv run ladder runs/16k-marks \
    --checkpoint runs/16k-marks/checkpoints/iteration-015000.pt \
    --stockfish "$SF16" --elos 1320 1500 1700 1900 \
    --move-nodes 40000 --games 500 --opening-moves 2 --compute-cap 0 \
    --jobs 8 --seed "$seed" --tensorboard "ladder-$seed"
done
```

**Head-to-head raw-play match** between two checkpoints:

```bash
uv run match \
  runs/16k-marks/checkpoints/iteration-015000.pt \
  runs/16k-pruned/checkpoints/iteration-234000.pt \
  --games 200 \
  --opening-moves 2 \
  --seed 0
```

**Tactical puzzles** (ChessBench `puzzles.csv`):

```bash
uv run puzzles runs/16k-marks \
  --checkpoint runs/16k-marks/checkpoints/iteration-015000.pt \
  --puzzles data/chessbench/puzzles.csv \
  --device cpu
```

**Round-robin tournament.** Save the following as `data/eval/players.json`. Checkpoint paths are relative to the directory where you run the command.

```json
{
  "base": {"checkpoint": "runs/16k-pruned/checkpoints/iteration-234000.pt"},
  "marked": {"checkpoint": "runs/16k-marks/checkpoints/iteration-015000.pt"}
}
```

We use a PGN with at least 100 opening lines (both colors per pair) and set `BAYESELO` to a BayesElo binary to get relative ratings within the roster (pass `--device cuda` to batch checkpoint inference in fp32 on GPU).

```bash
uv run python scripts/round_robin.py \
  --players data/eval/players.json \
  --openings data/eval/openings.pgn --openings-used 100 \
  --out runs/round-robin --jobs 8

uv run python scripts/round_robin_elo.py --bayeselo "$BAYESELO" \
  --pgn runs/round-robin/games.pgn \
  --out runs/round-robin/ratings
```

This two-player run gives relative ratings; the paper included Lc0 T82 with `--anchor T82 --anchor-elo 2292`.

| Output-directory rule | When to start a fresh `--out` directory |
|---|---|
| **Checkpoints & openings** | Older runs without identity metadata, changed openings, or replacement checkpoints. |
| **UCI players** | The runner checks only the command and node limit; start a fresh run if an engine or its weights change behind the same command. |

## 5. ONNX Export

We export a checkpoint to a policy-only `.onnx` model (no value head) along with a sidecar `.json` with total and non-zero (pruned) weight counts:

```bash
uv run --extra export python scripts/export_onnx.py \
  runs/16k-marks/checkpoints/iteration-015000.pt \
  -o public-demo/public/models/16k.onnx \
  --verify
```

The example keeps FP32 weights. Optional `--fp16` reduces file size and can change close move decisions.

## 6. Running Tests & Linting

```bash
uv run pytest -m "not slow"
uv run --extra export pytest tests/test_export_onnx.py -v
uv run ruff check . && uv run ruff format --check .
cd public-demo && npm test && npm run build
```
