# Tiny Chess Networks Without Explicit Search

These chess networks play each move in **one forward pass** without explicit search. We include the code, training recipes, ONNX export, plus a browser demo.

- **Paper:** https://arxiv.org/abs/2612.45989
- **Live Demo:** https://chess.akritw.com
- **Weights:** https://huggingface.co/akritw/tiny-chess-networks
- **Author:** [Akrit Woranithiphong](https://akritw.com)

## Models

Four Stage-2 marked models from `configs/release/` (total weights include the two mark planes, Lc0 T82 anchored at 2,292 Elo):

| Tier | Config | Non-zero weights | Total weights | Round-robin Elo |
|---|---|---:|---:|---:|
| `8k` | `configs/release/8k-pruned.toml` | 8,499 | 31,230 | 1,371 |
| `16k` | `configs/release/16k-pruned.toml` | 16,498 | 83,726 | 1,440 |
| `123k` | `configs/release/123k-pruned.toml` | 123,204 | 609,152 | 1,774 |
| `979k` | `configs/release/979k-pruned.toml` | 978,570 | 5,065,770 | 2,017 |

Download the `.pt` files from Hugging Face and run a head-to-head match:

```bash
uv run match 16k.pt 8k.pt --games 200 --opening-moves 2 --seed 0
```

## Setup

Requires Python 3.13 (`uv`) and Rust (`cargo`) for the `tiny_chess_rust` extension:

```bash
uv sync                 # core training & eval
uv sync --extra export  # adds ONNX export and Lc0 teacher labeling
```

Run the fast test suite:

```bash
uv run pytest -m "not slow"
```

## Browser Demo

We have a static web demo (React and Tailwind v4) for Cloudflare Pages in `public-demo/` where moves are computed in the browser with `onnxruntime-web` (WASM) in one forward pass without explicit search or a backend. We put setup instructions and the model manifest format in [`public-demo/README.md`](public-demo/README.md).

```bash
cd public-demo
npm install
npm run dev
```

## Reproducing the Paper

Dataset prep, teacher labeling, base/Stage-2 training (`configs/release/*.toml`), evaluation (Stockfish, puzzles, round-robin), and ONNX export are in [`docs/reproducing.md`](docs/reproducing.md).

## Citation

```bibtex
@misc{woranithiphong2026tinychessnetworksexplicit,
  title={Tiny Chess Networks Without Explicit Search},
  author={Akrit Woranithiphong},
  year={2026},
  eprint={2612.45989},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.45989},
}
```

## License

Code and released weights are licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for full bundled attributions.

| Component | License / Note |
|---|---|
| This repository & released weights | [Apache-2.0](LICENSE) |
| Bundled demo & runtime assets | Colin M. L. Burnett pieces (BSD 3-Clause), `chess.js` (BSD 2-Clause), ONNX Runtime Web (MIT / MPL-2.0), ChessBench puzzles (CC-BY 4.0 / CC0) |
| `python-chess` | GPL-3.0-or-later (external dependency in `pyproject.toml`; not bundled here or in the browser demo) |
| Teacher weights (Lc0 BT4) | Distilled from Leela Chess Zero's BT4 network (no stated upstream license) |
