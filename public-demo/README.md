# Tiny Chess Networks Without Explicit Search: Browser Demo

Here is a static web demo for Cloudflare Pages that computes moves in the browser with `onnxruntime-web` (WASM) in one forward pass without explicit search or a backend.

## Local Development & Build

```bash
cd public-demo
npm install
npm run dev      # http://localhost:5173
npm test         # Vitest: 135-position Rust parity + ONNX Runtime Web E2E parity + PGN
npm run build    # Outputs static site to dist/ (ready for Cloudflare Pages)
```

## Deploying to Cloudflare Pages

| Setting | Value |
|---|---|
| Root directory | `public-demo` |
| Build command | `npm run build` |
| Build output directory | `dist` |
| WASM bundle | `ort-wasm-simd-threaded-*.wasm` (~14.8 MB, under Cloudflare Pages' 25 MiB limit) emitted to `dist/assets/` |
| Caching (`public/_headers`, `functions/models/`) | Immutable for `/assets/*`; `max-age=60, stale-while-revalidate=604800` for models, `manifest.json`, icons, and `og-card.png` |
| Unlisted `/models/*` paths | Return `404` (`no-store`) |

## Exporting & Swapping in Trained Checkpoints

From the repository root:

```bash
uv run --with onnx --with onnxruntime --with onnxscript \
  python scripts/export_onnx.py <checkpoint.pt> \
  -o public-demo/public/models/<model-name>.onnx --fp16 --verify
```

We export a checkpoint to a policy-only `<model-name>.onnx` model (no value head) along with a sidecar `<model-name>.json` with exact non-zero weight counts, encoding flags, and byte size.

We load a model in the demo by putting `file`, `weightsNonzero`, `onnxBytes`, `game`, `ruleFeatures`, and `hasMarks` into `public-demo/public/models/manifest.json` (no UI edits).

| Note | Detail |
|---|---|
| Parameter counts & storage | Reported counts match the fp32 `.pt` checkpoints; fp16 ONNX export rounds a few tiny weights to zero (`8k`: 8,495 vs 8,499; `16k`: 16,434 vs 16,498; `123k`: 122,880 vs 123,204; `979k`: 977,492 vs 978,570), and `.pt`/`.onnx` files store zeros densely. |
| Evaluation precision | All Elo figures in the paper and demo selector were measured in fp32; fp16 browser play was not benchmarked separately. |

## Regenerating Parity Fixtures

```bash
# 135-position tiny_chess_rust encoder parity fixture
uv run python scripts/generate_demo_parity_fixture.py

# Untrained 11.4k demo fixture ONNX + PyTorch E2E parity reference
uv run --with onnx --with onnxruntime --with onnxscript \
  python scripts/generate_demo_fixture_model.py
```
