import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { initialPosition, playUci, positionFromFen, type RuleGroup } from "../src/chess/encoder.ts";
import { configureOrtWasm, createSessionFromBytes } from "../src/inference/engine.ts";
import type { ModelEntry, ModelManifest } from "../src/inference/types.ts";

interface E2ECase {
  id: string;
  fen: string;
  moves: string[];
  expected_index: number;
  expected_uci: string;
  expected_logit: number;
}

interface E2EFixture {
  model_file: string;
  game: "chess" | "chess-marks";
  rule_features: RuleGroup[];
  has_marks: boolean;
  weights_nonzero: number;
  cases: E2ECase[];
}

describe("End-to-end ONNX Runtime Web parity with PyTorch", () => {
  it("runs the exported fp16 ONNX model via onnxruntime-web and picks the exact same argmax legal move as PyTorch across all 16 positions", async () => {
    const fixturePath = resolve(__dirname, "fixtures/onnx_e2e_parity.json");
    const fixture = JSON.parse(readFileSync(fixturePath, "utf-8")) as E2EFixture;

    const onnxPath = resolve(__dirname, "fixtures", fixture.model_file);
    const modelBytes = new Uint8Array(readFileSync(onnxPath));

    configureOrtWasm();

    const modelEntry: ModelEntry = {
      id: "e2e-fixture",
      name: "E2E Fixture",
      file: fixture.model_file,
      weightsNonzero: fixture.weights_nonzero,
      game: fixture.game,
      ruleFeatures: fixture.rule_features,
      hasMarks: fixture.has_marks,
    };

    const session = await createSessionFromBytes(modelEntry, modelBytes);
    try {
      for (const tc of fixture.cases) {
        let pos = positionFromFen(tc.fen);
        for (const uci of tc.moves) {
          pos = playUci(pos, uci);
        }

        const pred = await session.predict(pos);
        expect(pred.move.uci, `${tc.id}: argmax UCI must match PyTorch`).toBe(tc.expected_uci);
        expect(pred.move.index, `${tc.id}: argmax policy index must match PyTorch`).toBe(
          tc.expected_index,
        );
        expect(
          Math.abs(pred.topLogit - tc.expected_logit),
          `${tc.id}: logit close to PyTorch`,
        ).toBeLessThan(5e-3);
        expect(pred.inferenceMs).toBeGreaterThanOrEqual(0);
      }
    } finally {
      await session.dispose();
    }
  });

  it("loads every model in public/models/manifest.json via onnxruntime-web and predicts a legal move", async () => {
    const modelsDir = resolve(__dirname, "../public/models");
    const manifest = JSON.parse(
      readFileSync(resolve(modelsDir, "manifest.json"), "utf-8"),
    ) as ModelManifest;

    expect(manifest.models.length).toBeGreaterThan(0);
    expect(manifest.models.some((m) => m.id === manifest.defaultModelId)).toBe(true);
    configureOrtWasm();

    const startPos = initialPosition();
    for (const model of manifest.models) {
      const modelBytes = new Uint8Array(readFileSync(resolve(modelsDir, model.file)));
      if (model.onnxBytes !== undefined) {
        expect(modelBytes.byteLength, `${model.id}: manifest onnxBytes mismatch`).toBe(
          model.onnxBytes,
        );
      }
      const session = await createSessionFromBytes(model, modelBytes);
      try {
        const pred = await session.predict(startPos);
        expect(pred.move.uci).toMatch(/^[a-h][1-8][a-h][1-8][qrbn]?$/);
        expect(Number.isFinite(pred.topLogit)).toBe(true);
        expect(pred.inferenceMs).toBeGreaterThanOrEqual(0);
      } finally {
        await session.dispose();
      }
    }
  }, 30_000);
});
