import * as ort from "onnxruntime-web/wasm";

import {
  encodePosition,
  encodingInputSize,
  getEnding,
  getLegalMoves,
  type EncodingSpec,
  type GamePosition,
  type LegalMove,
} from "../chess/encoder.ts";
import { POLICY_SIZE } from "../chess/moveList.ts";
import type { ModelEntry, ModelManifest } from "./types.ts";

export interface MovePrediction {
  readonly move: LegalMove;
  readonly inferenceMs: number;
  readonly totalMs: number;
  readonly topLogit: number;
}

export interface PolicySession {
  readonly model: ModelEntry;
  readonly predict: (position: GamePosition) => Promise<MovePrediction>;
  readonly dispose: () => Promise<void>;
}

export interface PolicyEngine {
  readonly loadModel: (model: ModelEntry) => Promise<PolicySession>;
  readonly predict: (model: ModelEntry, position: GamePosition) => Promise<MovePrediction>;
  readonly clear: () => Promise<void>;
}

let wasmConfigured = false;

export function configureOrtWasm(wasmBaseUrl?: string): void {
  if (wasmConfigured) return;
  wasmConfigured = true;
  // Single-threaded WASM SIMD avoids SharedArrayBuffer / COOP+COEP header requirements.
  ort.env.wasm.numThreads = 1;
  if (wasmBaseUrl !== undefined) {
    ort.env.wasm.wasmPaths = wasmBaseUrl;
  }
}

export function selectArgmaxLegalMove(
  logits: Float32Array,
  position: GamePosition,
): { readonly move: LegalMove; readonly logit: number } {
  const legal = getLegalMoves(position);
  if (legal.length === 0) {
    throw new Error(`No legal moves in position (${getEnding(position) ?? "unknown"})`);
  }
  if (logits.length !== POLICY_SIZE) {
    throw new Error(`Expected ${POLICY_SIZE} policy logits, got ${logits.length}`);
  }
  let best = legal[0];
  let bestScore = logits[best.index];
  for (let i = 1; i < legal.length; i++) {
    const candidate = legal[i];
    const score = logits[candidate.index];
    // Lowest policy index breaks ties to match PyTorch argmax.
    if (score > bestScore || (score === bestScore && candidate.index < best.index)) {
      best = candidate;
      bestScore = score;
    }
  }
  return { move: best, logit: bestScore };
}

function isModelManifest(value: unknown): value is ModelManifest {
  if (typeof value !== "object" || value === null) return false;
  const obj = value as Record<string, unknown>;
  return (
    typeof obj.version === "number" &&
    typeof obj.defaultModelId === "string" &&
    Array.isArray(obj.models) &&
    obj.models.length > 0
  );
}

export async function loadManifest(url: string): Promise<ModelManifest> {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`Failed to fetch model manifest (${response.status} ${response.statusText})`);
  }
  const data: unknown = await response.json();
  if (!isModelManifest(data)) {
    throw new Error("Model manifest is invalid or contains no models");
  }
  return data;
}

function wrapSession(model: ModelEntry, session: ort.InferenceSession): PolicySession {
  const spec: EncodingSpec = {
    ruleFeatures: model.ruleFeatures,
    hasMarks: model.hasMarks,
  };
  const expectedInputSize = encodingInputSize(spec).inputSize;

  async function predict(position: GamePosition): Promise<MovePrediction> {
    const t0 = performance.now();
    const encoded = encodePosition(position, spec);
    if (encoded.flat.length !== expectedInputSize) {
      throw new Error(
        `Input size mismatch: encoded ${encoded.flat.length}, expected ${expectedInputSize}`,
      );
    }

    const inputTensor = new ort.Tensor("float32", encoded.flat, [1, encoded.flat.length]);
    const tInfer0 = performance.now();
    const outputs = await session.run({ input: inputTensor });
    const inferenceMs = performance.now() - tInfer0;

    const rawLogits = outputs.logits;
    if (!rawLogits || !(rawLogits.data instanceof Float32Array)) {
      throw new Error('ONNX model did not return float32 output tensor "logits"');
    }
    const { move, logit } = selectArgmaxLegalMove(rawLogits.data, position);
    const totalMs = performance.now() - t0;

    return { move, inferenceMs, totalMs, topLogit: logit };
  }

  async function dispose(): Promise<void> {
    await session.release();
  }

  return { model, predict, dispose };
}

export async function createSessionFromBytes(
  model: ModelEntry,
  bytes: Uint8Array,
): Promise<PolicySession> {
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return wrapSession(model, session);
}

export async function createSessionFromUrl(
  model: ModelEntry,
  modelUrl: string,
): Promise<PolicySession> {
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to load model "${model.name}" (${response.status})`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  return createSessionFromBytes(model, bytes);
}

export function createPolicyEngine(modelsBaseUrl: string, wasmBaseUrl?: string): PolicyEngine {
  const baseUrl = modelsBaseUrl.endsWith("/") ? modelsBaseUrl : `${modelsBaseUrl}/`;
  const sessions = new Map<string, Promise<PolicySession>>();
  configureOrtWasm(wasmBaseUrl);

  function loadModel(model: ModelEntry): Promise<PolicySession> {
    const existing = sessions.get(model.id);
    if (existing) return existing;
    const url =
      model.file.startsWith("http") || model.file.startsWith("/")
        ? model.file
        : `${baseUrl}${model.file}`;
    const pending = createSessionFromUrl(model, url).catch((err) => {
      sessions.delete(model.id);
      throw err;
    });
    sessions.set(model.id, pending);
    return pending;
  }

  async function predict(model: ModelEntry, position: GamePosition): Promise<MovePrediction> {
    const session = await loadModel(model);
    return session.predict(position);
  }

  async function clear(): Promise<void> {
    const active = Array.from(sessions.values());
    sessions.clear();
    await Promise.allSettled(
      active.map(async (pending) => {
        const session = await pending;
        await session.dispose();
      }),
    );
  }

  return { loadModel, predict, clear };
}
