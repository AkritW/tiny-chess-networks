import { describe, expect, it, vi } from "vitest";

import { getLegalMoves, getTurn, initialPosition, playMove } from "../src/chess/encoder.ts";
import { createDemoController, undoHistory, type HistoryEntry } from "../src/demoController.ts";
import type { MovePrediction, PolicyEngine, PolicySession } from "../src/inference/engine.ts";
import type { ModelEntry, ModelManifest } from "../src/inference/types.ts";

interface Deferred<T> {
  readonly promise: Promise<T>;
  readonly resolve: (value: T) => void;
  readonly reject: (reason?: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flushMicrotasks(): Promise<void> {
  for (let i = 0; i < 6; i++) {
    await Promise.resolve();
  }
}

const MODEL_A: ModelEntry = {
  id: "model-a",
  name: "Model A (16k)",
  file: "model-a.onnx",
  weightsNonzero: 16_000,
  game: "chess",
  ruleFeatures: [],
  hasMarks: false,
};

const MODEL_B: ModelEntry = {
  id: "model-b",
  name: "Model B (123k)",
  file: "model-b.onnx",
  weightsNonzero: 123_000,
  game: "chess",
  ruleFeatures: [],
  hasMarks: false,
};

const MANIFEST: ModelManifest = {
  version: 1,
  defaultModelId: MODEL_A.id,
  models: [MODEL_A, MODEL_B],
};

function makeFakeSession(
  model: ModelEntry,
  predictImpl?: PolicySession["predict"],
): PolicySession {
  return {
    model,
    predict:
      predictImpl ??
      (async (position) => {
        const move = getLegalMoves(position)[0];
        return { move, inferenceMs: 1.5, totalMs: 2.0, topLogit: 1.0 };
      }),
    dispose: vi.fn(async () => {}),
  };
}

function createImmediateFrameScheduler() {
  let nextId = 1;
  const cancelledFrames = new Set<number>();
  const cancelledTimeouts = new Set<number>();
  return {
    scheduleFrame: (cb: () => void) => {
      const id = nextId++;
      queueMicrotask(() => {
        if (!cancelledFrames.has(id)) cb();
      });
      return id;
    },
    cancelFrame: (id: number) => {
      cancelledFrames.add(id);
    },
    scheduleTimeout: (cb: () => void, _ms: number) => {
      const id = nextId++;
      queueMicrotask(() => {
        if (!cancelledTimeouts.has(id)) cb();
      });
      return id;
    },
    cancelTimeout: (id: number) => {
      cancelledTimeouts.add(id);
    },
  };
}

function createManualPaintScheduler() {
  let nextId = 1;
  const frames = new Map<number, () => void>();
  const timeouts = new Map<number, { cb: () => void; ms: number }>();
  const cancelFrame = vi.fn((id: number) => {
    frames.delete(id);
  });
  const cancelTimeout = vi.fn((id: number) => {
    timeouts.delete(id);
  });
  return {
    deps: {
      scheduleFrame: (cb: () => void) => {
        const id = nextId++;
        frames.set(id, cb);
        return id;
      },
      cancelFrame,
      scheduleTimeout: (cb: () => void, ms: number) => {
        const id = nextId++;
        timeouts.set(id, { cb, ms });
        return id;
      },
      cancelTimeout,
    },
    frames,
    timeouts,
    cancelFrame,
    cancelTimeout,
    flushFrames() {
      const batch = Array.from(frames.entries());
      frames.clear();
      for (const [, cb] of batch) cb();
    },
    flushTimeouts() {
      const batch = Array.from(timeouts.entries());
      timeouts.clear();
      for (const [, entry] of batch) entry.cb();
    },
  };
}

describe("demoController model loading and move cancellation", () => {
  it("completes delayed model load after New Game is clicked during download", async () => {
    const loadA = deferred<PolicySession>();
    const engine: PolicyEngine = {
      loadModel: vi.fn(() => loadA.promise),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("loading");

    // User clicks New Game while the model is still downloading.
    controller.startNewGame("white");
    expect(controller.getState().engineState.status).toBe("loading");

    loadA.resolve(makeFakeSession(MODEL_A));
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_A.id);
    stop();
  });

  it("completes delayed model load after switching to Black during download and plays White's opening move", async () => {
    const loadA = deferred<PolicySession>();
    const sessionA = makeFakeSession(MODEL_A);
    const engine: PolicyEngine = {
      loadModel: vi.fn(() => loadA.promise),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    // Switch side to Black while model is still downloading.
    controller.startNewGame("black");
    expect(controller.getState().humanSide).toBe("black");
    expect(controller.getState().engineState.status).toBe("loading");

    loadA.resolve(sessionA);
    await flushMicrotasks();

    const state = controller.getState();
    expect(state.engineState.status).toBe("ready");
    expect(state.history.length).toBe(2);
    expect(getTurn(state.history[state.history.length - 1].position)).toBe("black");
    stop();
  });

  it("completes delayed model load after Undo is triggered during download", async () => {
    const sessionA = makeFakeSession(MODEL_A);
    const loadB = deferred<PolicySession>();
    const engine: PolicyEngine = {
      loadModel: vi.fn((model) =>
        model.id === MODEL_A.id ? Promise.resolve(sessionA) : loadB.promise,
      ),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    // Play a full turn (human White + engine Black) so Undo is enabled.
    const opening = getLegalMoves(controller.getState().history[0].position)[0];
    controller.playHumanMove(opening);
    await flushMicrotasks();
    expect(controller.getState().history.length).toBe(3);

    // Switch to Model B (slow download), then click Undo mid-download.
    controller.selectModelById(MODEL_B.id);
    expect(controller.getState().engineState.status).toBe("loading");

    controller.undo();
    expect(controller.getState().history.length).toBe(1);

    loadB.resolve(makeFakeSession(MODEL_B));
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_B.id);
    stop();
  });

  it("ignores stale model completions and stale model errors after switching models", async () => {
    const loadA = deferred<PolicySession>();
    const loadB = deferred<PolicySession>();
    const sessionB = makeFakeSession(MODEL_B);
    const engine: PolicyEngine = {
      loadModel: vi.fn((model) => (model.id === MODEL_A.id ? loadA.promise : loadB.promise)),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    // Switch to Model B while Model A is still downloading.
    controller.selectModelById(MODEL_B.id);
    loadB.resolve(sessionB);
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_B.id);

    // Stale Model A resolves late -> must not overwrite Model B.
    loadA.resolve(makeFakeSession(MODEL_A));
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_B.id);

    // Now test stale model rejection after switching back.
    const loadA2 = deferred<PolicySession>();
    const loadB2 = deferred<PolicySession>();
    (engine.loadModel as ReturnType<typeof vi.fn>).mockImplementation((model: ModelEntry) =>
      model.id === MODEL_A.id ? loadA2.promise : loadB2.promise,
    );

    controller.selectModelById(MODEL_A.id);
    controller.selectModelById(MODEL_B.id);
    loadB2.resolve(sessionB);
    await flushMicrotasks();

    loadA2.reject(new Error("stale download failed"));
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_B.id);
    stop();
  });

  it("ignores stale move completions and move errors after switching models or starting a new game", async () => {
    const pendingMove = deferred<MovePrediction>();
    const sessionA = makeFakeSession(MODEL_A, () => pendingMove.promise);
    const loadB = deferred<PolicySession>();
    const engine: PolicyEngine = {
      loadModel: vi.fn((model) =>
        model.id === MODEL_A.id ? Promise.resolve(sessionA) : loadB.promise,
      ),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    // Human plays White so Model A starts thinking.
    const opening = getLegalMoves(controller.getState().history[0].position)[0];
    controller.playHumanMove(opening);
    await flushMicrotasks();
    const beforeSwitch = controller.getState().engineState;
    expect(beforeSwitch.status).toBe("ready");
    if (beforeSwitch.status === "ready") {
      expect(beforeSwitch.thinking).toBe(true);
    }

    // Switch to Model B while Model A's predict() is still pending.
    controller.selectModelById(MODEL_B.id);
    expect(controller.getState().engineState.status).toBe("loading");

    // Stale Model A predict rejects -> must not clobber Model B's loading state.
    pendingMove.reject(new Error("session disposed"));
    await flushMicrotasks();
    expect(controller.getState().engineState.status).toBe("loading");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_B.id);

    loadB.resolve(makeFakeSession(MODEL_B));
    await flushMicrotasks();
    expect(controller.getState().engineState.status).toBe("ready");
    stop();
  });

  it("retries after a failed model load and recovers to ready", async () => {
    let attempts = 0;
    const engine: PolicyEngine = {
      loadModel: vi.fn(async (model) => {
        attempts += 1;
        if (attempts === 1) {
          throw new Error("Network timeout");
        }
        return makeFakeSession(model);
      }),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("error");

    controller.retry();
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("ready");
    expect(controller.getState().engineState.model?.id).toBe(MODEL_A.id);
    stop();
  });

  it("retries after a failed manifest load and recovers to ready", async () => {
    let manifestAttempts = 0;
    const engine: PolicyEngine = {
      loadModel: vi.fn(async (model) => makeFakeSession(model)),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };

    const controller = createDemoController({
      loadManifest: async () => {
        manifestAttempts += 1;
        if (manifestAttempts === 1) {
          throw new Error("Manifest fetch failed");
        }
        return MANIFEST;
      },
      createEngine: () => engine,
      ...createImmediateFrameScheduler(),
    });
    const stop = controller.start();
    await flushMicrotasks();

    expect(controller.getState().engineState.status).toBe("error");
    expect(controller.getState().manifest).toBeNull();

    controller.retry();
    await flushMicrotasks();

    expect(controller.getState().manifest?.defaultModelId).toBe(MODEL_A.id);
    expect(controller.getState().engineState.status).toBe("ready");
    stop();
  });

  it("ignores in-flight model load completion after cleanup (StrictMode unmount/remount)", async () => {
    const firstLoad = deferred<PolicySession>();
    const secondLoad = deferred<PolicySession>();
    let engineCount = 0;

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => {
        engineCount += 1;
        const load = engineCount === 1 ? firstLoad : secondLoad;
        return {
          loadModel: vi.fn(() => load.promise),
          predict: vi.fn(),
          clear: vi.fn(async () => {}),
        };
      },
      ...createImmediateFrameScheduler(),
    });

    const stop1 = controller.start();
    await flushMicrotasks();
    stop1();

    // Unmounted engine resolves before any remount -> must be ignored.
    firstLoad.resolve(makeFakeSession(MODEL_A));
    await flushMicrotasks();
    expect(controller.getState().engineState.status).toBe("loading");

    const stop2 = controller.start();
    await flushMicrotasks();

    // Second active engine resolves -> becomes ready.
    const session2 = makeFakeSession(MODEL_A);
    secondLoad.resolve(session2);
    await flushMicrotasks();
    const state = controller.getState();
    expect(state.engineState.status).toBe("ready");
    if (state.engineState.status === "ready") {
      expect(state.engineState.session).toBe(session2);
    }
    stop2();
  });

  it("keeps undoHistory pure without mutating the input array", () => {
    const p0 = initialPosition();
    const m1 = getLegalMoves(p0)[0];
    const p1 = playMove(p0, m1);
    const m2 = getLegalMoves(p1)[0];
    const p2 = playMove(p1, m2);

    const original: readonly HistoryEntry[] = [
      { position: p0, record: null },
      { position: p1, record: null },
      { position: p2, record: null },
    ];
    const snapshot = [...original];

    const undone = undoHistory(original, "white");
    expect(undone.length).toBe(1);
    expect(original).toEqual(snapshot);
    const single = [original[0]];
    expect(undoHistory(single, "white")).toBe(single);
  });

  it("defers inference until post-paint timeout instead of running synchronously inside requestAnimationFrame", async () => {
    const predict = vi.fn(async (position) => {
      const move = getLegalMoves(position)[0];
      return { move, inferenceMs: 42.0, totalMs: 43.0, topLogit: 1.0 };
    });
    const sessionA = makeFakeSession(MODEL_A, predict);
    const engine: PolicyEngine = {
      loadModel: vi.fn(async () => sessionA),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };
    const scheduler = createManualPaintScheduler();

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...scheduler.deps,
    });
    const stop = controller.start();
    await flushMicrotasks();

    const opening = getLegalMoves(controller.getState().history[0].position)[0];
    controller.playHumanMove(opening);

    expect(scheduler.frames.size).toBe(1);
    expect(scheduler.timeouts.size).toBe(0);
    expect(predict).not.toHaveBeenCalled();

    // Firing rAF must NOT run inference synchronously before browser paint.
    scheduler.flushFrames();
    expect(predict).not.toHaveBeenCalled();
    expect(scheduler.timeouts.size).toBe(1);
    const [pendingTimeout] = Array.from(scheduler.timeouts.values());
    expect(pendingTimeout.ms).toBe(0);

    // Firing the post-paint timeout executes inference and records the reply.
    scheduler.flushTimeouts();
    await flushMicrotasks();
    expect(predict).toHaveBeenCalledTimes(1);
    expect(controller.getState().history.length).toBe(3);
    stop();
  });

  it("cancels pending post-paint timeout cleanly when undo or startNewGame is called between rAF and timeout", async () => {
    const predict = vi.fn(async (position) => {
      const move = getLegalMoves(position)[0];
      return { move, inferenceMs: 42.0, totalMs: 43.0, topLogit: 1.0 };
    });
    const sessionA = makeFakeSession(MODEL_A, predict);
    const engine: PolicyEngine = {
      loadModel: vi.fn(async () => sessionA),
      predict: vi.fn(),
      clear: vi.fn(async () => {}),
    };
    const scheduler = createManualPaintScheduler();

    const controller = createDemoController({
      loadManifest: async () => MANIFEST,
      createEngine: () => engine,
      ...scheduler.deps,
    });
    const stop = controller.start();
    await flushMicrotasks();

    // 1. Human moves -> rAF fires -> timeout pending -> undo() cancels timeout.
    const opening = getLegalMoves(controller.getState().history[0].position)[0];
    controller.playHumanMove(opening);
    scheduler.flushFrames();
    expect(scheduler.timeouts.size).toBe(1);

    controller.undo();
    expect(scheduler.cancelTimeout).toHaveBeenCalledTimes(1);
    expect(scheduler.timeouts.size).toBe(0);
    expect(controller.getState().history.length).toBe(1);
    scheduler.flushTimeouts();
    await flushMicrotasks();
    expect(predict).not.toHaveBeenCalled();

    // 2. Human moves -> rAF fires -> timeout pending -> startNewGame() cancels timeout.
    controller.playHumanMove(opening);
    scheduler.flushFrames();
    expect(scheduler.timeouts.size).toBe(1);

    controller.startNewGame("white");
    expect(scheduler.cancelTimeout).toHaveBeenCalledTimes(2);
    expect(scheduler.timeouts.size).toBe(0);
    scheduler.flushTimeouts();
    await flushMicrotasks();
    expect(predict).not.toHaveBeenCalled();

    // 3. Human moves -> rAF fires -> timeout pending -> stop() cancels timeout.
    controller.playHumanMove(opening);
    scheduler.flushFrames();
    expect(scheduler.timeouts.size).toBe(1);

    stop();
    expect(scheduler.cancelTimeout).toHaveBeenCalledTimes(3);
    expect(scheduler.timeouts.size).toBe(0);
    scheduler.flushTimeouts();
    await flushMicrotasks();
    expect(predict).not.toHaveBeenCalled();
  });
});
