import {
  getTurn,
  initialPosition,
  isGameOver,
  playMove,
  sanOf,
  type Color,
  type GamePosition,
  type LegalMove,
} from "./chess/encoder.ts";
import type { MoveRecord } from "./chess/pgn.ts";
import {
  createPolicyEngine,
  loadManifest,
  type PolicyEngine,
  type PolicySession,
} from "./inference/engine.ts";
import type { ModelEntry, ModelManifest } from "./inference/types.ts";

export interface HistoryEntry {
  readonly position: GamePosition;
  readonly record: MoveRecord | null;
}

export type EngineState =
  | { readonly status: "loading"; readonly model: ModelEntry | null }
  | {
      readonly status: "ready";
      readonly model: ModelEntry;
      readonly session: PolicySession;
      readonly thinking: boolean;
    }
  | { readonly status: "error"; readonly model: ModelEntry | null; readonly message: string };

export interface DemoState {
  readonly manifest: ModelManifest | null;
  readonly engineState: EngineState;
  readonly humanSide: Color;
  readonly orientation: Color;
  readonly history: readonly HistoryEntry[];
  readonly lastInferenceMs: number | null;
}

export interface DemoControllerDeps {
  readonly baseUrl?: string;
  readonly loadManifest?: (url: string) => Promise<ModelManifest>;
  readonly createEngine?: (modelsBaseUrl: string) => PolicyEngine;
  readonly scheduleFrame?: (cb: () => void) => number;
  readonly cancelFrame?: (id: number) => void;
  readonly scheduleTimeout?: (cb: () => void, ms: number) => number;
  readonly cancelTimeout?: (id: number) => void;
}

export interface DemoController {
  readonly getState: () => DemoState;
  readonly subscribe: (listener: () => void) => () => void;
  readonly start: () => () => void;
  readonly selectModel: (model: ModelEntry) => Promise<void>;
  readonly selectModelById: (modelId: string) => void;
  readonly retry: () => void;
  readonly startNewGame: (side: Color) => void;
  readonly undo: () => void;
  readonly playHumanMove: (move: LegalMove) => void;
  readonly flip: () => void;
}

function toErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function undoHistory(
  prev: readonly HistoryEntry[],
  humanSide: Color,
): readonly HistoryEntry[] {
  if (prev.length <= 1) return prev;
  const next = prev.slice(0, -1);
  while (next.length > 1 && getTurn(next[next.length - 1].position) !== humanSide) {
    next.pop();
  }
  return next;
}

export function createDemoController(deps: DemoControllerDeps = {}): DemoController {
  const baseUrl = deps.baseUrl ?? "/";
  const fetchManifest = deps.loadManifest ?? loadManifest;
  const makeEngine = deps.createEngine ?? ((url: string) => createPolicyEngine(url));
  const scheduleFrame =
    deps.scheduleFrame ?? ((cb: () => void) => window.requestAnimationFrame(cb));
  const cancelFrame = deps.cancelFrame ?? ((id: number) => window.cancelAnimationFrame(id));
  const scheduleTimeout =
    deps.scheduleTimeout ?? ((cb: () => void, ms: number) => window.setTimeout(cb, ms));
  const cancelTimeout = deps.cancelTimeout ?? ((id: number) => window.clearTimeout(id));

  let engine: PolicyEngine | null = null;
  // Model loads and move inference use separate tokens so game actions (New Game,
  // side switch, Undo) never cancel an in-flight model download.
  let modelToken = 0;
  let moveToken = 0;
  let pendingFrameId: number | null = null;
  let pendingTimeoutId: number | null = null;

  let state: DemoState = {
    manifest: null,
    engineState: { status: "loading", model: null },
    humanSide: "white",
    orientation: "white",
    history: [{ position: initialPosition(), record: null }],
    lastInferenceMs: null,
  };

  const listeners = new Set<() => void>();

  function setState(updater: (prev: DemoState) => DemoState): void {
    const next = updater(state);
    if (next === state) return;
    state = next;
    for (const listener of listeners) {
      listener();
    }
  }

  function clearPendingFrame(): void {
    if (pendingFrameId !== null) {
      cancelFrame(pendingFrameId);
      pendingFrameId = null;
    }
    if (pendingTimeoutId !== null) {
      cancelTimeout(pendingTimeoutId);
      pendingTimeoutId = null;
    }
  }

  function maybeScheduleEngineMove(): void {
    const { engineState, history, humanSide } = state;
    if (engineState.status !== "ready" || engineState.thinking) return;
    const current = history[history.length - 1].position;
    if (isGameOver(current) || getTurn(current) === humanSide) return;

    clearPendingFrame();
    const reqMoveToken = ++moveToken;
    const reqModelToken = modelToken;
    const session = engineState.session;
    const pos = current;
    const ply = history.length;

    setState((prev) =>
      prev.engineState.status === "ready" && prev.engineState.session === session
        ? { ...prev, engineState: { ...prev.engineState, thinking: true } }
        : prev,
    );

    // Defer ONNX inference past browser paint (rAF runs before paint; setTimeout(0) runs after).
    pendingFrameId = scheduleFrame(() => {
      pendingFrameId = null;
      if (reqMoveToken !== moveToken || reqModelToken !== modelToken) return;
      pendingTimeoutId = scheduleTimeout(() => {
        pendingTimeoutId = null;
        if (reqMoveToken !== moveToken || reqModelToken !== modelToken) return;
        void session
          .predict(pos)
          .then((pred) => {
            if (reqMoveToken !== moveToken || reqModelToken !== modelToken) return;
            const san = sanOf(pos, pred.move);
            const nextPos = playMove(pos, pred.move);
            setState((prev) => {
              if (prev.engineState.status !== "ready" || prev.engineState.session !== session) {
                return prev;
              }
              return {
                ...prev,
                lastInferenceMs: pred.inferenceMs,
                engineState: { ...prev.engineState, thinking: false },
                history: [
                  ...prev.history,
                  {
                    position: nextPos,
                    record: {
                      ply,
                      uci: pred.move.uci,
                      san,
                      from: pred.move.from,
                      to: pred.move.to,
                      inferenceMs: pred.inferenceMs,
                    },
                  },
                ],
              };
            });
          })
          .catch((err) => {
            if (reqMoveToken !== moveToken || reqModelToken !== modelToken) return;
            setState((prev) => {
              if (prev.engineState.status !== "ready" || prev.engineState.session !== session) {
                return prev;
              }
              return {
                ...prev,
                engineState: {
                  status: "error",
                  model: prev.engineState.model,
                  message: toErrorMessage(err),
                },
              };
            });
          });
      }, 0);
    });
  }

  async function selectModel(model: ModelEntry): Promise<void> {
    const activeEngine = engine;
    if (!activeEngine) return;

    const loadToken = ++modelToken;
    moveToken += 1;
    clearPendingFrame();

    setState((prev) => ({
      ...prev,
      engineState: { status: "loading", model },
      lastInferenceMs: null,
    }));

    try {
      const session = await activeEngine.loadModel(model);
      if (loadToken !== modelToken || activeEngine !== engine) return;
      setState((prev) => ({
        ...prev,
        engineState: { status: "ready", model, session, thinking: false },
      }));
      maybeScheduleEngineMove();
    } catch (err) {
      if (loadToken !== modelToken || activeEngine !== engine) return;
      setState((prev) => ({
        ...prev,
        engineState: { status: "error", model, message: toErrorMessage(err) },
      }));
    }
  }

  async function loadInitialManifest(): Promise<void> {
    const activeEngine = engine;
    if (!activeEngine) return;

    const loadToken = ++modelToken;
    moveToken += 1;
    clearPendingFrame();

    setState((prev) => ({
      ...prev,
      engineState: { status: "loading", model: null },
      lastInferenceMs: null,
    }));

    try {
      const loaded = await fetchManifest(`${baseUrl}models/manifest.json`);
      if (loadToken !== modelToken || activeEngine !== engine) return;
      setState((prev) => ({ ...prev, manifest: loaded }));
      const initial =
        loaded.models.find((m) => m.id === loaded.defaultModelId) ?? loaded.models[0];
      await selectModel(initial);
    } catch (err) {
      if (loadToken !== modelToken || activeEngine !== engine) return;
      setState((prev) => ({
        ...prev,
        engineState: { status: "error", model: null, message: toErrorMessage(err) },
      }));
    }
  }

  function start(): () => void {
    const activeEngine = makeEngine(`${baseUrl}models/`);
    engine = activeEngine;
    void loadInitialManifest();

    return () => {
      modelToken += 1;
      moveToken += 1;
      clearPendingFrame();
      if (engine === activeEngine) {
        engine = null;
      }
      void activeEngine.clear();
    };
  }

  function selectModelById(modelId: string): void {
    const chosen = state.manifest?.models.find((m) => m.id === modelId);
    if (chosen) {
      void selectModel(chosen);
    }
  }

  function retry(): void {
    if (!engine) return;
    if (state.engineState.model) {
      void selectModel(state.engineState.model);
    } else {
      void loadInitialManifest();
    }
  }

  function startNewGame(side: Color): void {
    moveToken += 1;
    clearPendingFrame();
    setState((prev) => ({
      ...prev,
      humanSide: side,
      orientation: side,
      history: [{ position: initialPosition(), record: null }],
      engineState:
        prev.engineState.status === "ready"
          ? { ...prev.engineState, thinking: false }
          : prev.engineState,
      lastInferenceMs: null,
    }));
    maybeScheduleEngineMove();
  }

  function undo(): void {
    if (state.history.length <= 1) return;
    moveToken += 1;
    clearPendingFrame();
    setState((prev) => ({
      ...prev,
      engineState:
        prev.engineState.status === "ready"
          ? { ...prev.engineState, thinking: false }
          : prev.engineState,
      history: undoHistory(prev.history, prev.humanSide),
    }));
    maybeScheduleEngineMove();
  }

  function playHumanMove(move: LegalMove): void {
    const current = state.history[state.history.length - 1].position;
    if (
      state.engineState.status !== "ready" ||
      state.engineState.thinking ||
      isGameOver(current) ||
      getTurn(current) !== state.humanSide
    ) {
      return;
    }

    const san = sanOf(current, move);
    const nextPos = playMove(current, move);
    const record: MoveRecord = {
      ply: state.history.length,
      uci: move.uci,
      san,
      from: move.from,
      to: move.to,
    };
    setState((prev) => ({
      ...prev,
      history: [...prev.history, { position: nextPos, record }],
    }));
    maybeScheduleEngineMove();
  }

  function flip(): void {
    setState((prev) => ({
      ...prev,
      orientation: prev.orientation === "white" ? "black" : "white",
    }));
  }

  return {
    getState: () => state,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    start,
    selectModel,
    selectModelById,
    retry,
    startNewGame,
    undo,
    playHumanMove,
    flip,
  };
}
