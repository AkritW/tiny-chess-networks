import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import {
  getEnding,
  getTurn,
  isGameOver,
  isInCheck,
  type ChessEnding,
  type Color,
} from "./chess/encoder.ts";
import { endingLabel, formatPgn, type MoveRecord } from "./chess/pgn.ts";
import { ChessBoard } from "./components/ChessBoard.tsx";
import { Controls, type StatusTone } from "./components/Controls.tsx";
import { MoveList } from "./components/MoveList.tsx";
import { createDemoController, type EngineState } from "./demoController.ts";
import { PROJECT_LINKS } from "./links.ts";

interface StatusDisplay {
  readonly text: string;
  readonly tone: StatusTone;
}

function formatWeightCount(n: number) {
  return `${n.toLocaleString("en-US")} weights`;
}

function formatMs(ms: number | null) {
  if (ms === null) return "—";
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`;
}

function deriveStatus(
  engineState: EngineState,
  ending: ChessEnding | null,
  turn: Color,
  humanSide: Color,
  inCheck: boolean,
): StatusDisplay {
  switch (engineState.status) {
    case "error":
      return { text: `Error: ${engineState.message}`, tone: "error" };
    case "loading":
      return { text: "Loading network in browser…", tone: "muted" };
    case "ready": {
      if (ending !== null) return { text: endingLabel(ending, turn), tone: "ended" };
      if (engineState.thinking) return { text: "Network moving…", tone: "muted" };
      if (turn === humanSide) {
        return inCheck
          ? { text: "Your turn · Check", tone: "check" }
          : { text: "Your turn", tone: "active" };
      }
      return { text: "Network to move", tone: "muted" };
    }
  }
}

export function App() {
  const controllerRef = useRef<ReturnType<typeof createDemoController> | null>(null);
  if (controllerRef.current === null) {
    controllerRef.current = createDemoController({
      baseUrl: import.meta.env.BASE_URL ?? "/",
    });
  }
  const controller = controllerRef.current;

  const copyTimerRef = useRef<number | null>(null);
  const [copiedPgn, setCopiedPgn] = useState(false);

  const { manifest, engineState, humanSide, orientation, history, lastInferenceMs } =
    useSyncExternalStore(controller.subscribe, controller.getState, controller.getState);

  useEffect(() => {
    const stop = controller.start();
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      stop();
    };
  }, [controller]);

  const latest = history[history.length - 1];
  const current = latest.position;
  const currentTurn = getTurn(current);
  const currentEnding = getEnding(current);
  const lastMove = latest.record ? { from: latest.record.from, to: latest.record.to } : null;
  const activeModel = engineState.model;

  const moveRecords = useMemo(
    () => history.map((h) => h.record).filter((r): r is MoveRecord => r !== null),
    [history],
  );

  const interactive =
    engineState.status === "ready" &&
    !engineState.thinking &&
    !isGameOver(current) &&
    currentTurn === humanSide;

  const handleCopyPgn = useCallback(async () => {
    const pgn = formatPgn({
      moves: moveRecords,
      humanSide,
      modelName: activeModel?.name ?? "Tiny Chess Network",
      ending: currentEnding,
      sideToMove: currentTurn,
    });

    try {
      await navigator.clipboard.writeText(pgn);
      setCopiedPgn(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedPgn(false);
      }, 1400);
    } catch {
      window.prompt("Copy PGN:", pgn);
    }
  }, [moveRecords, humanSide, activeModel, currentEnding, currentTurn]);

  const status = deriveStatus(
    engineState,
    currentEnding,
    currentTurn,
    humanSide,
    isInCheck(current),
  );
  const weightStr = activeModel ? formatWeightCount(activeModel.weightsNonzero) : "— weights";
  const canUndo = history.length > (humanSide === "black" ? 2 : 1);

  return (
    <div className="mx-auto flex min-h-dvh max-w-[980px] flex-col gap-5 px-3 py-4 md:px-5 md:py-5">
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 border-b border-[#e3e2dc] pb-3.5 dark:border-[#2f3338]">
        <div>
          <h1 className="m-0 text-xl font-semibold tracking-tight">
            Tiny Chess Networks Without Explicit Search
          </h1>
          <p className="mt-0.5 text-sm text-[#5c5c66] dark:text-[#9aa0a9]">
            Chess in one neural forward pass per move, with no explicit search and no backend.
          </p>
        </div>
        <nav aria-label="Project links" className="flex gap-4 text-sm">
          {PROJECT_LINKS.paper ? (
            <a
              href={PROJECT_LINKS.paper}
              target="_blank"
              rel="noreferrer"
              className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
            >
              Paper (arXiv)
            </a>
          ) : (
            <span className="font-medium text-[#5c5c66]/60 dark:text-[#9aa0a9]/60">
              Paper (soon)
            </span>
          )}
          <a
            href={PROJECT_LINKS.code}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
          >
            Code (GitHub)
          </a>
          {PROJECT_LINKS.weights ? (
            <a
              href={PROJECT_LINKS.weights}
              target="_blank"
              rel="noreferrer"
              className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
            >
              Weights (HF)
            </a>
          ) : (
            <span className="font-medium text-[#5c5c66]/60 dark:text-[#9aa0a9]/60">
              Weights (soon)
            </span>
          )}
        </nav>
      </header>

      <main className="flex flex-1 flex-col items-center justify-center gap-4 md:flex-row md:items-start md:gap-6">
        <section aria-label="Chessboard" className="flex flex-col items-center gap-2.5">
          <ChessBoard
            position={current}
            orientation={orientation}
            interactive={interactive}
            lastMove={lastMove}
            onMove={controller.playHumanMove}
          />
          <div
            aria-live="polite"
            className="w-[var(--board-size)] rounded-md border border-[#e3e2dc] bg-white px-2.5 py-1.5 text-center font-mono text-xs text-[#5c5c66] dark:border-[#2f3338] dark:bg-[#1c1e21] dark:text-[#9aa0a9]"
          >
            {weightStr} · 1 forward pass · 0 search ·{" "}
            <span className="whitespace-nowrap">{formatMs(lastInferenceMs)}</span>
          </div>
        </section>

        <aside
          aria-label="Game controls"
          className="flex w-[var(--board-size)] max-w-full flex-col gap-3.5 md:w-[310px]"
        >
          <Controls
            statusText={status.text}
            statusTone={status.tone}
            models={manifest?.models ?? []}
            activeModel={activeModel}
            humanSide={humanSide}
            canUndo={canUndo}
            canCopyPgn={history.length > 1}
            copiedPgn={copiedPgn}
            onSelectModel={controller.selectModelById}
            onSelectSide={controller.startNewGame}
            onNewGame={() => controller.startNewGame(humanSide)}
            onUndo={controller.undo}
            onFlip={controller.flip}
            onCopyPgn={() => void handleCopyPgn()}
            onRetry={engineState.status === "error" ? controller.retry : undefined}
          />
          <MoveList moves={moveRecords} />
        </aside>
      </main>

      <footer className="flex flex-wrap justify-between gap-x-4 gap-y-2 border-t border-[#e3e2dc] pt-3.5 text-xs text-[#5c5c66] dark:border-[#2f3338] dark:text-[#9aa0a9]">
        <span>
          Runs locally in your browser via ONNX Runtime Web (WASM). No moves leave your device.
        </span>
        <span>
          By{" "}
          <a
            href={PROJECT_LINKS.authorUrl}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
          >
            {PROJECT_LINKS.authorName}
          </a>{" "}
          ·{" "}
          {PROJECT_LINKS.paper ? (
            <>
              <a
                href={PROJECT_LINKS.paper}
                target="_blank"
                rel="noreferrer"
                className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
              >
                arXiv
              </a>{" "}
              ·{" "}
            </>
          ) : (
            <>
              <span className="font-medium text-[#5c5c66]/60 dark:text-[#9aa0a9]/60">
                Paper (soon)
              </span>{" "}
              ·{" "}
            </>
          )}
          <a
            href={PROJECT_LINKS.code}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
          >
            GitHub
          </a>
          {PROJECT_LINKS.weights && (
            <>
              {" "}
              ·{" "}
              <a
                href={PROJECT_LINKS.weights}
                target="_blank"
                rel="noreferrer"
                className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
              >
                Hugging Face
              </a>
            </>
          )}
          {" · "}Pieces by{" "}
          <a
            href="https://commons.wikimedia.org/wiki/Category:SVG_chess_pieces"
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
          >
            Colin M. L. Burnett
          </a>{" "}
          (BSD-3-Clause) ·{" "}
          <a
            href={`${import.meta.env.BASE_URL ?? "/"}THIRD_PARTY_NOTICES.txt`}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-[#5c5c66] no-underline hover:text-[#18181b] hover:underline hover:underline-offset-3 dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]"
          >
            Notices
          </a>
        </span>
      </footer>
    </div>
  );
}
