import type { Color } from "../chess/encoder.ts";
import type { ModelEntry } from "../inference/types.ts";

export type StatusTone = "active" | "muted" | "check" | "error" | "ended";

export interface ControlsProps {
  readonly statusText: string;
  readonly statusTone: StatusTone;
  readonly models: readonly ModelEntry[];
  readonly activeModel: ModelEntry | null;
  readonly humanSide: Color;
  readonly canUndo: boolean;
  readonly canCopyPgn: boolean;
  readonly copiedPgn: boolean;
  readonly onSelectModel: (modelId: string) => void;
  readonly onSelectSide: (side: Color) => void;
  readonly onNewGame: () => void;
  readonly onUndo: () => void;
  readonly onFlip: () => void;
  readonly onCopyPgn: () => void;
  readonly onRetry?: () => void;
}

function formatWeightCount(n: number): string {
  return `${n.toLocaleString("en-US")} weights`;
}

function formatBytes(bytes?: number): string {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const TONE_CLASS = {
  active: "text-[#18181b] dark:text-[#f1f2f4]",
  muted: "text-[#5c5c66] dark:text-[#9aa0a9]",
  check: "text-[#c83232] dark:text-[#ef5350]",
  error: "text-[#c83232] dark:text-[#ef5350]",
  ended: "text-[#2f6f4e] dark:text-[#3d8b63]",
} satisfies Record<StatusTone, string>;

export function Controls({
  statusText,
  statusTone,
  models,
  activeModel,
  humanSide,
  canUndo,
  canCopyPgn,
  copiedPgn,
  onSelectModel,
  onSelectSide,
  onNewGame,
  onUndo,
  onFlip,
  onCopyPgn,
  onRetry,
}: ControlsProps) {
  const modelMeta = activeModel
    ? [
        formatWeightCount(activeModel.weightsNonzero),
        activeModel.onnxBytes ? formatBytes(activeModel.onnxBytes) : "",
        activeModel.architecture ?? "",
      ]
        .filter(Boolean)
        .join(" · ")
    : "";

  return (
    <div className="flex flex-col gap-3.5 rounded-[10px] border border-[#e3e2dc] bg-white p-4 dark:border-[#2f3338] dark:bg-[#1c1e21]">
      <div className="flex items-center justify-between gap-2 border-b border-[#e3e2dc] pb-2.5 dark:border-[#2f3338]">
        <div
          aria-live="polite"
          className={`text-base font-semibold ${TONE_CLASS[statusTone]}`}
        >
          {statusText}
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="shrink-0 cursor-pointer rounded-[6px] border border-[#e3e2dc] bg-[#f1f0ec] px-2.5 py-1 text-xs font-medium text-[#18181b] transition-colors hover:bg-[#e3e2dc] dark:border-[#2f3338] dark:bg-[#25282c] dark:text-[#f1f2f4] dark:hover:bg-[#33383e]"
          >
            Retry
          </button>
        )}
      </div>

      <div className="flex flex-col gap-1.5">
        <label
          htmlFor="model-select"
          className="text-xs font-semibold tracking-wider text-[#5c5c66] uppercase dark:text-[#9aa0a9]"
        >
          Network
        </label>
        <div className="relative">
          <select
            id="model-select"
            value={activeModel?.id ?? ""}
            onChange={(e) => onSelectModel(e.target.value)}
            disabled={models.length === 0}
            className="w-full cursor-pointer appearance-none truncate rounded-[7px] border border-[#e3e2dc] bg-[#f1f0ec] py-2 pr-9 pl-2.5 text-sm text-[#18181b] focus:border-[#2f6f4e] focus:outline-none dark:border-[#2f3338] dark:bg-[#25282c] dark:text-[#f1f2f4] dark:focus:border-[#3d8b63]"
          >
            {models.map((model) => {
              const sizePart = model.onnxBytes ? ` · ${formatBytes(model.onnxBytes)}` : "";
              return (
                <option key={model.id} value={model.id}>
                  {model.name}
                  {sizePart}
                </option>
              );
            })}
          </select>
          <svg
            aria-hidden="true"
            viewBox="0 0 20 20"
            fill="currentColor"
            className="pointer-events-none absolute top-1/2 right-2.5 h-4 w-4 -translate-y-1/2 text-[#5c5c66] dark:text-[#9aa0a9]"
          >
            <path
              fillRule="evenodd"
              d="M5.23 7.21a.75.75 0 0 1 1.06.02L10 11.168l3.71-3.938a.75.75 0 1 1 1.08 1.04l-4.25 4.5a.75.75 0 0 1-1.08 0l-4.25-4.5a.75.75 0 0 1 .02-1.06Z"
              clipRule="evenodd"
            />
          </svg>
        </div>

        {modelMeta && (
          <div className="font-mono text-[0.74rem] text-[#5c5c66] dark:text-[#9aa0a9]">
            {modelMeta}
          </div>
        )}

        {activeModel?.subtitle && (
          <div className="text-xs text-[#5c5c66] dark:text-[#9aa0a9]">
            {activeModel.subtitle}
          </div>
        )}
      </div>

      <div className="flex flex-col gap-1.5">
        <span className="text-xs font-semibold tracking-wider text-[#5c5c66] uppercase dark:text-[#9aa0a9]">
          Play as
        </span>
        <div
          role="group"
          aria-label="Choose side"
          className="grid grid-cols-2 gap-1.5 rounded-lg border border-[#e3e2dc] bg-[#f1f0ec] p-1 dark:border-[#2f3338] dark:bg-[#25282c]"
        >
          {(["white", "black"] as const).map((side) => {
            const active = humanSide === side;
            return (
              <button
                key={side}
                type="button"
                aria-pressed={active}
                onClick={() => onSelectSide(side)}
                className={[
                  "cursor-pointer rounded-md px-2 py-1.5 text-sm font-medium transition-colors",
                  active
                    ? "bg-white text-[#18181b] shadow-xs dark:bg-[#1c1e21] dark:text-[#f1f2f4]"
                    : "bg-transparent text-[#5c5c66] hover:text-[#18181b] dark:text-[#9aa0a9] dark:hover:text-[#f1f2f4]",
                ].join(" ")}
              >
                {side === "white" ? "White" : "Black"}
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onNewGame}
          className="cursor-pointer rounded-[7px] border border-[#2f6f4e] bg-[#2f6f4e] px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-[#255a3e] dark:border-[#3d8b63] dark:bg-[#3d8b63] dark:hover:bg-[#4aa074]"
        >
          New Game
        </button>
        <button
          type="button"
          onClick={onUndo}
          disabled={!canUndo}
          className="cursor-pointer rounded-[7px] border border-[#e3e2dc] bg-[#f1f0ec] px-3 py-2 text-sm font-medium text-[#18181b] transition-colors hover:bg-[#e3e2dc] disabled:cursor-default disabled:opacity-45 disabled:hover:bg-[#f1f0ec] dark:border-[#2f3338] dark:bg-[#25282c] dark:text-[#f1f2f4] dark:hover:bg-[#2f3338] dark:disabled:hover:bg-[#25282c]"
        >
          Undo
        </button>
        <button
          type="button"
          onClick={onFlip}
          className="cursor-pointer rounded-[7px] border border-[#e3e2dc] bg-[#f1f0ec] px-3 py-2 text-sm font-medium text-[#18181b] transition-colors hover:bg-[#e3e2dc] dark:border-[#2f3338] dark:bg-[#25282c] dark:text-[#f1f2f4] dark:hover:bg-[#2f3338]"
        >
          Flip
        </button>
        <button
          type="button"
          onClick={onCopyPgn}
          disabled={!canCopyPgn}
          className="cursor-pointer rounded-[7px] border border-[#e3e2dc] bg-[#f1f0ec] px-3 py-2 text-sm font-medium text-[#18181b] transition-colors hover:bg-[#e3e2dc] disabled:cursor-default disabled:opacity-45 disabled:hover:bg-[#f1f0ec] dark:border-[#2f3338] dark:bg-[#25282c] dark:text-[#f1f2f4] dark:hover:bg-[#2f3338] dark:disabled:hover:bg-[#25282c]"
        >
          {copiedPgn ? "Copied PGN" : "Copy PGN"}
        </button>
      </div>
    </div>
  );
}
