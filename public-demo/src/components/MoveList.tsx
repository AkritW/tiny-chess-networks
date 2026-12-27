import { useEffect, useRef } from "react";

import type { MoveRecord } from "../chess/pgn.ts";

export interface MoveListProps {
  readonly moves: readonly MoveRecord[];
}

export function MoveList({ moves }: MoveListProps) {
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [moves.length]);

  const rows: { readonly moveNumber: number; readonly white: string; readonly black: string }[] =
    [];
  for (let i = 0; i < moves.length; i += 2) {
    rows.push({
      moveNumber: Math.floor(i / 2) + 1,
      white: moves[i].san,
      black: moves[i + 1]?.san ?? "",
    });
  }

  return (
    <div className="flex flex-col gap-2 rounded-[10px] border border-[#e3e2dc] bg-white p-4 dark:border-[#2f3338] dark:bg-[#1c1e21]">
      <div className="text-xs font-semibold tracking-wider text-[#5c5c66] uppercase dark:text-[#9aa0a9]">
        Moves
      </div>
      <div
        ref={listRef}
        aria-live="polite"
        className="h-[130px] overflow-y-auto rounded-md border border-[#e3e2dc] bg-[#f1f0ec] px-1.5 py-1.5 font-mono text-[0.84rem] md:h-[190px] dark:border-[#2f3338] dark:bg-[#25282c]"
      >
        {rows.length === 0 ? (
          <span className="font-sans text-[0.84rem] text-[#5c5c66] dark:text-[#9aa0a9]">
            No moves yet.
          </span>
        ) : (
          rows.map((row) => (
            <div
              key={row.moveNumber}
              className="grid grid-cols-[2.3rem_1fr_1fr] gap-1.5 rounded px-1 py-0.5 even:bg-zinc-500/8"
            >
              <span className="text-[#5c5c66] dark:text-[#9aa0a9]">{row.moveNumber}.</span>
              <span>{row.white}</span>
              <span>{row.black}</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
