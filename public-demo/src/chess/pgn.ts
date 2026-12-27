import type { ChessEnding, Color } from "./encoder.ts";

export interface MoveRecord {
  readonly ply: number;
  readonly uci: string;
  readonly san: string;
  readonly from: number;
  readonly to: number;
  readonly inferenceMs?: number;
}

export function pgnResult(ending: ChessEnding | null, sideToMove: Color): string {
  if (ending === null) return "*";
  if (ending === "checkmate") {
    return sideToMove === "white" ? "0-1" : "1-0";
  }
  return "1/2-1/2";
}

export function endingLabel(ending: ChessEnding, sideToMove: Color): string {
  switch (ending) {
    case "checkmate":
      return sideToMove === "white" ? "Checkmate · Black wins" : "Checkmate · White wins";
    case "stalemate":
      return "Draw · Stalemate";
    case "insufficient_material":
      return "Draw · Insufficient material";
    case "fifty_moves":
      return "Draw · 50-move rule";
    case "repetition":
      return "Draw · Threefold repetition";
  }
}

export function formatPgn(options: {
  moves: readonly MoveRecord[];
  humanSide: Color;
  modelName: string;
  ending: ChessEnding | null;
  sideToMove: Color;
  date?: Date;
}): string {
  const { moves, humanSide, modelName, ending, sideToMove } = options;
  const result = pgnResult(ending, sideToMove);
  const d = options.date ?? new Date();
  const dateStr = `${d.getUTCFullYear()}.${String(d.getUTCMonth() + 1).padStart(2, "0")}.${String(d.getUTCDate()).padStart(2, "0")}`;
  const whiteName = humanSide === "white" ? "Human" : modelName;
  const blackName = humanSide === "black" ? "Human" : modelName;

  const headers = [
    `[Event "Tiny Chess Networks Without Explicit Search"]`,
    `[Site "Browser (Client-Side ONNX)"]`,
    `[Date "${dateStr}"]`,
    `[White "${whiteName.replace(/"/g, "'")}"]`,
    `[Black "${blackName.replace(/"/g, "'")}"]`,
    `[Result "${result}"]`,
  ];

  const tokens: string[] = [];
  for (let i = 0; i < moves.length; i++) {
    if (i % 2 === 0) {
      tokens.push(`${Math.floor(i / 2) + 1}.`);
    }
    tokens.push(moves[i].san);
  }
  tokens.push(result);

  return `${headers.join("\n")}\n\n${tokens.join(" ")}\n`;
}
