import { describe, expect, it } from "vitest";

import {
  getEnding,
  getLegalMoves,
  getTurn,
  initialPosition,
  playMove,
  sanOf,
} from "../src/chess/encoder.ts";
import { endingLabel, formatPgn, type MoveRecord, pgnResult } from "../src/chess/pgn.ts";

describe("PGN formatting and game-over helpers", () => {
  it("formats a scholar's mate game with exact SAN and 1-0 result", () => {
    let pos = initialPosition();
    const ucis = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"];
    const records: MoveRecord[] = [];
    for (let i = 0; i < ucis.length; i++) {
      const m = getLegalMoves(pos).find((lm) => lm.uci === ucis[i]);
      expect(m).toBeDefined();
      records.push({
        ply: i + 1,
        uci: m!.uci,
        san: sanOf(pos, m!),
        from: m!.from,
        to: m!.to,
      });
      pos = playMove(pos, m!);
    }

    const ending = getEnding(pos);
    const turn = getTurn(pos);
    expect(ending).toBe("checkmate");
    expect(pgnResult(ending, turn)).toBe("1-0");
    expect(endingLabel(ending!, turn)).toBe("Checkmate · White wins");

    const pgn = formatPgn({
      moves: records,
      humanSide: "white",
      modelName: "123k Loop-16",
      ending,
      sideToMove: turn,
      date: new Date("2026-12-13T00:00:00Z"),
    });
    expect(pgn).toContain('[White "Human"]');
    expect(pgn).toContain('[Black "123k Loop-16"]');
    expect(pgn).toContain('[Result "1-0"]');
    expect(pgn).toContain("1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0");
  });

  it("reports draw labels for all four draw endings", () => {
    expect(endingLabel("stalemate", "white")).toContain("Stalemate");
    expect(endingLabel("insufficient_material", "black")).toContain("Insufficient material");
    expect(endingLabel("fifty_moves", "white")).toContain("50-move");
    expect(endingLabel("repetition", "black")).toContain("Threefold repetition");
    expect(pgnResult("repetition", "white")).toBe("1/2-1/2");
  });
});
