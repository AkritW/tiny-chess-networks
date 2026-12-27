import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";

import {
  CANONICAL_RULE_GROUPS,
  type ChessEnding,
  encodePosition,
  getEnding,
  getFen,
  getLegalMask,
  getLegalMoves,
  indexToUci,
  moveToIndex,
  playUci,
  positionFromFen,
} from "../src/chess/encoder.ts";
import { MOVE_LIST, POLICY_SIZE } from "../src/chess/moveList.ts";

interface FixturePosition {
  id: string;
  fen: string;
  moves: string[];
  expected_fen: string;
  ending: ChessEnding | null;
  legal_moves: [string, number][];
  planes_f32_b64: string;
  scalars_f32_b64: string;
}

interface ParityFixture {
  rule_groups: string[];
  move_list: [number, number, number][];
  positions: FixturePosition[];
}

function loadFixture(): ParityFixture {
  const path = resolve(__dirname, "fixtures/rust_parity.json.gz");
  const raw = gunzipSync(readFileSync(path));
  return JSON.parse(raw.toString("utf-8")) as ParityFixture;
}

function decodeFloat32(b64: string): Float32Array {
  const buf = Buffer.from(b64, "base64");
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return new Float32Array(ab);
}

function assertBitExactFloat32(actual: Float32Array, expected: Float32Array, label: string): void {
  expect(actual.length, `${label}: length mismatch`).toBe(expected.length);
  let maxDiff = 0;
  let firstBad = -1;
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    if (diff > maxDiff || Number.isNaN(diff)) {
      maxDiff = diff;
    }
    if (actual[i] !== expected[i] && firstBad === -1) {
      firstBad = i;
    }
  }
  if (firstBad !== -1) {
    throw new Error(
      `${label}: mismatch at index ${firstBad}: actual=${actual[firstBad]} expected=${expected[firstBad]} (maxDiff=${maxDiff})`,
    );
  }
  expect(maxDiff, `${label}: maxDiff must be 0`).toBe(0);
}

describe("Bit-exact parity with tiny_chess_rust", () => {
  const fixture = loadFixture();

  it("matches the 1,858-entry MOVE_LIST identically", () => {
    expect(MOVE_LIST.length).toBe(POLICY_SIZE);
    expect(fixture.move_list.length).toBe(POLICY_SIZE);
    for (let i = 0; i < POLICY_SIZE; i++) {
      expect(MOVE_LIST[i]).toEqual(fixture.move_list[i]);
    }
  });

  it("covers at least 100 tricky positions", () => {
    expect(fixture.positions.length).toBeGreaterThanOrEqual(100);
  });

  it("matches planes, scalars, legal mask, move indices, FEN, and endings bit-for-bit across all 135 positions", () => {
    for (const tc of fixture.positions) {
      let pos = positionFromFen(tc.fen);
      for (const uci of tc.moves) {
        pos = playUci(pos, uci);
      }

      // 1. Exact FEN & ending
      expect(getFen(pos), `${tc.id}: FEN`).toBe(tc.expected_fen);
      expect(getEnding(pos), `${tc.id}: ending`).toBe(tc.ending);

      // 2. Exact legal moves, policy indices, indexToUci/moveToIndex roundtrip, and legal mask
      const actualPairs: [string, number][] = getLegalMoves(pos)
        .map((m) => [m.uci, m.index] as [string, number])
        .sort((a, b) => a[1] - b[1]);
      expect(actualPairs, `${tc.id}: legal moves + indices`).toEqual(tc.legal_moves);

      const mask = getLegalMask(pos);
      const expectedMask = new Uint8Array(POLICY_SIZE);
      for (const [uci, idx] of tc.legal_moves) {
        expectedMask[idx] = 1;
        expect(moveToIndex(pos, uci), `${tc.id}: moveToIndex(${uci})`).toBe(idx);
        expect(indexToUci(pos, idx), `${tc.id}: indexToUci(${idx})`).toBe(uci);
      }
      expect(Array.from(mask), `${tc.id}: legalMask`).toEqual(Array.from(expectedMask));

      // 3. Exact 25 planes + 12 scalars (RuleChessMarks)
      const expectedPlanes = decodeFloat32(tc.planes_f32_b64);
      const expectedScalars = decodeFloat32(tc.scalars_f32_b64);
      const encodedFull = encodePosition(pos, {
        ruleFeatures: CANONICAL_RULE_GROUPS,
        hasMarks: true,
      });
      assertBitExactFloat32(encodedFull.planes, expectedPlanes, `${tc.id}: full planes (25x64)`);
      assertBitExactFloat32(encodedFull.scalars, expectedScalars, `${tc.id}: full scalars (12)`);

      // 4. Verify all sub-encodings (base 14+6, chess-marks 16+6, rule-chess 23+12)
      const encodedBase = encodePosition(pos, { ruleFeatures: [], hasMarks: false });
      assertBitExactFloat32(
        encodedBase.planes,
        expectedPlanes.subarray(0, 14 * 64),
        `${tc.id}: base planes (14x64)`,
      );
      assertBitExactFloat32(
        encodedBase.scalars,
        expectedScalars.subarray(0, 6),
        `${tc.id}: base scalars (6)`,
      );

      const encodedRules = encodePosition(pos, {
        ruleFeatures: CANONICAL_RULE_GROUPS,
        hasMarks: false,
      });
      assertBitExactFloat32(
        encodedRules.planes,
        expectedPlanes.subarray(0, 23 * 64),
        `${tc.id}: rule planes (23x64)`,
      );
      assertBitExactFloat32(encodedRules.scalars, expectedScalars, `${tc.id}: rule scalars (12)`);

      const encodedMarks = encodePosition(pos, { ruleFeatures: [], hasMarks: true });
      assertBitExactFloat32(
        encodedMarks.planes.subarray(0, 14 * 64),
        expectedPlanes.subarray(0, 14 * 64),
        `${tc.id}: marks base planes`,
      );
      assertBitExactFloat32(
        encodedMarks.planes.subarray(14 * 64, 16 * 64),
        expectedPlanes.subarray(23 * 64, 25 * 64),
        `${tc.id}: marks planes (2x64)`,
      );
      assertBitExactFloat32(
        encodedMarks.scalars,
        expectedScalars.subarray(0, 6),
        `${tc.id}: marks scalars (6)`,
      );
    }
  });
});
