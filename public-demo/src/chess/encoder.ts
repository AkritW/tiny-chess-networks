/**
 * Bit-exact pure functional TypeScript chess rules, 5-group rule features, repetition marks, and
 * 1,858-move policy encoder matching `tiny_chess_rust` (side-to-move perspective), backed by
 * `chess.js` and 64-bit BigInt bitboards.
 */

import { Chess, type PieceSymbol } from "chess.js";

import {
  INDEX_TABLE,
  MOVE_LIST,
  moveKeyToUci,
  packMoveKey,
  parseSquareName,
  POLICY_SIZE,
  PROMO_BISHOP,
  PROMO_KNIGHT,
  PROMO_NONE,
  PROMO_QUEEN,
  PROMO_ROOK,
  squareName,
  uciToMoveKey,
} from "./moveList.ts";

export type Color = "white" | "black";
export type Role = "pawn" | "knight" | "bishop" | "rook" | "queen" | "king";
export type Square = number;

export interface Piece {
  readonly color: Color;
  readonly role: Role;
}

export type ChessEnding =
  | "checkmate"
  | "stalemate"
  | "insufficient_material"
  | "fifty_moves"
  | "repetition";

export type RuleGroup = "attacks" | "pins" | "moves" | "counts" | "material";

export const CANONICAL_RULE_GROUPS: readonly RuleGroup[] = [
  "attacks",
  "pins",
  "moves",
  "counts",
  "material",
] as const;

export interface EncodingSpec {
  readonly ruleFeatures: readonly RuleGroup[];
  readonly hasMarks: boolean;
}

export interface EncodedInput {
  readonly planes: Float32Array;
  readonly scalars: Float32Array;
  readonly flat: Float32Array;
  readonly planeCount: number;
  readonly scalarCount: number;
}

export interface LegalMove {
  /** Packed move key (`promo << 12 | from << 6 | to`), castling as king-2-squares. */
  readonly key: number;
  /** Policy index in `[0, 1858)`. */
  readonly index: number;
  /** Standard UCI string (`e1g1` for castling, `e7e8q` for queen promotion). */
  readonly uci: string;
  /** From square (`0..63`, a1=0). */
  readonly from: Square;
  /** To square (`0..63`, king-2-squares for castling). */
  readonly to: Square;
  /** Promotion piece code (`0`, `2=N`, `3=B`, `4=R`, `5=Q`). */
  readonly promo: number;
  /** True for captures and pawn moves (zeroes halfmove clock, cannot repeat). */
  readonly isZeroing: boolean;
}

interface CastlingRights {
  readonly whiteK: boolean;
  readonly whiteQ: boolean;
  readonly blackK: boolean;
  readonly blackQ: boolean;
}

interface BoardBits {
  readonly white: bigint;
  readonly black: bigint;
  readonly pawn: bigint;
  readonly knight: bigint;
  readonly bishop: bigint;
  readonly rook: bigint;
  readonly queen: bigint;
  readonly king: bigint;
  readonly occupied: bigint;
}

export interface GamePosition {
  /** Canonical FEN with en-passant square only when capture is legal. */
  readonly fen: string;
  /** Raw en-passant target square from FEN or double pawn push (may be pinned). */
  readonly rawEpSquare: Square | undefined;
  readonly turn: Color;
  readonly halfmoves: number;
  readonly castling: CastlingRights;
  readonly board: BoardBits;
  readonly pieces: readonly (Piece | null)[];
  readonly checkersBits: bigint;
  readonly repKey: string;
  /** Parent position since last zeroing move (for repetition detection only). */
  readonly repParent: GamePosition | null;
  /** Number of earlier occurrences of this exact position in history. */
  readonly repeats: number;
  /** All legal moves on the board regardless of automatic draw ending (used by `moves` rule plane). */
  readonly rawLegal: readonly LegalMove[];
  /** Automatic game ending (checkmate, stalemate, insufficient material, 50-move, or 3-fold repetition), or `null` if ongoing. */
  readonly ending: ChessEnding | null;
}

const ROLES: readonly Role[] = ["pawn", "knight", "bishop", "rook", "queen", "king"] as const;
const PROMO_CODES = [PROMO_QUEEN, PROMO_ROOK, PROMO_BISHOP, PROMO_KNIGHT] as const;
const MATERIAL_ROLES: readonly Role[] = ["pawn", "knight", "bishop", "rook", "queen"] as const;
const MATERIAL_STARTS = [8, 2, 2, 2, 1] as const;
const MATERIAL_VALUES = [1, 3, 3, 5, 9] as const;

const SYMBOL_TO_ROLE: Record<PieceSymbol, Role> = {
  p: "pawn",
  n: "knight",
  b: "bishop",
  r: "rook",
  q: "queen",
  k: "king",
};

const PROMO_CODE_TO_SYMBOL: Record<number, "n" | "b" | "r" | "q"> = {
  [PROMO_KNIGHT]: "n",
  [PROMO_BISHOP]: "b",
  [PROMO_ROOK]: "r",
  [PROMO_QUEEN]: "q",
};

const LIGHT_SQUARES = 0x55aa55aa55aa55aan;
const DARK_SQUARES = 0xaa55aa55aa55aa55n;

const ORTHO_DIRS: readonly [number, number][] = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];
const DIAG_DIRS: readonly [number, number][] = [
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
];

function opposite(color: Color): Color {
  return color === "white" ? "black" : "white";
}

function sqBit(sq: Square): bigint {
  return 1n << BigInt(sq);
}

function forEachBit(bits: bigint, fn: (sq: Square) => void): void {
  let lo = Number(bits & 0xffffffffn) | 0;
  while (lo !== 0) {
    const lsb = lo & -lo;
    fn(31 - Math.clz32(lsb));
    lo ^= lsb;
  }
  let hi = Number((bits >> 32n) & 0xffffffffn) | 0;
  while (hi !== 0) {
    const lsb = hi & -hi;
    fn(32 + (31 - Math.clz32(lsb)));
    hi ^= lsb;
  }
}

function firstBit(bits: bigint): Square | undefined {
  const lo = Number(bits & 0xffffffffn) | 0;
  if (lo !== 0) {
    return 31 - Math.clz32(lo & -lo);
  }
  const hi = Number((bits >> 32n) & 0xffffffffn) | 0;
  if (hi !== 0) {
    return 32 + (31 - Math.clz32(hi & -hi));
  }
  return undefined;
}

function popcount32(x: number): number {
  let n = 0;
  let v = x | 0;
  while (v !== 0) {
    v &= v - 1;
    n += 1;
  }
  return n;
}

function popcount(bits: bigint): number {
  return (
    popcount32(Number(bits & 0xffffffffn)) + popcount32(Number((bits >> 32n) & 0xffffffffn))
  );
}

const PAWN_ATTACKS_WHITE: readonly bigint[] = Array.from({ length: 64 }, (_, sq) => {
  const f = sq & 7;
  const r = sq >> 3;
  if (r >= 7) return 0n;
  let bits = 0n;
  if (f > 0) bits |= sqBit(((r + 1) << 3) | (f - 1));
  if (f < 7) bits |= sqBit(((r + 1) << 3) | (f + 1));
  return bits;
});

const PAWN_ATTACKS_BLACK: readonly bigint[] = Array.from({ length: 64 }, (_, sq) => {
  const f = sq & 7;
  const r = sq >> 3;
  if (r <= 0) return 0n;
  let bits = 0n;
  if (f > 0) bits |= sqBit(((r - 1) << 3) | (f - 1));
  if (f < 7) bits |= sqBit(((r - 1) << 3) | (f + 1));
  return bits;
});

const KNIGHT_ATTACKS: readonly bigint[] = Array.from({ length: 64 }, (_, sq) => {
  const f = sq & 7;
  const r = sq >> 3;
  let bits = 0n;
  const deltas: readonly [number, number][] = [
    [-2, -1],
    [-2, 1],
    [-1, -2],
    [-1, 2],
    [1, -2],
    [1, 2],
    [2, -1],
    [2, 1],
  ];
  for (const [df, dr] of deltas) {
    const nf = f + df;
    const nr = r + dr;
    if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
      bits |= sqBit((nr << 3) | nf);
    }
  }
  return bits;
});

const KING_ATTACKS: readonly bigint[] = Array.from({ length: 64 }, (_, sq) => {
  const f = sq & 7;
  const r = sq >> 3;
  let bits = 0n;
  for (let df = -1; df <= 1; df++) {
    for (let dr = -1; dr <= 1; dr++) {
      if (df === 0 && dr === 0) continue;
      const nf = f + df;
      const nr = r + dr;
      if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
        bits |= sqBit((nr << 3) | nf);
      }
    }
  }
  return bits;
});

const BETWEEN: readonly (readonly bigint[])[] = Array.from({ length: 64 }, (_, a) => {
  const fa = a & 7;
  const ra = a >> 3;
  return Array.from({ length: 64 }, (_, b) => {
    if (a === b) return 0n;
    const fb = b & 7;
    const rb = b >> 3;
    const df = fb - fa;
    const dr = rb - ra;
    if (df !== 0 && dr !== 0 && Math.abs(df) !== Math.abs(dr)) {
      return 0n;
    }
    const sf = Math.sign(df);
    const sr = Math.sign(dr);
    let bits = 0n;
    let f = fa + sf;
    let r = ra + sr;
    while (f !== fb || r !== rb) {
      bits |= sqBit((r << 3) | f);
      f += sf;
      r += sr;
    }
    return bits;
  });
});

function pawnAttacks(color: Color, sq: Square): bigint {
  return color === "white" ? PAWN_ATTACKS_WHITE[sq] : PAWN_ATTACKS_BLACK[sq];
}

function rayAttacks(sq: Square, occupied: bigint, dirs: readonly [number, number][]): bigint {
  const f0 = sq & 7;
  const r0 = sq >> 3;
  let hits = 0n;
  for (const [df, dr] of dirs) {
    let f = f0 + df;
    let r = r0 + dr;
    while (f >= 0 && f < 8 && r >= 0 && r < 8) {
      const bit = sqBit((r << 3) | f);
      hits |= bit;
      if ((occupied & bit) !== 0n) break;
      f += df;
      r += dr;
    }
  }
  return hits;
}

function rookAttacks(sq: Square, occupied: bigint): bigint {
  return rayAttacks(sq, occupied, ORTHO_DIRS);
}

function bishopAttacks(sq: Square, occupied: bigint): bigint {
  return rayAttacks(sq, occupied, DIAG_DIRS);
}

function pieceAttacks(role: Role, color: Color, sq: Square, occupied: bigint): bigint {
  switch (role) {
    case "pawn":
      return pawnAttacks(color, sq);
    case "knight":
      return KNIGHT_ATTACKS[sq];
    case "bishop":
      return bishopAttacks(sq, occupied);
    case "rook":
      return rookAttacks(sq, occupied);
    case "queen":
      return rookAttacks(sq, occupied) | bishopAttacks(sq, occupied);
    case "king":
      return KING_ATTACKS[sq];
  }
}

function colorBits(board: BoardBits, color: Color): bigint {
  return color === "white" ? board.white : board.black;
}

function roleBits(board: BoardBits, role: Role): bigint {
  return board[role];
}

function put(out: Float32Array, offset: number, bits: bigint, white: boolean): void {
  forEachBit(bits, (sq) => {
    out[offset + (white ? sq : sq ^ 56)] = 1.0;
  });
}

function extractBoard(chess: Chess): {
  readonly board: BoardBits;
  readonly pieces: readonly (Piece | null)[];
} {
  let white = 0n;
  let black = 0n;
  let pawn = 0n;
  let knight = 0n;
  let bishop = 0n;
  let rook = 0n;
  let queen = 0n;
  let king = 0n;
  const pieces: (Piece | null)[] = new Array<Piece | null>(64).fill(null);
  const grid = chess.board();
  for (let row = 0; row < 8; row++) {
    const rank = 7 - row;
    const gridRow = grid[row];
    for (let file = 0; file < 8; file++) {
      const cell = gridRow[file];
      if (!cell) continue;
      const sq = (rank << 3) | file;
      const bit = sqBit(sq);
      const color: Color = cell.color === "w" ? "white" : "black";
      const role = SYMBOL_TO_ROLE[cell.type];
      pieces[sq] = { color, role };
      if (color === "white") white |= bit;
      else black |= bit;
      switch (role) {
        case "pawn":
          pawn |= bit;
          break;
        case "knight":
          knight |= bit;
          break;
        case "bishop":
          bishop |= bit;
          break;
        case "rook":
          rook |= bit;
          break;
        case "queen":
          queen |= bit;
          break;
        case "king":
          king |= bit;
          break;
      }
    }
  }
  return {
    board: {
      white,
      black,
      pawn,
      knight,
      bishop,
      rook,
      queen,
      king,
      occupied: white | black,
    },
    pieces,
  };
}

function isSquareAttacked(
  board: BoardBits,
  sq: Square,
  byColor: Color,
  occupied: bigint,
  attackers: bigint = colorBits(board, byColor),
): boolean {
  return (
    (((pawnAttacks(opposite(byColor), sq) & board.pawn) |
      (KNIGHT_ATTACKS[sq] & board.knight) |
      (KING_ATTACKS[sq] & board.king) |
      (bishopAttacks(sq, occupied) & (board.bishop | board.queen)) |
      (rookAttacks(sq, occupied) & (board.rook | board.queen))) &
      attackers) !==
    0n
  );
}

function computeCheckers(board: BoardBits, us: Color): bigint {
  const king = firstBit(board.king & colorBits(board, us));
  if (king === undefined) return 0n;
  const enemy = colorBits(board, opposite(us));
  return (
    ((pawnAttacks(us, king) & board.pawn) |
      (KNIGHT_ATTACKS[king] & board.knight) |
      (bishopAttacks(king, board.occupied) & (board.bishop | board.queen)) |
      (rookAttacks(king, board.occupied) & (board.rook | board.queen))) &
    enemy
  );
}

/** Pieces of `color` pinned to its own king. */
function pinnedPieces(board: BoardBits, color: Color): bigint {
  const king = firstBit(board.king & colorBits(board, color));
  if (king === undefined) return 0n;
  const enemy = colorBits(board, opposite(color));
  const own = colorBits(board, color);
  const rooksAndQueens = board.rook | board.queen;
  const bishopsAndQueens = board.bishop | board.queen;
  const snipers =
    ((rookAttacks(king, 0n) & rooksAndQueens) |
      (bishopAttacks(king, 0n) & bishopsAndQueens)) &
    enemy;
  let result = 0n;
  forEachBit(snipers, (sniper) => {
    const mid = BETWEEN[king][sniper] & board.occupied;
    if (mid !== 0n && (mid & (mid - 1n)) === 0n) {
      result |= mid & own;
    }
  });
  return result;
}

/** Pseudo-legal destinations from `sq` for `color` (no castling, no en passant). */
function pseudoLegalFrom(
  board: BoardBits,
  pieces: readonly (Piece | null)[],
  color: Color,
  sq: Square,
): bigint {
  const piece = pieces[sq];
  if (!piece) return 0n;
  const occupied = board.occupied;
  const own = colorBits(board, color);
  if (piece.role !== "pawn") {
    return pieceAttacks(piece.role, color, sq, occupied) & ~own;
  }
  let to = pawnAttacks(color, sq) & colorBits(board, opposite(color));
  const step = color === "white" ? 8 : -8;
  const startRank = color === "white" ? 1 : 6;
  const one = sq + step;
  if (one >= 0 && one < 64 && (occupied & sqBit(one)) === 0n) {
    to |= sqBit(one);
    if (sq >> 3 === startRank) {
      const two = sq + 2 * step;
      if ((occupied & sqBit(two)) === 0n) {
        to |= sqBit(two);
      }
    }
  }
  return to;
}

function pseudoLegalDestinations(
  board: BoardBits,
  pieces: readonly (Piece | null)[],
  color: Color,
): bigint {
  let to = 0n;
  forEachBit(colorBits(board, color), (sq) => {
    to |= pseudoLegalFrom(board, pieces, color, sq);
  });
  return to;
}

/** EnPassantMode::PseudoLegal: raw EP square attacked by an own pawn (pins ignored). */
function pseudoLegalEpSquare(
  board: BoardBits,
  turn: Color,
  rawEpSquare: Square | undefined,
): Square | undefined {
  if (rawEpSquare === undefined) return undefined;
  const ourPawns = board.pawn & colorBits(board, turn);
  if ((pawnAttacks(opposite(turn), rawEpSquare) & ourPawns) === 0n) {
    return undefined;
  }
  return rawEpSquare;
}

/** FIDE insufficient material check (K vs K, K+N/B vs K, same-color bishops). */
function isInsufficientMaterial(board: BoardBits): boolean {
  if ((board.pawn | board.rook | board.queen) !== 0n) return false;
  const total = popcount(board.occupied);
  if (total <= 2) return true;
  if (total === 3 && (board.bishop !== 0n || board.knight !== 0n)) return true;
  if (board.knight === 0n) {
    return (board.bishop & LIGHT_SQUARES) === 0n || (board.bishop & DARK_SQUARES) === 0n;
  }
  return false;
}

/** Canonical FIDE 9.2.3 repetition key: board, turn, castling rights, and legal EP square. */
function repetitionKeyFromFen(legalFen: string): string {
  const parts = legalFen.split(" ");
  return `${parts[0]} ${parts[1]} ${parts[2]} ${parts[3]}`;
}

/** Generate all strictly legal moves using bitboards (avoids chess.js verbose FEN overhead). */
function buildRawLegalMoves(
  board: BoardBits,
  pieces: readonly (Piece | null)[],
  turn: Color,
  castling: CastlingRights,
  rawEpSquare: Square | undefined,
  checkersBits: bigint,
): LegalMove[] {
  const moves: LegalMove[] = [];
  const us = turn;
  const them = opposite(us);
  const white = us === "white";
  const table = INDEX_TABLE[white ? 1 : 0];
  const own = colorBits(board, us);
  const enemy = colorBits(board, them);
  const occupied = board.occupied;
  const kingSq = firstBit(board.king & own);
  if (kingSq === undefined) return moves;

  const inCheck = checkersBits !== 0n;
  const pinned = pinnedPieces(board, us);
  const promoRank = white ? 7 : 0;

  const pushMove = (from: Square, to: Square, promo: number, isZeroing: boolean) => {
    const key = packMoveKey(from, to, promo);
    moves.push({
      key,
      index: table[key],
      uci: moveKeyToUci(key),
      from,
      to,
      promo,
      isZeroing,
    });
  };

  const kingSafeAfter = (from: Square, to: Square, capturedSq: Square): boolean => {
    const nextOcc = (occupied & ~sqBit(from) & ~sqBit(capturedSq)) | sqBit(to);
    const enemyAfter = enemy & ~sqBit(capturedSq);
    return !isSquareAttacked(board, kingSq, them, nextOcc, enemyAfter);
  };

  // King moves
  const occWithoutKing = occupied ^ sqBit(kingSq);
  const kingTargets = KING_ATTACKS[kingSq] & ~own;
  forEachBit(kingTargets, (to) => {
    if (!isSquareAttacked(board, to, them, occWithoutKing)) {
      pushMove(kingSq, to, PROMO_NONE, (enemy & sqBit(to)) !== 0n);
    }
  });

  // Castling (only when not in check)
  if (!inCheck) {
    const homeRank = white ? 0 : 7;
    const expectedKing = (homeRank << 3) | 4;
    if (kingSq === expectedKing) {
      const canK = white ? castling.whiteK : castling.blackK;
      const canQ = white ? castling.whiteQ : castling.blackQ;
      const fSq = (homeRank << 3) | 5;
      const gSq = (homeRank << 3) | 6;
      if (
        canK &&
        (occupied & (sqBit(fSq) | sqBit(gSq))) === 0n &&
        !isSquareAttacked(board, fSq, them, occupied) &&
        !isSquareAttacked(board, gSq, them, occupied)
      ) {
        pushMove(kingSq, gSq, PROMO_NONE, false);
      }
      const bSq = (homeRank << 3) | 1;
      const cSq = (homeRank << 3) | 2;
      const dSq = (homeRank << 3) | 3;
      if (
        canQ &&
        (occupied & (sqBit(bSq) | sqBit(cSq) | sqBit(dSq))) === 0n &&
        !isSquareAttacked(board, dSq, them, occupied) &&
        !isSquareAttacked(board, cSq, them, occupied)
      ) {
        pushMove(kingSq, cSq, PROMO_NONE, false);
      }
    }
  }

  // In double check, only king moves are legal.
  if (inCheck && (checkersBits & (checkersBits - 1n)) !== 0n) {
    return moves;
  }

  // Non-king moves
  forEachBit(own & ~sqBit(kingSq), (from) => {
    const piece = pieces[from];
    if (!piece) return;
    const isPawn = piece.role === "pawn";
    const needSafetyCheck = inCheck || (pinned & sqBit(from)) !== 0n;
    const targets = pseudoLegalFrom(board, pieces, us, from);
    forEachBit(targets, (to) => {
      if (needSafetyCheck && !kingSafeAfter(from, to, to)) {
        return;
      }
      if (isPawn && to >> 3 === promoRank) {
        for (const promo of PROMO_CODES) {
          pushMove(from, to, promo, true);
        }
      } else {
        pushMove(from, to, PROMO_NONE, isPawn || (enemy & sqBit(to)) !== 0n);
      }
    });
  });

  // En passant captures
  if (rawEpSquare !== undefined) {
    const capturedPawnSq = white ? rawEpSquare - 8 : rawEpSquare + 8;
    const candidates = pawnAttacks(them, rawEpSquare) & board.pawn & own;
    forEachBit(candidates, (from) => {
      if (kingSafeAfter(from, rawEpSquare, capturedPawnSq)) {
        pushMove(from, rawEpSquare, PROMO_NONE, true);
      }
    });
  }

  return moves;
}

function createPosition(chess: Chess, repParent: GamePosition | null): GamePosition {
  const fen = chess.fen();
  const fenParts = fen.split(" ");
  const halfmoves = Number.parseInt(fenParts[4], 10);
  const rawEpStr = chess.fen({ forceEnpassantSquare: true }).split(" ")[3];
  const rawEpSquare = rawEpStr !== "-" ? parseSquareName(rawEpStr) : undefined;
  const turn: Color = chess.turn() === "w" ? "white" : "black";

  const wCastle = chess.getCastlingRights("w");
  const bCastle = chess.getCastlingRights("b");
  const castling: CastlingRights = {
    whiteK: wCastle.k,
    whiteQ: wCastle.q,
    blackK: bCastle.k,
    blackQ: bCastle.q,
  };

  const { board, pieces } = extractBoard(chess);
  const checkersBits = computeCheckers(board, turn);
  const repKey = repetitionKeyFromFen(fen);

  let repeats = 0;
  let cursor = repParent;
  while (cursor !== null) {
    if (cursor.repKey === repKey) {
      repeats += 1;
    }
    cursor = cursor.repParent;
  }

  const rawLegal = buildRawLegalMoves(board, pieces, turn, castling, rawEpSquare, checkersBits);

  // Ending priority: checkmate/stalemate first (mate on 100th ply still wins), then draw rules.
  let ending: ChessEnding | null = null;
  if (rawLegal.length === 0) {
    ending = checkersBits !== 0n ? "checkmate" : "stalemate";
  } else if (isInsufficientMaterial(board)) {
    ending = "insufficient_material";
  } else if (halfmoves >= 100) {
    ending = "fifty_moves";
  } else if (repeats >= 2) {
    ending = "repetition";
  }

  return {
    fen,
    rawEpSquare,
    turn,
    halfmoves,
    castling,
    board,
    pieces,
    checkersBits,
    repKey,
    repParent,
    repeats,
    rawLegal,
    ending,
  };
}

export function encodingInputSize(spec: EncodingSpec): {
  planeCount: number;
  scalarCount: number;
  inputSize: number;
} {
  const set = new Set(spec.ruleFeatures);
  let planes = 14;
  if (set.has("attacks")) planes += 2;
  if (set.has("pins")) planes += 3;
  if (set.has("moves")) planes += 2;
  if (set.has("counts")) planes += 2;
  if (spec.hasMarks) planes += 2;
  const scalars = 6 + (set.has("material") ? 6 : 0);
  return { planeCount: planes, scalarCount: scalars, inputSize: planes * 64 + scalars };
}

export function initialPosition(): GamePosition {
  return createPosition(new Chess(), null);
}

export function positionFromFen(fen: string): GamePosition {
  try {
    return createPosition(new Chess(fen), null);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Invalid FEN "${fen}": ${msg}`);
  }
}

export function getPieceAt(position: GamePosition, sq: Square): Piece | undefined {
  return position.pieces[sq] ?? undefined;
}

export function getTurn(position: GamePosition): Color {
  return position.turn;
}

export function getHalfmoves(position: GamePosition): number {
  return position.halfmoves;
}

export function getEnding(position: GamePosition): ChessEnding | null {
  return position.ending;
}

export function isGameOver(position: GamePosition): boolean {
  return position.ending !== null;
}

export function isInCheck(position: GamePosition): boolean {
  return position.checkersBits !== 0n;
}

export function getCheckers(position: GamePosition): ReadonlySet<Square> {
  const squares = new Set<Square>();
  forEachBit(position.checkersBits, (sq) => {
    squares.add(sq);
  });
  return squares;
}

export function getKingSquare(
  position: GamePosition,
  color: Color = position.turn,
): Square | undefined {
  return firstBit(position.board.king & colorBits(position.board, color));
}

/** FEN with en-passant square only when capture is legal. */
export function getFen(position: GamePosition): string {
  return position.fen;
}

/** Legal moves in standard UCI / king-2-squares form; empty once the game is over. */
export function getLegalMoves(position: GamePosition): readonly LegalMove[] {
  return position.ending === null ? position.rawLegal : [];
}

/** Legal move boolean mask of length 1,858 (`1` = legal, `0` = illegal). */
export function getLegalMask(position: GamePosition): Uint8Array {
  const mask = new Uint8Array(POLICY_SIZE);
  if (position.ending === null) {
    for (const m of position.rawLegal) {
      mask[m.index] = 1;
    }
  }
  return mask;
}

/** Map a UCI move string (e.g. `e2e4`, `e1g1`, `e7e8q`) to its policy index. */
export function moveToIndex(position: GamePosition, uci: string): number {
  const key = uciToMoveKey(uci);
  const turnIdx = position.turn === "white" ? 1 : 0;
  const index = INDEX_TABLE[turnIdx][key];
  if (index < 0) {
    throw new Error(`Move "${uci}" is not in the 1,858-move policy list`);
  }
  return index;
}

/** Map a policy index `[0, 1858)` back to its UCI string (plain last-rank pawn = queen). */
export function indexToUci(position: GamePosition, index: number): string {
  const entry = MOVE_LIST[index];
  if (!entry) {
    throw new RangeError(`Policy index out of range: ${index}`);
  }
  let [from, to, promo] = entry;
  if (position.turn === "black") {
    from ^= 56;
    to ^= 56;
  }
  const toRank = to >> 3;
  if (
    promo === PROMO_NONE &&
    (toRank === 0 || toRank === 7) &&
    position.pieces[from]?.role === "pawn"
  ) {
    promo = PROMO_QUEEN;
  }
  return moveKeyToUci(packMoveKey(from, to, promo));
}

/** Compute Standard Algebraic Notation (SAN) for a legal move before playing it. */
export function sanOf(position: GamePosition, move: LegalMove): string {
  const chess = new Chess(position.fen);
  const played = chess.move({
    from: squareName(move.from),
    to: squareName(move.to),
    promotion: PROMO_CODE_TO_SYMBOL[move.promo],
  });
  return played.san;
}

/** Play a legal move by `LegalMove` object. */
export function playMove(position: GamePosition, move: LegalMove): GamePosition {
  if (position.ending !== null) {
    throw new Error(`Cannot play ${move.uci}: game already ended (${position.ending})`);
  }
  const next = new Chess(position.fen);
  next.move({
    from: squareName(move.from),
    to: squareName(move.to),
    promotion: PROMO_CODE_TO_SYMBOL[move.promo],
  });
  const nextHalfmoves = Number.parseInt(next.fen().split(" ")[4], 10);
  // A capture or pawn move resets halfmoves to 0 and clears repetition history.
  const nextParent = nextHalfmoves > 0 ? position : null;
  return createPosition(next, nextParent);
}

export function playUci(position: GamePosition, uci: string): GamePosition {
  const found = getLegalMoves(position).find((m) => m.uci === uci);
  if (!found) {
    throw new Error(`Illegal move "${uci}" in position ${getFen(position)}`);
  }
  return playMove(position, found);
}

export function playIndex(position: GamePosition, index: number): GamePosition {
  const found = getLegalMoves(position).find((m) => m.index === index);
  if (!found) {
    throw new Error(`Illegal policy index ${index} in position ${getFen(position)}`);
  }
  return playMove(position, found);
}

/** Compute the two repetition-mark planes (2 x 64 float32). */
export function getRepetitionMarks(position: GamePosition): Float32Array {
  const marks = new Float32Array(2 * 64);
  if (position.ending !== null || position.repParent === null) {
    return marks;
  }
  const flip = position.turn === "white" ? 0 : 56;
  const sim = new Chess(position.fen);
  for (const m of position.rawLegal) {
    if (m.isZeroing) continue;
    sim.move({
      from: squareName(m.from),
      to: squareName(m.to),
      promotion: PROMO_CODE_TO_SYMBOL[m.promo],
    });
    const afterKey = repetitionKeyFromFen(sim.fen());
    sim.undo();
    let seen = 0;
    let cursor: GamePosition | null = position;
    while (cursor !== null) {
      if (cursor.repKey === afterKey) {
        seen += 1;
      }
      cursor = cursor.repParent;
    }
    if (seen === 0) continue;
    const mark = Math.min(seen, 2) / 2.0;
    const fromSq = m.from ^ flip;
    const toSq = m.to ^ flip;
    if (mark > marks[fromSq]) marks[fromSq] = mark;
    if (mark > marks[64 + toSq]) marks[64 + toSq] = mark;
  }
  return marks;
}

/** Encode input planes + scalars (and flat network vector) matching `tiny_chess.network.encode`. */
export function encodePosition(position: GamePosition, spec: EncodingSpec): EncodedInput {
  const groups = new Set<RuleGroup>(spec.ruleFeatures);
  const { planeCount, scalarCount, inputSize } = encodingInputSize(spec);
  const flat = new Float32Array(inputSize);
  const planes = flat.subarray(0, planeCount * 64);
  const scalars = flat.subarray(planeCount * 64, inputSize);

  const board = position.board;
  const pieces = position.pieces;
  const us = position.turn;
  const them = opposite(us);
  const white = us === "white";

  // --- 14 base planes ---
  const sides: readonly Color[] = [us, them];
  for (let s = 0; s < 2; s++) {
    const sideColorBits = colorBits(board, sides[s]);
    for (let r = 0; r < 6; r++) {
      put(planes, (s * 6 + r) * 64, roleBits(board, ROLES[r]) & sideColorBits, white);
    }
  }

  const ep = pseudoLegalEpSquare(board, us, position.rawEpSquare);
  if (ep !== undefined) {
    planes[12 * 64 + 7 * 8 + (ep & 7)] = 1.0;
  }
  planes.fill(1.0, 13 * 64, 14 * 64);

  // --- 6 base scalars ---
  const { whiteK, whiteQ, blackK, blackQ } = position.castling;
  scalars[0] = (white ? whiteK : blackK) ? 1.0 : 0.0;
  scalars[1] = (white ? whiteQ : blackQ) ? 1.0 : 0.0;
  scalars[2] = (white ? blackK : whiteK) ? 1.0 : 0.0;
  scalars[3] = (white ? blackQ : whiteQ) ? 1.0 : 0.0;
  scalars[4] = position.repeats >= 1 ? 1.0 : 0.0;
  scalars[5] = position.halfmoves / 100.0;

  // --- Rule-feature planes (canonical order: attacks, pins, moves, counts) ---
  let planeIdx = 14;
  const needAttacks = groups.has("attacks") || groups.has("counts");
  const attacked: [bigint, bigint] = [0n, 0n];
  const counts: [Uint8Array, Uint8Array] = [new Uint8Array(64), new Uint8Array(64)];

  if (needAttacks) {
    const occupied = board.occupied;
    for (let s = 0; s < 2; s++) {
      const color = sides[s];
      forEachBit(colorBits(board, color), (sq) => {
        const piece = pieces[sq];
        if (!piece) return;
        const hits = pieceAttacks(piece.role, color, sq, occupied);
        attacked[s] |= hits;
        if (groups.has("counts")) {
          forEachBit(hits, (to) => {
            counts[s][to] += 1;
          });
        }
      });
    }
  }

  if (groups.has("attacks")) {
    put(planes, planeIdx++ * 64, attacked[0], white);
    put(planes, planeIdx++ * 64, attacked[1], white);
  }

  if (groups.has("pins")) {
    put(planes, planeIdx++ * 64, pinnedPieces(board, us), white);
    put(planes, planeIdx++ * 64, pinnedPieces(board, them), white);
    put(planes, planeIdx++ * 64, position.checkersBits, white);
  }

  if (groups.has("moves")) {
    let ours = 0n;
    for (const m of position.rawLegal) {
      ours |= sqBit(m.to);
    }
    put(planes, planeIdx++ * 64, ours, white);
    put(planes, planeIdx++ * 64, pseudoLegalDestinations(board, pieces, them), white);
  }

  if (groups.has("counts")) {
    for (let s = 0; s < 2; s++) {
      const base = planeIdx++ * 64;
      const sideCounts = counts[s];
      for (let sq = 0; sq < 64; sq++) {
        const n = sideCounts[sq];
        if (n > 0) {
          planes[base + (white ? sq : sq ^ 56)] = Math.min(n / 4.0, 1.0);
        }
      }
    }
  }

  // --- Material scalars (6 scalars appended after the 6 base scalars) ---
  if (groups.has("material")) {
    let total = 0;
    const ourColorBits = colorBits(board, us);
    const theirColorBits = colorBits(board, them);
    for (let i = 0; i < MATERIAL_ROLES.length; i++) {
      const rBits = roleBits(board, MATERIAL_ROLES[i]);
      const ours = popcount(rBits & ourColorBits);
      const theirs = popcount(rBits & theirColorBits);
      const diff = ours - theirs;
      scalars[6 + i] = diff / MATERIAL_STARTS[i];
      total += diff * MATERIAL_VALUES[i];
    }
    scalars[11] = total / 39.0;
  }

  // --- Repetition marks (2 planes at the very end) ---
  if (spec.hasMarks) {
    const marks = getRepetitionMarks(position);
    planes.set(marks, planeIdx * 64);
    planeIdx += 2;
  }

  if (planeIdx !== planeCount) {
    throw new Error(`Internal plane count mismatch: wrote ${planeIdx}, expected ${planeCount}`);
  }

  return { planes, scalars, flat, planeCount, scalarCount };
}

export function encodeFlatInput(position: GamePosition, spec: EncodingSpec): Float32Array {
  return encodePosition(position, spec).flat;
}
