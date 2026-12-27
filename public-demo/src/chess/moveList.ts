/**
 * The fixed 1,858-move policy list matching `rust/src/lib.rs` (side-to-move perspective).
 *
 * Squares use standard a1=0 .. h8=63 numbering (`rank * 8 + file`), seen from the
 * side to move (Black's ranks are flipped via `sq ^ 56`).
 *
 * Promotion codes match python-chess / `tiny_chess_rust`:
 *   0 = none (or queen promotion on last rank)
 *   2 = knight
 *   3 = bishop
 *   4 = rook
 *   5 = queen (mapped to the plain last-rank entry 0 in INDEX_TABLE)
 *
 * Move key packing: `(promo << 12) | (from << 6) | to`.
 * Castling is encoded as the king moving two squares (`e1g1`, `e1c1`, `e8g8`, `e8c8`).
 */

export const POLICY_SIZE = 1858;

export const PROMO_NONE = 0;
export const PROMO_KNIGHT = 2;
export const PROMO_BISHOP = 3;
export const PROMO_ROOK = 4;
export const PROMO_QUEEN = 5;

const UNDERPROMOTIONS = [PROMO_KNIGHT, PROMO_BISHOP, PROMO_ROOK] as const;
const KEYS_SIZE = 7 << 12;

export type MoveEntry = readonly [from: number, to: number, promo: number];

export function packMoveKey(from: number, to: number, promo: number = 0): number {
  return (promo << 12) | (from << 6) | to;
}

export function buildMoveList(): readonly MoveEntry[] {
  const entries: MoveEntry[] = [];
  for (let from = 0; from < 64; from++) {
    const fromFile = from & 7;
    const fromRank = from >> 3;
    for (let to = 0; to < 64; to++) {
      const df = (to & 7) - fromFile;
      const dr = (to >> 3) - fromRank;
      const adf = Math.abs(df);
      const adr = Math.abs(dr);
      const isQueen = (df !== 0 || dr !== 0) && (df === 0 || dr === 0 || adf === adr);
      const isKnight = (adf === 1 && adr === 2) || (adf === 2 && adr === 1);
      if (!isQueen && !isKnight) continue;

      entries.push([from, to, PROMO_NONE]);
      if (fromRank === 6 && dr === 1 && adf <= 1) {
        for (const piece of UNDERPROMOTIONS) {
          entries.push([from, to, piece]);
        }
      }
    }
  }
  if (entries.length !== POLICY_SIZE) {
    throw new Error(`Expected ${POLICY_SIZE} policy moves, built ${entries.length}`);
  }
  return entries;
}

export const MOVE_LIST: readonly MoveEntry[] = buildMoveList();

/**
 * Policy index lookup tables indexed by `[turnIndex][moveKey]`, where
 * `turnIndex = 0` for Black, `1` for White. Entries are `-1` if no policy entry exists.
 * Matches `INDEX_TABLE` in `rust/src/lib.rs`.
 */
export const INDEX_TABLE: readonly [Int16Array, Int16Array] = (() => {
  const black = new Int16Array(KEYS_SIZE).fill(-1);
  const white = new Int16Array(KEYS_SIZE).fill(-1);
  for (let index = 0; index < MOVE_LIST.length; index++) {
    const [from, to, promo] = MOVE_LIST[index];
    const promos = promo !== 0 ? [promo] : [PROMO_NONE, PROMO_QUEEN];
    for (const piece of promos) {
      white[packMoveKey(from, to, piece)] = index;
      black[packMoveKey(from ^ 56, to ^ 56, piece)] = index;
    }
  }
  return [black, white] as const;
})();

const FILES = "abcdefgh";

export function squareName(sq: number): string {
  return FILES[sq & 7] + String((sq >> 3) + 1);
}

export function parseSquareName(name: string): number {
  const file = name.charCodeAt(0) - 97;
  const rank = name.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) {
    throw new Error(`Invalid square name: ${name}`);
  }
  return (rank << 3) | file;
}

export function promoToChar(promo: number): string {
  switch (promo) {
    case PROMO_KNIGHT:
      return "n";
    case PROMO_BISHOP:
      return "b";
    case PROMO_ROOK:
      return "r";
    case PROMO_QUEEN:
      return "q";
    default:
      return "";
  }
}

export function charToPromo(ch: string | undefined): number {
  switch (ch) {
    case "n":
      return PROMO_KNIGHT;
    case "b":
      return PROMO_BISHOP;
    case "r":
      return PROMO_ROOK;
    case "q":
      return PROMO_QUEEN;
    default:
      return PROMO_NONE;
  }
}

export function moveKeyToUci(key: number): string {
  const from = (key >> 6) & 63;
  const to = key & 63;
  const promo = key >> 12;
  return squareName(from) + squareName(to) + promoToChar(promo);
}

export function uciToMoveKey(uci: string): number {
  const from = parseSquareName(uci.slice(0, 2));
  const to = parseSquareName(uci.slice(2, 4));
  const promo = charToPromo(uci[4]);
  return packMoveKey(from, to, promo);
}
