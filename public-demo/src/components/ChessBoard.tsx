import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type Ref,
} from "react";
import {
  getKingSquare,
  getLegalMoves,
  getPieceAt,
  getTurn,
  isInCheck,
  type Color,
  type GamePosition,
  type LegalMove,
} from "../chess/encoder.ts";
import { PROMO_BISHOP, PROMO_KNIGHT, PROMO_QUEEN, PROMO_ROOK } from "../chess/moveList.ts";
import { pieceDataUrl, pieceKey } from "../ui/pieces.ts";

const FILES = "abcdefgh";

const PROMO_ORDER: readonly [number, "queen" | "rook" | "bishop" | "knight"][] = [
  [PROMO_QUEEN, "queen"],
  [PROMO_ROOK, "rook"],
  [PROMO_BISHOP, "bishop"],
  [PROMO_KNIGHT, "knight"],
];

interface DragState {
  readonly from: number;
  readonly pointerId: number;
  readonly startX: number;
  readonly startY: number;
  readonly wasAlreadySelected: boolean;
  moved: boolean;
}

export function nextSelectedAfterRelease(
  selectedSq: number | null,
  fromSq: number,
  wasAlreadySelected: boolean,
  moved: boolean,
): number | null {
  if (!moved && wasAlreadySelected && selectedSq === fromSq) {
    return null;
  }
  return selectedSq;
}

export interface PieceImageProps {
  readonly src: string;
  readonly alt: string;
  readonly ariaHidden?: boolean;
  readonly className?: string;
  readonly style?: CSSProperties;
  readonly imgRef?: Ref<HTMLImageElement>;
}

export function PieceImage({
  src,
  alt,
  ariaHidden,
  className = "",
  style,
  imgRef,
}: PieceImageProps) {
  return (
    <img
      ref={imgRef}
      src={src}
      alt={alt}
      aria-hidden={ariaHidden}
      draggable={false}
      style={style}
      className={`pointer-events-none select-none [-webkit-touch-callout:none] [-webkit-user-drag:none] ${className}`.trim()}
    />
  );
}

export function suppressPrimaryBrowserSelection(
  event: { readonly button: number; preventDefault: () => void },
  interactive: boolean,
): boolean {
  if (!interactive || event.button > 0) return false;
  // Prevent native drag-selection / WebKit image highlight from tinting pieces blue mid-drag.
  event.preventDefault();
  return true;
}

export interface ChessBoardProps {
  readonly position: GamePosition;
  readonly orientation: Color;
  readonly interactive: boolean;
  readonly lastMove: { readonly from: number; readonly to: number } | null;
  readonly onMove: (move: LegalMove) => void;
}

export function ChessBoard({
  position,
  orientation,
  interactive,
  lastMove,
  onMove,
}: ChessBoardProps) {
  const boardRef = useRef<HTMLDivElement | null>(null);
  const ghostRef = useRef<HTMLImageElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const ghostPosRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const [selectedSq, setSelectedSq] = useState<number | null>(null);
  const [draggingFromSq, setDraggingFromSq] = useState<number | null>(null);
  const [ghostPieceUrl, setGhostPieceUrl] = useState<string | null>(null);
  const [ghostSize, setGhostSize] = useState<number>(64);
  const [pendingPromos, setPendingPromos] = useState<readonly LegalMove[] | null>(null);

  const turn = getTurn(position);
  const allLegalMoves = useMemo(() => getLegalMoves(position), [position]);

  useEffect(() => {
    setPendingPromos(null);
    setSelectedSq((prev) => {
      if (prev === null || !interactive) return null;
      const piece = getPieceAt(position, prev);
      if (!piece || piece.color !== turn) return null;
      return prev;
    });
  }, [position, interactive, turn]);

  useEffect(() => {
    if (!pendingPromos) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPendingPromos(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [pendingPromos]);

  const legalFrom = useCallback(
    (sq: number): LegalMove[] => {
      if (!interactive) return [];
      return allLegalMoves.filter((m) => m.from === sq);
    },
    [interactive, allLegalMoves],
  );

  const legalTargets = useMemo(() => {
    const map = new Map<number, LegalMove[]>();
    if (selectedSq !== null && interactive) {
      for (const m of legalFrom(selectedSq)) {
        const list = map.get(m.to) ?? [];
        list.push(m);
        map.set(m.to, list);
      }
    }
    return map;
  }, [selectedSq, interactive, legalFrom]);

  const squareAtPoint = useCallback(
    (clientX: number, clientY: number): number | null => {
      const el = boardRef.current;
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      if (
        clientX < rect.left ||
        clientX >= rect.right ||
        clientY < rect.top ||
        clientY >= rect.bottom
      ) {
        return null;
      }
      const col = Math.floor(((clientX - rect.left) / rect.width) * 8);
      const row = Math.floor(((clientY - rect.top) / rect.height) * 8);
      if (col < 0 || col > 7 || row < 0 || row > 7) return null;
      const rank = orientation === "white" ? 7 - row : row;
      const file = orientation === "white" ? col : 7 - col;
      return (rank << 3) | file;
    },
    [orientation],
  );

  const tryCommitMove = useCallback(
    (from: number, to: number): boolean => {
      const matches = legalFrom(from).filter((m) => m.to === to);
      if (matches.length === 0) return false;
      if (matches.length === 1) {
        setSelectedSq(null);
        onMove(matches[0]);
        return true;
      }
      setPendingPromos(matches);
      return true;
    },
    [legalFrom, onMove],
  );

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!suppressPrimaryBrowserSelection(e, interactive)) return;
      const sq = squareAtPoint(e.clientX, e.clientY);
      if (sq === null) return;

      if (selectedSq !== null && selectedSq !== sq) {
        if (tryCommitMove(selectedSq, sq)) {
          return;
        }
      }

      const piece = getPieceAt(position, sq);
      if (piece && piece.color === turn) {
        const wasAlreadySelected = selectedSq === sq;
        setSelectedSq(sq);
        dragRef.current = {
          from: sq,
          pointerId: e.pointerId,
          startX: e.clientX,
          startY: e.clientY,
          wasAlreadySelected,
          moved: false,
        };
        e.currentTarget.setPointerCapture?.(e.pointerId);
      } else {
        setSelectedSq(null);
      }
    },
    [interactive, squareAtPoint, selectedSq, tryCommitMove, position, turn],
  );

  const handleMouseDown = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      suppressPrimaryBrowserSelection(e, interactive);
    },
    [interactive],
  );

  const handleDragStart = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
  }, []);

  useEffect(() => {
    const handlePointerMove = (e: PointerEvent) => {
      const drag = dragRef.current;
      if (!drag || e.pointerId !== drag.pointerId) return;

      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      if (!drag.moved && Math.hypot(dx, dy) > 4) {
        drag.moved = true;
        ghostPosRef.current = { x: e.clientX, y: e.clientY };
        const piece = getPieceAt(position, drag.from);
        if (piece && boardRef.current) {
          const sqSize = boardRef.current.getBoundingClientRect().width / 8;
          setGhostSize(sqSize * 0.95);
          setGhostPieceUrl(pieceDataUrl(pieceKey(piece.color, piece.role)));
          setDraggingFromSq(drag.from);
        }
      }

      if (drag.moved) {
        ghostPosRef.current = { x: e.clientX, y: e.clientY };
        if (ghostRef.current) {
          ghostRef.current.style.left = `${e.clientX}px`;
          ghostRef.current.style.top = `${e.clientY}px`;
        }
      }
    };

    const finishDrag = (e: PointerEvent | null) => {
      const drag = dragRef.current;
      if (!drag) return;
      if (e && e.pointerId !== drag.pointerId) return;

      dragRef.current = null;
      if (boardRef.current?.hasPointerCapture?.(drag.pointerId)) {
        boardRef.current.releasePointerCapture(drag.pointerId);
      }
      setDraggingFromSq(null);
      setGhostPieceUrl(null);

      if (e && drag.moved) {
        const target = squareAtPoint(e.clientX, e.clientY);
        if (target !== null && target !== drag.from) {
          tryCommitMove(drag.from, target);
        }
      } else if (e) {
        setSelectedSq((prev) =>
          nextSelectedAfterRelease(prev, drag.from, drag.wasAlreadySelected, drag.moved),
        );
      }
    };

    const handlePointerUp = (e: PointerEvent) => finishDrag(e);
    const handlePointerCancel = () => finishDrag(null);
    const handleWindowBlur = () => finishDrag(null);

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("pointercancel", handlePointerCancel);
    window.addEventListener("blur", handleWindowBlur);
    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("pointercancel", handlePointerCancel);
      window.removeEventListener("blur", handleWindowBlur);
    };
  }, [position, squareAtPoint, tryCommitMove]);

  const kingInCheck = isInCheck(position) ? getKingSquare(position, turn) : undefined;

  const squares = [];
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const rank = orientation === "white" ? 7 - row : row;
      const file = orientation === "white" ? col : 7 - col;
      const sq = (rank << 3) | file;
      const isLight = (rank + file) % 2 === 1;
      const isLastMove = lastMove !== null && (sq === lastMove.from || sq === lastMove.to);
      const isSelected = sq === selectedSq;
      const isCheckedKing = sq === kingInCheck;
      const piece = getPieceAt(position, sq);
      const isTarget = legalTargets.has(sq);
      const isOwnTurn = Boolean(piece && interactive && piece.color === turn);
      const isDraggingOrigin = draggingFromSq === sq;

      let bgStyle: string | undefined;
      let checkClass = "";
      if (isCheckedKing) {
        checkClass = isLight
          ? "[background:radial-gradient(circle,rgba(225,45,45,0.85)_0%,rgba(225,45,45,0.35)_55%,transparent_78%),var(--sq-light)]"
          : "[background:radial-gradient(circle,rgba(225,45,45,0.85)_0%,rgba(225,45,45,0.35)_55%,transparent_78%),var(--sq-dark)]";
      } else if (isLastMove) {
        bgStyle = isLight ? "var(--sq-last-light)" : "var(--sq-last-dark)";
      } else {
        bgStyle = isLight ? "var(--sq-light)" : "var(--sq-dark)";
      }

      const isDraggingAny = draggingFromSq !== null;

      squares.push(
        <div
          key={sq}
          data-sq={sq}
          className={[
            "relative flex items-center justify-center",
            checkClass,
            !isDraggingAny && isOwnTurn ? "cursor-grab" : "",
            !isDraggingAny && isTarget ? "cursor-pointer" : "",
          ].join(" ")}
          style={{
            backgroundColor: checkClass ? undefined : bgStyle,
            boxShadow: isSelected ? "inset 0 0 0 999px var(--sq-selected)" : undefined,
          }}
        >
          {piece && (
            <PieceImage
              src={pieceDataUrl(pieceKey(piece.color, piece.role))}
              alt={`${piece.color} ${piece.role}`}
              className={`z-[1] h-[88%] w-[88%] ${isDraggingOrigin ? "opacity-20" : ""}`}
            />
          )}

          {isTarget &&
            (piece ? (
              <span
                aria-hidden="true"
                className="pointer-events-none absolute z-[2] h-[88%] w-[88%] rounded-full border-[5px] border-zinc-900/25"
              />
            ) : (
              <span
                aria-hidden="true"
                className="pointer-events-none absolute z-[2] h-[28%] w-[28%] rounded-full bg-zinc-900/22"
              />
            ))}

          {col === 0 && (
            <span
              className="pointer-events-none absolute top-[3px] left-[4px] text-[0.65rem] leading-none font-bold opacity-85"
              style={{ color: isLight ? "var(--sq-dark)" : "var(--sq-light)" }}
            >
              {rank + 1}
            </span>
          )}
          {row === 7 && (
            <span
              className="pointer-events-none absolute right-[4px] bottom-[2px] text-[0.65rem] leading-none font-bold opacity-85"
              style={{ color: isLight ? "var(--sq-dark)" : "var(--sq-light)" }}
            >
              {FILES[file]}
            </span>
          )}
        </div>,
      );
    }
  }

  return (
    <>
      <div className="h-[var(--board-size)] w-[var(--board-size)] overflow-hidden rounded-md border border-[#e3e2dc] shadow-[0_4px_20px_rgba(0,0,0,0.14)] select-none dark:border-[#2f3338]">
        <div
          ref={boardRef}
          role="grid"
          aria-label="Chessboard"
          onPointerDown={handlePointerDown}
          onMouseDown={handleMouseDown}
          onDragStart={handleDragStart}
          className={`relative grid h-full w-full touch-none grid-cols-8 grid-rows-8 select-none [-webkit-tap-highlight-color:transparent] [-webkit-touch-callout:none] ${
            draggingFromSq !== null ? "cursor-grabbing" : ""
          }`.trim()}
        >
          {squares}
        </div>
      </div>

      {ghostPieceUrl && (
        <PieceImage
          imgRef={ghostRef}
          src={ghostPieceUrl}
          alt=""
          ariaHidden={true}
          style={{
            width: `${ghostSize}px`,
            height: `${ghostSize}px`,
            left: `${ghostPosRef.current.x}px`,
            top: `${ghostPosRef.current.y}px`,
          }}
          className="fixed z-50 -translate-x-1/2 -translate-y-1/2 drop-shadow-[0_6px_12px_rgba(0,0,0,0.28)]"
        />
      )}

      {pendingPromos && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Choose promotion piece"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              setPendingPromos(null);
            }
          }}
          className="fixed inset-0 z-60 flex items-center justify-center bg-black/45"
        >
          <div className="flex flex-col items-center gap-2.5 rounded-xl border border-[#e3e2dc] bg-white p-4 shadow-[0_12px_32px_rgba(0,0,0,0.3)] dark:border-[#2f3338] dark:bg-[#1c1e21]">
            <div className="text-sm font-semibold">Promote pawn</div>
            <div className="flex gap-2">
              {PROMO_ORDER.map(([code, role]) => {
                const match = pendingPromos.find((m) => m.promo === code);
                if (!match) return null;
                return (
                  <button
                    key={role}
                    type="button"
                    title={role}
                    aria-label={`Promote to ${role}`}
                    onClick={() => {
                      setPendingPromos(null);
                      setSelectedSq(null);
                      onMove(match);
                    }}
                    className="flex h-[60px] w-[60px] cursor-pointer items-center justify-center rounded-lg border border-[#e3e2dc] p-1.5 hover:outline-2 hover:outline-[#2f6f4e] dark:border-[#2f3338] dark:hover:outline-[#3d8b63]"
                    style={{ backgroundColor: "var(--sq-light)" }}
                  >
                    <PieceImage
                      src={pieceDataUrl(pieceKey(turn, role))}
                      alt={role}
                      className="h-full w-full"
                    />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
