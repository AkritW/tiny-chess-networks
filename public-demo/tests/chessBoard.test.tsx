import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import { initialPosition } from "../src/chess/encoder.ts";
import {
  ChessBoard,
  PieceImage,
  nextSelectedAfterRelease,
  suppressPrimaryBrowserSelection,
} from "../src/components/ChessBoard.tsx";

describe("ChessBoard drag and selection guards", () => {
  it("prevents native image selection and drag highlights on board and piece icons", () => {
    const html = renderToStaticMarkup(
      <ChessBoard
        position={initialPosition()}
        orientation="white"
        interactive={true}
        lastMove={null}
        onMove={() => {}}
      />,
    );

    const gridMatch = html.match(/<div[^>]*role="grid"[^>]*>/);
    expect(gridMatch).not.toBeNull();
    expect(gridMatch![0]).toContain("select-none");
    expect(gridMatch![0]).toContain("touch-none");
    expect(gridMatch![0]).toContain("[-webkit-touch-callout:none]");
    expect(gridMatch![0]).toContain("[-webkit-tap-highlight-color:transparent]");

    const imgs = html.match(/<img\b[^>]*>/g) ?? [];
    expect(imgs.length).toBe(32);
    for (const img of imgs) {
      expect(img).toContain('draggable="false"');
      expect(img).toContain("select-none");
      expect(img).toContain("pointer-events-none");
      expect(img).toContain("[-webkit-user-drag:none]");
      expect(img).toContain("[-webkit-touch-callout:none]");
    }
  });

  it("renders the floating drag ghost PieceImage non-selectable and non-draggable", () => {
    const html = renderToStaticMarkup(
      <PieceImage
        src="data:image/svg+xml;utf8,%3Csvg/%3E"
        alt=""
        ariaHidden={true}
        className="fixed z-50"
      />,
    );

    expect(html).toContain('draggable="false"');
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain("select-none");
    expect(html).toContain("pointer-events-none");
    expect(html).toContain("[-webkit-user-drag:none]");
    expect(html).toContain("[-webkit-touch-callout:none]");
  });

  it("suppresses default browser drag-selection only on interactive primary pointer/mouse down", () => {
    const preventDefault = vi.fn();
    expect(suppressPrimaryBrowserSelection({ button: 0, preventDefault }, true)).toBe(true);
    expect(preventDefault).toHaveBeenCalledTimes(1);

    preventDefault.mockClear();
    expect(suppressPrimaryBrowserSelection({ button: 2, preventDefault }, true)).toBe(false);
    expect(preventDefault).not.toHaveBeenCalled();

    expect(suppressPrimaryBrowserSelection({ button: 0, preventDefault }, false)).toBe(false);
    expect(preventDefault).not.toHaveBeenCalled();
  });

  it("deselects a piece when tapped a second time without dragging", () => {
    // First tap on e2 (sq=12): was not selected before -> stays selected.
    expect(nextSelectedAfterRelease(12, 12, false, false)).toBe(12);
    // Second tap on e2 without dragging: was already selected -> deselects.
    expect(nextSelectedAfterRelease(12, 12, true, false)).toBeNull();
    // Dragging an already-selected piece and cancelling back onto its own square keeps selection.
    expect(nextSelectedAfterRelease(12, 12, true, true)).toBe(12);
    // Different selected square is untouched.
    expect(nextSelectedAfterRelease(11, 12, true, false)).toBe(11);
  });
});
