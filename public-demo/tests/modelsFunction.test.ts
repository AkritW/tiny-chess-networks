import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";

// @ts-expect-error Plain JS Cloudflare Pages Function module.
import { onRequest } from "../functions/models/[[path]].js";

interface ManifestJson {
  readonly models: readonly { readonly file: string }[];
}

describe("Cloudflare Pages /models/[[path]] function", () => {
  it("returns 404 no-store for unlisted or nested paths without touching ASSETS", async () => {
    const fetchSpy = vi.fn();
    for (const path of [["unknown.onnx"], ["nested", "8k.onnx"], []]) {
      const res: Response = await onRequest({
        params: { path },
        request: new Request("https://chess.akritw.com/models/unknown.onnx"),
        env: { ASSETS: { fetch: fetchSpy } },
      });
      expect(res.status).toBe(404);
      expect(res.headers.get("Cache-Control")).toBe("no-store");
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("serves manifest.json and every manifest model with 60s/7d SWR headers", async () => {
    const manifestPath = resolve(import.meta.dirname, "../public/models/manifest.json");
    const manifest = JSON.parse(readFileSync(manifestPath, "utf8")) as ManifestJson;
    const expectedFiles = ["manifest.json", ...manifest.models.map((m) => m.file)];

    for (const file of expectedFiles) {
      const fetchSpy = vi.fn(async () => new Response("ok", { status: 200 }));
      const req = new Request(`https://chess.akritw.com/models/${file}`);
      const res: Response = await onRequest({
        params: { path: [file] },
        request: req,
        env: { ASSETS: { fetch: fetchSpy } },
      });

      expect(res.status).toBe(200);
      expect(fetchSpy).toHaveBeenCalledWith(req);
      expect(res.headers.get("Cache-Control")).toBe(
        "public, max-age=60, stale-while-revalidate=604800",
      );
      expect(res.headers.get("Content-Type")).toBe(
        file === "manifest.json"
          ? "application/json; charset=utf-8"
          : "application/octet-stream",
      );
    }
  });
});
