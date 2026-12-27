const ALLOWED_FILES = new Set([
  "manifest.json",
  "8k.onnx",
  "16k.onnx",
  "123k.onnx",
  "979k.onnx",
]);

const SWR_CACHE = "public, max-age=60, stale-while-revalidate=604800";

export async function onRequest(context) {
  const segments = context.params?.path;
  const name = Array.isArray(segments) && segments.length === 1 ? segments[0] : "";
  if (!ALLOWED_FILES.has(name)) {
    return new Response("Not Found", {
      status: 404,
      headers: {
        "Content-Type": "text/plain; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
  }

  const assetResponse = await context.env.ASSETS.fetch(context.request);
  const response = new Response(assetResponse.body, assetResponse);
  response.headers.set("Cache-Control", SWR_CACHE);
  response.headers.set(
    "Content-Type",
    name === "manifest.json"
      ? "application/json; charset=utf-8"
      : "application/octet-stream",
  );
  return response;
}
