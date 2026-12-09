// Local preview of web/dist: node serve.mjs [port] [base path, e.g. /Empath-RAG/]
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "dist");
const PORT = Number(process.argv[2] || 8765);
// GitHub Pages serves a project site under /<repo>/; pass that to test it.
const BASE = process.argv[3] || "/";
const TYPES = {
  ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm", ".zip": "application/zip", ".woff2": "font/woff2",
  ".onnx": "application/octet-stream", ".jsonl": "text/plain; charset=utf-8", ".py": "text/plain; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
};

http.createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  if (!url.pathname.startsWith(BASE)) { res.writeHead(404).end("not found"); return; }
  let file = path.normalize(path.join(DIST, decodeURIComponent(url.pathname.slice(BASE.length - 1))));
  if (!file.startsWith(DIST)) { res.writeHead(403).end(); return; }
  if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, "index.html");
  if (!fs.existsSync(file)) { res.writeHead(404).end("not found"); return; }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream", "Cache-Control": "no-store" });
  fs.createReadStream(file).pipe(res);
}).listen(PORT, "127.0.0.1", () => console.log(`serving ${DIST} on http://127.0.0.1:${PORT}${BASE}`));
