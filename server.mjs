import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { createReadStream } from "node:fs";
import { extname, join, normalize } from "node:path";

const PORT = Number(process.env.PORT || 3000);
const ROOT_DIR = process.cwd();
const MAX_BODY_SIZE = 1_000_000;
const DEFAULT_GEMINI_MODEL = "gemini-2.5-flash";
const REQUEST_COOLDOWN_MS = Number(process.env.REQUEST_COOLDOWN_MS || 4000);
const GEMINI_RETRY_DELAYS_MS = [1500, 3000];
const ipLastRequestAt = new Map();

function loadEnv() {
  const envPath = join(ROOT_DIR, ".env");
  return readFile(envPath, "utf8")
    .then((content) => {
      const lines = content.split(/\r?\n/);
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith("#") || !trimmed.includes("=")) continue;
        const [key, ...rest] = trimmed.split("=");
        const value = rest.join("=").trim();
        if (!process.env[key]) process.env[key] = value;
      }
    })
    .catch(() => {});
}

function sendJson(res, statusCode, payload) {
  res.writeHead(statusCode, { "Content-Type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(payload));
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function getContentType(filePath) {
  const ext = extname(filePath).toLowerCase();
  const map = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".mp3": "audio/mpeg",
    ".ico": "image/x-icon"
  };
  return map[ext] || "application/octet-stream";
}

async function readRequestBody(req) {
  let raw = "";
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > MAX_BODY_SIZE) throw new Error("REQUEST_TOO_LARGE");
  }
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    throw new Error("BAD_JSON");
  }
}

async function handleChat(req, res) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return sendJson(res, 500, { error: "Serverio konfigūracijos klaida: nerastas GEMINI_API_KEY." });
  }

  const clientIp = req.socket.remoteAddress || "unknown";
  const now = Date.now();
  const lastRequestAt = ipLastRequestAt.get(clientIp) || 0;
  const elapsed = now - lastRequestAt;
  if (elapsed < REQUEST_COOLDOWN_MS) {
    const retryAfterSeconds = Math.ceil((REQUEST_COOLDOWN_MS - elapsed) / 1000);
    return sendJson(res, 429, {
      error: `Per dažnos užklausos. Bandykite po ${retryAfterSeconds} sek.`,
      retryAfterSeconds
    });
  }
  ipLastRequestAt.set(clientIp, now);

  let body;
  try {
    body = await readRequestBody(req);
  } catch (error) {
    if (error.message === "REQUEST_TOO_LARGE") {
      return sendJson(res, 413, { error: "Užklausa per didelė." });
    }
    return sendJson(res, 400, { error: "Neteisingas JSON formatas." });
  }

  const userMessage = typeof body.message === "string" ? body.message.trim() : "";
  const systemPrompt = typeof body.systemPrompt === "string" ? body.systemPrompt.trim() : "";

  if (!userMessage) {
    return sendJson(res, 400, { error: "Žinutė negali būti tuščia." });
  }

  const model = process.env.GEMINI_MODEL || DEFAULT_GEMINI_MODEL;
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${apiKey}`;
  const payload = {
    contents: [{ parts: [{ text: userMessage }] }],
    systemInstruction: { parts: [{ text: systemPrompt }] }
  };

  try {
    let response;
    let data = {};
    let lastRetryAfterSeconds = 0;

    for (let attempt = 0; attempt <= GEMINI_RETRY_DELAYS_MS.length; attempt++) {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      data = await response.json().catch(() => ({}));

      if (response.ok) break;
      if (response.status !== 429 || attempt === GEMINI_RETRY_DELAYS_MS.length) break;

      const retryHeaderValue = Number(response.headers.get("retry-after") || 0);
      const retryDelayMs = retryHeaderValue > 0 ? retryHeaderValue * 1000 : GEMINI_RETRY_DELAYS_MS[attempt];
      lastRetryAfterSeconds = Math.max(1, Math.ceil(retryDelayMs / 1000));
      await sleep(retryDelayMs);
    }

    if (!response.ok) {
      if (response.status === 429) {
        const retryHeaderValue = Number(response.headers.get("retry-after") || 0);
        const retryAfterSeconds = retryHeaderValue > 0 ? retryHeaderValue : (lastRetryAfterSeconds || 10);
        return sendJson(res, 429, {
          error: `DI limitas pasiektas. Bandykite po ${retryAfterSeconds} sek.`,
          retryAfterSeconds
        });
      }
      const apiError = data?.error?.message || "Nepavyko susisiekti su Gemini API.";
      return sendJson(res, response.status, { error: apiError });
    }

    const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
    return sendJson(res, 200, {
      text: text || "Atsiprašau, nepavyko sugeneruoti atsakymo."
    });
  } catch {
    return sendJson(res, 502, { error: "Serveris negali pasiekti DI paslaugos." });
  }
}

async function serveStatic(req, res) {
  const reqPath = req.url === "/" ? "/index.html" : req.url;
  const normalized = normalize(reqPath).replace(/^(\.\.[/\\])+/, "");
  const filePath = join(ROOT_DIR, normalized);

  try {
    const fileStat = await stat(filePath);
    if (fileStat.isDirectory()) {
      return sendJson(res, 404, { error: "Failas nerastas." });
    }
  } catch {
    return sendJson(res, 404, { error: "Failas nerastas." });
  }

  res.writeHead(200, { "Content-Type": getContentType(filePath) });
  createReadStream(filePath).pipe(res);
}

await loadEnv();

const server = createServer(async (req, res) => {
  if (req.method === "GET" && req.url === "/api/health") {
    return sendJson(res, 200, { ok: true });
  }
  if (req.method === "POST" && req.url === "/api/chat") {
    return handleChat(req, res);
  }
  if (req.method === "GET") {
    return serveStatic(req, res);
  }
  sendJson(res, 405, { error: "Metodas neleidžiamas." });
});

server.listen(PORT, () => {
  console.log(`Saviugdos Gidas serveris paleistas: http://localhost:${PORT}`);
});
