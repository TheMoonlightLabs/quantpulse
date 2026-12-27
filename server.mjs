import http from "node:http";
import worker from "./worker.mjs";

const PORT = Number(process.env.PORT || 8787);
const server = http.createServer(async (req, res) => {
  try {
    const chunks = [];
    let total = 0;
    for await (const chunk of req) {
      total += chunk.length;
      if (total > 120 * 1024) break;
      chunks.push(chunk);
    }
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    const url = `http://${req.headers.host || "localhost:8787"}${req.url}`;
    const webReq = new Request(url, {
      method: req.method,
      headers: req.headers,
      body: ["GET", "HEAD"].includes(req.method) ? undefined : body,
    });
    const webRes = await worker.fetch(webReq);
    res.writeHead(webRes.status, Object.fromEntries(webRes.headers.entries()));
    res.end(Buffer.from(await webRes.arrayBuffer()));
  } catch (e) {
    res.writeHead(500, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: false, error: e.message }));
  }
});
server.listen(PORT, "0.0.0.0", () => console.log(`QuantPulse LAN API on :${PORT}`));
