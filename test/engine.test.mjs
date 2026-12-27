import test from "node:test";
import assert from "node:assert/strict";
import { normalizeCandles, runStrategy, generateForecast, STRATEGIES } from "../src/engine.mjs";
import worker from "../worker.mjs";

function makeSyntheticCandles(count = 80) {
  const out = [];
  let price = 50000;
  const start = 1798000000;
  for (let i = 0; i < count; i++) {
    const drift = Math.sin(i / 6) * 180 + 25;
    const open = price;
    const close = Math.max(100, open + drift);
    const high = Math.max(open, close) + 50;
    const low = Math.min(open, close) - 50;
    out.push([start + i * 3600, low, high, open, close, 120 + i]);
    price = close;
  }
  return out;
}

test("all 4 strategies compute valid metrics and Brier score in [0,1]", () => {
  const candles = normalizeCandles(makeSyntheticCandles(100));
  for (const s of STRATEGIES) {
    const res = runStrategy(candles, s, { granularity_sec: 3600, fee_bps: 5 });
    assert.equal(res.strategy, s);
    assert.ok(res.bars_evaluated > 50);
    assert.ok(res.brier_score >= 0 && res.brier_score <= 1);
    assert.ok(res.equity_curve.length > 10);
    assert.ok(Number.isFinite(res.annualized_sharpe));
  }
});

test("generateForecast emits calibrated probability and deterministic SHA-256 receipt", async () => {
  const raw = makeSyntheticCandles(90);
  const f1 = await generateForecast(raw, "BTC-USD", 3600);
  const f2 = await generateForecast(raw, "BTC-USD", 3600);
  assert.equal(f1.receipt_sha256, f2.receipt_sha256);
  assert.equal(f1.receipt_sha256.length, 64);
  assert.ok(f1.prob_up >= 0 && f1.prob_up <= 1);
  assert.ok(f1.ci_95_low < f1.spot && f1.ci_95_high > f1.spot);
});

test("worker GET /health returns 200 OK with pairs & strategies", async () => {
  const res = await worker.fetch(new Request("https://quantpulse.local/health"));
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.ok, true);
  assert.equal(data.service, "quantpulse");
  assert.equal(data.strategies.length, 4);
});

test("worker POST /v1/backtest runs valid OHLCV payload", async () => {
  const req = new Request("https://quantpulse.local/v1/backtest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candles: makeSyntheticCandles(60), strategy: "kalman_kelly" }),
  });
  const res = await worker.fetch(req);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.ok, true);
  assert.equal(data.results.length, 1);
  assert.equal(data.results[0].strategy, "kalman_kelly");
  assert.equal(data.receipt_sha256.length, 64);
});

test("worker POST /v1/backtest rejects malformed JSON with 400", async () => {
  const req = new Request("https://quantpulse.local/v1/backtest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{bad-json",
  });
  const res = await worker.fetch(req);
  assert.equal(res.status, 400);
});

test("worker POST /v1/backtest enforces 413 >100KB payload limit", async () => {
  const huge = "x".repeat(105 * 1024);
  const req = new Request("https://quantpulse.local/v1/backtest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: huge,
  });
  const res = await worker.fetch(req);
  assert.equal(res.status, 413);
});
