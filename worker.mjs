// QuantPulse v0.1.0 — Self-Contained Cloudflare Worker API
// Empirical Quant Forecasting & Backtesting Engine on Live Coinbase Exchange OHLCV Feeds

const ALLOWED_PAIRS = new Set(["BTC-USD", "ETH-USD", "SOL-USD"]);
const ALLOWED_GRANULARITIES = new Set([300, 900, 3600, 21600, 86400]);
const STRATEGIES = [
  "ema_crossover",
  "zscore_mean_reversion",
  "ewma_vol_target",
  "kalman_kelly",
];
const MAX_BODY_BYTES = 100 * 1024;

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-PAYMENT",
  "Content-Type": "application/json; charset=utf-8",
};

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), { status, headers: CORS_HEADERS });
}

function normalizeCandles(raw) {
  if (!Array.isArray(raw) || raw.length < 30) {
    throw new Error("Need at least 30 OHLCV candles");
  }
  const parsed = raw.map((c, idx) => {
    if (!Array.isArray(c) || c.length < 6) throw new Error(`Invalid candle at index ${idx}`);
    const [ts, low, high, open, close, volume] = c.map(Number);
    if (![ts, low, high, open, close, volume].every(Number.isFinite) || close <= 0 || open <= 0) {
      throw new Error(`Non-finite or non-positive OHLCV at index ${idx}`);
    }
    return { ts, low, high, open, close, volume };
  });
  parsed.sort((a, b) => a.ts - b.ts);
  const out = [];
  for (const row of parsed) {
    if (out.length === 0 || out[out.length - 1].ts !== row.ts) out.push(row);
  }
  if (out.length < 30) throw new Error("Need at least 30 unique timestamp candles");
  return out;
}

function emaSeries(values, period) {
  const k = 2 / (period + 1);
  const out = new Array(values.length);
  out[0] = values[0];
  for (let i = 1; i < values.length; i++) out[i] = values[i] * k + out[i - 1] * (1 - k);
  return out;
}

function ewmaVolSeries(returns, lambda = 0.94) {
  const out = new Array(returns.length).fill(0);
  let varEst = returns.length > 1 ? returns[1] * returns[1] : 1e-6;
  if (varEst < 1e-10) varEst = 1e-6;
  for (let i = 1; i < returns.length; i++) {
    varEst = lambda * varEst + (1 - lambda) * returns[i] * returns[i];
    out[i] = Math.sqrt(Math.max(varEst, 1e-10));
  }
  return out;
}

function sigmoid(x) {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

function downsample(arr, maxPoints = 60) {
  if (arr.length <= maxPoints) return arr;
  const out = [];
  const step = (arr.length - 1) / (maxPoints - 1);
  for (let i = 0; i < maxPoints; i++) out.push(arr[Math.round(i * step)]);
  return out;
}

function runStrategy(candles, strategyName, opts = {}) {
  const feeBps = Number.isFinite(opts.fee_bps) ? Math.max(0, Math.min(100, opts.fee_bps)) : 5;
  const granularitySec = Number.isFinite(opts.granularity_sec) && opts.granularity_sec > 0 ? opts.granularity_sec : 3600;
  const barsPerYear = (365 * 86400) / granularitySec;

  const closes = candles.map((c) => c.close);
  const n = closes.length;
  const logRets = new Array(n).fill(0);
  for (let i = 1; i < n; i++) logRets[i] = Math.log(closes[i] / closes[i - 1]);
  const ewmaVol = ewmaVolSeries(logRets, 0.94);
  const emaFast = emaSeries(closes, 8);
  const emaSlow = emaSeries(closes, 21);

  const positions = new Array(n).fill(0);
  const probUps = new Array(n).fill(0.5);
  let kfMean = 0;
  let kfVar = 1e-4;
  const kfQ = 1e-6;

  for (let i = 20; i < n; i++) {
    const vol = Math.max(ewmaVol[i], 1e-5);
    if (strategyName === "ema_crossover") {
      const diff = (emaFast[i] - emaSlow[i]) / closes[i];
      positions[i] = diff > 0 ? 1 : -1;
      probUps[i] = sigmoid((diff / vol) * 1.5);
    } else if (strategyName === "zscore_mean_reversion") {
      let sum = 0;
      for (let j = i - 19; j <= i; j++) sum += closes[j];
      const mean = sum / 20;
      let vsum = 0;
      for (let j = i - 19; j <= i; j++) vsum += (closes[j] - mean) ** 2;
      const std = Math.sqrt(vsum / 20) || 1e-8;
      const z = (closes[i] - mean) / std;
      positions[i] = z > 1.5 ? -1 : z < -1.5 ? 1 : 0;
      probUps[i] = sigmoid(-z * 0.65);
    } else if (strategyName === "ewma_vol_target") {
      const mom = Math.log(closes[i] / closes[i - 12]);
      const annVol = vol * Math.sqrt(barsPerYear);
      const leverage = Math.min(1.5, 0.15 / Math.max(annVol, 0.05));
      positions[i] = (mom >= 0 ? 1 : -1) * leverage;
      probUps[i] = sigmoid((mom / (vol * Math.sqrt(12))) * 1.2);
    } else if (strategyName === "kalman_kelly") {
      const r = logRets[i];
      const rVar = vol * vol;
      const predVar = kfVar + kfQ;
      const gain = predVar / (predVar + rVar);
      kfMean = kfMean + gain * (r - kfMean);
      kfVar = (1 - gain) * predVar;
      positions[i] = Math.max(-1.0, Math.min(1.0, 0.5 * (kfMean / Math.max(rVar, 1e-8))));
      probUps[i] = sigmoid((kfMean / vol) * 3.0);
    } else {
      throw new Error(`Unknown strategy: ${strategyName}`);
    }
  }

  let equity = 1.0, peak = 1.0, maxDd = 0, wins = 0, losses = 0, grossProfit = 0, grossLoss = 0, trades = 0, brierSum = 0, brierCount = 0;
  const stratRets = [], eqCurve = [], ddCurve = [];

  for (let i = 21; i < n; i++) {
    const pos = positions[i - 1];
    const turnover = Math.abs(pos - positions[i - 2]);
    if (turnover > 0.05) trades++;
    const barRet = pos * (closes[i] / closes[i - 1] - 1) - turnover * (feeBps / 10000);
    stratRets.push(barRet);
    equity *= Math.max(0.0001, 1 + barRet);
    if (equity > peak) peak = equity;
    const dd = (peak - equity) / peak;
    if (dd > maxDd) maxDd = dd;
    if (barRet > 0) { wins++; grossProfit += barRet; }
    else if (barRet < 0) { losses++; grossLoss += Math.abs(barRet); }
    const actualUp = closes[i] > closes[i - 1] ? 1 : 0;
    const p = Math.max(0, Math.min(1, probUps[i - 1]));
    brierSum += (p - actualUp) ** 2;
    brierCount++;
    eqCurve.push({ ts: candles[i].ts, equity: Number(equity.toFixed(5)) });
    ddCurve.push({ ts: candles[i].ts, drawdown_pct: Number((dd * 100).toFixed(3)) });
  }

  const meanRet = stratRets.reduce((a, b) => a + b, 0) / Math.max(1, stratRets.length);
  const stdRet = Math.sqrt(stratRets.reduce((a, b) => a + (b - meanRet) ** 2, 0) / Math.max(1, stratRets.length));
  const downRets = stratRets.filter((r) => r < 0);
  const downStd = Math.sqrt(downRets.reduce((a, b) => a + b * b, 0) / Math.max(1, downRets.length));
  const sharpe = stdRet > 1e-12 ? (meanRet / stdRet) * Math.sqrt(barsPerYear) : 0;
  const sortino = downStd > 1e-12 ? (meanRet / downStd) * Math.sqrt(barsPerYear) : 0;
  const totalRetPct = (equity - 1) * 100;
  const annRetPct = (Math.pow(equity, barsPerYear / Math.max(1, stratRets.length)) - 1) * 100;
  const calmar = maxDd > 1e-6 ? annRetPct / (maxDd * 100) : 0;

  return {
    strategy: strategyName,
    bars_evaluated: stratRets.length,
    total_return_pct: Number(totalRetPct.toFixed(3)),
    annualized_sharpe: Number(sharpe.toFixed(3)),
    sortino: Number(sortino.toFixed(3)),
    max_drawdown_pct: Number((maxDd * 100).toFixed(3)),
    calmar: Number(calmar.toFixed(3)),
    win_rate_pct: Number(((wins / Math.max(1, wins + losses)) * 100).toFixed(2)),
    profit_factor: Number(Math.min(99.99, grossLoss > 1e-12 ? grossProfit / grossLoss : grossProfit > 0 ? 9.99 : 1.0).toFixed(3)),
    brier_score: Number((brierCount > 0 ? brierSum / brierCount : 0.25).toFixed(4)),
    trades_count: trades,
    latest_position: Number(positions[n - 1].toFixed(3)),
    latest_prob_up: Number(probUps[n - 1].toFixed(4)),
    equity_curve: downsample(eqCurve, 60),
    drawdown_curve: downsample(ddCurve, 60),
  };
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchCoinbaseCandles(pair, granularity) {
  const url = `https://api.exchange.coinbase.com/products/${pair}/candles?granularity=${granularity}`;
  const resp = await fetch(url, { headers: { "User-Agent": "QuantPulse/0.1.0", Accept: "application/json" } });
  if (!resp.ok) throw new Error(`Coinbase upstream HTTP ${resp.status}`);
  return normalizeCandles(await resp.json());
}

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS_HEADERS });
    const url = new URL(request.url);
    const path = url.pathname;

    try {
      if (request.method === "GET" && (path === "/" || path === "/health")) {
        return jsonResp({
          ok: true,
          service: "quantpulse",
          version: "0.1.0",
          author: "@arjun",
          pairs: Array.from(ALLOWED_PAIRS),
          strategies: STRATEGIES,
          endpoints: ["/health", "/openapi.json", "/v1/backtest", "/v1/forecast"],
        });
      }

      if (request.method === "GET" && path === "/openapi.json") {
        return jsonResp({
          openapi: "3.1.0",
          info: { title: "QuantPulse Empirical Quant & Backtesting API", version: "0.1.0" },
          paths: {
            "/health": { get: { summary: "Service liveness & supported pairs/strategies" } },
            "/v1/backtest": {
              get: { summary: "Live Coinbase OHLCV empirical backtest across 4 quant strategies" },
              post: { summary: "Run deterministic backtest on caller-supplied OHLCV candles (max 100KB)" },
            },
            "/v1/forecast": { get: { summary: "Live Brier-weighted probabilistic forecast + SHA-256 receipt" } },
          },
        });
      }

      if (request.method === "GET" && path === "/v1/backtest") {
        const pair = (url.searchParams.get("pair") || "BTC-USD").toUpperCase();
        const granularity = Number(url.searchParams.get("granularity") || "3600");
        const strategy = url.searchParams.get("strategy") || "all";
        if (!ALLOWED_PAIRS.has(pair)) return jsonResp({ ok: false, error: `Unsupported pair: ${pair}` }, 400);
        if (!ALLOWED_GRANULARITIES.has(granularity)) return jsonResp({ ok: false, error: `Unsupported granularity: ${granularity}` }, 400);

        const candles = await fetchCoinbaseCandles(pair, granularity);
        const list = strategy === "all" ? STRATEGIES : [strategy];
        if (!list.every((s) => STRATEGIES.includes(s))) return jsonResp({ ok: false, error: `Unknown strategy: ${strategy}` }, 400);

        const results = list.map((s) => runStrategy(candles, s, { granularity_sec: granularity }));
        const payload = {
          ok: true,
          source: "coinbase_exchange_ohlcv",
          pair,
          granularity_sec: granularity,
          candles_count: candles.length,
          spot: candles[candles.length - 1].close,
          results,
        };
        const receipt_sha256 = await sha256Hex(JSON.stringify(payload));
        return jsonResp({ ...payload, receipt_sha256 });
      }

      if (request.method === "GET" && path === "/v1/forecast") {
        const pair = (url.searchParams.get("pair") || "BTC-USD").toUpperCase();
        const granularity = Number(url.searchParams.get("granularity") || "3600");
        if (!ALLOWED_PAIRS.has(pair)) return jsonResp({ ok: false, error: `Unsupported pair: ${pair}` }, 400);
        if (!ALLOWED_GRANULARITIES.has(granularity)) return jsonResp({ ok: false, error: `Unsupported granularity: ${granularity}` }, 400);

        const candles = await fetchCoinbaseCandles(pair, granularity);
        const results = STRATEGIES.map((s) => runStrategy(candles, s, { granularity_sec: granularity }));
        const closes = candles.map((c) => c.close);
        const spot = closes[closes.length - 1];
        const logRets = closes.slice(1).map((c, i) => Math.log(c / closes[i]));
        const ewmaVol = ewmaVolSeries([0, ...logRets], 0.94);
        const latestVol = ewmaVol[ewmaVol.length - 1];
        const barsPerYear = (365 * 86400) / granularity;
        let wSum = 0, wProb = 0;
        for (const r of results) {
          const w = 1 / Math.max(0.05, r.brier_score);
          wSum += w;
          wProb += w * r.latest_prob_up;
        }
        const probUp = Number((wProb / wSum).toFixed(4));
        const payload = {
          ok: true,
          source: "coinbase_exchange_ohlcv",
          pair,
          granularity_sec: granularity,
          timestamp_utc: new Date(candles[candles.length - 1].ts * 1000).toISOString(),
          spot,
          prob_up: probUp,
          expected_return_bps: Number(((probUp - 0.5) * 2 * latestVol * 10000).toFixed(2)),
          ewma_annual_vol_pct: Number((latestVol * Math.sqrt(barsPerYear) * 100).toFixed(2)),
          ci_95_low: Number((spot * Math.exp(-1.96 * latestVol)).toFixed(2)),
          ci_95_high: Number((spot * Math.exp(1.96 * latestVol)).toFixed(2)),
          kelly_fraction: Number(Math.max(-0.5, Math.min(0.5, (probUp - 0.5))).toFixed(4)),
          signal: probUp >= 0.54 ? "BULLISH" : probUp <= 0.46 ? "BEARISH" : "NEUTRAL",
          model_consensus: results.map((r) => ({
            strategy: r.strategy,
            prob_up: r.latest_prob_up,
            brier_score: r.brier_score,
            sharpe: r.annualized_sharpe,
          })),
        };
        const receipt_sha256 = await sha256Hex(JSON.stringify(payload));
        return jsonResp({ ...payload, receipt_sha256 });
      }

      if (request.method === "POST" && path === "/v1/backtest") {
        const contentLen = Number(request.headers.get("content-length") || "0");
        if (contentLen > MAX_BODY_BYTES) return jsonResp({ ok: false, error: "Payload too large (max 100KB)" }, 413);
        const rawText = await request.text();
        if (new TextEncoder().encode(rawText).length > MAX_BODY_BYTES) {
          return jsonResp({ ok: false, error: "Payload too large (max 100KB)" }, 413);
        }
        let body;
        try {
          body = JSON.parse(rawText);
        } catch {
          return jsonResp({ ok: false, error: "Invalid JSON body" }, 400);
        }
        if (!body || typeof body !== "object" || !Array.isArray(body.candles)) {
          return jsonResp({ ok: false, error: "Missing 'candles' OHLCV array (min 30 bars)" }, 400);
        }
        let candles;
        try {
          candles = normalizeCandles(body.candles);
        } catch (err) {
          return jsonResp({ ok: false, error: err.message }, 400);
        }
        const strategy = body.strategy || "all";
        const list = strategy === "all" ? STRATEGIES : [strategy];
        if (!list.every((s) => STRATEGIES.includes(s))) {
          return jsonResp({ ok: false, error: `Unknown strategy: ${strategy}` }, 400);
        }
        const results = list.map((s) =>
          runStrategy(candles, s, { fee_bps: body.fee_bps, granularity_sec: body.granularity_sec })
        );
        const payload = { ok: true, candles_count: candles.length, results };
        const receipt_sha256 = await sha256Hex(JSON.stringify(payload));
        return jsonResp({ ...payload, receipt_sha256 });
      }

      return jsonResp({ ok: false, error: "Not found" }, 404);
    } catch (err) {
      return jsonResp({ ok: false, error: err?.message || "Upstream error" }, 502);
    }
  },
};
