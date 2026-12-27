// QuantPulse v0.1.0 — Zero-Dependency Empirical Quant Forecasting & Backtesting Engine
// Operates on Coinbase Exchange OHLCV candles: [ts, low, high, open, close, volume]

export function normalizeCandles(raw) {
  if (!Array.isArray(raw) || raw.length < 30) {
    throw new Error("Need at least 30 OHLCV candles");
  }
  const parsed = raw.map((c, idx) => {
    if (!Array.isArray(c) || c.length < 6) {
      throw new Error(`Invalid candle at index ${idx}`);
    }
    const [ts, low, high, open, close, volume] = c.map(Number);
    if (![ts, low, high, open, close, volume].every(Number.isFinite) || close <= 0 || open <= 0) {
      throw new Error(`Non-finite or non-positive OHLCV at index ${idx}`);
    }
    return { ts, low, high, open, close, volume };
  });
  parsed.sort((a, b) => a.ts - b.ts);
  // Deduplicate by timestamp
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
  for (let i = 1; i < values.length; i++) {
    out[i] = values[i] * k + out[i - 1] * (1 - k);
  }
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
  for (let i = 0; i < maxPoints; i++) {
    out.push(arr[Math.round(i * step)]);
  }
  return out;
}

export function runStrategy(candles, strategyName, opts = {}) {
  const feeBps = Number.isFinite(opts.fee_bps) ? Math.max(0, Math.min(100, opts.fee_bps)) : 5;
  const granularitySec = Number.isFinite(opts.granularity_sec) && opts.granularity_sec > 0 ? opts.granularity_sec : 3600;
  const barsPerYear = (365 * 86400) / granularitySec;

  const closes = candles.map((c) => c.close);
  const n = closes.length;
  const logRets = new Array(n).fill(0);
  for (let i = 1; i < n; i++) {
    logRets[i] = Math.log(closes[i] / closes[i - 1]);
  }
  const ewmaVol = ewmaVolSeries(logRets, 0.94);

  const emaFast = emaSeries(closes, 8);
  const emaSlow = emaSeries(closes, 21);

  const positions = new Array(n).fill(0);
  const probUps = new Array(n).fill(0.5);

  // 1D Kalman filter state for kalman_kelly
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
      if (z > 1.5) positions[i] = -1;
      else if (z < -1.5) positions[i] = 1;
      else positions[i] = 0;
      probUps[i] = sigmoid(-z * 0.65);
    } else if (strategyName === "ewma_vol_target") {
      const mom = Math.log(closes[i] / closes[i - 12]);
      const annVol = vol * Math.sqrt(barsPerYear);
      const targetVol = 0.15;
      const leverage = Math.min(1.5, targetVol / Math.max(annVol, 0.05));
      const dir = mom >= 0 ? 1 : -1;
      positions[i] = dir * leverage;
      probUps[i] = sigmoid((mom / (vol * Math.sqrt(12))) * 1.2);
    } else if (strategyName === "kalman_kelly") {
      const r = logRets[i];
      const rVar = vol * vol;
      const predVar = kfVar + kfQ;
      const gain = predVar / (predVar + rVar);
      kfMean = kfMean + gain * (r - kfMean);
      kfVar = (1 - gain) * predVar;
      const rawKelly = kfMean / Math.max(rVar, 1e-8);
      const halfKelly = Math.max(-1.0, Math.min(1.0, 0.5 * rawKelly));
      positions[i] = halfKelly;
      probUps[i] = sigmoid((kfMean / vol) * 3.0);
    } else {
      throw new Error(`Unknown strategy: ${strategyName}`);
    }
  }

  let equity = 1.0;
  let peak = 1.0;
  let maxDd = 0;
  const stratRets = [];
  const eqCurve = [];
  const ddCurve = [];
  let wins = 0;
  let losses = 0;
  let grossProfit = 0;
  let grossLoss = 0;
  let trades = 0;
  let brierSum = 0;
  let brierCount = 0;

  for (let i = 21; i < n; i++) {
    const pos = positions[i - 1];
    const prevPos = positions[i - 2];
    const turnover = Math.abs(pos - prevPos);
    if (turnover > 0.05) trades++;
    const fee = turnover * (feeBps / 10000);
    const barRet = pos * (closes[i] / closes[i - 1] - 1) - fee;
    stratRets.push(barRet);
    equity *= Math.max(0.0001, 1 + barRet);
    if (equity > peak) peak = equity;
    const dd = (peak - equity) / peak;
    if (dd > maxDd) maxDd = dd;

    if (barRet > 0) {
      wins++;
      grossProfit += barRet;
    } else if (barRet < 0) {
      losses++;
      grossLoss += Math.abs(barRet);
    }

    const actualUp = closes[i] > closes[i - 1] ? 1 : 0;
    const p = Math.max(0, Math.min(1, probUps[i - 1]));
    brierSum += (p - actualUp) ** 2;
    brierCount++;

    eqCurve.push({ ts: candles[i].ts, equity: Number(equity.toFixed(5)) });
    ddCurve.push({ ts: candles[i].ts, drawdown_pct: Number((dd * 100).toFixed(3)) });
  }

  const meanRet = stratRets.reduce((a, b) => a + b, 0) / Math.max(1, stratRets.length);
  const variance = stratRets.reduce((a, b) => a + (b - meanRet) ** 2, 0) / Math.max(1, stratRets.length);
  const stdRet = Math.sqrt(variance);
  const downRets = stratRets.filter((r) => r < 0);
  const downStd = Math.sqrt(downRets.reduce((a, b) => a + b * b, 0) / Math.max(1, downRets.length));

  const sharpe = stdRet > 1e-12 ? (meanRet / stdRet) * Math.sqrt(barsPerYear) : 0;
  const sortino = downStd > 1e-12 ? (meanRet / downStd) * Math.sqrt(barsPerYear) : 0;
  const totalRetPct = (equity - 1) * 100;
  const annRetPct = ((Math.pow(equity, barsPerYear / Math.max(1, stratRets.length)) - 1) * 100);
  const calmar = maxDd > 1e-6 ? annRetPct / (maxDd * 100) : 0;
  const winRatePct = (wins / Math.max(1, wins + losses)) * 100;
  const profitFactor = grossLoss > 1e-12 ? grossProfit / grossLoss : grossProfit > 0 ? 9.99 : 1.0;
  const brierScore = brierCount > 0 ? brierSum / brierCount : 0.25;

  return {
    strategy: strategyName,
    bars_evaluated: stratRets.length,
    total_return_pct: Number(totalRetPct.toFixed(3)),
    annualized_sharpe: Number(sharpe.toFixed(3)),
    sortino: Number(sortino.toFixed(3)),
    max_drawdown_pct: Number((maxDd * 100).toFixed(3)),
    calmar: Number(calmar.toFixed(3)),
    win_rate_pct: Number(winRatePct.toFixed(2)),
    profit_factor: Number(Math.min(99.99, profitFactor).toFixed(3)),
    brier_score: Number(brierScore.toFixed(4)),
    trades_count: trades,
    latest_position: Number(positions[n - 1].toFixed(3)),
    latest_prob_up: Number(probUps[n - 1].toFixed(4)),
    equity_curve: downsample(eqCurve, 60),
    drawdown_curve: downsample(ddCurve, 60),
  };
}

export const STRATEGIES = [
  "ema_crossover",
  "zscore_mean_reversion",
  "ewma_vol_target",
  "kalman_kelly",
];

export async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function generateForecast(candles, pair = "BTC-USD", granularitySec = 3600) {
  const norm = normalizeCandles(candles);
  const results = STRATEGIES.map((s) => runStrategy(norm, s, { granularity_sec: granularitySec }));
  const closes = norm.map((c) => c.close);
  const spot = closes[closes.length - 1];
  const logRets = closes.slice(1).map((c, i) => Math.log(c / closes[i]));
  const ewmaVol = ewmaVolSeries([0, ...logRets], 0.94);
  const latestVol = ewmaVol[ewmaVol.length - 1];
  const barsPerYear = (365 * 86400) / granularitySec;
  const annVolPct = latestVol * Math.sqrt(barsPerYear) * 100;

  // Brier-weighted ensemble probability
  let weightSum = 0;
  let weightedProb = 0;
  for (const r of results) {
    const w = 1 / Math.max(0.05, r.brier_score);
    weightSum += w;
    weightedProb += w * r.latest_prob_up;
  }
  const probUp = Number((weightedProb / weightSum).toFixed(4));
  const expectedRetBps = Number(((probUp - 0.5) * 2 * latestVol * 10000).toFixed(2));
  const ci95Low = Number((spot * Math.exp(-1.96 * latestVol)).toFixed(2));
  const ci95High = Number((spot * Math.exp(1.96 * latestVol)).toFixed(2));
  const edge = probUp - (1 - probUp);
  const kellyFraction = Number(Math.max(-0.5, Math.min(0.5, edge * 0.5)).toFixed(4));
  const signal = probUp >= 0.54 ? "BULLISH" : probUp <= 0.46 ? "BEARISH" : "NEUTRAL";

  const payload = {
    pair,
    granularity_sec: granularitySec,
    timestamp_utc: new Date(norm[norm.length - 1].ts * 1000).toISOString(),
    spot,
    prob_up: probUp,
    expected_return_bps: expectedRetBps,
    ewma_annual_vol_pct: Number(annVolPct.toFixed(2)),
    ci_95_low: ci95Low,
    ci_95_high: ci95High,
    kelly_fraction: kellyFraction,
    signal,
    model_consensus: results.map((r) => ({
      strategy: r.strategy,
      prob_up: r.latest_prob_up,
      brier_score: r.brier_score,
      sharpe: r.annualized_sharpe,
    })),
  };
  const receipt_sha256 = await sha256Hex(JSON.stringify(payload));
  return { ...payload, receipt_sha256 };
}
