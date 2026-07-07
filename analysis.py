"""
Investment Portfolio Risk Analysis
A 13-stock, 4-sector equal-weight portfolio vs. the S&P 500.
Computes real risk metrics (Sharpe, 95% VaR, Max Drawdown, correlations) from
live Yahoo Finance data. Numbers are as-of the run date and will refresh on re-run.
"""
import json, datetime as dt
import numpy as np, pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("figures", exist_ok=True)
sns.set_style("whitegrid")
R = {}

SECTORS = {
    "Technology": ["AAPL", "MSFT", "NVDA"],
    "Energy":     ["XOM", "CVX"],
    "Healthcare": ["JNJ", "PFE", "UNH"],
    "Financials": ["JPM", "BAC", "GS"],
    "Consumer":   ["PG", "KO"],
}
tickers = [t for v in SECTORS.values() for t in v]
R["as_of"] = str(dt.date.today())
R["tickers"] = tickers
R["n_holdings"] = len(tickers)

# ── pull 3y adjusted close (robust to a failed ticker) ────────────────────
px = yf.download(tickers + ["^GSPC", "SPY"], period="3y", auto_adjust=True, progress=False)["Close"]
px = px.dropna(axis=1, how="all")     # drop any ticker that fully failed to download
px = px.ffill().dropna()
bench_col = "^GSPC" if "^GSPC" in px.columns else "SPY"
tickers = [t for t in tickers if t in px.columns]
SECTORS = {s: [t for t in v if t in tickers] for s, v in SECTORS.items()}
R["tickers"] = tickers
R["n_holdings"] = len(tickers)
R["benchmark"] = bench_col
R["trading_days"] = int(len(px))
R["date_range"] = [str(px.index[0].date()), str(px.index[-1].date())]

bench = px[bench_col]
holdings = px[tickers]

# risk-free rate from 13-week T-bill (^IRX, quoted in %)
try:
    irx = yf.download("^IRX", period="1mo", auto_adjust=True, progress=False)["Close"].dropna()
    rf = float(irx.iloc[-1]) / 100.0
except Exception:
    rf = 0.04
R["risk_free_rate"] = round(rf, 4)

# ── returns ───────────────────────────────────────────────────────────────
rets = holdings.pct_change().dropna()
bench_rets = bench.pct_change().dropna()
weights = np.repeat(1/len(tickers), len(tickers))       # equal weight
port_rets = rets.dot(weights)

ann_return = (1 + port_rets.mean())**252 - 1
ann_vol = port_rets.std() * np.sqrt(252)
sharpe = (ann_return - rf) / ann_vol
bench_ann = (1 + bench_rets.mean())**252 - 1

R["portfolio_annual_return_pct"] = round(float(ann_return*100), 2)
R["portfolio_annual_vol_pct"] = round(float(ann_vol*100), 2)
R["benchmark_annual_return_pct"] = round(float(bench_ann*100), 2)
R["sharpe_ratio"] = round(float(sharpe), 3)

# 95% historical 1-day VaR (on $100k)
var95 = np.percentile(port_rets, 5)
R["var_95_1day_pct"] = round(float(-var95*100), 2)
R["var_95_1day_usd_per_100k"] = round(float(-var95*100_000), 0)

# max drawdown
cum = (1 + port_rets).cumprod()
drawdown = cum / cum.cummax() - 1
R["max_drawdown_pct"] = round(float(drawdown.min()*100), 2)

# ── correlation / concentration ───────────────────────────────────────────
corr = rets.corr()
pairs = []
for i in range(len(tickers)):
    for j in range(i+1, len(tickers)):
        c = corr.iloc[i, j]
        if c > 0.85:
            pairs.append({"pair": f"{tickers[i]}-{tickers[j]}", "corr": round(float(c), 3)})
R["high_corr_pairs_gt_0.85"] = sorted(pairs, key=lambda x: -x["corr"])
R["avg_pairwise_corr"] = round(float(corr.values[np.triu_indices(len(tickers), 1)].mean()), 3)
R["sector_weights_pct"] = {s: round(len(v)/len(tickers)*100, 1) for s, v in SECTORS.items()}

# ── figures ───────────────────────────────────────────────────────────────
plt.figure(figsize=(9, 4.8))
port_cum = (1 + port_rets).cumprod()
bench_cum = (1 + bench_rets).cumprod()
plt.plot(port_cum.index, port_cum, label="Equal-weight portfolio", color="#c4500a", lw=1.6)
plt.plot(bench_cum.index, bench_cum, label="S&P 500", color="#4a4a47", lw=1.3, ls="--")
plt.ylabel("Growth of $1"); plt.title("Cumulative return vs. S&P 500 (3 years)"); plt.legend()
plt.tight_layout(); plt.savefig("figures/cumulative_returns.png", dpi=120); plt.close()

plt.figure(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
            cbar_kws={"shrink": .8}, annot_kws={"size": 7})
plt.title("Holdings correlation matrix (daily returns)")
plt.tight_layout(); plt.savefig("figures/correlation_heatmap.png", dpi=120); plt.close()

plt.figure(figsize=(9, 4))
plt.fill_between(drawdown.index, drawdown*100, 0, color="#c4500a", alpha=.4)
plt.ylabel("Drawdown (%)"); plt.title("Portfolio drawdown")
plt.tight_layout(); plt.savefig("figures/drawdown.png", dpi=120); plt.close()

R["figures"] = os.listdir("figures")
with open("results.json", "w") as f:
    json.dump(R, f, indent=2, default=str)
print(json.dumps(R, indent=2, default=str))
