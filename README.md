# Investment Portfolio Risk Analysis

**How risky is a 13-stock, 4-sector portfolio — and is it actually diversified?**

A quantitative risk analysis of an equal-weight portfolio of 13 US stocks across 5 sectors, benchmarked against the S&P 500, using **3 years of live Yahoo Finance data**. Includes a deployable Streamlit dashboard.

> **Author:** Ini Isaac Aniefiok · [Portfolio](https://iniisaac24.github.io) · Data Analyst
> Figures below are as of the last run (2026-07-07) and refresh every time the code runs.

---

## Key results (as of 2026-07-07, 751 trading days)

| Metric | Portfolio | S&P 500 |
|---|---|---|
| Annualised return | **23.55%** | 20.91% |
| Annualised volatility | 12.31% | — |
| **Sharpe ratio** (risk-free 3.72%) | **1.61** | — |
| 95% 1-day Value at Risk | 1.04% (**$1,039 per $100k**) | — |
| Max drawdown | **−14.94%** | — |
| Avg pairwise correlation | **0.167** | — |

**Findings:**
- **The portfolio beat the S&P 500 with lower volatility** over the period — a Sharpe of 1.61 indicates strong risk-adjusted returns.
- **It is genuinely diversified:** no pair of holdings exceeds 0.85 correlation, and the average pairwise correlation is just 0.167. There is *no* concentration-risk cluster to flag.
- **Downside is contained:** a 95% 1-day VaR of ~1% means that on 95% of days, losses stay under ~$1,039 per $100k invested; the worst peak-to-trough decline was ~15%.

---

## Dashboard

An interactive **Streamlit** dashboard (`app.py`) exposes all of this live — pick tickers and a lookback window and the metrics + charts recompute.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy free on [Streamlit Community Cloud](https://streamlit.io/cloud) (connect this GitHub repo).

---

## Results at a glance

![Cumulative return vs S&P 500](figures/cumulative_returns.png)
![Correlation heatmap](figures/correlation_heatmap.png)
![Drawdown](figures/drawdown.png)

## Method
1. **Portfolio** — 13 equal-weight holdings across Technology, Energy, Healthcare, Financials, Consumer.
2. **Data** — 3 years of daily adjusted close via `yfinance`; S&P 500 (`^GSPC`) as benchmark; 13-week T-bill (`^IRX`) as the risk-free rate.
3. **Returns** — daily `pct_change`, annualised return and volatility.
4. **Risk** — Sharpe ratio, 95% historical VaR, maximum drawdown.
5. **Diversification** — full correlation matrix; flag any pair > 0.85.

## Files
- `app.py` — Streamlit dashboard
- `portfolio_risk.ipynb` — full analysis notebook
- `analysis.py` — reproducible script (→ `results.json` + `figures/`)
- `requirements.txt`

## Tools
Python · yfinance · pandas · NumPy · matplotlib · seaborn · Streamlit · Plotly
