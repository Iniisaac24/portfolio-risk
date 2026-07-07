"""
Investment Portfolio Risk Dashboard — Streamlit
Live risk metrics for an equal-weight, multi-sector portfolio vs. the S&P 500.
Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Portfolio Risk Dashboard", layout="wide")

DEFAULT = ["AAPL", "MSFT", "NVDA", "XOM", "CVX", "JNJ", "PFE", "UNH", "JPM", "BAC", "GS", "PG", "KO"]

st.title("Investment Portfolio Risk Dashboard")
st.caption("Equal-weight portfolio vs. S&P 500 · live Yahoo Finance data · by Ini Isaac Aniefiok")

with st.sidebar:
    st.header("Portfolio")
    tickers = st.multiselect("Holdings", DEFAULT + ["META", "GOOGL", "TSLA", "V", "HD"], default=DEFAULT)
    period = st.select_slider("Lookback", ["1y", "2y", "3y", "5y"], value="3y")

if len(tickers) < 2:
    st.warning("Pick at least two holdings.")
    st.stop()

@st.cache_data(ttl=3600)
def load(tks, period):
    px_ = yf.download(tks + ["^GSPC"], period=period, auto_adjust=True, progress=False)["Close"]
    return px_.dropna(axis=1, how="all").ffill().dropna()

@st.cache_data(ttl=3600)
def rf_rate():
    try:
        return float(yf.download("^IRX", period="1mo", auto_adjust=True, progress=False)["Close"].dropna().iloc[-1]) / 100
    except Exception:
        return 0.04

data = load(tickers, period)
have = [t for t in tickers if t in data.columns]
rf = rf_rate()

rets = data[have].pct_change().dropna()
bench = data["^GSPC"].pct_change().dropna()
w = np.repeat(1/len(have), len(have))
port = rets.dot(w)

ann_ret = (1 + port.mean())**252 - 1
ann_vol = port.std() * np.sqrt(252)
sharpe = (ann_ret - rf) / ann_vol
var95 = -np.percentile(port, 5)
cum = (1 + port).cumprod()
mdd = (cum / cum.cummax() - 1).min()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annual return", f"{ann_ret*100:.1f}%")
c2.metric("Sharpe ratio", f"{sharpe:.2f}")
c3.metric("95% 1-day VaR", f"{var95*100:.2f}%")
c4.metric("Max drawdown", f"{mdd*100:.1f}%")

left, right = st.columns([3, 2])
with left:
    st.subheader("Cumulative return vs. S&P 500")
    bench_cum = (1 + bench).cumprod()
    fig = go.Figure()
    fig.add_scatter(x=cum.index, y=cum, name="Portfolio", line=dict(color="#c4500a"))
    fig.add_scatter(x=bench_cum.index, y=bench_cum, name="S&P 500", line=dict(color="#888", dash="dash"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Growth of $1")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Correlation")
    st.plotly_chart(px.imshow(rets.corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              aspect="auto").update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0)),
                    use_container_width=True)

st.subheader("Diversification check")
corr = rets.corr()
pairs = [(have[i], have[j], corr.iloc[i, j])
         for i in range(len(have)) for j in range(i+1, len(have)) if corr.iloc[i, j] > 0.85]
if pairs:
    st.dataframe(pd.DataFrame(pairs, columns=["A", "B", "Correlation"]).round(3))
else:
    st.success(f"No holding pair exceeds 0.85 correlation (avg pairwise {corr.values[np.triu_indices(len(have),1)].mean():.3f}) — well diversified.")
