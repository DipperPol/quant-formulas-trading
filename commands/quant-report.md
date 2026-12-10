---
description: Full quant risk report for one or more tickers using the quant-trading-formulas skill
argument-hint: TICKER [TICKER ...] (e.g. SPY TLT GLD)
---

Use the quant-trading-formulas skill. For these tickers: $ARGUMENTS

1. Download 5 years of daily adjusted closes (and OHLC for range vol) with yfinance.
2. For each ticker report: annualised return, Sharpe, Sortino, max drawdown, Calmar, 95% VaR and CVaR, Parkinson vol, EWMA vol today, and a 20-day GARCH(1,1) vol forecast (fit omega/alpha/beta with a simple MLE; if that fails use 0.05/0.90 and the sample variance).
3. Give the time-series momentum signal (12-month) for each.
4. If there are 2+ tickers: correlation matrix, min-variance and risk-parity weights, and the risk-contribution table for equal weights vs risk parity.
5. Put everything in one table, then 5 bullet points in plain English. End with what this analysis cannot tell you.
