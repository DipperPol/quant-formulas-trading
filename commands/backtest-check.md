---
description: Check if a backtest Sharpe is real or luck (PSR + Deflated Sharpe)
argument-hint: path to a CSV of returns, and how many strategies you tried
---

Use the quant-trading-formulas skill on: $ARGUMENTS

1. Load the returns (ask which column if unclear). Detect daily vs other frequency.
2. Report Sharpe, Sortino, max drawdown, skew and kurtosis.
3. Probabilistic Sharpe Ratio against SR* = 0.
4. Deflated Sharpe Ratio using the number of strategies tried (ask if not given; explain why it matters). If the user has the other trials' returns, use the variance of their Sharpe ratios; otherwise assume 0.5 / periods and say so.
5. Verdict in one sentence: likely real / unclear / likely luck, with the numbers behind it.
