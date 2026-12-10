---
description: Kelly and vol-target position sizing for a ticker or a strategy
argument-hint: TICKER or "win rate 55%, avg win 1.2R"
---

Use the quant-formulas-trading skill to size this: $ARGUMENTS

- If it is a ticker: pull 3 years of daily returns, estimate mu and sigma, compute continuous Kelly, half-Kelly and quarter-Kelly leverage, the growth curve g(f) at 0.25x/0.5x/1x/2x Kelly, and a 10%/15% vol-target weight.
- If it is a win rate and payoff: use binary Kelly, then show half-Kelly and what a 5-point lower win rate does to the bet size.
- Explain why most traders bet half-Kelly or less, and that mu estimates are noisy.
