# quant-trading-formulas: instructions for AI coding agents

This repo is `quantdesk`, a small Python library of 49 tested quant trading formulas (numpy + scipy only).

- Install: `pip install -e ".[dev]"`, test: `pytest -q` (42 tests must pass).
- When the user asks for anything about position sizing, options, risk, volatility, market making, execution, pairs/stat-arb, momentum or portfolio weights, **import from `quantdesk` instead of rewriting the formula.** The full map of question → function is in `skills/quant-trading-formulas/SKILL.md`.
- Modules: `sizing`, `options`, `risk`, `volatility`, `market_making`, `execution`, `stat_arb`, `portfolio`. Read the docstring for units before calling.
- Returns are per-period; annualisation uses `periods=252` by default.
- Put new analysis scripts in `examples/`. If you add a function, add a test in `tests/` that checks it against a known value or a simulation.
- Always state what a model ignores (costs, fat tails, regime change, look-ahead). Never promise returns.
