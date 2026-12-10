<p align="center"><img src="assets/banner.png" alt="quant-trading-formulas: the math Wall Street desks run on" width="100%"></p>

<p align="center">
<img src="https://img.shields.io/badge/functions-49-111111?style=flat-square">
<img src="https://img.shields.io/badge/tests-42%20passing-2ea44f?style=flat-square">
<img src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-555?style=flat-square">
<img src="https://img.shields.io/badge/license-MIT-ffe45c?style=flat-square&labelColor=111">
</p>

A trading firm splits its work between desks: one sizes bets, one prices options, one quotes markets, one executes big orders, one runs pairs. Each desk lives on a handful of formulas.

This repo puts those formulas in one place. Each one comes with:

- **the equation** and who published it, and when;
- **what it actually tells you**, in one line;
- **a plain Python function** you can read in 30 seconds;
- **a test** that checks it against a textbook value or a simulation.

No black boxes, no frameworks. Just `numpy` and `scipy`. **Plug it into Claude Code, Grok, ChatGPT, Cursor or any AI** and it stops guessing formulas and starts using tested ones.

> **Fastest start (Claude Code):**
> ```
> /plugin install quant-trading-formulas --marketplace DipperPol/quant-trading-formulas
> ```
> then type `/quant-report SPY TLT GLD`. The full setup guide for every AI is [below](#setup-guide-claude-code-grok-chatgpt-cursor-any-ai).

<p align="center"><img src="assets/desks.png" alt="one chart per desk" width="100%"></p>

---

## The 8 desks

| # | Desk | The question it answers | Module |
|---|------|------------------------|--------|
| 01 | Sizing | How much do I bet? | [`sizing.py`](quantdesk/sizing.py) |
| 02 | Options | What is this option worth, and what does the market think vol is? | [`options.py`](quantdesk/options.py) |
| 03 | Risk | How bad can it get, and is my Sharpe real or luck? | [`risk.py`](quantdesk/risk.py) |
| 04 | Volatility | How volatile is it, and where is vol going next? | [`volatility.py`](quantdesk/volatility.py) |
| 05 | Market making | Where do I put my bid and ask? | [`market_making.py`](quantdesk/market_making.py) |
| 06 | Execution | How do I sell 1M shares without crashing the price? | [`execution.py`](quantdesk/execution.py) |
| 07 | Stat arb | Is this spread going to snap back, and how fast? | [`stat_arb.py`](quantdesk/stat_arb.py) |
| 08 | Portfolio | How do I turn views into weights? | [`portfolio.py`](quantdesk/portfolio.py) |

---

## 01 · Sizing

**Kelly criterion** (Kelly, 1956; Thorp). It gives the bet size that maximises long-run growth.

$$f^* = p - \frac{1-p}{b} \qquad\qquad f^* = \frac{\mu - r}{\sigma^2}$$

- **Growth at leverage $f$:** $g(f) = r + f(\mu-r) - \tfrac12 f^2\sigma^2$. At 2× Kelly your excess growth is **zero**; past that you shrink.
- **Half-Kelly:** keeps 75% of the growth at half the volatility. That's why most desks run a fraction.
- **Vol targeting:** $w = \sigma_{\text{target}} / \sigma_{\text{realised}}$ gives the same position risk in calm and stormy markets.

```python
from quantdesk import sizing
sizing.kelly_binary(p=0.6, b=1)              # 0.20 -> bet 20%
sizing.kelly_continuous(mu=.10, r=.02, sigma=.20)  # 2.0x leverage
```

## 02 · Options

**Black-Scholes-Merton** (1973):

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad d_{1,2} = \frac{\ln(S/K) + (r - q \pm \tfrac12\sigma^2)T}{\sigma\sqrt T}$$

- `bs_greeks`: delta, gamma, vega, theta and rho, checked against finite differences in the tests.
- `implied_vol`: inverts the formula. The market quotes prices; traders think in vol.
- `binomial_crr` (Cox-Ross-Rubinstein, 1979): handles **American** early exercise, which Black-Scholes can't.
- `put_call_parity_gap`: $C - P - (Se^{-qT} - Ke^{-rT})$. Anything not ≈ 0 is a mispricing before costs.

## 03 · Risk

| Function | Formula | Read it as |
|---|---|---|
| `sharpe` | $\sqrt{252}\,\bar r / s$ | return per unit of risk |
| `sortino` | $\sqrt{252}\,\bar r / \sigma_{\text{down}}$ | only losses count as risk |
| `max_drawdown` | $\min_t (E_t / \max_{s\le t} E_s - 1)$ | worst peak-to-trough |
| `calmar` | CAGR / \|MDD\| | return per unit of pain |
| `var_historical` / `var_parametric` | $-q_\alpha$ / $-(\mu + \sigma z_\alpha)$ | "95% of days you lose less than this" |
| `cvar` | $-\mathbb E[r \mid r \le q_\alpha]$ | how bad the bad days are on average |
| `ewma_vol` | $\sigma^2_t = \lambda\sigma^2_{t-1} + (1-\lambda) r^2_{t-1}$ | RiskMetrics (1996), λ = 0.94 |

**Is the Sharpe real?** These come from Bailey & López de Prado (2012, 2014).

$$\text{PSR} = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{n-1}}{\sqrt{1 - \gamma_3\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right)$$

- `probabilistic_sharpe`: the probability that the true Sharpe beats a benchmark, after accounting for skew, fat tails and sample length.
- `deflated_sharpe`: the same test, but the benchmark is **the best Sharpe you'd expect from pure luck after N backtests**. If you tried 1,000 strategies and kept the best, use this one.

## 04 · Volatility

- **Parkinson (1980):** $\sigma^2 = \frac{1}{4\ln 2}\,\overline{\ln^2(H/L)}$. It uses the day's range and is about 5× more efficient than close-to-close.
- **Garman-Klass (1980):** $\tfrac12\ln^2(H/L) - (2\ln2 - 1)\ln^2(C/O)$.
- **GARCH(1,1) (Bollerslev, 1986):** $\sigma^2_t = \omega + \alpha r^2_{t-1} + \beta\sigma^2_{t-1}$.
  - Forecasts revert to $V_L = \omega/(1-\alpha-\beta)$ at speed $\alpha+\beta$.
  - Vol clusters: high vol today means high vol tomorrow, but not forever.
- **Variance risk premium:** $\sigma^2_{\text{implied}} - \sigma^2_{\text{realised}}$. On average implied sits above realised, and that gap is what option sellers get paid.

## 05 · Market making

**Avellaneda-Stoikov (2008).** This is the standard starting model for an inventory-aware market maker.

$$r = s - q\,\gamma\sigma^2 (T-t) \qquad\qquad \delta^a + \delta^b = \gamma\sigma^2(T-t) + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right)$$

- **Long inventory** ($q>0$): your reservation price drops below mid, so you quote lower and sell it off.
- **Risk aversion** $\gamma$ widens the spread; **order-flow decay** $k$ sets how far out fills stop.

Microstructure tools:
- `roll_spread`, Roll (1984): $2\sqrt{-\text{cov}(\Delta P_t, \Delta P_{t-1})}$. It recovers the bid-ask spread from trade prices alone.
- `kyle_lambda`, Kyle (1985): the price move per unit of net order flow. A higher λ means a thinner, more informed market.
- `microprice`: $\frac{P_b Q_a + P_a Q_b}{Q_b + Q_a}$. A mid that leans toward the side about to get eaten.
- `order_book_imbalance`: $\frac{Q_b - Q_a}{Q_b + Q_a}$.

## 06 · Execution

**Almgren-Chriss (2000).** It trades off market impact against the risk of holding too long.

$$x(t) = X\,\frac{\sinh\kappa(T-t)}{\sinh \kappa T}, \qquad \kappa = \sqrt{\lambda\sigma^2/\eta}$$

- **Risk aversion λ → 0:** a straight line (TWAP).
- **Higher λ:** sell more up front.

Also in this module:
- `sqrt_impact`, the square-root law: $I \approx Y\sigma\sqrt{Q/V}$. Doubling the order does **not** double the impact.
- `vwap`.
- `implementation_shortfall_bps`, Perold (1988): what you actually paid versus the price when you decided.

## 07 · Stat arb

- **`hedge_ratio_ols`:** step 1 of Engle-Granger, $y = \alpha + \beta x + \varepsilon$.
- **`kalman_hedge_ratio`:** the same β, but allowed to drift over time.
- **`zscore`:** $z = (x - \bar x)/s$ over a rolling window. Common entries are $|z| > 2$; exit near 0.
- **`ou_half_life`:** regress $\Delta S_t = a + bS_{t-1}$, then $t_{1/2} = -\ln 2 / \ln(1+b)$. This tells you how long to expect to wait.
- **`hurst_exponent`:** $\text{std}(x_{t+k} - x_t) \sim k^H$.
  - $H<0.5$: mean-reverting.
  - $H≈0.5$: random walk.
  - $H>0.5$: trending.
- **`tsmom_signal`:** time-series momentum (Moskowitz, Ooi & Pedersen, 2012). Position = sign(12-month return) × target vol / realised vol.

## 08 · Portfolio

| Function | Formula | Idea |
|---|---|---|
| `min_variance` | $w \propto \Sigma^{-1}\mathbf 1$ | lowest risk, ignores returns |
| `max_sharpe` | $w \propto \Sigma^{-1}(\mu - r_f)$ | Markowitz tangency |
| `risk_parity` | $w_i(\Sigma w)_i = \tfrac1n w^\top\Sigma w$ | every asset adds the same risk |
| `black_litterman` | $\mu = [(\tau\Sigma)^{-1} + P^\top\Omega^{-1}P]^{-1}[(\tau\Sigma)^{-1}\pi + P^\top\Omega^{-1}Q]$ | start from the market, tilt by your views |

The chart above shows why risk parity exists. With equal dollar weights, stocks carry over 60% of the risk; risk parity brings every asset to 25%.

---

## Setup guide: Claude Code, Grok, ChatGPT, Cursor, any AI

### 1 · Claude Code (recommended: skill + 3 slash commands)

**Option A: one command.** Paste this inside Claude Code (needs Claude Code 2.1.275+):

```
/plugin install quant-trading-formulas --marketplace DipperPol/quant-trading-formulas
```

On older versions, run these two lines instead:

```
/plugin marketplace add DipperPol/quant-trading-formulas
/plugin install quant-trading-formulas@quant-trading-formulas
```

**What you get:**

| | What it does |
|---|---|
| **Skill** `quant-trading-formulas` | Claude loads it by itself whenever you ask about sizing, options, risk, vol, execution, pairs or portfolios, and calls the tested functions instead of improvising |
| `/quant-report SPY TLT GLD` | Full risk report: Sharpe, Sortino, drawdown, VaR/CVaR, Parkinson + GARCH vol, momentum, risk-parity weights |
| `/size-position NVDA` | Kelly, half-Kelly and vol-target sizing (also takes "win rate 55%, avg win 1.2R") |
| `/backtest-check returns.csv 200` | Probabilistic and Deflated Sharpe: is your backtest real or luck after 200 tries? |

**Option B: clone and open.** `CLAUDE.md` is read automatically.

```bash
git clone https://github.com/DipperPol/quant-trading-formulas && cd quant-trading-formulas
pip install -e ".[dev]" && pytest -q     # 42 passed
claude
```

### 2 · Grok, ChatGPT, Gemini, Claude.ai (chat apps)

1. Download [`ai/quant-trading-formulas.md`](ai/quant-trading-formulas.md). It is one 22 KB file with every formula and all the code.
2. Attach it to the chat, or add it to a **Project** or **Custom GPT** as knowledge.
3. Paste [`ai/system-prompt.md`](ai/system-prompt.md) as custom instructions, or as your first message.
4. Ask: *"Size a position in BTC with half-Kelly"* or *"Is a 2.1 Sharpe over 3 years with 50 strategies tried real?"*

### 3 · Cursor, Codex, Windsurf, Copilot, any coding agent

Clone the repo and open it. [`AGENTS.md`](AGENTS.md) tells the agent to import from `quantdesk` instead of rewriting formulas, and where the question → function map lives.

### 4 · Plain Python

```bash
pip install "git+https://github.com/DipperPol/quant-trading-formulas"
```

```python
from quantdesk import options, risk, portfolio
options.bs_greeks(S=100, K=105, T=0.5, r=0.04, sigma=0.25)
risk.deflated_sharpe(my_returns, n_trials=200, sr_variance=0.002)
```

### Try these prompts

```
Using quant-trading-formulas: pull 5y of SPY, QQQ, TLT, GLD. Compare equal-weight vs risk parity
(risk contributions, Sharpe, max drawdown). Then explain in plain English which one you'd trust and why.
```

```
Using quant-trading-formulas: I want to sell 2M shares of a stock that trades 10M/day with 2% daily vol.
Show the square-root impact estimate and an Almgren-Chriss schedule over one day for low vs high risk aversion.
```

```
Using quant-trading-formulas: find the hedge ratio, half-life and Hurst exponent for KO vs PEP over 3 years,
plot the z-score, and tell me if this pair is worth trading.
```

## Sources

Kelly (1956) · Black & Scholes (1973), Merton (1973) · Cox, Ross & Rubinstein (1979) · Parkinson (1980) · Garman & Klass (1980) · Roll (1984) · Kyle (1985) · Bollerslev (1986) · Perold (1988) · Black & Litterman (1992) · RiskMetrics (1996) · Almgren & Chriss (2000) · Avellaneda & Stoikov (2008) · Maillard, Roncalli & Teiletche (2010) · Bailey & López de Prado (2012, 2014) · Moskowitz, Ooi & Pedersen (2012)

---

<sub>Educational code. Not investment advice. Models are simplifications; real desks add costs, constraints and a lot of data cleaning. Regenerate the charts with `python examples/make_charts.py` and the AI bundle with `python scripts/build_ai_bundle.py`.</sub>
