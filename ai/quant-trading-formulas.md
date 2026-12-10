# quant-trading-formulas: full library for chat AIs

Source: https://github.com/DipperPol/quant-trading-formulas (MIT)

You are given a tested Python library of quant trading formulas. When the user asks a trading/quant question, use these exact functions (copy them into your code tool, or reproduce the math step by step if you can't run code). Show numbers, name the formula, explain in plain words, and say what the model ignores. Never promise returns.



# Quant trading formulas

Use the `quantdesk` Python package instead of re-deriving formulas. Every function has a test against a textbook value or a simulation.

## Setup (do this once per environment)

1. Try `python -c "import quantdesk"`.
2. If that fails, install it. Pick the first option that works:
   - the plugin root (two folders above this skill's base directory): `pip install -e <plugin_root>`;
   - from GitHub: `pip install "git+https://github.com/DipperPol/quant-trading-formulas"`.
3. For market data, use `yfinance` (install it if missing) unless the user gives their own data.

## Which function for which question

| User asks | Call |
|---|---|
| "how much should I bet / leverage" | `sizing.kelly_binary`, `sizing.kelly_continuous`, `sizing.fractional_kelly`, `sizing.vol_target_weight` |
| "price this option", greeks, IV | `options.bs_price`, `options.bs_greeks`, `options.implied_vol`, `options.binomial_crr` (American) |
| "is this strategy good" | `risk.sharpe`, `risk.sortino`, `risk.max_drawdown`, `risk.calmar` |
| "how much can I lose" | `risk.var_historical`, `risk.var_parametric`, `risk.cvar` |
| "is my backtest real or luck" | `risk.probabilistic_sharpe`, `risk.deflated_sharpe` (needs number of trials) |
| volatility now / forecast | `volatility.parkinson_vol`, `volatility.garman_klass_vol`, `volatility.garch11_filter`, `volatility.garch11_forecast`, `risk.ewma_vol` |
| bid/ask quotes, inventory | `market_making.as_quotes`, `as_reservation_price`, `as_optimal_spread`, `microprice` |
| spread / impact from trades | `market_making.roll_spread`, `market_making.kyle_lambda`, `execution.sqrt_impact` |
| "how do I sell a big position" | `execution.almgren_chriss_trajectory`, `execution.implementation_shortfall_bps` |
| pairs trading | `stat_arb.hedge_ratio_ols`, `stat_arb.kalman_hedge_ratio`, `stat_arb.zscore`, `stat_arb.ou_half_life`, `stat_arb.hurst_exponent` |
| trend / momentum | `stat_arb.tsmom_signal` |
| portfolio weights | `portfolio.min_variance`, `portfolio.max_sharpe`, `portfolio.risk_parity`, `portfolio.black_litterman`, `portfolio.risk_contributions` |

Read the function's docstring before you call it: units matter. Most functions take per-period returns and annualise with `periods=252`.

## How to answer

1. Write a short script that imports from `quantdesk`, then run it. Show the numbers.
2. Name the formula and its author in one line, e.g. "Avellaneda-Stoikov (2008) reservation price".
3. Explain each number in plain words: what it means for the trade.
4. Always end with what the model ignores, such as fees, slippage, fat tails, regime changes and look-ahead bias. Say it in one or two lines.
5. Never promise returns. This is analysis, not investment advice.


## quantdesk/sizing.py

```python
"""Desk 01 - Position sizing: how much to bet."""
from __future__ import annotations

import numpy as np


def kelly_binary(p: float, b: float) -> float:
    """Kelly fraction for a bet that wins `b` per 1 staked with probability `p`.

    f* = p - (1 - p) / b      (Kelly, 1956)
    Negative result = no edge, don't bet.
    """
    if not 0 <= p <= 1 or b <= 0:
        raise ValueError("need 0 <= p <= 1 and b > 0")
    return p - (1 - p) / b


def kelly_continuous(mu: float, r: float, sigma: float) -> float:
    """Kelly leverage for a continuously traded asset (Merton / Thorp).

    f* = (mu - r) / sigma^2
    mu, r, sigma are annualised.
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    return (mu - r) / sigma**2


def fractional_kelly(full_kelly: float, fraction: float = 0.5) -> float:
    """Half-Kelly keeps ~75% of the growth with ~half the volatility."""
    return full_kelly * fraction


def kelly_growth_rate(f: float, mu: float, r: float, sigma: float) -> float:
    """Expected log-growth at leverage f:  g(f) = r + f(mu - r) - f^2 sigma^2 / 2."""
    return r + f * (mu - r) - 0.5 * f**2 * sigma**2


def vol_target_weight(returns, target_vol: float = 0.10, periods: int = 252,
                      max_leverage: float = 3.0) -> float:
    """Volatility targeting: w = sigma_target / sigma_realised (capped)."""
    r = np.asarray(returns, dtype=float)
    realised = r.std(ddof=1) * np.sqrt(periods)
    if realised == 0:
        return max_leverage
    return float(min(target_vol / realised, max_leverage))
```


## quantdesk/options.py

```python
"""Desk 02 - Options: pricing, greeks, implied volatility."""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             kind: str = "call", q: float = 0.0) -> float:
    """Black-Scholes-Merton (1973) price of a European option.

    C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    P = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
    """
    if T <= 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    if kind == "put":
        return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")


def bs_greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict:
    """Delta, gamma, vega (per 1.00 vol), theta (per year), rho."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf, sqT = norm.pdf(d1), math.sqrt(T)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    gamma = dq * pdf / (S * sigma * sqT)
    vega = S * dq * pdf * sqT
    if kind == "call":
        delta = dq * norm.cdf(d1)
        theta = -S * dq * pdf * sigma / (2 * sqT) - r * K * dr * norm.cdf(d2) + q * S * dq * norm.cdf(d1)
        rho = K * T * dr * norm.cdf(d2)
    else:
        delta = dq * (norm.cdf(d1) - 1)
        theta = -S * dq * pdf * sigma / (2 * sqT) + r * K * dr * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)
        rho = -K * T * dr * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price: float, S, K, T, r, kind="call", q=0.0,
                lo: float = 1e-6, hi: float = 5.0) -> float:
    """Invert Black-Scholes: find sigma such that bs_price(sigma) = price."""
    return brentq(lambda s: bs_price(S, K, T, r, s, kind, q) - price, lo, hi, xtol=1e-10)


def binomial_crr(S, K, T, r, sigma, steps=500, kind="put", american=True) -> float:
    """Cox-Ross-Rubinstein (1979) tree. Handles early exercise.

    u = e^{sigma sqrt(dt)}, d = 1/u, p = (e^{r dt} - d) / (u - d)
    """
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    disc = math.exp(-r * dt)
    p = (math.exp(r * dt) - d) / (u - d)
    payoff = (lambda s: max(s - K, 0.0)) if kind == "call" else (lambda s: max(K - s, 0.0))
    values = [payoff(S * u**j * d**(steps - j)) for j in range(steps + 1)]
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            cont = disc * (p * values[j + 1] + (1 - p) * values[j])
            values[j] = max(cont, payoff(S * u**j * d**(i - j))) if american else cont
    return values[0]


def put_call_parity_gap(call, put, S, K, T, r, q=0.0) -> float:
    """C - P - (S e^{-qT} - K e^{-rT}). Non-zero = mispricing (before costs)."""
    return call - put - (S * math.exp(-q * T) - K * math.exp(-r * T))
```


## quantdesk/risk.py

```python
"""Desk 03 - Risk: how bad can it get, and is the Sharpe real."""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(returns, rf: float = 0.0, periods: int = 252) -> float:
    """Annualised Sharpe ratio: sqrt(periods) * mean(r - rf) / std(r - rf)."""
    ex = np.asarray(returns, dtype=float) - rf / periods
    return float(np.sqrt(periods) * ex.mean() / ex.std(ddof=1))


def sortino(returns, target: float = 0.0, periods: int = 252) -> float:
    """Like Sharpe, but only downside deviation is punished."""
    r = np.asarray(returns, dtype=float) - target
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(np.sqrt(periods) * r.mean() / downside)


def max_drawdown(returns) -> float:
    """Worst peak-to-trough loss of the compounded equity curve (negative number)."""
    equity = np.cumprod(1 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float((equity / peak - 1).min())


def calmar(returns, periods: int = 252) -> float:
    """CAGR / |max drawdown|."""
    r = np.asarray(returns, dtype=float)
    cagr = np.prod(1 + r) ** (periods / len(r)) - 1
    return float(cagr / abs(max_drawdown(r)))


def var_historical(returns, alpha: float = 0.05) -> float:
    """Historical VaR: loss not exceeded with prob 1 - alpha (positive number)."""
    return float(-np.quantile(np.asarray(returns, dtype=float), alpha))


def var_parametric(returns, alpha: float = 0.05) -> float:
    """Gaussian VaR: -(mu + sigma * z_alpha)."""
    r = np.asarray(returns, dtype=float)
    return float(-(r.mean() + r.std(ddof=1) * norm.ppf(alpha)))


def cvar(returns, alpha: float = 0.05) -> float:
    """Expected shortfall: average loss in the worst alpha tail."""
    r = np.asarray(returns, dtype=float)
    q = np.quantile(r, alpha)
    return float(-r[r <= q].mean())


def ewma_vol(returns, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics (1996): sigma^2_t = lam sigma^2_{t-1} + (1 - lam) r^2_{t-1}."""
    r = np.asarray(returns, dtype=float)
    var = np.empty_like(r)
    var[0] = r[: min(20, len(r))].var()
    for t in range(1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(var)


def probabilistic_sharpe(returns, sr_benchmark: float = 0.0) -> float:
    """PSR (Bailey & Lopez de Prado, 2012): P(true SR > benchmark SR).

    PSR = Phi( (SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) )
    SR and SR* are per-period (not annualised). g3 = skew, g4 = kurtosis.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best Sharpe out of N tries when the true Sharpe is zero.

    E[max SR] ~ sqrt(V) * ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)))
    """
    if n_trials < 2:
        return 0.0
    return float(np.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(returns, n_trials: int, sr_variance: float) -> float:
    """DSR (Bailey & Lopez de Prado, 2014): PSR against the best-of-N luck benchmark.

    Use it when you tested many strategies and kept the best one.
    `sr_variance` = variance of per-period Sharpe ratios across the trials.
    """
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, sr_variance))
```


## quantdesk/volatility.py

```python
"""Desk 04 - Volatility: measure it and forecast it."""
from __future__ import annotations

import math

import numpy as np


def parkinson_vol(high, low, periods: int = 252) -> float:
    """Parkinson (1980) range estimator: sigma^2 = mean(ln(H/L)^2) / (4 ln 2).

    About 5x more efficient than close-to-close on the same number of days.
    """
    hl = np.log(np.asarray(high, float) / np.asarray(low, float))
    return float(math.sqrt(periods * np.mean(hl**2) / (4 * math.log(2))))


def garman_klass_vol(open_, high, low, close, periods: int = 252) -> float:
    """Garman-Klass (1980): 0.5 ln(H/L)^2 - (2 ln2 - 1) ln(C/O)^2."""
    o, h, l, c = (np.asarray(x, float) for x in (open_, high, low, close))
    v = 0.5 * np.log(h / l) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
    return float(math.sqrt(periods * v.mean()))


def garch11_filter(returns, omega: float, alpha: float, beta: float) -> np.ndarray:
    """GARCH(1,1) (Bollerslev, 1986): sigma^2_t = w + a r^2_{t-1} + b sigma^2_{t-1}.

    Returns the conditional variance path; last element is the 1-step forecast.
    """
    if alpha + beta >= 1:
        raise ValueError("need alpha + beta < 1 (stationary)")
    r = np.asarray(returns, float)
    var = np.empty(len(r) + 1)
    var[0] = omega / (1 - alpha - beta)
    for t in range(len(r)):
        var[t + 1] = omega + alpha * r[t] ** 2 + beta * var[t]
    return var


def garch11_forecast(next_var: float, omega: float, alpha: float, beta: float,
                     horizon: int) -> np.ndarray:
    """h-step variance forecasts: V_L + (a + b)^(h-1) (sigma^2_{t+1} - V_L)."""
    vl = omega / (1 - alpha - beta)
    h = np.arange(1, horizon + 1)
    return vl + (alpha + beta) ** (h - 1) * (next_var - vl)


def variance_risk_premium(implied_vol: float, realised_vol: float) -> float:
    """VRP = implied^2 - realised^2. Positive on average: option sellers get paid."""
    return implied_vol**2 - realised_vol**2
```


## quantdesk/market_making.py

```python
"""Desk 05 - Market making & microstructure: quoting, spreads, price impact."""
from __future__ import annotations

import math

import numpy as np


def as_reservation_price(mid: float, inventory: float, gamma: float,
                         sigma: float, time_left: float) -> float:
    """Avellaneda-Stoikov (2008) reservation price.

    r = s - q * gamma * sigma^2 * (T - t)
    Long inventory -> quote lower to get rid of it.
    """
    return mid - inventory * gamma * sigma**2 * time_left


def as_optimal_spread(gamma: float, sigma: float, time_left: float, k: float) -> float:
    """Avellaneda-Stoikov total bid-ask spread.

    delta_a + delta_b = gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k)
    k = how fast order-arrival intensity decays with distance from mid.
    """
    return gamma * sigma**2 * time_left + (2 / gamma) * math.log(1 + gamma / k)


def as_quotes(mid, inventory, gamma, sigma, time_left, k) -> tuple[float, float]:
    """(bid, ask) centred on the reservation price."""
    r = as_reservation_price(mid, inventory, gamma, sigma, time_left)
    half = as_optimal_spread(gamma, sigma, time_left, k) / 2
    return r - half, r + half


def roll_spread(prices) -> float:
    """Roll (1984): effective spread from trade prices alone.

    spread = 2 sqrt(-cov(dP_t, dP_{t-1})). Returns nan if covariance is positive.
    """
    dp = np.diff(np.asarray(prices, float))
    c = np.cov(dp[1:], dp[:-1])[0, 1]
    return float(2 * math.sqrt(-c)) if c < 0 else float("nan")


def kyle_lambda(price_changes, signed_volume) -> float:
    """Kyle (1985) lambda: price move per unit of net order flow (OLS slope).

    dP = lambda * signed_volume + e. Bigger lambda = thinner, more informed market.
    """
    x = np.asarray(signed_volume, float)
    y = np.asarray(price_changes, float)
    x = x - x.mean()
    return float(x @ (y - y.mean()) / (x @ x))


def microprice(bid: float, ask: float, bid_size: float, ask_size: float) -> float:
    """Size-weighted mid: leans toward the side about to be eaten.

    micro = (bid * Q_ask + ask * Q_bid) / (Q_bid + Q_ask)
    """
    return (bid * ask_size + ask * bid_size) / (bid_size + ask_size)


def order_book_imbalance(bid_size: float, ask_size: float) -> float:
    """(Q_bid - Q_ask) / (Q_bid + Q_ask), in [-1, 1]."""
    return (bid_size - ask_size) / (bid_size + ask_size)
```


## quantdesk/execution.py

```python
"""Desk 06 - Execution: trade big without moving the price against yourself."""
from __future__ import annotations

import math

import numpy as np


def almgren_chriss_trajectory(shares: float, n_slices: int, horizon: float,
                              sigma: float, eta: float, risk_aversion: float) -> np.ndarray:
    """Almgren-Chriss (2000) optimal liquidation path (continuous-time form).

    x(t) = X sinh(kappa (T - t)) / sinh(kappa T),   kappa = sqrt(lambda sigma^2 / eta)
    eta = temporary impact coefficient. risk_aversion -> 0 gives a straight line (TWAP).
    Returns holdings at t_0..t_N (N + 1 points, starts at X, ends at 0).
    """
    t = np.linspace(0, horizon, n_slices + 1)
    kappa = math.sqrt(risk_aversion * sigma**2 / eta)
    if kappa * horizon < 1e-8:
        return shares * (1 - t / horizon)
    return shares * np.sinh(kappa * (horizon - t)) / math.sinh(kappa * horizon)


def sqrt_impact(order_size: float, daily_volume: float, daily_vol: float,
                y: float = 1.0) -> float:
    """Square-root law of market impact: I = Y * sigma_daily * sqrt(Q / V).

    Y is ~1 empirically (Torre 1997; Bouchaud et al.). Returns impact as a fraction of price.
    """
    return y * daily_vol * math.sqrt(order_size / daily_volume)


def vwap(prices, volumes) -> float:
    """Volume-weighted average price."""
    p, v = np.asarray(prices, float), np.asarray(volumes, float)
    return float(p @ v / v.sum())


def implementation_shortfall_bps(decision_price: float, fill_prices, fill_sizes,
                                 side: int = 1) -> float:
    """Perold (1988) shortfall in basis points. side = +1 buy, -1 sell.

    Positive = you paid more (buy) or received less (sell) than the decision price.
    """
    avg = vwap(fill_prices, fill_sizes)
    return float(side * (avg - decision_price) / decision_price * 1e4)
```


## quantdesk/stat_arb.py

```python
"""Desk 07 - Statistical arbitrage: pairs, mean reversion, regimes."""
from __future__ import annotations

import math

import numpy as np


def hedge_ratio_ols(y, x) -> tuple[float, float]:
    """Engle-Granger step 1: y = alpha + beta x + e. Returns (alpha, beta)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    beta, alpha = np.polyfit(x, y, 1)
    return float(alpha), float(beta)


def zscore(series, window: int) -> np.ndarray:
    """Rolling z = (x - mean) / std. First window-1 values are nan."""
    s = np.asarray(series, float)
    out = np.full(len(s), np.nan)
    for i in range(window - 1, len(s)):
        w = s[i - window + 1: i + 1]
        sd = w.std(ddof=1)
        out[i] = (s[i] - w.mean()) / sd if sd > 0 else 0.0
    return out


def ou_half_life(spread) -> float:
    """Half-life of mean reversion for an Ornstein-Uhlenbeck-like spread.

    Regress dS_t = a + b S_{t-1}; half-life = -ln 2 / ln(1 + b). inf if b >= 0.
    """
    s = np.asarray(spread, float)
    b, _ = np.polyfit(s[:-1], np.diff(s), 1)
    if b >= 0:
        return float("inf")
    return float(-math.log(2) / math.log(1 + b))


def hurst_exponent(log_prices, max_lag: int = 100) -> float:
    """Hurst exponent from std of lagged differences: std(x_{t+k} - x_t) ~ k^H.

    H < 0.5 mean-reverting, H ~ 0.5 random walk, H > 0.5 trending.
    """
    x = np.asarray(log_prices, float)
    lags = np.arange(2, max_lag)
    tau = [np.std(x[k:] - x[:-k]) for k in lags]
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


def kalman_hedge_ratio(y, x, delta: float = 1e-4, obs_var: float = 1e-3) -> np.ndarray:
    """Time-varying hedge ratio with a Kalman filter.

    State: [beta, alpha] follows a random walk. Observation: y_t = beta_t x_t + alpha_t + e.
    delta controls how fast beta is allowed to drift. Returns array (n, 2).
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    theta = np.zeros(2)
    P = np.eye(2)
    Q = delta / (1 - delta) * np.eye(2)
    out = np.empty((n, 2))
    for t in range(n):
        P = P + Q
        H = np.array([x[t], 1.0])
        err = y[t] - H @ theta
        S = H @ P @ H + obs_var
        K = P @ H / S
        theta = theta + K * err
        P = P - np.outer(K, H) @ P
        out[t] = theta
    return out


def tsmom_signal(prices, lookback: int = 252, vol_window: int = 60,
                 target_vol: float = 0.40, periods: int = 252) -> float:
    """Time-series momentum (Moskowitz, Ooi & Pedersen, 2012).

    position = sign(past 12m return) * target_vol / sigma_annual
    """
    p = np.asarray(prices, float)
    past = p[-1] / p[-1 - lookback] - 1
    r = np.diff(np.log(p[-vol_window - 1:]))
    sigma = r.std(ddof=1) * math.sqrt(periods)
    return float(np.sign(past) * target_vol / sigma)
```


## quantdesk/portfolio.py

```python
"""Desk 08 - Portfolio construction: from signals to weights."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def min_variance(cov) -> np.ndarray:
    """Global minimum variance: w = S^-1 1 / (1' S^-1 1). Fully invested, shorts allowed."""
    S = np.asarray(cov, float)
    w = np.linalg.solve(S, np.ones(len(S)))
    return w / w.sum()


def max_sharpe(mu, cov, rf: float = 0.0) -> np.ndarray:
    """Tangency portfolio (Markowitz 1952 / Tobin 1958): w ~ S^-1 (mu - rf)."""
    S = np.asarray(cov, float)
    w = np.linalg.solve(S, np.asarray(mu, float) - rf)
    return w / w.sum()


def risk_contributions(w, cov) -> np.ndarray:
    """Share of portfolio variance from each asset: w_i (S w)_i / w' S w."""
    w, S = np.asarray(w, float), np.asarray(cov, float)
    m = S @ w
    return w * m / (w @ m)


def risk_parity(cov, budget=None) -> np.ndarray:
    """Equal (or budgeted) risk contribution, long-only (Maillard, Roncalli, Teiletche 2010).

    Solves min 0.5 y'Sy - sum b_i ln y_i, then w = y / sum(y).
    """
    S = np.asarray(cov, float)
    n = len(S)
    b = np.full(n, 1 / n) if budget is None else np.asarray(budget, float)
    res = minimize(lambda y: 0.5 * y @ S @ y - b @ np.log(y),
                   x0=np.full(n, 1 / n), jac=lambda y: S @ y - b / y,
                   bounds=[(1e-10, None)] * n, method="L-BFGS-B",
                   options={"ftol": 1e-14, "gtol": 1e-12})
    return res.x / res.x.sum()


def black_litterman(cov, market_weights, P, Q, omega=None, delta: float = 2.5,
                    tau: float = 0.05) -> np.ndarray:
    """Black-Litterman (1992) posterior expected returns.

    pi = delta S w_mkt  (what the market implies)
    mu = [(tS)^-1 + P' W^-1 P]^-1 [(tS)^-1 pi + P' W^-1 Q]
    P = view matrix (k x n), Q = view returns (k). omega defaults to diag(P tS P').
    """
    S = np.asarray(cov, float)
    P = np.atleast_2d(np.asarray(P, float))
    Q = np.asarray(Q, float)
    pi = delta * S @ np.asarray(market_weights, float)
    tS = tau * S
    if omega is None:
        omega = np.diag(np.diag(P @ tS @ P.T))
    inv_tS = np.linalg.inv(tS)
    inv_om = np.linalg.inv(omega)
    A = inv_tS + P.T @ inv_om @ P
    return np.linalg.solve(A, inv_tS @ pi + P.T @ inv_om @ Q)


def implied_returns(cov, market_weights, delta: float = 2.5) -> np.ndarray:
    """Reverse optimisation: pi = delta S w_mkt."""
    return delta * np.asarray(cov, float) @ np.asarray(market_weights, float)
```
