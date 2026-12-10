"""Regenerate assets/desks.png - one chart per desk, every curve computed by quantdesk."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quantdesk import execution as ex, market_making as mm, options as op, portfolio as pf
from quantdesk import risk as rk, sizing as sz, stat_arb as sa, volatility as vo

INK, MUTE, HI, ACC = "#111111", "#8a8a8a", "#ffe45c", "#2f5bea"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cfcfcf",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.labelcolor": MUTE})
rng = np.random.default_rng(3)
fig, axs = plt.subplots(2, 4, figsize=(16, 7.6), dpi=160)
fig.patch.set_facecolor("white")


def title(ax, n, name, formula):
    ax.set_title(f"{n}  {name}", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.04, formula, transform=ax.transAxes, fontsize=10.5, color="#444")


# 01 Kelly
ax = axs[0, 0]
f = np.linspace(0, 4.2, 200)
g = [sz.kelly_growth_rate(x, 0.10, 0.02, 0.20) for x in f]
k = sz.kelly_continuous(0.10, 0.02, 0.20)
ax.axvspan(k / 2, k, color=HI, alpha=0.6, lw=0)
ax.plot(f, g, color=INK, lw=2)
ax.axhline(0.02, color=MUTE, ls=":", lw=1)
ax.set_xlabel("leverage"); ax.set_ylabel("log growth / yr")
ax.text(k + 0.08, 0.035, "half → full\nKelly", fontsize=9)
ax.text(2.95, 0.09, "2x Kelly =\nzero growth", ha="left", fontsize=9, color="#c0392b")
title(ax, "01", "SIZING", r"$f^*=(\mu-r)/\sigma^2$")

# 02 Black-Scholes
ax = axs[0, 1]
S = np.linspace(60, 140, 200)
for T, a in [(1, 1), (0.25, .55), (0.02, .25)]:
    ax.plot(S, [op.bs_price(s, 100, T, 0.03, 0.25) for s in S], color=INK, lw=2, alpha=a)
ax.plot(S, np.maximum(S - 100, 0), color=ACC, lw=1.4, ls="--")
ax.set_xlabel("spot"); ax.set_ylabel("call price")
ax.text(62, 33, "1y → 3m → 1w\nto expiry", fontsize=9, color=MUTE)
title(ax, "02", "OPTIONS", r"$C=SN(d_1)-Ke^{-rT}N(d_2)$")

# 03 VaR / CVaR
ax = axs[0, 2]
r = rng.standard_t(4, 60_000) * 0.01
v, c = rk.var_historical(r), rk.cvar(r)
h, b = np.histogram(r, bins=160, range=(-0.06, 0.06))
mid = (b[:-1] + b[1:]) / 2
ax.bar(mid, h, width=b[1] - b[0], color=np.where(mid <= -v, "#c0392b", "#d9d9d9"), lw=0)
ax.axvline(-v, color=INK, lw=1.4); ax.axvline(-c, color=INK, lw=1.4, ls="--")
ax.text(-v + 0.002, h.max() * .8, f"VaR 95%\n{v:.1%}", fontsize=9)
ax.text(-c - 0.002, h.max() * .5, f"CVaR\n{c:.1%}", fontsize=9, ha="right")
ax.set_yticks([]); ax.set_xlabel("daily return")
title(ax, "03", "RISK", r"$\mathrm{CVaR}_\alpha=-\mathbb{E}[r\mid r\leq q_\alpha]$")

# 04 GARCH
ax = axs[0, 3]
w, a_, b_ = 2e-6, 0.08, 0.9
lr = math.sqrt(252 * w / (1 - a_ - b_))
for start, col in [(0.0009, "#c0392b"), (0.00003, ACC)]:
    fc = np.sqrt(252 * vo.garch11_forecast(start, w, a_, b_, 120))
    ax.plot(fc, color=col, lw=2)
ax.axhline(lr, color=INK, ls=":", lw=1.2)
ax.text(118, lr + 0.012, f"long-run {lr:.0%}", ha="right", fontsize=9)
ax.text(62, 0.36, "after a crash", ha="left", fontsize=9, color="#c0392b")
ax.text(118, 0.12, "after calm", ha="right", fontsize=9, color=ACC)
ax.set_xlabel("days ahead"); ax.set_ylabel("vol forecast")
title(ax, "04", "VOLATILITY", r"$\sigma^2_t=\omega+\alpha r^2_{t-1}+\beta\sigma^2_{t-1}$")

# 05 Avellaneda-Stoikov
ax = axs[1, 0]
q = np.arange(-10, 11)
quotes = np.array([mm.as_quotes(100, i, 0.1, 2, 1, 1.5) for i in q])
ax.fill_between(q, quotes[:, 0], quotes[:, 1], color=HI, alpha=0.7, lw=0)
ax.plot(q, quotes[:, 0], color=ACC, lw=2, label="bid")
ax.plot(q, quotes[:, 1], color="#c0392b", lw=2, label="ask")
ax.axhline(100, color=MUTE, ls=":", lw=1)
ax.set_xlabel("inventory (lots)"); ax.set_ylabel("quote")
ax.legend(frameon=False, fontsize=9)
title(ax, "05", "MARKET MAKING", r"$r=s-q\gamma\sigma^2(T-t)$")

# 06 Almgren-Chriss
ax = axs[1, 1]
for lam, a in [(0, .3), (2e-5, .6), (1.5e-4, 1)]:
    x = ex.almgren_chriss_trajectory(1.0, 50, 1.0, 0.3, 1e-6, lam)
    ax.plot(np.linspace(0, 1, 51), x, color=INK, lw=2, alpha=a)
ax.text(0.62, 0.45, "TWAP", fontsize=9, color=MUTE)
ax.text(0.03, 0.04, "risk-averse:\nsell faster", fontsize=9)
ax.set_xlabel("time"); ax.set_ylabel("shares left")
title(ax, "06", "EXECUTION", r"$x(t)=X\,\frac{\sinh\kappa(T-t)}{\sinh\kappa T}$")

# 07 Stat arb
ax = axs[1, 2]
s = np.zeros(400)
for t in range(1, 400):
    s[t] = 0.93 * s[t - 1] + rng.normal()
z = sa.zscore(s, 40)
ax.plot(z, color=INK, lw=1.2, zorder=3); ax.set_ylim(-4.1, 3.8)
for lvl in (2, -2):
    ax.axhline(lvl, color="#c0392b", ls="--", lw=1)
ax.fill_between(range(400), 2, np.where(z > 2, z, 2), color=HI, lw=0)
ax.fill_between(range(400), -2, np.where(z < -2, z, -2), color=HI, lw=0)
ax.text(5, 3.35, "z > 2: short spread", fontsize=9, color="#c0392b")
ax.text(5, -3.75, "z < -2: long spread", fontsize=9, color="#c0392b")
ax.set_xlabel(f"days  ·  half-life {sa.ou_half_life(s):.1f}d"); ax.set_ylabel("z-score")
title(ax, "07", "STAT ARB", r"$t_{1/2}=-\ln 2/\ln(1+b)$")

# 08 Risk parity
ax = axs[1, 3]
C = np.diag([0.16, 0.04, 0.01, 0.0225]) + 0.002
names = ["stocks", "credit", "bonds", "gold"]
w_eq = np.full(4, .25); w_rp = pf.risk_parity(C)
y = np.arange(4)
ax.barh(y + .2, pf.risk_contributions(w_eq, C), height=.38, color="#d9d9d9", label="equal $ weights")
ax.barh(y - .2, pf.risk_contributions(w_rp, C), height=.38, color=INK, label="risk parity")
ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlabel("share of portfolio risk")
ax.legend(frameon=False, fontsize=9, loc="lower right")
title(ax, "08", "PORTFOLIO", r"$w_i(\Sigma w)_i=\frac{1}{n}w^\top\Sigma w$")

fig.tight_layout(h_pad=3.2, w_pad=2.2)
out = Path(__file__).resolve().parents[1] / "assets" / "desks.png"
fig.savefig(out, facecolor="white")
print(out)
