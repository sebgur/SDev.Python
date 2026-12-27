""" Alpha and beta of a portfolio against a market index.
Model
    r_p - rf = alpha + beta * (r_m - rf) + eps, a linear regression (OLS) of the daily excess returns.
    beta = Cov(r_p, r_m) / Var(r_m): sensitivity to the market. The return beta * (r_m - rf) could have been
    earned with an index ETF. alpha: average return left over, annualized by x252. eps: risk not explained by
    the market, zero mean. The t-stat of alpha (|t| > 2 as a rule of thumb) says if it differs from noise.
Portfolios
    1. Toy: simulated from the actual market returns with known alpha and beta, to see how well they are recovered.
    2. Basket: fixed weights in a few assets, rebalanced daily, no costs.
    3. Hedged basket: the basket, short beta units of the market, with beta estimated on the fit period only.
Caution
    Prices must include dividends (yfinance's default), otherwise the dividends are missing from alpha or beta.

Notes for later on IBKR's delta
It isn't your beta, but the two are related. I can't see your account, so check which label you have:

* Delta (per position): the usual option delta, dV/dS. It is 1 per share for a stock.
* Delta Dollars: delta * quantity * multiplier * price, i.e. your equivalent stock exposure in dollars. It treats $10k
  of a utility and $10k of NVDA the same.
* SPX Delta (beta-weighted): each delta is scaled by the asset's beta and the price ratio to SPX, so positions
  can be summed. This is the one linked to beta: portfolio beta ≈ SPX delta * SPX level / net liquidation value

For example, an SPX delta of 10 with SPX at 6,000 is about $60k of market exposure. On a $100k account, that is a beta
of about 0.6. This is a snapshot of current positions, while the regression gives an average over the past.

Basic recommendations
1. Know your beta and choose it deliberately. Check that you could live with beta * -30% in a crash.
2. Compare yourself with beta * SPY plus cash, not with zero or with SPY alone.
3. Don't trust alpha without its t-stat. You need roughly (2 * residual vol / alpha)² years to reach t = 2: 16 years
   for a 5% alpha with 10% residual vol.
4. Get beta cheaply through an index ETF, and save effort and fees for strategies with low beta and plausible alpha.
5. Hedge only if you believe in the alpha. To hedge, short beta * portfolio value of SPY or futures. Without alpha,
   you are left with roughly cash minus costs.
ToDo: a natural next step is adding alpha, beta and the t-stat to metrics.summary, so every backtest reports them.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sdevpy.backtesting import data, engine


def alpha_beta(returns: pd.Series, market: pd.Series, rf_daily: float, yearly_days: int=252) -> dict:
    """ Regress daily excess returns on the market's. Alpha and residual vol are annualized """
    df = pd.DataFrame({'p': returns, 'm': market}).dropna() - rf_daily
    reg = sm.OLS(df['p'], sm.add_constant(df['m'])).fit()
    return {'Return': df['p'].mean() * yearly_days,  # Excess return = Beta part + Alpha
            'Beta part': reg.params['m'] * df['m'].mean() * yearly_days,
            'Alpha': reg.params['const'] * yearly_days,
            'Alpha s.e.': reg.bse['const'] * yearly_days,
            'Alpha t-stat': reg.tvalues['const'],
            'Beta': reg.params['m'],
            'R2': reg.rsquared,
            'Residual vol': np.sqrt(reg.mse_resid * yearly_days)}


root_path = Path.home() / "temp" / "sdevpy"
use_file_data = True  # False on the first run, to download the prices
market_ticker = "SPY"
weights = {"AAPL": 0.4, "EWA": 0.3, "EWC": 0.3}  # Basket
start_date, end_date = "2017-01-03", "2025-01-01"
fit_end = "2019-12-31"  # Hedge ratio fitted from start_date to there
eval_start = "2020-01-02"  # Evaluation from there to end_date
rf = 1.5 / 100  # Risk-free rate
toy_alpha, toy_beta, toy_vol = 0.05, 0.8, 0.10  # Yearly alpha and residual vol of the toy portfolio

# Fetch data, on the dates common to all assets
data_path = root_path / "timeseries" / "eqspot"
prices = pd.DataFrame({ticker: data.load_prices(ticker, data_path, start_date, end_date, use_file_data)['Close']
                       for ticker in [market_ticker, *weights]}).dropna()
returns = prices.pct_change().dropna()
market = returns[market_ticker]
drf = engine.daily_rate(rf)

# Portfolio returns
rng = np.random.default_rng(42)
noise = rng.normal(0.0, toy_vol / np.sqrt(252), len(market))
toy = drf + toy_alpha / 252 + toy_beta * (market - drf) + noise
basket = (returns[list(weights)] * pd.Series(weights)).sum(axis=1)

# Beta hedge: short hedge_beta of market per unit of basket, the proceeds earn the risk-free rate
hedge_beta = alpha_beta(basket.loc[:fit_end], market.loc[:fit_end], drf)['Beta']
hedged = basket - hedge_beta * (market - drf)

# Output
portfolios = {'Market': market, 'Toy': toy, 'Basket': basket, 'Hedged basket': hedged}
portfolios = {name: r.loc[eval_start:end_date] for name, r in portfolios.items()}
market = market.loc[eval_start:end_date]
stats = pd.DataFrame({name: alpha_beta(r, market, drf) for name, r in portfolios.items() if name != 'Market'}).T
print(f"<><><><> Alpha/beta against {market_ticker}, {eval_start} to {end_date} <><><><>")
print(stats.round(3).to_string())
print(f"Toy: true alpha {toy_alpha:.3f}, true beta {toy_beta:.3f}")
print(f"Hedge ratio, fitted up to {fit_end}: {hedge_beta:.3f}")

fig, (ax_reg, ax_eq) = plt.subplots(1, 2, figsize=(14, 6))
x, y = market - drf, portfolios['Basket'] - drf
line = np.array([x.min(), x.max()])
alpha, beta = stats.loc['Basket', 'Alpha'], stats.loc['Basket', 'Beta']
ax_reg.scatter(x, y, s=6, alpha=0.4)
ax_reg.plot(line, alpha / 252 + beta * line, color='red', label=f"Beta (slope) {beta:.2f}, alpha {alpha:.1%}/year")
ax_reg.set_title(f"Basket vs {market_ticker}: daily excess returns")
ax_reg.set_xlabel(f"{market_ticker} excess return")
ax_reg.set_ylabel("Basket excess return")
for name, r in portfolios.items():
    ax_eq.plot((1.0 + r).cumprod(), label=name)
ax_eq.set_title("Growth of 1")

for ax in (ax_reg, ax_eq):
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
