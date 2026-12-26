""" Generate a mean-reverting process and test its properties.
    The process s(t) is defined by
        ds(t) = kappa x (bigl - s(t-1))dt + sigma x dW(t)
    where bigl is the long term mean and kappa is the mean reversion speed
 """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # noqa
from sdevpy.timeseries.meanreversion import compute_mean_reversion_params, rolling_mean_reversion_params


#### Simulate a mean-reverting series ####
n_days = 252 * 10
s0 = 119
big_l = 120
target_l = big_l * 0.99999
target_t = 1.0 # in years
kappa = - np.log((target_l - big_l) / (s0 - big_l)) / target_t
dt = 1.0 / 252.0
sqrt_dt = np.sqrt(dt)
sigma = 0.1 * s0

print(f"Simulating time series for {n_days} days")
t0 = 0.0
svec = [s0]
tvec = [t0]
ltmean = [big_l] * (n_days + 1)
rng = np.random.RandomState(42)
gaussians = rng.normal(0.0, 1.0, n_days)
se = s0
te = t0
for g in gaussians:
    ds = kappa * (big_l - se) * dt + sigma * sqrt_dt * g
    se = se + ds
    te = te + dt
    svec.append(se)
    tvec.append(te)

s = pd.Series(svec, index=tvec, name='S')

# Plot
# plt.plot(tvec, svec, color='blue')
# plt.plot(tvec, ltmean, color='red')
# plt.show()

#### Run tests ####
print()
print("Estimate MR-Method(1): compute_mean_reversion_params")
mr_res1 = compute_mean_reversion_params(s)
mr_rate1 = mr_res1['MR Rate']
mr_level1 = mr_res1['MR Level']
hl1 = mr_res1['Half Life']
p1 = mr_res1['DF p-value']

print("Estimate MR-Method(2): rolling_mean_reversion_params")
mr_res2 = rolling_mean_reversion_params(s, len(s) - 1).iloc[-1]
mr_rate2 = mr_res2['MR Rate']
mr_level2 = mr_res2['MR Level']
hl2 = mr_res2['Half Life']
p2 = mr_res2['DF p-value']


print(f"True MR level: {big_l:,.6f}")
print(f"Estimated MR level(1): {mr_level1:,.6f}")
print(f"Estimated MR level(2): {mr_level2:,.6f}")


print()
print(f"True MR speed: {kappa:,.6f}")
print(f"Estimated MR speed(1): {-mr_rate1 / dt:,.6f}")
print(f"Estimated MR speed(2): {-mr_rate2 / dt:,.6f}")

print()
print(f"Half Life(1): {hl1:,.6f}")
print(f"Half Life(2): {hl2:,.6f}")

print()
print(f"p-value(1): {p1:.3e}")
print(f"p-value(2): {p2:.3e}")


#### Show Kendall bias in rolling window ####
# The OLS estimate of b is biased downwards on short windows, i.e. towards too much mean reversion:
# E[b_est] - b ~ -(1 + 3 phi) / n, with phi = 1 + b and n the window (Kendall 1954, Marriott-Pope 1954).
# Not accurate at the unit root: for a random walk, the bias is closer to -5.4 / n than to -4 / n.
# The bias depends on n, not on dt: sampling more often over the same period does not remove it.
# Use long paths, so that the averages over the rolling windows are accurate.
n_long = 200_000
b_true = -kappa * dt
eps = sigma * sqrt_dt * rng.normal(0.0, 1.0, n_long)
dev = [0.0]
for e in eps:
    dev.append((1.0 + b_true) * dev[-1] + e)

paths = {'OU': (pd.Series(dev) + big_l, b_true), 'Random walk': (s0 + pd.Series(eps).cumsum(), 0.0)}
windows = [40, 60, 125, 250, 500, 1000, 2500]

print()
print(f"Kendall bias, true OU half-life: {-np.log(2) / np.log(1.0 + b_true):.1f} days")
mean_rates = {}
for name, (path, b_ref) in paths.items():
    rows = []
    for window in windows:
        fit = rolling_mean_reversion_params(path, window).iloc[window:]
        rows.append({'Window': window, 'True b': b_ref, 'Mean b': fit['MR Rate'].mean(),
                     'Kendall b': b_ref - (4.0 + 3.0 * b_ref) / window,
                     'Median HL': fit['Half Life'].median(),
                     'HL <= 20': (fit['Half Life'] <= 20.0).mean(),
                     'DF p < 5%': (fit['DF p-value'] < 0.05).mean()})

    table = pd.DataFrame(rows).set_index('Window')
    mean_rates[name] = table['Mean b']
    print()
    print(name)
    print(table.to_string(float_format='{:.4f}'.format))

# Plot
fig, ax = plt.subplots(figsize=(9, 5))
for (name, rates), color in zip(mean_rates.items(), ('blue', 'red'), strict=True):
    b_ref = paths[name][1]
    ax.plot(rates.index, rates, 'o-', color=color, label=f"{name}: mean estimate")
    ax.axhline(b_ref, color=color, linestyle='--', linewidth=0.8, label=f"{name}: true b")

ax.set_xscale('log')
ax.set_xticks(windows, labels=[str(w) for w in windows])
ax.minorticks_off()
ax.set_xlabel("Rolling window (days)")
ax.set_ylabel("MR rate b (per day)")
ax.set_title("Kendall bias: short windows overstate the mean reversion")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()
