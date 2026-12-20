""" Generate a mean-reverting process and test its properties.
    The process s(t) is defined by
        ds(t) = kappa x (bigl - s(t-1))dt + sigma x dW(t)
    where bigl is the long term mean and kappa is the mean reversion speed
 """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # noqa
from sdevpy.timeseries.meanreversion import compute_mean_reversion_params, rolling_mean_reversion_params


##################### TODO ########################################################################
# Why are the p-values different in both tests?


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
p1 = mr_res1['Series p-value']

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



#### Show Kendall bias in rolling window
