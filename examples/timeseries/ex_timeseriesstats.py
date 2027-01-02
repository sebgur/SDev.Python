from pathlib import Path
import datetime as dt
import pandas as pd
from sdevpy.calibration.repository import CalibrationDataRepository
from sdevpy.calibration.filesource import CalibrationDataFileSource
from sdevpy.timeseries import timeseriestools as tst
from sdevpy.timeseries import swaptimeseries as swapts
from sdevpy.timeseries import seriesstats as sst
from sdevpy.timeseries import rvscanner as rvs
from sdevpy.timeseries import swapcarry as swc


######################## TODO #####################################################################
# * Make swap_series() receive dict "payload" that specifies a list of tenors per conv_id.
# * Input pillars with the single string 1Yx2Y, so then there's a similar logic for the spreads?
#   This way the input format can be generic rather than rectangular.
# * Not sure how to use the 'now' input in swap_series(), needs to be clarified.
# * Check the last line of the summaries thing, to get the stats on the total window.
#   Does it make sense, for speed, to implement a function that only does the last line?


# Specify series to query
start_date = dt.datetime(2005, 12, 19)
end_date = dt.datetime(2025, 12, 19)
conv_id = 'USD.SOFR.1D.SWAP'
expiries = ['', '', '', '3Y', '10Y']
tenors = ['1Y', '5Y', '10Y', '2Y', '20Y']

# Query data
calib_repo = CalibrationDataRepository(CalibrationDataFileSource(root=Path.home() / "sdevpy" / "timeseries"))
conv_ids = [conv_id] * len(tenors)
df = swapts.swap_series(calib_repo, conv_ids, expiries, tenors, start_date, end_date)
df = df.set_index('Date')
print(df.head())

# Calculate spreads, butterfly, and a generic function
# Combine series: spreads, butterfly, custom weights, row-by-row functions
ids = {f"{e + 'x' if e else ''}{t}": swapts.swap_series_id(conv_id, e, t)
       for e, t in zip(expiries, tenors, strict=True)}  # '1Y', '5Y', '10Y', '3Yx2Y', '10Yx20Y'
combos = pd.concat([
    # Curve slope, 10Y minus 1Y, in bp
    tst.combine_series(df, [ids['1Y'], ids['10Y']], 'spread', scale=100.0, name='1s10s'),
    # Curvature, 2 x 5Y - 1Y - 10Y, in bp
    tst.combine_series(df, [ids['1Y'], ids['5Y'], ids['10Y']], 'butterfly', scale=100.0, name='1s5s10s'),
    # Custom weights on 4 series, in bp
    tst.combine_series(df, [ids['1Y'], ids['5Y'], ids['10Y'], ids['10Yx20Y']], weights=[0.5, -1.0, 1.0, -0.5],
                       scale=100.0, name='custom4'),
    # Level: average of the spot rates, in %
    tst.combine_series(df, [ids['1Y'], ids['5Y'], ids['10Y']], 'average', name='spot_avg'),
    # Highest of the two forward rates, in %
    tst.combine_series(df, [ids['3Yx2Y'], ids['10Yx20Y']], 'max', name='fwd_max'),
], axis=1)
print(combos.tail())
print(combos.describe().round(2))

# Calculate returns: absolute changes in bp
rets_abs = tst.compute_returns(combos[['1s10s', '1s5s10s', 'custom4']])
rets_log = tst.compute_returns(combos[['spot_avg', 'fwd_max']], method='log', shift=3.0)
rets_weekly = tst.compute_returns(combos[['1s10s']], horizon=5, overlapping=False)
print(pd.concat([rets_abs, rets_log], axis=1).dropna().describe().round(4))

#### Calculate statistics ####
# Whole-sample statistics of the daily changes
print(sst.summary_stats(pd.concat([rets_abs, rets_log], axis=1)).round(3))

# Whole-sample statistics of the levels: zscore, pct_rank and range_pos are those of the last point
print(sst.summary_stats(combos).round(4))

# Rolling: 1Y z-score, percentile rank and range position of the butterfly, and 3M vol of its daily changes
zs = sst.rolling_stats(combos['1s5s10s'], ['zscore', 'pct_rank', 'range_pos'], window=252)
vol = sst.rolling_stats(rets_abs['1s5s10s'], 'std', window=63)
print(pd.concat([zs, vol], axis=1).dropna().tail())

# Carry + roll over 3M of each swap (receiver, bp), then of the combinations with the same weights
cr = swc.carry_roll_series(calib_repo, conv_ids, expiries, tenors, '3M', start_date, end_date)
c = cr['Carry+Roll']
carry = pd.concat([tst.combine_series(c, [ids['1Y'], ids['10Y']], 'spread', name='1s10s'),
                   tst.combine_series(c, [ids['1Y'], ids['5Y'], ids['10Y']], 'butterfly', name='1s5s10s'),
                   tst.combine_series(c, [ids['1Y'], ids['5Y'], ids['10Y'], ids['10Yx20Y']],
                                      weights=[0.5, -1.0, 1.0, -0.5], name='custom4')], axis=1)

# RV scanner with carry, sorted by carry per unit of risk
pd.set_option('display.width', 250)
scanner = rvs.scan(combos[['1s10s', '1s5s10s', 'custom4']], carry=carry, carry_horizon=0.25, sort_by='Carry/Risk')
print(scanner.round(3).T)
