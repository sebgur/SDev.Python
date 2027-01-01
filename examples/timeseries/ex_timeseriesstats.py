from pathlib import Path
import datetime as dt
from sdevpy.calibration.repository import CalibrationDataRepository
from sdevpy.calibration.filesource import CalibrationDataFileSource
from sdevpy.timeseries import swaptimeseries as swapts


######################## TODO #####################################################################
# * Make swap_series() receive dict "payload" that specifies a list of tenors per conv_id.
#   This way the input format can be generic rather than rectangular.
# * Not sure how to use the 'now' input in swap_series(), needs to be clarified.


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
print(df.head())

# Calculate spreads, butterfly, and a generic function


# Calculate returns


# Calculate statistics: should we do a version for the whole series
# and a sliding window one?
