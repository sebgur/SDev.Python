""" Toy history of daily yield curves for benchmarking. Zero rates follow a Nelson-Siegel shape whose
    factors are mean-reverting. """
import datetime as dt
import time
from pathlib import Path
import numpy as np
from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve
from sdevpy.utilities.calendars import make_calendar
from sdevpy.utilities import dates as dts
from sdevpy.utilities import timegrids


PILLARS = ['1M', '3M', '6M', '1Y', '18M', '2Y', '3Y', '4Y', '5Y', '7Y', '10Y', '12Y', '15Y', '20Y', '25Y',
           '30Y', '40Y', '50Y']
NS_DECAY = 2.0  # Nelson-Siegel decay (years)
# Factor dynamics, annualized: dx = kappa (mean - x) dt + vol dW
FACTOR_X0 = np.array([0.045, -0.005, 0.000])  # level, slope, curvature at the start date
FACTOR_MEAN = np.array([0.040, -0.010, 0.000])
FACTOR_KAPPA = np.array([0.10, 0.40, 0.60])
FACTOR_VOL = np.array([0.008, 0.010, 0.015])


def business_days(start: dt.datetime, end: dt.datetime, cdr: str) -> list[dt.datetime]:
    """ Business days in [start, end] on calendar cdr """
    cal = make_calendar(cdr)
    n_days = (end - start).days
    days = (start + dt.timedelta(days=i) for i in range(n_days + 1))
    return [d for d in days if cal.is_business_day(d)]


def factor_paths(dates: list[dt.datetime], seed: int) -> np.ndarray:
    """ Exact OU steps between consecutive dates (calendar time): (n_dates, 3) """
    rng = np.random.default_rng(seed)
    x = np.empty((len(dates), 3))
    x[0] = FACTOR_X0
    for k in range(1, len(dates)):
        h = (dates[k] - dates[k - 1]).days / 365.0
        decay = np.exp(-FACTOR_KAPPA * h)
        std = FACTOR_VOL * np.sqrt((1.0 - decay**2) / (2.0 * FACTOR_KAPPA))
        x[k] = FACTOR_MEAN + (x[k - 1] - FACTOR_MEAN) * decay + std * rng.standard_normal(3)
    return x


def ns_zero_rates(t: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """ Nelson-Siegel zero rates at times t for factors (level, slope, curvature) """
    u = t / NS_DECAY
    loading = (1.0 - np.exp(-u)) / u
    return factors[0] + factors[1] * loading + factors[2] * (loading - np.exp(-u))


def toy_curve(curve_id: str, valdate: dt.datetime, factors: np.ndarray) -> InterpolatedYieldCurve:
    """ Zero-rate linear curve on PILLARS for the given factors """
    curve = InterpolatedYieldCurve(name=curve_id, valdate=valdate, interp_var='zerorate', interp_type='linear')
    pillar_dates = [dts.advance(valdate, p) for p in PILLARS]
    t = np.asarray(timegrids.model_time(valdate, pillar_dates))
    curve.set_data(pillar_dates, np.exp(-ns_zero_rates(t, factors) * t))
    return curve


def generate_toy_curves(root: Path, curve_id: str, start: dt.datetime, end: dt.datetime, seed: int=42,
                        cdr: str='USGOV', overwrite: bool=False) -> int:
    """ Write one curve per business day in [start, end] under root. Skipped if the folder already holds
        curves (unless overwrite). Returns the number of curves written. """
    folder = Path(root) / "yieldcurves" / curve_id
    if not overwrite and folder.is_dir() and any(folder.glob("*.json")):
        return 0

    folder.mkdir(parents=True, exist_ok=True)
    dates = business_days(start, end, cdr)
    for date, factors in zip(dates, factor_paths(dates, seed), strict=True):
        toy_curve(curve_id, date, factors).dump(folder / (date.strftime(dts.DATETIME_FILE_FORMAT) + ".json"))
    return len(dates)


if __name__ == "__main__":
    root = Path.home() / "sdevpy" / "timeseries"
    curve_id = "USD.SOFR.1D"
    start, end = dt.datetime(2005, 12, 19), dt.datetime(2025, 12, 19)

    timer = time.perf_counter()
    n = generate_toy_curves(root, curve_id, start, end)
    print(f"Generated {n} curves for {curve_id} in {time.perf_counter() - timer:.1f}s under {root}")
