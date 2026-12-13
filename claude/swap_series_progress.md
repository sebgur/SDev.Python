# swap_series — progress notes

Last updated: 2026-12-13. Work is step-by-step: Claude proposes code, user types it in.

## Goal
Run `swap_series` (`sdevpy/timeseries/swaptimeseries.py`) on real examples: a curve history, then a case with
different discount and forward curves. Order: clear the blockers, test `CurveStack` and `swap_series`, then set up
the examples.

## Blockers
1. Done: `Interpolation.pieces()` + per-interpolator `pieces()` / `extrapolation_line()`; strict extrapolation
   masks in `CurveStack.interp_value` (now match `Interpolation.value`).
2. Done: `swap_series` read `conv.fixed_calendar`, `fix_freq`, ... which `FixFloatSwapConvention` doesn't have.
   Fix: build `sched_args` from `conv.fixed_leg` / `float_leg` / `spot_lag` / index daycount, passed to both
   `float_schedule` and `par_rate_unstacked`; `to_daycount` passes a `DayCount` through.
3. Done: `par_rate_unstacked` builds a `FloatSchedule` on its own valdate; shared `_par_rates(ps, pf, sched)`
   (`...` indexing: 1-D curve or 2-D stack) used by both paths. Unstacked = exact per-date reference.
4. Done: live row priced with `par_rate_unstacked` on caller-supplied `live_curves={curve_id: curve}` (ValueError
   if missing); `get_available_curves` gets the resolved `live_date` (raw 'live'/None raised TypeError).
5. Fixed with 2: spot lag and BDC were not passed to `float_schedule`.

## Tests done
- `test_swaps.py`: `swap_unadjusted_dates`, `float_schedule` (structure, accruals, BDC, empty expiry).
- `test_curvestack.py` (new): stack vs each curve's `discount_float`, all schemes, mixed/padded stacks, NaN pins.
- `test_interpolation.py`: step `pieces()`, `NotImplementedError` cases.
- `test_calendars.py`: `holidays_array` vs `is_business_day`. `test_curvestack.py`: per-curve times (2-D).
- `test_swaps.py`: `float_schedules` vs `float_schedule` (730 calendar days, SOFR/EURIBOR), irregular raise,
  `par_rates_vectorized` vs `par_rate_unstacked` (single and dual curve).
- `test_timeseries.py`: `swap_series` on a fake calib repo (modes, dual curve, override, keep_missing, fallback,
  live row/end dates/errors); `test_swaps.py`: `par_rates_stacked`, 30E/360 and unsupported daycounts in
  `float_schedules`. swaptimeseries.py and swaps.py now 100% covered.
- Still open: `to_daycount` DayCount pass-through test.

## Benchmark (`__main__` of swaptimeseries.py)
- Toy history: `examples/calibration/ex_toycurvedata.py` writes 5003 USD.SOFR.1D curves (USGOV business days
  19-Dec-2005 .. 19-Dec-2025, Nelson-Siegel with OU factors, seed 42, 18 pillars, zerorate linear) under
  `Path.home() / "sdevpy" / "timeseries"`. Live: Mon 22-Dec-2025 11:00 NY, 19-Dec EOD re-dated +3bp.
- 10 SOFR series (spot 1Y/2Y/5Y/10Y/30Y, fwd 1Yx1Y/2Yx3Y/5Yx5Y/10Yx10Y/10Yx20Y) x 5004 dates = 50040 rates.
- Timings (Mac): cold load 0.32s, CurveStack 16ms, cached 0.053s (1.0us/rate), exact 6.3s (126us/rate): 121x.
  Exact path cost is the pure-Python schedule build per date and series.
- Accuracy cached vs exact: max |diff| 0.98bp (1Y), 0.89 (2Y), 0.86 (1Yx1Y), 0.43 (5Y), 0.15 (30Y), 0.02 (10Yx20Y);
  RMS 0.03-0.21bp, mean bias -0.02 to -0.12bp, |diff| > 0.1bp on ~45% of days for 1Y/2Y. First date and live row
  exact. Cause: the `dates[0]` (Monday) schedule always has a 2-day spot; Thu/Fri spot is 4 days, and
  weekend/holiday rolls differ.
- Done: `swap_series(float_cache=...)` in {'exact', 'shifted', 'vectorized', 'vectorized_or_shifted' (default:
  vectorized, per-series fallback to shifted on NotImplementedError from `float_schedules`)}; legacy
  `use_float_cache` removed. Vectorized = `Calendar.holidays_array()`, 2-D `CurveStack`
  times, `swaps.float_schedules` / `par_rates_vectorized` (Y/M regular swaps only, else NotImplementedError).
- Three-way benchmark (Mac): exact 6.3s (126us/rate), shifted 0.052s (1.05us), vectorized 0.105s (2.1us, 61x).
  Vectorized vs exact: max 6e-13bp, every series and date. vectorized_or_shifted 0.103s (same as vectorized).

## Dual curve (done)
- `RFR_CURVES` (rateconventions.py: USD SOFR, EUR ESTR, GBP SONIA, JPY TONA, CHF SARON), used by dataset.py and
  `_discount_curve_id(conv_id, conv, disc_curves)`: `disc_curves` override, else RFR curve of the currency, else
  the float index curve.
- `swap_series`: curves loaded and stacked once per (discount, projection) pair, on dates where both exist
  (single curve: same list/stack for both roles). `live_curves` must hold every discount and projection curve;
  the ValueError lists the missing ones.
- Toy data: `generate_toy_curve_pair` writes EUR.ESTR.1D and EUR.EURIBOR.6M (5122 TARGET days each, seed 7);
  EURIBOR = ESTR + OU basis (x0 15bp, mean 25bp, kappa 0.5, vol 20bp) x term shape 0.8 + 0.4(1 - exp(-t/3)).
- `__main__` test_id 'dual_curve': 5 EURIBOR 6M (ESTR-discounted) + 5 ESTR swaps x 5123 dates, live row.
  Mac: exact 10.0s (196us/rate), shifted 0.133s (2.6us, max err 2.24bp on EURIBOR 2Y), vectorized and
  vectorized_or_shifted 0.205s (4.0us, 49x, max err 1e-12bp). ESTR vs EURIBOR discounting of EURIBOR swaps:
  mean -0.15..+0.16bp, max 1.4bp (30Y). EURIBOR - ESTR par basis mean 25-32bp.

## Things to keep in mind (not blockers)
- **'shifted' approximation**: see Benchmark: up to ~1bp on short swaps over 20Y; 'vectorized' is exact.
- **Pay lag ignored**: `FloatSchedule` pays on the adjusted accrual end; SOFR swaps pay T+2 (`pay_lag=2`).
  Small bias vs the true par rate (fraction of a bp). Add the pay lag if exact parity with
  `make_spot_swap_scheduler` is wanted.
- **Single calendar**: spot date and both legs use `conv.spot_calendar or fixed_leg.calendar`, one BDC
  (`fixed_leg.bdc`) for both legs. Fine for all swaps in `conventions.json` (legs share a calendar).
- **Discounting default**: a series in a `RFR_CURVES` currency is discounted on the RFR curve (cash CSA) even
  when projected on an IBOR curve: its dates are those where both curves exist. Override with `disc_curves`.
- Where `Interpolation.value` raises (no extrapolation allowed), `CurveStack` returns NaN instead (pinned in tests).
