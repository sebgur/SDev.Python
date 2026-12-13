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
- Still to do (deferred by user): pytest tests for `swap_series` (fake `calib_repo` with `get_available_curves`,
  real convention repo), `par_rates_stacked` / `par_rate_unstacked` directly, `to_daycount` DayCount pass-through.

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
  `use_float_cache` True/False = 'shifted'/'exact'. Vectorized = `Calendar.holidays_array()`, 2-D `CurveStack`
  times, `swaps.float_schedules` / `par_rates_vectorized` (Y/M regular swaps only, else NotImplementedError).
- Three-way benchmark (Mac): exact 6.3s (126us/rate), shifted 0.052s (1.05us), vectorized 0.105s (2.1us, 61x).
  Vectorized vs exact: max 6e-13bp, every series and date. vectorized_or_shifted 0.103s (same as vectorized).

## Things to keep in mind (not blockers)
- **'shifted' approximation**: see Benchmark: up to ~1bp on short swaps over 20Y; 'vectorized' is exact.
- **Pay lag ignored**: `FloatSchedule` pays on the adjusted accrual end; SOFR swaps pay T+2 (`pay_lag=2`).
  Small bias vs the true par rate (fraction of a bp). Add the pay lag if exact parity with
  `make_spot_swap_scheduler` is wanted.
- **Single calendar**: spot date and both legs use `conv.spot_calendar or fixed_leg.calendar`, one BDC
  (`fixed_leg.bdc`) for both legs. Fine for all swaps in `conventions.json` (legs share a calendar).
- **Single curve**: `swap_series` uses the float index curve for both discounting and projection;
  dual-curve is a later step.
- Where `Interpolation.value` raises (no extrapolation allowed), `CurveStack` returns NaN instead (pinned in tests).
