# swap_series — progress notes

Last updated: 2026-12-12. Work is step-by-step: Claude proposes code, user types it in.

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
- Still to do: `par_rates_stacked`, `par_rate_unstacked`, `swap_series` (fake `calib_repo` with
  `get_available_curves`, real convention repo). Stacked = unstacked exactly on `dates[0]`, within tolerance later
  (schedule built once on `dates[0]` and reused: weekend/holiday rolls shift on later dates).

## Things to keep in mind (not blockers)
- **Cached schedule approximation**: `par_rates_stacked` reuses the `dates[0]` schedule shifted to each date, so
  weekend/month-end rolls differ from the true swap. Fake sloped curves 15-22 Dec 2025: exact on `dates[0]`, up to
  0.29bp later (EURIBOR 6M 2Yx10Y). Option: rebuild the schedule when the roll pattern changes.
- **Pay lag ignored**: `FloatSchedule` pays on the adjusted accrual end; SOFR swaps pay T+2 (`pay_lag=2`).
  Small bias vs the true par rate (fraction of a bp). Add the pay lag if exact parity with
  `make_spot_swap_scheduler` is wanted.
- **Single calendar**: spot date and both legs use `conv.spot_calendar or fixed_leg.calendar`, one BDC
  (`fixed_leg.bdc`) for both legs. Fine for all swaps in `conventions.json` (legs share a calendar).
- **Single curve**: `swap_series` uses the float index curve for both discounting and projection;
  dual-curve is a later step.
- Leftover debug `print(series_id)` in `swap_series` (line 50).
- Pre-existing ruff E731 in `swaps.py` `__main__` (lambda `df_proj`).
- Where `Interpolation.value` raises (no extrapolation allowed), `CurveStack` returns NaN instead (pinned in tests).
