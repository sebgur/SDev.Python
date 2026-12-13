import numpy as np
from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve, YieldCurveVariable


class CurveStack:
    """ Stacking multiple instances of InterpolatedYieldCurve for vectorized evaluation of discount factors.
        Built from each curve's own Interpolation.pieces(), so it follows each curve's interpolation,
        extrapolation and interpolation variable (curves of different types can be mixed). """
    def __init__(self, curves: list[InterpolatedYieldCurve]):
        polys = [c.interp.pieces() for c in curves]
        n_curves = len(polys)
        n_breaks = max(len(p.x) for p in polys)
        n_coefs = max(p.c.shape[0] for p in polys)
        self.breaks = np.full((n_curves, n_breaks), np.inf)
        self.coefs = np.zeros((n_coefs, n_curves, n_breaks - 1))
        self.n_intervals = np.empty(n_curves, dtype=int)
        for row, poly in enumerate(polys):
            self.breaks[row, :len(poly.x)] = poly.x
            self.coefs[n_coefs - poly.c.shape[0]:, row, :poly.c.shape[1]] = poly.c
            self.n_intervals[row] = poly.c.shape[1]
        self.x_left = np.array([p.x_left for p in polys])
        self.x_right = np.array([p.x_right for p in polys])
        self.eps = np.array([p.eps for p in polys])
        self.extrapolate = np.array([p.extrapolate for p in polys])
        self.left_use, self.left_value, self.left_slope = self._extrapolation_lines([p.left for p in polys])
        self.right_use, self.right_value, self.right_slope = self._extrapolation_lines([p.right for p in polys])
        self.var = np.array([c.interp_var.value for c in curves])

        finite = np.isfinite(self.breaks)
        self._x_min, self._x_max = self.breaks[finite].min(), self.breaks[finite].max()
        self._breaks_fill = np.where(finite, self.breaks, self._x_max)

    @staticmethod
    def _extrapolation_lines(lines: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ Per-curve (use, value, slope) arrays for each curve's (value, slope) line or None """
        use = np.array([line is not None for line in lines])
        value = np.array([line[0] if line is not None else 0.0 for line in lines])
        slope = np.array([line[1] if line is not None else 0.0 for line in lines])
        return use, value, slope

    def _interval(self, t: np.ndarray) -> np.ndarray:
        """ Index of the interval containing each t on each curve, (n_curves, n_times), via one flat
            searchsorted: each row is shifted by its own offset so rows never overlap """
        n_curves, n_breaks = self.breaks.shape
        lo = min(self._x_min, t.min()) - 1.0
        width = max(self._x_max, t.max()) - lo + 1.0
        offsets = (np.arange(n_curves) * width)[:, None]
        flat = (self._breaks_fill - lo + offsets).ravel()
        # pos = np.searchsorted(flat, (t[None, :] - lo + offsets).ravel(), side='right').reshape(n_curves, -1)
        pos = np.searchsorted(flat, (t - lo + offsets).ravel(), side='right').reshape(n_curves, -1)
        idx = pos - (np.arange(n_curves) * n_breaks)[:, None] - 1
        return np.clip(idx, 0, (self.n_intervals - 1)[:, None])

    def _times(self, t) -> np.ndarray:
        """ Times as (1, n_times), shared by all curves, or (n_curves, n_times), one row per curve """
        t = np.asarray(t, dtype=float)
        if t.ndim <= 1:
            return np.atleast_1d(t)[None, :]
        if t.ndim != 2 or t.shape[0] not in (1, self.breaks.shape[0]):
            raise ValueError(f"Per-curve times must have shape ({self.breaks.shape[0]}, n_times), got {t.shape}")
        return t

    def interp_value(self, t) -> np.ndarray:
        """ Interpolated variable for every curve at times t: (n_curves, n_times). t is either shared by all
            curves, (n_times,), or given per curve, (n_curves, n_times) """
        t_row = self._times(t)
        idx = self._interval(t_row)
        # t = np.atleast_1d(np.asarray(t, dtype=float))
        # t_row = t[None, :]
        # idx = self._interval(t)
        rows = np.arange(self.breaks.shape[0])[:, None]
        dx = t_row - self.breaks[rows, idx]
        y = np.zeros_like(dx)
        for coef in self.coefs:
            y = y * dx + coef[rows, idx]
        # Extrapolation, same rules as Interpolation.value()
        below = t_row < (self.x_left - self.eps)[:, None]
        above = t_row > (self.x_right + self.eps)[:, None]
        # below = t_row < (self.x_left + self.eps)[:, None]
        # above = t_row > (self.x_right - self.eps)[:, None]
        y_left = self.left_value[:, None] + self.left_slope[:, None] * (t_row - self.x_left[:, None])
        y_right = self.right_value[:, None] + self.right_slope[:, None] * (t_row - self.x_right[:, None])
        # Polynomials that may not be extended (e.g. scipy Akima): NaN strictly outside the grid
        outside = (t_row < self.x_left[:, None]) | (t_row > self.x_right[:, None])
        y = np.where(outside & ~self.extrapolate[:, None], np.nan, y)
        y = np.where(below & self.left_use[:, None], y_left, y)
        y = np.where(above & self.right_use[:, None], y_right, y)
        return y

    def discount_float(self, t) -> np.ndarray:
        """ Discount factors for every curve at times t (years from each curve's valdate): (n_curves, n_times).
            t is either shared by all curves, (n_times,), or given per curve, (n_curves, n_times) """
        t_row = self._times(t)
        y = self.interp_value(t_row)
        # t = np.atleast_1d(np.asarray(t, dtype=float))
        # y = self.interp_value(t)
        var = self.var[:, None]
        return np.select([var == YieldCurveVariable.ZERORATE.value, var == YieldCurveVariable.DISCOUNT.value],
                         [np.exp(-y * t_row), y], default=np.exp(y))
